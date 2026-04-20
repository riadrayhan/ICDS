"""ThreatAgent: fuses detector outputs + behavioral rules into alerts."""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import numpy as np

from ..detectors.types import FrameDetections
from . import behaviors as B
from .severity import Alert, Severity, fuse


class ThreatAgent:
    """Stateful per-camera agent.

    Call :meth:`process` once per frame. Returns a list of new :class:`Alert`
    objects (already de-duplicated by cooldown).
    """

    def __init__(
        self,
        cam_id: str,
        agent_cfg: dict,
        zones: dict[str, list[tuple[float, float]]] | None = None,
    ) -> None:
        self.cam_id = cam_id
        self.cfg = agent_cfg or {}
        self.zones = zones or {}
        hist_secs = float(self.cfg.get("history_seconds", 5.0))
        self.history = B.TrackHistory(history_seconds=hist_secs)
        self._cooldowns: dict[str, float] = self.cfg.get("cooldown_seconds", {}) or {}
        # last-emit ts keyed by (label_root, track_key)
        self._last_emit: dict[tuple[str, str], float] = {}
        self._rolling: dict = {}
        # Motion state
        self._prev_gray: np.ndarray | None = None
        self._motion_history: list[tuple[float, float]] = []  # (ts, ratio)

    # ------------------------------------------------------------------ #

    def _cooldown_for(self, label: str) -> float:
        root = label.split(":")[0]
        return float(self._cooldowns.get(root, 5.0))

    def _should_emit(self, label: str, ts: float, track_ids: Iterable[int]) -> bool:
        root = label.split(":")[0]
        tkey = ",".join(str(t) for t in sorted(set(track_ids))) or "_"
        key = (root, tkey)
        last = self._last_emit.get(key, -1e9)
        if ts - last < self._cooldown_for(label):
            return False
        self._last_emit[key] = ts
        return True

    # ------------------------------------------------------------------ #

    def process(self, fd: FrameDetections, image: "np.ndarray | None" = None) -> list[Alert]:
        self.history.update(fd)
        thr = self.cfg.get("thresholds", {}) or {}

        raw: list[B.RuleResult] = []
        raw += B.rule_weapon(fd)
        raw += B.rule_fire(fd)
        raw += B.rule_fight(fd, self.history, thr)
        raw += B.rule_running(fd, self.history, thr)
        raw += B.rule_loiter(fd, self.history, thr, self.zones)
        raw += B.rule_crowd_anomaly(fd, self.history, thr, self._rolling)
        raw += B.rule_person_present(fd)

        # Motion-anomaly: frame-diff inside person bboxes. Requires multiple
        # persons close together (fight signature) to avoid firing on single-person
        # dancing, exercise, or waving. Works even when pose/track is unreliable.
        if image is not None:
            persons = fd.persons()
            ratio, new_gray = B.compute_motion_ratio(
                self._prev_gray, image, persons,
                pixel_thr=int(thr.get("motion_pixel_thr", 25)),
            )
            self._prev_gray = new_gray
            self._motion_history.append((fd.ts, ratio))
            window = float(thr.get("motion_window_s", 1.0))
            cutoff = fd.ts - window
            while self._motion_history and self._motion_history[0][0] < cutoff:
                self._motion_history.pop(0)

            min_people = int(thr.get("motion_min_people", 2))
            proximity = float(thr.get("motion_proximity_ratio", 1.4))
            close_pair = False
            if len(persons) >= min_people:
                import math as _math
                mean_h = max(1.0, float(np.mean([p.h for p in persons])))
                for i, a in enumerate(persons):
                    for b in persons[i + 1:]:
                        if _math.hypot(a.cx - b.cx, a.cy - b.cy) < proximity * mean_h:
                            close_pair = True
                            break
                    if close_pair:
                        break

            if len(self._motion_history) >= int(thr.get("motion_min_frames", 4)):
                mean_ratio = float(
                    sum(r for _, r in self._motion_history) / len(self._motion_history)
                )
                trigger = float(thr.get("motion_trigger_ratio", 0.32))
                if (mean_ratio >= trigger
                        and len(persons) >= min_people
                        and close_pair):
                    raw.append(B.RuleResult(
                        label="violent_motion",
                        evidence={"mean_ratio": round(mean_ratio, 3),
                                  "persons": len(persons),
                                  "close_pair": close_pair},
                        track_ids=[p.track_id for p in persons
                                   if p.track_id is not None],
                    ))

        context_labels = {r.label for r in raw}
        alerts: list[Alert] = []
        for r in raw:
            if not self._should_emit(r.label, fd.ts, r.track_ids):
                continue
            sev: Severity = fuse(r.label, context_labels)
            alerts.append(Alert(
                cam_id=self.cam_id,
                ts=fd.ts,
                label=r.label,
                severity=sev,
                message=_format_message(r.label, sev, r.evidence),
                evidence=r.evidence,
                track_ids=r.track_ids,
            ))
        return alerts


def _format_message(label: str, sev: str, evidence: dict) -> str:
    root = label.split(":")[0]
    if root == "weapon":
        kind = label.split(":", 1)[1] if ":" in label else "weapon"
        return f"[{sev.upper()}] Weapon detected: {kind} (conf={evidence.get('conf')})"
    if root == "fire":
        return f"[{sev.upper()}] Fire/smoke detected ({evidence.get('conf')})"
    if root == "fight":
        return f"[{sev.upper()}] Physical fight detected between {len(evidence)} signals"
    if root == "running":
        return f"[{sev.upper()}] Person running/fleeing (ratio {evidence.get('speed_ratio')})"
    if root == "loiter":
        return f"[{sev.upper()}] Suspicious loitering in zone '{evidence.get('zone')}' for {evidence.get('dwell_s')}s"
    if root == "crowd_anomaly":
        return f"[{sev.upper()}] Crowd anomaly: {evidence.get('people')} people, speed jump"
    if root == "person_present":
        n = evidence.get("count", 1)
        return f"[{sev.upper()}] Person detected ({n} in view) \u2014 agent monitoring"
    if root == "distress_audio":
        return f"[{sev.upper()}] Distress shout detected (loudness {evidence.get('rms')})"
    if root == "violent_motion":
        return (f"[{sev.upper()}] Violent motion detected "
                f"(intensity {evidence.get('mean_ratio')}, persons={evidence.get('persons')})")
    return f"[{sev.upper()}] {label}"
