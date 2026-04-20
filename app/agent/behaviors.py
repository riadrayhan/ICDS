"""Behavioral rules operating on per-track history.

Each rule returns zero or more (label, evidence, track_ids) tuples.
"""
from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Deque

import numpy as np

from ..detectors.types import Detection, FrameDetections


# ---------- track history ------------------------------------------------- #

@dataclass
class TrackState:
    track_id: int
    samples: Deque[tuple[float, Detection]] = field(default_factory=lambda: deque(maxlen=150))

    def add(self, ts: float, det: Detection) -> None:
        self.samples.append((ts, det))

    def last(self) -> tuple[float, Detection] | None:
        return self.samples[-1] if self.samples else None

    def at_or_before(self, target_ts: float) -> tuple[float, Detection] | None:
        best = None
        for ts, det in self.samples:
            if ts <= target_ts:
                best = (ts, det)
            else:
                break
        return best


class TrackHistory:
    def __init__(self, history_seconds: float = 5.0) -> None:
        self.history_seconds = history_seconds
        self.tracks: dict[int, TrackState] = {}

    def update(self, fd: FrameDetections) -> None:
        cutoff = fd.ts - self.history_seconds
        for det in fd.persons():
            if det.track_id is None:
                continue
            st = self.tracks.get(det.track_id)
            if st is None:
                st = TrackState(track_id=det.track_id)
                self.tracks[det.track_id] = st
            st.add(fd.ts, det)
            # prune old samples
            while st.samples and st.samples[0][0] < cutoff:
                st.samples.popleft()
        # drop tracks that haven't been seen recently
        dead = [tid for tid, st in self.tracks.items()
                if not st.samples or st.samples[-1][0] < cutoff]
        for tid in dead:
            del self.tracks[tid]


# ---------- helpers ------------------------------------------------------- #

# COCO-17 pose indices
KP_LWRIST, KP_RWRIST = 9, 10


def _speed_px_per_sec(st: TrackState) -> float:
    if len(st.samples) < 2:
        return 0.0
    t0, d0 = st.samples[0]
    t1, d1 = st.samples[-1]
    dt = max(1e-3, t1 - t0)
    dx = d1.cx - d0.cx
    dy = d1.cy - d0.cy
    return math.hypot(dx, dy) / dt


def _mean_bbox_h(dets: list[Detection]) -> float:
    if not dets:
        return 1.0
    return float(np.mean([d.h for d in dets]))


def _wrist_speed(st: TrackState) -> float:
    """Return the maximum wrist speed (px/s) across the track window."""
    pts: list[tuple[float, float, float]] = []  # (ts, x, y) for any wrist kp
    for ts, det in st.samples:
        if det.keypoints is None:
            continue
        for idx in (KP_LWRIST, KP_RWRIST):
            if idx < det.keypoints.shape[0]:
                x, y, c = det.keypoints[idx]
                if c > 0.3:
                    pts.append((ts, float(x), float(y)))
    if len(pts) < 2:
        return 0.0
    speeds = []
    for i in range(1, len(pts)):
        t0, x0, y0 = pts[i - 1]
        t1, x1, y1 = pts[i]
        dt = max(1e-3, t1 - t0)
        speeds.append(math.hypot(x1 - x0, y1 - y0) / dt)
    return float(max(speeds)) if speeds else 0.0


def _point_in_polygon(x: float, y: float, poly: list[tuple[float, float]]) -> bool:
    n = len(poly)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        intersect = ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-9) + xi)
        if intersect:
            inside = not inside
        j = i
    return inside


# ---------- rules --------------------------------------------------------- #

@dataclass
class RuleResult:
    label: str
    evidence: dict
    track_ids: list[int]


def rule_weapon(fd: FrameDetections) -> list[RuleResult]:
    out: list[RuleResult] = []
    for w in fd.weapons():
        out.append(RuleResult(
            label=f"weapon:{w.cls_name.lower()}",
            evidence={"conf": round(w.conf, 3),
                      "bbox": [w.x1, w.y1, w.x2, w.y2]},
            track_ids=[],
        ))
    return out


def rule_fire(fd: FrameDetections) -> list[RuleResult]:
    out: list[RuleResult] = []
    for f in fd.fires():
        out.append(RuleResult(
            label=f"fire:{f.cls_name.lower()}",
            evidence={"conf": round(f.conf, 3),
                      "bbox": [f.x1, f.y1, f.x2, f.y2]},
            track_ids=[],
        ))
    return out


def rule_fight(fd: FrameDetections, hist: TrackHistory, cfg: dict) -> list[RuleResult]:
    persons = fd.persons()
    if len(persons) < 2:
        return []
    prox_ratio = float(cfg.get("fight_proximity_px_ratio", 1.1))
    wrist_min = float(cfg.get("fight_wrist_speed", 180.0))
    min_frames = int(cfg.get("fight_min_frames", 5))

    mean_h = _mean_bbox_h(persons)
    out: list[RuleResult] = []
    seen: set[tuple[int, int]] = set()
    for i, a in enumerate(persons):
        for b in persons[i + 1:]:
            if a.track_id is None or b.track_id is None:
                continue
            key = tuple(sorted((a.track_id, b.track_id)))
            if key in seen:
                continue
            seen.add(key)
            dist = math.hypot(a.cx - b.cx, a.cy - b.cy)
            if dist > prox_ratio * mean_h:
                continue
            sta = hist.tracks.get(a.track_id)
            stb = hist.tracks.get(b.track_id)
            if not sta or not stb:
                continue
            if len(sta.samples) < min_frames or len(stb.samples) < min_frames:
                continue
            ws = max(_wrist_speed(sta), _wrist_speed(stb))
            if ws < wrist_min:
                continue
            out.append(RuleResult(
                label="fight",
                evidence={
                    "distance_px": round(dist, 1),
                    "mean_bbox_h": round(mean_h, 1),
                    "max_wrist_speed": round(ws, 1),
                },
                track_ids=[a.track_id, b.track_id],
            ))
    return out


def rule_running(fd: FrameDetections, hist: TrackHistory, cfg: dict) -> list[RuleResult]:
    ratio = float(cfg.get("running_speed_ratio", 2.0))
    min_frames = int(cfg.get("running_min_frames", 8))
    out: list[RuleResult] = []
    for det in fd.persons():
        if det.track_id is None:
            continue
        st = hist.tracks.get(det.track_id)
        if not st or len(st.samples) < min_frames:
            continue
        sp = _speed_px_per_sec(st)
        if det.h <= 1:
            continue
        if sp / det.h >= ratio:
            out.append(RuleResult(
                label="running",
                evidence={"speed_px_s": round(sp, 1),
                          "speed_ratio": round(sp / det.h, 2)},
                track_ids=[det.track_id],
            ))
    return out


def rule_loiter(fd: FrameDetections, hist: TrackHistory, cfg: dict,
                zones: dict[str, list[tuple[float, float]]]) -> list[RuleResult]:
    if not zones:
        return []
    min_secs = float(cfg.get("loiter_seconds", 15.0))
    max_move = float(cfg.get("loiter_max_move_ratio", 0.4))
    out: list[RuleResult] = []
    W, H = fd.width, fd.height
    # convert normalized polygons to pixel polys
    zones_px = {name: [(x * W, y * H) for x, y in poly] for name, poly in zones.items()}

    for det in fd.persons():
        if det.track_id is None:
            continue
        st = hist.tracks.get(det.track_id)
        if not st or len(st.samples) < 5:
            continue
        # check current centroid in any zone
        for zname, poly in zones_px.items():
            if not _point_in_polygon(det.cx, det.cy, poly):
                continue
            # verify all samples within history window are inside + low movement
            xs = [d.cx for _, d in st.samples]
            ys = [d.cy for _, d in st.samples]
            if not all(_point_in_polygon(x, y, poly) for x, y in zip(xs, ys)):
                continue
            dwell = st.samples[-1][0] - st.samples[0][0]
            if dwell < min_secs:
                continue
            move = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
            if det.h > 0 and move / det.h > max_move:
                continue
            out.append(RuleResult(
                label="loiter",
                evidence={"zone": zname, "dwell_s": round(dwell, 1),
                          "move_ratio": round(move / max(1.0, det.h), 2)},
                track_ids=[det.track_id],
            ))
            break
    return out


def rule_crowd_anomaly(fd: FrameDetections, hist: TrackHistory, cfg: dict,
                       rolling: dict) -> list[RuleResult]:
    min_people = int(cfg.get("crowd_min_people", 6))
    jump = float(cfg.get("crowd_speed_jump_ratio", 2.5))
    persons = fd.persons()
    if len(persons) < min_people:
        rolling["mean_speed"] = rolling.get("mean_speed", 0.0) * 0.9
        return []
    speeds = []
    for p in persons:
        if p.track_id is None:
            continue
        st = hist.tracks.get(p.track_id)
        if st:
            speeds.append(_speed_px_per_sec(st))
    if not speeds:
        return []
    mean_sp = float(np.mean(speeds))
    baseline = rolling.get("mean_speed", mean_sp)
    rolling["mean_speed"] = 0.8 * baseline + 0.2 * mean_sp
    if baseline > 1.0 and mean_sp / baseline >= jump:
        return [RuleResult(
            label="crowd_anomaly",
            evidence={"people": len(persons),
                      "mean_speed": round(mean_sp, 1),
                      "baseline": round(baseline, 1)},
            track_ids=[p.track_id for p in persons if p.track_id is not None],
        )]
    return []


def rule_person_present(fd: FrameDetections) -> list[RuleResult]:
    """Low-severity heartbeat alert: visible proof the agent is alive when a
    person enters the frame. Cooldown (configured in fusion) prevents spam."""
    persons = fd.persons()
    if not persons:
        return []
    tids = [p.track_id for p in persons if p.track_id is not None]
    return [RuleResult(
        label="person_present",
        evidence={"count": len(persons)},
        track_ids=tids,
    )]


def rule_violent_motion(fd: FrameDetections, prev_gray, motion_state: dict,
                        cfg: dict) -> tuple[list[RuleResult], "np.ndarray | None"]:
    """Frame-difference based violent-motion detector.

    Computes the fraction of significantly-changed pixels *inside person bboxes*
    between consecutive frames. A sustained spike indicates fast/violent motion
    (fighting, running, thrashing) that works even on videos-of-videos where
    track-based pose rules don't fire.
    """
    import cv2  # local import
    from .behaviors import _grey as _  # no-op
    # We don't have direct access to the image here; handled in pipeline instead.
    return [], None


def compute_motion_ratio(prev_gray: "np.ndarray | None", cur_bgr: "np.ndarray",
                         persons: list[Detection], pixel_thr: int = 25) -> tuple[float, "np.ndarray"]:
    """Return (changed_pixel_ratio_in_person_regions, new_gray)."""
    import cv2
    cur_gray = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2GRAY)
    cur_gray = cv2.GaussianBlur(cur_gray, (5, 5), 0)
    if prev_gray is None or prev_gray.shape != cur_gray.shape:
        return 0.0, cur_gray
    diff = cv2.absdiff(prev_gray, cur_gray)
    _, mask = cv2.threshold(diff, pixel_thr, 255, cv2.THRESH_BINARY)
    if not persons:
        # fallback: use whole frame
        changed = float(np.count_nonzero(mask)) / float(mask.size)
        return changed, cur_gray
    total_area = 0
    total_changed = 0
    H, W = mask.shape
    for p in persons:
        x1 = max(0, int(p.x1)); y1 = max(0, int(p.y1))
        x2 = min(W, int(p.x2)); y2 = min(H, int(p.y2))
        if x2 <= x1 or y2 <= y1:
            continue
        roi = mask[y1:y2, x1:x2]
        total_area += roi.size
        total_changed += int(np.count_nonzero(roi))
    if total_area == 0:
        return 0.0, cur_gray
    return total_changed / total_area, cur_gray
