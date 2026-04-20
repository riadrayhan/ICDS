"""Severity model for CyberEye AI alerts."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Severity = Literal["info", "low", "medium", "high", "critical"]

SEVERITY_ORDER: dict[str, int] = {
    "info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4,
}


@dataclass
class Alert:
    cam_id: str
    ts: float
    label: str           # e.g. "weapon:knife", "fight", "fire", "loiter"
    severity: Severity
    message: str
    evidence: dict
    track_ids: list[int]

    def to_dict(self) -> dict:
        return {
            "cam_id": self.cam_id,
            "ts": self.ts,
            "label": self.label,
            "severity": self.severity,
            "message": self.message,
            "evidence": self.evidence,
            "track_ids": self.track_ids,
        }


# Base severities per behavior. Fusion can escalate.
BASE_SEVERITY: dict[str, Severity] = {
    "weapon": "high",
    "fire": "high",
    "fight": "medium",
    "running": "low",
    "loiter": "low",
    "crowd_anomaly": "medium",
    "person_present": "info",
    "distress_audio": "high",
    "violent_motion": "medium",
    "emotion": "low",
}


def escalate(a: Severity, b: Severity) -> Severity:
    return a if SEVERITY_ORDER[a] >= SEVERITY_ORDER[b] else b


def fuse(label: str, context_labels: set[str]) -> Severity:
    """Combine a behavior label with other concurrent labels to pick severity."""
    sev: Severity = BASE_SEVERITY.get(label.split(":")[0], "info")
    # Weapon + any violence / fight => critical.
    if label.startswith("weapon") and ("fight" in context_labels or "running" in context_labels):
        return "critical"
    if label == "fight" and any(c.startswith("weapon") for c in context_labels):
        return "critical"
    if label == "fire" and "crowd_anomaly" in context_labels:
        return "critical"
    if label == "distress_audio" and any(
        c.startswith("weapon") or c == "fight" or c == "violent_motion" for c in context_labels
    ):
        return "critical"
    if label == "violent_motion" and (
        "distress_audio" in context_labels
        or any(c.startswith("weapon") for c in context_labels)
    ):
        return "critical"
    return sev
