"""Unit tests for the AI Agent rules and severity fusion."""
from __future__ import annotations

import numpy as np
import pytest

from app.agent.fusion import ThreatAgent
from app.agent.severity import fuse
from app.detectors.types import Detection, FrameDetections


DEFAULT_CFG = {
    "history_seconds": 5.0,
    "cooldown_seconds": {
        "weapon": 2.0, "fire": 2.0, "fight": 1.0,
        "running": 1.0, "loiter": 1.0, "crowd_anomaly": 1.0,
    },
    "thresholds": {
        "fight_proximity_px_ratio": 1.5,
        "fight_wrist_speed": 100.0,
        "fight_min_frames": 3,
        "running_speed_ratio": 1.5,
        "running_min_frames": 3,
        "loiter_seconds": 2.0,
        "loiter_max_move_ratio": 0.5,
        "crowd_min_people": 4,
        "crowd_speed_jump_ratio": 2.0,
    },
}


def make_person(track_id: int, cx: float, cy: float, h: float = 160.0,
                kps: np.ndarray | None = None) -> Detection:
    w = h * 0.5
    return Detection(
        cls_name="person", category="person", conf=0.9,
        x1=cx - w / 2, y1=cy - h / 2, x2=cx + w / 2, y2=cy + h / 2,
        track_id=track_id, keypoints=kps,
    )


def make_weapon(cls: str = "knife") -> Detection:
    return Detection(
        cls_name=cls, category="weapon", conf=0.8,
        x1=100, y1=100, x2=150, y2=160, track_id=None,
    )


def fd(ts: float, dets: list[Detection], cam="cam0", idx=1, W=960, H=540) -> FrameDetections:
    return FrameDetections(cam_id=cam, ts=ts, index=idx, width=W, height=H, detections=dets)


# ---------------------------------------------------------------- severity --

def test_fuse_weapon_plus_fight_is_critical():
    assert fuse("weapon:knife", {"weapon:knife", "fight"}) == "critical"
    assert fuse("fight", {"fight", "weapon:knife"}) == "critical"


def test_fuse_weapon_alone_is_high():
    assert fuse("weapon:pistol", {"weapon:pistol"}) == "high"


def test_fuse_loiter_is_low():
    assert fuse("loiter", {"loiter"}) == "low"


# ---------------------------------------------------------------- weapon ----

def test_weapon_alert_emitted_once_then_cooled_down():
    agent = ThreatAgent("cam0", DEFAULT_CFG)
    a1 = agent.process(fd(0.0, [make_weapon("knife")]))
    a2 = agent.process(fd(0.5, [make_weapon("knife")]))  # within cooldown
    a3 = agent.process(fd(3.0, [make_weapon("knife")]))  # after cooldown
    assert len(a1) == 1 and a1[0].label == "weapon:knife"
    assert a1[0].severity == "high"
    assert a2 == []
    assert len(a3) == 1


# ---------------------------------------------------------------- fusion ----

def test_weapon_plus_fight_escalates_to_critical():
    agent = ThreatAgent("cam0", DEFAULT_CFG)
    # build fight history: two close persons with fast wrists for several frames
    # wrist keypoints move 30 px per 0.1s -> 300 px/s (> threshold of 100)
    def kps(wx: float, wy: float) -> np.ndarray:
        arr = np.zeros((17, 3), dtype=np.float32)
        arr[9] = (wx, wy, 0.9)    # left wrist
        arr[10] = (wx + 5, wy, 0.9)  # right wrist
        return arr

    ts = 0.0
    alerts_total = []
    for i in range(6):
        dets = [
            make_person(1, 400, 300, kps=kps(300 + i * 30, 300)),
            make_person(2, 460, 300, kps=kps(500 - i * 30, 300)),
            make_weapon("knife"),
        ]
        ts += 0.1
        alerts_total += agent.process(fd(ts, dets, idx=i + 1))

    labels = {a.label for a in alerts_total}
    assert "fight" in labels
    assert any(l.startswith("weapon") for l in labels)
    # Fight is detected in a frame that also has the weapon => fight fuses to critical.
    # (The weapon alert itself fires on frame 1 before fight history exists; that
    # first emission is 'high', which is correct.)
    fight_alerts = [a for a in alerts_total if a.label == "fight"]
    assert fight_alerts and fight_alerts[0].severity == "critical"


# ---------------------------------------------------------------- running --

def test_running_detected_when_speed_exceeds_ratio():
    agent = ThreatAgent("cam0", DEFAULT_CFG)
    alerts = []
    # move person 400 px in 1.0s, bbox h=160 -> speed ratio = 2.5 (> 1.5)
    for i in range(6):
        ts = i * 0.2
        dets = [make_person(1, 100 + i * 80, 300)]
        alerts += agent.process(fd(ts, dets, idx=i + 1))
    assert any(a.label == "running" for a in alerts)


# ---------------------------------------------------------------- loiter ---

def test_loiter_detected_in_zone_after_dwell():
    zones = {"z": [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]}  # whole frame
    cfg = {**DEFAULT_CFG}
    agent = ThreatAgent("cam0", cfg, zones=zones)
    alerts = []
    for i in range(15):
        ts = i * 0.25   # 0..3.5s
        dets = [make_person(1, 500 + (i % 2), 300)]  # stays essentially still
        alerts += agent.process(fd(ts, dets, idx=i + 1))
    assert any(a.label == "loiter" and a.severity == "low" for a in alerts)


# ---------------------------------------------------------------- dedupe ---

def test_same_alert_within_cooldown_is_suppressed():
    agent = ThreatAgent("cam0", DEFAULT_CFG)
    out = []
    for t in (0.0, 0.3, 0.6, 0.9):
        out += agent.process(fd(t, [make_weapon("pistol")]))
    assert sum(1 for a in out if a.label == "weapon:pistol") == 1
