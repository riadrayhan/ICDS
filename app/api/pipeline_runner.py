"""Per-camera asyncio pipeline: capture -> detect -> agent -> broadcast."""
from __future__ import annotations

import asyncio
import base64
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any
import cv2
import numpy as np

from ..agent.fusion import ThreatAgent
from ..agent.severity import Alert
from ..detectors.frame_source import FrameSource
from ..detectors.object_detector import ObjectDetector
from ..detectors.emotion_detector import EmotionDetector, FaceEmotion
from ..detectors.types import FrameDetections
from ..storage.db import IncidentStore

logger = logging.getLogger(__name__)


SEVERITY_COLORS = {
    "info": (200, 200, 200),
    "low": (0, 255, 255),
    "medium": (0, 165, 255),
    "high": (0, 0, 255),
    "critical": (0, 0, 255),
}


def _face_hints_from_pose(fd: FrameDetections) -> list[tuple[int, int, int, int]]:
    """Build face bounding boxes from YOLO-pose COCO keypoints.

    Keypoint indices: 0=nose, 1=L-eye, 2=R-eye, 3=L-ear, 4=R-ear.
    Returns (x1,y1,x2,y2) boxes for every person with a visible face.
    """
    hints: list[tuple[int, int, int, int]] = []
    W, H = fd.width, fd.height
    for p in fd.persons():
        if p.keypoints is None or len(p.keypoints) < 5:
            continue
        face_kps = p.keypoints[:5]  # nose + eyes + ears
        vis = face_kps[face_kps[:, 2] > 0.3]
        if len(vis) < 2:
            continue
        xs = vis[:, 0]; ys = vis[:, 1]
        cx = float(xs.mean())
        cy = float(ys.mean())
        # Face size estimated from inter-ocular / ear-to-ear distance.
        span_x = float(xs.max() - xs.min())
        span_y = float(ys.max() - ys.min())
        span = max(span_x, span_y)
        if span < 10.0:
            # Fallback to person-bbox-derived size (~1/7th of body height).
            span = max(20.0, (p.y2 - p.y1) / 7.0)
        # Face box is ~1.8x the keypoint span; shifted slightly down toward chin.
        half = 0.9 * span
        x1 = int(max(0, cx - half))
        x2 = int(min(W, cx + half))
        y1 = int(max(0, cy - 0.8 * span))
        y2 = int(min(H, cy + 1.0 * span))
        if x2 - x1 >= 20 and y2 - y1 >= 20:
            hints.append((x1, y1, x2, y2))
    return hints


def _draw_overlay(img: np.ndarray, fd: FrameDetections, alerts: list[Alert],
                  faces: list[FaceEmotion] | None = None) -> np.ndarray:
    out = img.copy()
    for d in fd.detections:
        color = (0, 255, 0)
        if d.category == "weapon":
            color = (0, 0, 255)
        elif d.category == "fire":
            color = (0, 140, 255)
        elif d.category == "person":
            color = (255, 200, 0)
        p1 = (int(d.x1), int(d.y1))
        p2 = (int(d.x2), int(d.y2))
        cv2.rectangle(out, p1, p2, color, 2)
        label = f"{d.cls_name} {d.conf:.2f}"
        if d.track_id is not None:
            label = f"#{d.track_id} {label}"
        cv2.putText(out, label, (p1[0], max(15, p1[1] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        # skeleton
        if d.keypoints is not None:
            for (x, y, c) in d.keypoints:
                if c > 0.3:
                    cv2.circle(out, (int(x), int(y)), 2, (255, 255, 255), -1)

    # Emotion boxes with colored labels.
    if faces:
        EMO_COLORS = {
            "happy": (0, 200, 0), "neutral": (180, 180, 180),
            "surprise": (0, 200, 200), "sad": (255, 80, 80),
            "anger": (0, 0, 220), "disgust": (120, 60, 180),
            "fear": (0, 100, 255), "contempt": (200, 120, 0),
            "crying": (255, 0, 160),
        }
        for f in faces:
            col = EMO_COLORS.get(f.emotion, (255, 255, 255))
            cv2.rectangle(out, (f.x1, f.y1), (f.x2, f.y2), col, 2)
            # Show distress score for sad/fear/crying so tuning is visible.
            if f.emotion in ("sad", "fear", "crying"):
                lbl = f"{f.emotion} d={f.distress:.2f}"
            else:
                lbl = f"{f.emotion} {f.confidence:.2f}"
            cv2.putText(out, lbl, (f.x1, max(15, f.y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)

    # banner for highest severity
    if alerts:
        sev = max(alerts, key=lambda a: ("info", "low", "medium", "high", "critical").index(a.severity))
        color = SEVERITY_COLORS.get(sev.severity, (0, 0, 255))
        cv2.rectangle(out, (0, 0), (out.shape[1], 28), color, -1)
        cv2.putText(out, f"{sev.severity.upper()}: {sev.message}", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    return out


@dataclass
class Hub:
    """Fan-out hub with bounded per-client queues."""
    clients: set[asyncio.Queue] = field(default_factory=set)

    def add(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=4)
        self.clients.add(q)
        return q

    def remove(self, q: asyncio.Queue) -> None:
        self.clients.discard(q)

    def publish(self, msg: Any) -> None:
        dead = []
        for q in list(self.clients):
            try:
                q.put_nowait(msg)
            except asyncio.QueueFull:
                # drop oldest to keep realtime
                try:
                    _ = q.get_nowait()
                    q.put_nowait(msg)
                except Exception:
                    dead.append(q)
        for q in dead:
            self.clients.discard(q)


class CameraPipeline:
    def __init__(
        self,
        cam_cfg: dict,
        detector: ObjectDetector,
        agent_cfg: dict,
        store: IncidentStore,
        server_cfg: dict,
        loop: asyncio.AbstractEventLoop,
        emotion_detector: "EmotionDetector | None" = None,
        emotion_cfg: dict | None = None,
    ) -> None:
        self.cam_id = cam_cfg["id"]
        self.name = cam_cfg.get("name", self.cam_id)
        self.source = cam_cfg.get("source", 0)
        zones_raw = cam_cfg.get("zones", {}) or {}
        zones = {k: [tuple(p) for p in v] for k, v in zones_raw.items()}

        self.detector = detector
        self.agent = ThreatAgent(self.cam_id, agent_cfg, zones=zones)
        self.store = store
        self.loop = loop

        self.frame_hub = Hub()
        self.alert_hub = Hub()

        self.stream_fps = float(server_cfg.get("stream_fps", 12))
        self.jpeg_quality = int(server_cfg.get("jpeg_quality", 70))
        self.target_width = int(server_cfg.get("frame_width", 960))
        self.detect_every_n = max(1, int(server_cfg.get("detect_every_n", 1)))

        # Emotion detector (face-based FER+ ONNX).
        self.emotion_detector = emotion_detector
        ecfg = emotion_cfg or {}
        self.emotion_enabled = bool(ecfg.get("enabled", True)) and emotion_detector is not None
        self.emotion_every_n = max(1, int(ecfg.get("every_n_frames", 3)))
        self.emotion_sad_threshold = float(ecfg.get("sad_threshold", 0.35))
        self.emotion_fear_threshold = float(ecfg.get("fear_threshold", 0.35))
        self.emotion_distress_threshold = float(ecfg.get("distress_threshold", 0.45))
        self.emotion_sustain_s = float(ecfg.get("sustain_seconds", 1.0))
        self.emotion_cooldown_s = float(ecfg.get("cooldown_seconds", 8.0))
        self.emotion_min_face = int(ecfg.get("min_face_px", 40))
        self.emotion_strong_single = float(ecfg.get("strong_single_distress", 0.70))

        # emotion rolling state per detection-thread cycle
        self._emotion_tick = 0
        self._emotion_history: list[tuple[float, str, float]] = []  # (ts, emotion, conf)
        self._last_emotion_alert_ts = 0.0
        self._latest_faces: list[FaceEmotion] = []

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._detect_thread: threading.Thread | None = None

        # Shared state between capture thread and detection thread.
        self._latest_for_detect: tuple[np.ndarray, float, int] | None = None
        self._latest_lock = threading.Lock()
        self._latest_fd: FrameDetections | None = None
        self._latest_alerts: list[Alert] = []
        self._detect_event = threading.Event()

    # ------------------------------------------------------------------ #

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name=f"pipeline-{self.cam_id}", daemon=True)
        self._thread.start()
        self._detect_thread = threading.Thread(
            target=self._detect_loop, name=f"detect-{self.cam_id}", daemon=True
        )
        self._detect_thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._detect_event.set()
        if self._thread:
            self._thread.join(timeout=3.0)
        if self._detect_thread:
            self._detect_thread.join(timeout=3.0)

    def _publish_soon(self, hub: Hub, msg: Any) -> None:
        # Cross-thread publish from worker thread into the asyncio loop.
        self.loop.call_soon_threadsafe(hub.publish, msg)

    def _detect_loop(self) -> None:
        """Pulls the most recent captured frame and runs detection + agent.
        Runs independently of the capture/streaming loop so video stays smooth."""
        while not self._stop.is_set():
            self._detect_event.wait(timeout=0.5)
            self._detect_event.clear()
            if self._stop.is_set():
                break
            with self._latest_lock:
                item = self._latest_for_detect
                self._latest_for_detect = None
            if item is None:
                continue
            img, ts, idx = item
            try:
                fd = self.detector.detect(img, self.cam_id, ts, idx)
            except Exception as e:
                logger.exception("Detection error on %s: %s", self.cam_id, e)
                continue
            try:
                alerts = self.agent.process(fd, image=img)
            except Exception as e:
                logger.exception("Agent error on %s: %s", self.cam_id, e)
                alerts = []

            # --- Emotion detection (every Nth cycle) -------------------- #
            if self.emotion_enabled and self.emotion_detector is not None:
                self._emotion_tick += 1
                if self._emotion_tick % self.emotion_every_n == 0:
                    try:
                        hints = _face_hints_from_pose(fd)
                        faces = self.emotion_detector.detect(
                            img,
                            min_face=self.emotion_min_face,
                            distress_threshold=self.emotion_distress_threshold,
                            sad_threshold=self.emotion_sad_threshold,
                            fear_threshold=self.emotion_fear_threshold,
                            hint_boxes=hints,
                        )
                    except Exception as e:
                        logger.warning("Emotion detect failed: %s", e)
                        faces = []
                    with self._latest_lock:
                        self._latest_faces = faces
                    # Record distressed faces (sad / fear / crying) with their
                    # combined distress score in a short rolling window.
                    strong_now = False
                    for f in faces:
                        if f.emotion in ("sad", "fear", "crying") and \
                                f.distress >= self.emotion_distress_threshold:
                            self._emotion_history.append((ts, f.emotion, f.distress))
                            if f.distress >= self.emotion_strong_single:
                                strong_now = True
                    cutoff = ts - max(self.emotion_sustain_s * 2, 3.0)
                    self._emotion_history = [e for e in self._emotion_history if e[0] >= cutoff]
                    recent = [e for e in self._emotion_history if e[0] >= ts - self.emotion_sustain_s]
                    # Fire when we see either:
                    #   * one very strong distressed face in this cycle, OR
                    #   * >=2 distressed samples within the sustain window.
                    trigger = strong_now or len(recent) >= 2
                    if trigger and (ts - self._last_emotion_alert_ts) >= self.emotion_cooldown_s:
                        pool = recent if recent else [
                            (ts, f.emotion, f.distress) for f in faces
                            if f.emotion in ("sad", "fear", "crying")
                        ]
                        if pool:
                            sad_count = sum(1 for _, e, _ in pool if e == "sad")
                            fear_count = sum(1 for _, e, _ in pool if e == "fear")
                            cry_count = sum(1 for _, e, _ in pool if e == "crying")
                            if cry_count > 0 or (sad_count > 0 and fear_count > 0):
                                emo_label = "crying"
                            elif fear_count > sad_count:
                                emo_label = "fear"
                            else:
                                emo_label = "sad"
                            avg_conf = float(np.mean([c for _, _, c in pool]))
                            self._last_emotion_alert_ts = ts
                            severity = "medium" if emo_label == "crying" else "low"
                            alert = Alert(
                                cam_id=self.cam_id, ts=ts,
                                label=f"emotion:{emo_label}",
                                severity=severity,
                                message=f"[{severity.upper()}] Distressed face detected: "
                                        f"{emo_label} (distress={avg_conf:.2f})",
                                evidence={"emotion": emo_label,
                                          "distress": round(avg_conf, 3),
                                          "samples": len(pool)},
                                track_ids=[],
                            )
                            alerts.append(alert)
            # ------------------------------------------------------------ #

            for a in alerts:
                try:
                    self.store.record(a, frame=img)
                except Exception as e:
                    logger.exception("Storage error: %s", e)
                self._publish_soon(self.alert_hub, {"type": "alert", **a.to_dict()})
            with self._latest_lock:
                self._latest_fd = fd
                self._latest_alerts = alerts

    def _run(self) -> None:
        src = FrameSource(self.source, cam_id=self.cam_id,
                          target_width=self.target_width, max_fps=self.stream_fps)
        try:
            src.open()
        except Exception as e:
            logger.error("Camera %s open failed: %s", self.cam_id, e)
            # Push a visible error frame so the dashboard shows something.
            self._push_error_frame(f"Cannot open camera source: {self.source}")
            return
        logger.info("Camera %s opened (source=%s)", self.cam_id, self.source)
        try:
            for frame in src.frames():
                if self._stop.is_set():
                    break

                # Hand off the newest frame to the detection thread (non-blocking).
                with self._latest_lock:
                    self._latest_for_detect = (frame.image, frame.ts, frame.index)
                    fd_for_overlay = self._latest_fd
                    faces_for_overlay = list(self._latest_faces)
                self._detect_event.set()

                # Draw using last known detections (may be None on first frames).
                if fd_for_overlay is not None:
                    annotated = _draw_overlay(frame.image, fd_for_overlay, [],
                                              faces=faces_for_overlay)
                    det_dicts = [d.to_dict() for d in fd_for_overlay.detections]
                    out_w, out_h = fd_for_overlay.width, fd_for_overlay.height
                else:
                    annotated = frame.image
                    det_dicts = []
                    out_h, out_w = frame.image.shape[:2]

                ok, buf = cv2.imencode(".jpg", annotated,
                                       [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
                if not ok:
                    continue
                b64 = base64.b64encode(buf.tobytes()).decode("ascii")
                frame_msg = {
                    "type": "frame",
                    "cam_id": self.cam_id,
                    "ts": frame.ts,
                    "index": frame.index,
                    "width": out_w,
                    "height": out_h,
                    "jpeg_b64": b64,
                    "detections": det_dicts,
                }
                self._publish_soon(self.frame_hub, frame_msg)
        except Exception as e:
            logger.exception("Pipeline %s crashed: %s", self.cam_id, e)
            self._push_error_frame(f"Pipeline error: {e}")
        finally:
            src.close()
            logger.info("Pipeline %s stopped", self.cam_id)

    def _push_error_frame(self, text: str) -> None:
        """Render a black frame with an error message so the UI isn't blank."""
        img = np.zeros((360, 640, 3), dtype=np.uint8)
        cv2.putText(img, "CyberEye AI", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (60, 163, 255), 2, cv2.LINE_AA)
        cv2.putText(img, text[:70], (20, 180),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, "Check the server terminal for details.", (20, 220),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if not ok:
            return
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        msg = {
            "type": "frame", "cam_id": self.cam_id, "ts": time.time(), "index": 0,
            "width": 640, "height": 360, "jpeg_b64": b64, "detections": [],
        }
        self._publish_soon(self.frame_hub, msg)
