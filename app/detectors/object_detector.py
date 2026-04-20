"""YOLO object detector with built-in ByteTrack tracking for persons.

Uses Ultralytics YOLO11n (fine-tuned on weapons + fire classes if available,
falls back to pretrained COCO yolo11n.pt) and YOLO11n-pose for person keypoints.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

import numpy as np

from .types import Detection, FrameDetections

logger = logging.getLogger(__name__)


def _categorize(name: str, weapon_classes: Iterable[str], fire_classes: Iterable[str],
                person_class: str) -> str:
    n = name.lower()
    if n == person_class.lower():
        return "person"
    if any(w.lower() == n for w in weapon_classes):
        return "weapon"
    if any(f.lower() == n for f in fire_classes):
        return "fire"
    return "other"


class ObjectDetector:
    """Runs YOLO detection + tracking on frames.

    Returns a :class:`FrameDetections` per call. Detections are categorized as
    person / weapon / fire / other based on config-provided class name lists.
    """

    def __init__(
        self,
        weights: str,
        pose_weights: str | None = None,
        device: str = "cpu",
        conf: float = 0.35,
        iou: float = 0.5,
        pose_conf: float = 0.35,
        weapon_classes: list[str] | None = None,
        fire_classes: list[str] | None = None,
        person_class: str = "person",
        imgsz: int = 416,
        pose_every_n: int = 4,
    ) -> None:
        from ultralytics import YOLO  # local import to keep import cost lazy

        # Tune torch CPU threads for better parallelism.
        try:
            import torch, os as _os
            n = max(1, (_os.cpu_count() or 4))
            torch.set_num_threads(n)
        except Exception:
            pass

        # Fall back to pretrained COCO model if fine-tuned weights are missing.
        w_path = Path(weights)
        if not w_path.exists():
            logger.warning(
                "Object weights %s not found, falling back to pretrained yolo11n.pt "
                "(weapons/fire classes will not be detected until fine-tuning is done).",
                weights,
            )
            weights = "yolo11n.pt"

        self.model = YOLO(weights)
        self.pose_model = YOLO(pose_weights) if pose_weights else None
        self.device = device
        self.conf = conf
        self.iou = iou
        self.pose_conf = pose_conf
        self.weapon_classes = weapon_classes or []
        self.fire_classes = fire_classes or []
        self.person_class = person_class
        self.imgsz = int(imgsz)
        self.pose_every_n = max(1, int(pose_every_n))
        self._frame_counter = 0
        self._last_pose_res = None

    def warmup(self, width: int = 640, height: int = 480) -> None:
        """Run a dummy inference so the first real frame is fast."""
        try:
            dummy = np.zeros((height, width, 3), dtype=np.uint8)
            self.model.track(
                dummy, conf=self.conf, iou=self.iou, device=self.device,
                persist=True, verbose=False, tracker="bytetrack.yaml",
                imgsz=self.imgsz,
            )
            if self.pose_model is not None:
                self.pose_model.predict(dummy, conf=self.pose_conf,
                                        device=self.device, verbose=False,
                                        imgsz=self.imgsz)
            logger.info("Models warmed up.")
        except Exception as e:
            logger.warning("Warmup failed (non-fatal): %s", e)

    def _run_object(self, img: np.ndarray):
        # persist=True enables ByteTrack across calls per model instance.
        try:
            return self.model.track(
                img,
                conf=self.conf,
                iou=self.iou,
                device=self.device,
                persist=True,
                verbose=False,
                tracker="bytetrack.yaml",
                imgsz=self.imgsz,
            )
        except Exception as e:
            # Fallback: plain prediction without tracking (no stable IDs).
            logger.warning("Tracking failed (%s); falling back to predict()", e)
            return self.model.predict(
                img, conf=self.conf, iou=self.iou, device=self.device, verbose=False,
                imgsz=self.imgsz,
            )

    def _run_pose(self, img: np.ndarray):
        if self.pose_model is None:
            return None
        # Run pose only every Nth frame to save CPU; reuse last result in between.
        if self._frame_counter % self.pose_every_n != 0 and self._last_pose_res is not None:
            return self._last_pose_res
        res = self.pose_model.predict(
            img, conf=self.pose_conf, device=self.device, verbose=False,
            imgsz=self.imgsz,
        )
        self._last_pose_res = res
        return res

    def detect(self, image: np.ndarray, cam_id: str, ts: float, index: int) -> FrameDetections:
        self._frame_counter += 1
        h, w = image.shape[:2]
        fd = FrameDetections(cam_id=cam_id, ts=ts, index=index, width=w, height=h)

        results = self._run_object(image)
        if not results:
            return fd
        r0 = results[0]
        names = r0.names if hasattr(r0, "names") else {}
        boxes = r0.boxes
        if boxes is None or boxes.xyxy is None:
            return fd

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy() if boxes.conf is not None else np.zeros(len(xyxy))
        clss = boxes.cls.cpu().numpy().astype(int) if boxes.cls is not None else np.zeros(len(xyxy), dtype=int)
        ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [None] * len(xyxy)

        for i in range(len(xyxy)):
            cls_name = names.get(int(clss[i]), str(clss[i]))
            category = _categorize(
                cls_name, self.weapon_classes, self.fire_classes, self.person_class
            )
            x1, y1, x2, y2 = xyxy[i].tolist()
            fd.detections.append(
                Detection(
                    cls_name=cls_name,
                    category=category,  # type: ignore[arg-type]
                    conf=float(confs[i]),
                    x1=x1, y1=y1, x2=x2, y2=y2,
                    track_id=int(ids[i]) if ids[i] is not None else None,
                )
            )

        # Attach pose keypoints to person detections (best IoU match).
        pose_res = self._run_pose(image)
        if pose_res and len(pose_res) > 0 and pose_res[0].keypoints is not None:
            kps = pose_res[0].keypoints
            kxy = kps.xy.cpu().numpy() if kps.xy is not None else None
            kconf = kps.conf.cpu().numpy() if kps.conf is not None else None
            pboxes = pose_res[0].boxes.xyxy.cpu().numpy() if pose_res[0].boxes is not None else None
            if kxy is not None and pboxes is not None:
                persons = fd.persons()
                for j in range(len(pboxes)):
                    best = None
                    best_iou = 0.0
                    for p in persons:
                        iou = _iou(pboxes[j], (p.x1, p.y1, p.x2, p.y2))
                        if iou > best_iou:
                            best_iou = iou
                            best = p
                    if best is not None and best_iou > 0.3:
                        K = kxy.shape[1]
                        arr = np.zeros((K, 3), dtype=np.float32)
                        arr[:, :2] = kxy[j]
                        if kconf is not None:
                            arr[:, 2] = kconf[j]
                        best.keypoints = arr
        return fd


def _iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    ub = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = ua + ub - inter
    return float(inter / denom) if denom > 0 else 0.0
