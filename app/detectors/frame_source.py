"""Unified frame source: webcam index, video file, or RTSP URL."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterator

import cv2
import numpy as np


@dataclass
class Frame:
    image: np.ndarray        # BGR
    ts: float                # monotonic timestamp (seconds)
    index: int               # frame counter
    cam_id: str


class FrameSource:
    def __init__(
        self,
        source: int | str,
        cam_id: str = "cam0",
        target_width: int = 960,
        max_fps: float = 15.0,
    ) -> None:
        self.source = source
        self.cam_id = cam_id
        self.target_width = int(target_width)
        self.max_fps = float(max_fps)
        self._cap: cv2.VideoCapture | None = None
        self._idx = 0
        self._last_read = 0.0

    def open(self) -> None:
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {self.source!r}")
        self._cap = cap

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def _resize(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        if w <= self.target_width:
            return img
        scale = self.target_width / float(w)
        return cv2.resize(img, (self.target_width, int(h * scale)))

    def frames(self) -> Iterator[Frame]:
        if self._cap is None:
            self.open()
        assert self._cap is not None
        min_dt = 1.0 / self.max_fps if self.max_fps > 0 else 0.0
        while True:
            now = time.monotonic()
            wait = (self._last_read + min_dt) - now
            if wait > 0:
                time.sleep(wait)
            ok, img = self._cap.read()
            if not ok or img is None:
                # For video files: stop. For streams/webcams: try a brief re-open.
                if isinstance(self.source, str) and not self.source.startswith("rtsp"):
                    break
                time.sleep(0.05)
                continue
            self._last_read = time.monotonic()
            img = self._resize(img)
            self._idx += 1
            yield Frame(image=img, ts=self._last_read, index=self._idx, cam_id=self.cam_id)
