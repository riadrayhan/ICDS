"""Shared detection data classes."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np


Category = Literal["person", "weapon", "fire", "other"]


@dataclass
class Detection:
    cls_name: str
    category: Category
    conf: float
    # xyxy absolute pixel coords
    x1: float
    y1: float
    x2: float
    y2: float
    track_id: int | None = None
    keypoints: np.ndarray | None = None   # (K, 3) x,y,conf  (persons only)

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) * 0.5

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) * 0.5

    @property
    def w(self) -> float:
        return self.x2 - self.x1

    @property
    def h(self) -> float:
        return self.y2 - self.y1

    def to_dict(self) -> dict:
        return {
            "cls": self.cls_name,
            "category": self.category,
            "conf": round(float(self.conf), 3),
            "bbox": [round(float(self.x1), 1), round(float(self.y1), 1),
                     round(float(self.x2), 1), round(float(self.y2), 1)],
            "track_id": self.track_id,
        }


@dataclass
class FrameDetections:
    cam_id: str
    ts: float
    index: int
    width: int
    height: int
    detections: list[Detection] = field(default_factory=list)

    def persons(self) -> list[Detection]:
        return [d for d in self.detections if d.category == "person"]

    def weapons(self) -> list[Detection]:
        return [d for d in self.detections if d.category == "weapon"]

    def fires(self) -> list[Detection]:
        return [d for d in self.detections if d.category == "fire"]
