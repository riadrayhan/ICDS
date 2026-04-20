"""SQLite incident log using SQLModel + snapshot persistence."""
from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from sqlmodel import Field, Session, SQLModel, create_engine, select

from ..agent.severity import Alert


class Incident(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    ts: float
    created_at: str
    cam_id: str
    label: str
    severity: str
    message: str
    evidence_json: str
    track_ids_json: str
    snapshot_path: Optional[str] = None


class IncidentStore:
    def __init__(self, db_url: str, snapshots_dir: str, blur_faces: bool = True) -> None:
        self.db_url = db_url
        self.snapshots_dir = Path(snapshots_dir)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        # ensure sqlite directory exists
        if db_url.startswith("sqlite:///"):
            p = Path(db_url.replace("sqlite:///", "", 1))
            p.parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(db_url, connect_args={"check_same_thread": False})
        SQLModel.metadata.create_all(self.engine)
        self.blur_faces = blur_faces

    # ------------------------------------------------------------------ #

    def _save_snapshot(self, frame: np.ndarray, cam_id: str, ts: float) -> str:
        stamp = datetime.fromtimestamp(time.time()).strftime("%Y%m%d_%H%M%S_%f")
        fname = f"{cam_id}_{stamp}.jpg"
        fpath = self.snapshots_dir / fname
        img = frame
        if self.blur_faces:
            img = _blur_faces(img)
        cv2.imwrite(str(fpath), img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        return str(fpath)

    def record(self, alert: Alert, frame: np.ndarray | None = None) -> Incident:
        snap = self._save_snapshot(frame, alert.cam_id, alert.ts) if frame is not None else None
        inc = Incident(
            ts=alert.ts,
            created_at=datetime.utcnow().isoformat(),
            cam_id=alert.cam_id,
            label=alert.label,
            severity=alert.severity,
            message=alert.message,
            evidence_json=json.dumps(alert.evidence, default=str),
            track_ids_json=json.dumps(alert.track_ids),
            snapshot_path=snap,
        )
        with Session(self.engine) as s:
            s.add(inc)
            s.commit()
            s.refresh(inc)
        return inc

    def list_recent(self, limit: int = 100) -> list[dict]:
        with Session(self.engine) as s:
            rows = s.exec(
                select(Incident).order_by(Incident.id.desc()).limit(limit)
            ).all()
        out = []
        for r in rows:
            out.append({
                "id": r.id,
                "ts": r.ts,
                "created_at": r.created_at,
                "cam_id": r.cam_id,
                "label": r.label,
                "severity": r.severity,
                "message": r.message,
                "evidence": json.loads(r.evidence_json or "{}"),
                "track_ids": json.loads(r.track_ids_json or "[]"),
                "snapshot_path": r.snapshot_path,
            })
        return out


_FACE_CASCADE: cv2.CascadeClassifier | None = None


def _blur_faces(img: np.ndarray) -> np.ndarray:
    global _FACE_CASCADE
    if _FACE_CASCADE is None:
        path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        _FACE_CASCADE = cv2.CascadeClassifier(path)
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = _FACE_CASCADE.detectMultiScale(gray, 1.2, 4)
        out = img.copy()
        for (x, y, w, h) in faces:
            roi = out[y:y + h, x:x + w]
            if roi.size:
                out[y:y + h, x:x + w] = cv2.GaussianBlur(roi, (0, 0), 15)
        return out
    except Exception:
        return img
