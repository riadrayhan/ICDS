"""Facial emotion detector (sad / crying / fearful) using FER+ ONNX model.

Pipeline:
    1. Detect faces with Haar cascade (frontal + profile, both orientations).
    2. Crop each face with a small margin, convert to grayscale 64x64, apply
       CLAHE contrast enhancement (FER+ was trained on high-contrast faces).
    3. Run Microsoft's FER+ ONNX model via cv2.dnn to get 8 emotion scores:
       ["neutral","happy","surprise","sad","anger","disgust","fear","contempt"].
    4. Expose a "distress" score = P(sad) + P(fear) + 0.5 * P(contempt).
       A face counts as distressed when distress >= threshold OR when the
       argmax class is sad/fear with a lower per-class threshold. This is
       far more robust for real "sad / crying" faces than raw argmax, because
       FER+ often splits mild distress between sad / fear / neutral.

The ONNX model is ~34 MB and auto-downloads to `models/emotion_ferplus-8.onnx`
the first time it's used.
"""
from __future__ import annotations

import logging
import threading
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

EMOTION_LABELS = [
    "neutral", "happy", "surprise", "sad",
    "anger", "disgust", "fear", "contempt",
]

# Microsoft FER+ 8-class model from the ONNX Model Zoo.
FERPLUS_URL = (
    "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/"
    "emotion_ferplus/model/emotion-ferplus-8.onnx"
)


@dataclass
class FaceEmotion:
    x1: int
    y1: int
    x2: int
    y2: int
    emotion: str          # display label (argmax, "sad", "fear", or "crying")
    confidence: float     # confidence of display label
    scores: dict[str, float] = field(default_factory=dict)  # full softmax distribution
    distress: float = 0.0  # sad + fear + 0.5*contempt (0..~1)


class EmotionDetector:
    """Thread-safe facial emotion detector (FER+ ONNX), tuned for sad/crying."""

    def __init__(self, model_path: str | Path = "models/emotion_ferplus-8.onnx") -> None:
        self.model_path = Path(model_path)
        self._net: cv2.dnn.Net | None = None
        self._face_cascade: cv2.CascadeClassifier | None = None
        self._profile_cascade: cv2.CascadeClassifier | None = None
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ #

    def _ensure_model(self) -> bool:
        if self._net is not None:
            return True
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.model_path.exists():
            logger.info("Downloading FER+ emotion model from %s ...", FERPLUS_URL)
            try:
                urllib.request.urlretrieve(FERPLUS_URL, self.model_path)
                logger.info("Saved FER+ model to %s (%d bytes)",
                            self.model_path, self.model_path.stat().st_size)
            except Exception as e:
                logger.warning("FER+ download failed (%s). Emotion detection disabled.", e)
                return False
        try:
            self._net = cv2.dnn.readNetFromONNX(str(self.model_path))
        except Exception as e:
            logger.warning("Failed to load FER+ ONNX (%s). Emotion detection disabled.", e)
            return False
        hp = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self._face_cascade = cv2.CascadeClassifier(str(hp))
        pp = Path(cv2.data.haarcascades) / "haarcascade_profileface.xml"
        self._profile_cascade = cv2.CascadeClassifier(str(pp))
        if self._face_cascade.empty():
            logger.warning("Could not load Haar face cascade. Emotion detection disabled.")
            self._net = None
            return False
        return True

    # ------------------------------------------------------------------ #

    @staticmethod
    def _dedupe_boxes(boxes: list[tuple[int, int, int, int]],
                      iou_thr: float = 0.3) -> list[tuple[int, int, int, int]]:
        kept: list[tuple[int, int, int, int]] = []
        for b in sorted(boxes, key=lambda b: -b[2] * b[3]):
            x1, y1, w1, h1 = b
            a1 = w1 * h1
            dup = False
            for k in kept:
                x2, y2, w2, h2 = k
                ix1, iy1 = max(x1, x2), max(y1, y2)
                ix2, iy2 = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
                iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
                inter = iw * ih
                if inter <= 0:
                    continue
                iou = inter / float(a1 + w2 * h2 - inter)
                if iou >= iou_thr:
                    dup = True
                    break
            if not dup:
                kept.append(b)
        return kept

    def _detect_faces(self, gray: np.ndarray, min_face: int) -> list[tuple[int, int, int, int]]:
        """Multi-pass Haar face detection: frontal + left/right profile."""
        boxes: list[tuple[int, int, int, int]] = []
        try:
            f = self._face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=4,
                minSize=(min_face, min_face),
                flags=cv2.CASCADE_SCALE_IMAGE,
            )
            boxes.extend([(int(x), int(y), int(w), int(h)) for (x, y, w, h) in f])
        except Exception:
            pass
        if self._profile_cascade is not None and not self._profile_cascade.empty():
            for flip in (False, True):
                g = cv2.flip(gray, 1) if flip else gray
                try:
                    p = self._profile_cascade.detectMultiScale(
                        g, scaleFactor=1.1, minNeighbors=4,
                        minSize=(min_face, min_face),
                        flags=cv2.CASCADE_SCALE_IMAGE,
                    )
                except Exception:
                    p = []
                for (x, y, w, h) in p:
                    if flip:
                        x = gray.shape[1] - x - w
                    boxes.append((int(x), int(y), int(w), int(h)))
        return self._dedupe_boxes(boxes)

    # ------------------------------------------------------------------ #

    def detect(self, bgr: np.ndarray, min_face: int = 40,
               distress_threshold: float = 0.45,
               sad_threshold: float = 0.35,
               fear_threshold: float = 0.35,
               hint_boxes: list[tuple[int, int, int, int]] | None = None) -> list[FaceEmotion]:
        """Return FaceEmotion for every face detected in the frame.

        ``hint_boxes`` is an optional list of ``(x1, y1, x2, y2)`` face boxes
        (e.g. derived from pose keypoints). These are merged with Haar
        detections so we still classify emotion when Haar misses a tilted /
        partly occluded face.
        """
        if bgr is None or bgr.size == 0:
            return []
        if not self._ensure_model():
            return []
        with self._lock:
            gray_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            gray_eq = cv2.equalizeHist(gray_full)
            face_boxes = self._detect_faces(gray_eq, min_face=min_face)
            # Merge external hints (e.g. from pose keypoints) as (x, y, w, h).
            if hint_boxes:
                H, W = gray_full.shape[:2]
                for (hx1, hy1, hx2, hy2) in hint_boxes:
                    hx1 = max(0, int(hx1)); hy1 = max(0, int(hy1))
                    hx2 = min(W, int(hx2)); hy2 = min(H, int(hy2))
                    hw = hx2 - hx1; hh = hy2 - hy1
                    if hw >= min_face and hh >= min_face:
                        face_boxes.append((hx1, hy1, hw, hh))
                face_boxes = self._dedupe_boxes(face_boxes, iou_thr=0.3)
            results: list[FaceEmotion] = []
            H, W = gray_full.shape[:2]
            for (x, y, w, h) in face_boxes:
                # Pad crop by ~15% so chin/forehead are included — big impact
                # on FER+ accuracy for sad/crying vs neutral.
                pad = int(0.15 * max(w, h))
                xa = max(0, x - pad)
                ya = max(0, y - pad)
                xb = min(W, x + w + pad)
                yb = min(H, y + h + pad)
                face = gray_full[ya:yb, xa:xb]
                if face.size == 0 or min(face.shape[:2]) < 16:
                    continue
                try:
                    face = self._clahe.apply(face)
                except Exception:
                    pass
                face64 = cv2.resize(face, (64, 64)).astype(np.float32)
                blob = face64.reshape(1, 1, 64, 64)
                self._net.setInput(blob)
                out = self._net.forward()  # (1, 8)
                scores = out[0].astype(np.float64)
                scores = scores - scores.max()
                probs = np.exp(scores)
                probs = probs / probs.sum()
                dist = {EMOTION_LABELS[i]: float(probs[i]) for i in range(len(EMOTION_LABELS))}

                sad_p = dist["sad"]
                fear_p = dist["fear"]
                contempt_p = dist["contempt"]
                distress = sad_p + fear_p + 0.5 * contempt_p

                argmax_idx = int(np.argmax(probs))
                argmax_label = EMOTION_LABELS[argmax_idx]
                argmax_conf = float(probs[argmax_idx])

                label = argmax_label
                conf = argmax_conf
                if distress >= distress_threshold:
                    if sad_p >= sad_threshold and fear_p >= fear_threshold:
                        label = "crying"
                        conf = float(min(1.0, sad_p + fear_p))
                    elif sad_p >= fear_p:
                        label = "sad"
                        conf = float(max(sad_p, distress))
                    else:
                        label = "fear"
                        conf = float(max(fear_p, distress))
                else:
                    # Promote sad/fear label if it narrowly lost to neutral.
                    if argmax_label == "neutral":
                        if sad_p >= sad_threshold and sad_p >= fear_p:
                            label = "sad"
                            conf = float(sad_p)
                        elif fear_p >= fear_threshold:
                            label = "fear"
                            conf = float(fear_p)

                results.append(FaceEmotion(
                    x1=int(x), y1=int(y), x2=int(x + w), y2=int(y + h),
                    emotion=label, confidence=conf, scores=dist,
                    distress=float(distress),
                ))
            return results
