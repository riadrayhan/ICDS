"""Evaluate the fine-tuned YOLO model: mAP + FPS benchmark."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="models/cybereye_objects.pt")
    ap.add_argument("--data", default=None, help="data YAML for mAP")
    ap.add_argument("--video", default=None, help="video file for FPS test")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--frames", type=int, default=300)
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.weights)

    if args.data:
        print("=== mAP evaluation ===")
        metrics = model.val(data=args.data, device=args.device)
        print(metrics)

    if args.video:
        print("=== FPS benchmark ===")
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open {args.video}")
        n = 0
        t0 = time.monotonic()
        while n < args.frames:
            ok, img = cap.read()
            if not ok:
                break
            model.predict(img, device=args.device, verbose=False)
            n += 1
        dt = time.monotonic() - t0
        cap.release()
        print(f"Processed {n} frames in {dt:.2f}s => {n / dt:.2f} FPS on {args.device}")


if __name__ == "__main__":
    main()
