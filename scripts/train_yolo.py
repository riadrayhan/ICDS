"""Fine-tune YOLO11n on a merged weapons + fire/smoke dataset.

Expects a Ultralytics-style data YAML (see datasets/README.md).
Usage:
    python scripts/train_yolo.py --data datasets/cybereye.yaml --epochs 80
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to Ultralytics data YAML")
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0", help="CUDA device (0) or 'cpu'")
    ap.add_argument("--project", default="runs/cybereye")
    ap.add_argument("--name", default="train")
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.weights)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
    )

    # Copy best weights to models/cybereye_objects.pt for the server to use.
    best = Path(args.project) / args.name / "weights" / "best.pt"
    out = Path("models") / "cybereye_objects.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    if best.exists():
        import shutil
        shutil.copy2(best, out)
        print(f"Copied {best} -> {out}")
    else:
        print("Warning: best.pt not found at", best)


if __name__ == "__main__":
    main()
