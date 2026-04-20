"""Fetch weapons and fire/smoke datasets from Roboflow Universe.

Requires a Roboflow API key via the ROBOFLOW_API_KEY env var.
Edit PROJECTS below to point at the specific Roboflow projects you have
access to; public-licensed datasets (knife/pistol/fire/smoke) are widely
available on Roboflow Universe.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

# (workspace, project, version, format) tuples — edit as needed.
PROJECTS = [
    # Example placeholders; replace with actual public projects you have access to.
    # ("weapon-detection", "weapons-kjc9l", 1, "yolov11"),
    # ("fire-detection",    "fire-and-smoke-kvbkk", 1, "yolov11"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="datasets")
    args = ap.parse_args()

    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise SystemExit("Set ROBOFLOW_API_KEY in your environment.")
    if not PROJECTS:
        raise SystemExit(
            "Edit scripts/download_datasets.py and fill in PROJECTS with Roboflow "
            "workspace/project/version/format tuples before running."
        )

    from roboflow import Roboflow
    rf = Roboflow(api_key=api_key)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for workspace, project, version, fmt in PROJECTS:
        print(f"Downloading {workspace}/{project} v{version} ({fmt})...")
        proj = rf.workspace(workspace).project(project)
        ds = proj.version(version).download(fmt, location=str(out / project))
        print("  ->", ds.location)


if __name__ == "__main__":
    main()
