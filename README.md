# CyberEye AI — Intelligent Crime Detection System

Real-time, edge-friendly crime detection over CCTV / webcam / video-file feeds.
Combines **YOLO11n** (weapons + fire) and **YOLO11n-pose** with a rule-based
**AI Agent** that fuses object detections + behavioral signals (fight, running,
loitering, crowd anomaly) into severity-coded alerts. A FastAPI backend streams
annotated video and alerts to a plain HTML/CSS/JS control-room dashboard over
WebSocket. All processing runs locally; SQLite stores an incident log with
snapshot images.

## Stack
- Python: `ultralytics`, `opencv-python`, `torch`, `fastapi`, `uvicorn`,
  `sqlmodel`, `PyYAML`, `pytest`
- Web: HTML + CSS + vanilla JS (WebSocket, `<canvas>`, `<audio>` siren)
- No Node.js, no cloud.

## Project layout
```
app/
  api/           FastAPI server + per-camera pipeline runner
  agent/         ThreatAgent, behaviors (fight/running/loiter/crowd), severity fusion
  detectors/     YOLO object+pose detector, ByteTrack, frame source
  storage/       SQLModel incident log + face-blurred snapshots
configs/         default.yaml (cameras, thresholds, zones)
scripts/         run_demo, train_yolo, eval, download_datasets, generate_sounds
web/             dashboard (index.html, app.js, styles.css, sounds/)
tests/           pytest suite for agent rules
```

## Quick start

**Easiest (Windows — one click):** double-click **`start.bat`**.
It creates the virtualenv if needed, installs dependencies, and launches the server.

Or from a terminal:

```powershell
python -m pip install -r requirements.txt
python scripts\run_demo.py --source 0
```

Open http://127.0.0.1:8000/ — you should see live video with bounding boxes,
a live alert feed, and an incident history table. (The demo script also opens
your default browser automatically.)

> On the **first run** the YOLO weights (~12 MB) download automatically and
> the first inference takes a couple of seconds — the dashboard shows a
> "Waiting for video stream…" spinner until frames start flowing.

### No fine-tuned weights yet?
The server looks for `models/cybereye_objects.pt`. If missing, it falls back
to the pretrained COCO `yolo11n.pt`. In that mode it still detects `person`
and triggers action-based alerts (fight / running / loiter / crowd anomaly)
but weapon/fire detection will not fire until you fine-tune.

## Fine-tune on weapons + fire/smoke

1. Get Roboflow API key: `setx ROBOFLOW_API_KEY "<your-key>"`
2. Edit `scripts/download_datasets.py` → fill the `PROJECTS` list with the
   specific Roboflow Universe projects you want (weapons, fire, smoke).
3. `python scripts/download_datasets.py --out datasets`
4. Create a merged `datasets/cybereye.yaml` in Ultralytics format with
   classes `["knife", "pistol", "fire", "smoke", "person"]` (add `person`
   if you want to retain COCO person detections during fine-tuning).
5. Train:
   ```powershell
   python scripts/train_yolo.py --data datasets/cybereye.yaml --epochs 80 --device 0
   ```
   Best weights are copied to `models/cybereye_objects.pt`.
6. Make sure `configs/default.yaml` → `models.weapon_classes` /
   `fire_classes` match the class names used in your dataset.

## Configuration

See `configs/default.yaml`:
- `cameras`: list of cameras (id, name, source, zones). `source` can be
  `0` (webcam), a video file path, or an RTSP URL. Zones are normalized
  polygons (0..1 in x, y) used by the loitering rule.
- `agent.thresholds`: tune fight/running/loiter/crowd sensitivity.
- `agent.cooldown_seconds`: minimum gap between repeated alerts of the
  same kind for the same track.
- `server.stream_fps`: max FPS pushed to the dashboard (also caps capture).

Override the first camera's source from the CLI:
```powershell
python scripts/run_demo.py --source rtsp://user:pass@192.168.1.50/stream1
```

## Severity model

| Label              | Base severity | Escalated when…                         |
|--------------------|---------------|-----------------------------------------|
| `weapon:*`         | high          | `fight` or `running` present → critical |
| `fire:*`           | high          | `crowd_anomaly` present → critical      |
| `fight`            | medium        | weapon present → critical               |
| `crowd_anomaly`    | medium        |                                         |
| `running`          | low           |                                         |
| `loiter`           | low           |                                         |

The dashboard plays a different audible tone per severity and flashes the
video border red on critical events. Check "Mute siren" at the top to
silence audio.

## Incident log

All emitted alerts are persisted to `data/incidents.db` (SQLite) with a
face-blurred JPEG snapshot under `data/snapshots/`. Query via the
`/api/incidents?limit=N` endpoint or with `sqlite3`.

## Running the tests

```powershell
python -m pytest tests/
```

The tests drive the `ThreatAgent` with synthetic detection streams — no
video, no model weights needed.

## Endpoints

- `GET /` — dashboard
- `GET /api/cameras` — configured cameras
- `GET /api/incidents?limit=N` — recent incidents (JSON)
- `GET /api/snapshot/{id}` — incident snapshot JPEG
- `WS /ws/video/{cam_id}` — annotated frames + detection JSON (base64 JPEG)
- `WS /ws/alerts` — merged alert feed across all cameras

## Scope notes

This is the MVP prototype:
- Single machine, one backend process, one browser dashboard.
- Action recognition is pose + motion heuristics (fast, runs on CPU).
- Pluggable: swap in SlowFast/MoViNet later behind the same
  `app/agent/behaviors.py` interface without touching the UI.
- No mobile push — the dashboard acts as the "control room".
- Designed to run fully offline; no cloud dependency.
