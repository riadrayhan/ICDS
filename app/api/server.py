"""FastAPI server: serves dashboard, streams frames + alerts over WebSocket."""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from ..config import Config, ROOT
from ..detectors.object_detector import ObjectDetector
from ..detectors.emotion_detector import EmotionDetector
from ..storage.db import IncidentStore
from ..audio.mic_listener import MicListener
from .pipeline_runner import CameraPipeline, Hub

# Route all logs to stdout so hosts like Windows PowerShell don't flag them
# as errors (which happens for anything that lands on stderr).
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    stream=sys.stdout,
    force=True,
)
logger = logging.getLogger("cybereye")


def _override_source_env(cameras: list[dict]) -> list[dict]:
    """Allow `CYBEREYE_SOURCE` env var to override first camera's source."""
    src = os.environ.get("CYBEREYE_SOURCE")
    if not src or not cameras:
        return cameras
    try:
        cameras[0]["source"] = int(src)
    except ValueError:
        cameras[0]["source"] = src
    return cameras


def create_app(config_path: Optional[str] = None) -> FastAPI:
    cfg = Config.load(config_path)
    app = FastAPI(title="CyberEye AI", version="0.1.0")

    # Static assets
    web_dir = ROOT / "web"
    app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

    # Build shared pieces
    models_cfg = cfg.models
    detector = ObjectDetector(
        weights=models_cfg.get("object_weights", "yolo11n.pt"),
        pose_weights=models_cfg.get("pose_weights", "yolo11n-pose.pt"),
        device=models_cfg.get("device", "cpu"),
        conf=float(models_cfg.get("object_conf", 0.35)),
        iou=float(models_cfg.get("object_iou", 0.5)),
        pose_conf=float(models_cfg.get("pose_conf", 0.35)),
        weapon_classes=list(models_cfg.get("weapon_classes", [])),
        fire_classes=list(models_cfg.get("fire_classes", [])),
        person_class=str(models_cfg.get("person_class", "person")),
        imgsz=int(models_cfg.get("imgsz", 416)),
        pose_every_n=int(models_cfg.get("pose_every_n", 4)),
    )

    storage_cfg = cfg.storage
    store = IncidentStore(
        db_url=storage_cfg.get("db_url", "sqlite:///data/incidents.db"),
        snapshots_dir=storage_cfg.get("snapshots_dir", "data/snapshots"),
        blur_faces=bool(storage_cfg.get("blur_faces_in_snapshots", True)),
    )

    cameras_cfg = _override_source_env(cfg.cameras)
    pipelines: dict[str, CameraPipeline] = {}
    mic: MicListener | None = None

    emotion_cfg = dict(cfg.raw.get("emotion", {}))
    emotion_detector: EmotionDetector | None = None
    if emotion_cfg.get("enabled", True):
        model_path = emotion_cfg.get("model_path", "models/emotion_ferplus-8.onnx")
        emotion_detector = EmotionDetector(model_path=model_path)

    @app.on_event("startup")
    async def _startup() -> None:
        nonlocal mic
        loop = asyncio.get_event_loop()
        logger.info("Warming up AI models...")
        detector.warmup()
        # Merge models.detect_every_n into server_cfg for pipeline use.
        server_cfg = dict(cfg.server)
        server_cfg["detect_every_n"] = int(models_cfg.get("detect_every_n", 1))
        # Pre-download the emotion model in the background so first alert is fast.
        if emotion_detector is not None:
            try:
                emotion_detector._ensure_model()
                logger.info("Emotion detector ready (sad/fear/crying).")
            except Exception as e:
                logger.warning("Emotion detector init failed: %s", e)
        for cam in cameras_cfg:
            cp = CameraPipeline(
                cam_cfg=cam,
                detector=detector,
                agent_cfg=cfg.agent,
                store=store,
                server_cfg=server_cfg,
                loop=loop,
                emotion_detector=emotion_detector,
                emotion_cfg=emotion_cfg,
            )
            pipelines[cam["id"]] = cp
            cp.start()
            logger.info("Started pipeline for camera %s (source=%s)", cam["id"], cam.get("source"))

        # --- Audio / shout detector ---
        audio_cfg = cfg.audio
        if audio_cfg.get("enabled", True):
            target_cam = audio_cfg.get("cam_id") or (cameras_cfg[0]["id"] if cameras_cfg else "cam0")

            def _on_audio_alert(alert) -> None:
                # Persist and fan out via the target cam's hubs.
                try:
                    store.record(alert, frame=None)
                except Exception as e:
                    logger.warning("Audio alert persist failed: %s", e)
                cp = pipelines.get(target_cam)
                if cp is not None:
                    loop.call_soon_threadsafe(
                        cp.alert_hub.publish, {"type": "alert", **alert.to_dict()}
                    )
                logger.info("AUDIO ALERT: %s", alert.message)

            mic = MicListener(
                cam_id=target_cam,
                emit=_on_audio_alert,
                samplerate=int(audio_cfg.get("samplerate", 16000)),
                block_ms=int(audio_cfg.get("block_ms", 100)),
                rms_threshold=float(audio_cfg.get("rms_threshold", 0.08)),
                sustain_seconds=float(audio_cfg.get("sustain_seconds", 0.3)),
                cooldown_seconds=float(audio_cfg.get("cooldown_seconds", 6.0)),
                device=audio_cfg.get("device"),
            )
            mic.start()
            logger.info("Audio distress detector enabled (cam=%s, thr=%.3f)",
                        target_cam, float(audio_cfg.get("rms_threshold", 0.08)))

    @app.on_event("shutdown")
    async def _shutdown() -> None:
        for cp in pipelines.values():
            cp.stop()
        if mic is not None:
            mic.stop()

    # ------------------ routes ------------------ #

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(web_dir / "index.html")

    @app.get("/api/cameras")
    def api_cameras() -> JSONResponse:
        return JSONResponse([
            {"id": c["id"], "name": c.get("name", c["id"]), "source": str(c.get("source"))}
            for c in cameras_cfg
        ])

    @app.get("/api/incidents")
    def api_incidents(limit: int = 100) -> JSONResponse:
        return JSONResponse(store.list_recent(limit=limit))

    @app.get("/api/snapshot/{incident_id}")
    def api_snapshot(incident_id: int):
        rows = store.list_recent(limit=1000)
        for r in rows:
            if r["id"] == incident_id and r.get("snapshot_path"):
                p = Path(r["snapshot_path"])
                if p.exists():
                    return FileResponse(p)
        return JSONResponse({"error": "not found"}, status_code=404)

    async def _ws_loop(ws: WebSocket, hub: Hub) -> None:
        await ws.accept()
        q = hub.add()
        try:
            while True:
                msg = await q.get()
                await ws.send_text(json.dumps(msg))
        except WebSocketDisconnect:
            pass
        except Exception as e:
            logger.warning("WS error: %s", e)
        finally:
            hub.remove(q)

    @app.websocket("/ws/video/{cam_id}")
    async def ws_video(ws: WebSocket, cam_id: str) -> None:
        cp = pipelines.get(cam_id)
        if cp is None:
            await ws.close(code=4004)
            return
        await _ws_loop(ws, cp.frame_hub)

    @app.websocket("/ws/alerts")
    async def ws_alerts(ws: WebSocket) -> None:
        # Merge alerts from all cameras onto a single hub connection.
        await ws.accept()
        queues = []
        for cp in pipelines.values():
            queues.append(cp.alert_hub.add())
        try:
            while True:
                # round-robin poll; keeps things simple
                gathered = [asyncio.create_task(q.get()) for q in queues]
                done, pending = await asyncio.wait(gathered, return_when=asyncio.FIRST_COMPLETED)
                for t in pending:
                    t.cancel()
                for t in done:
                    msg = t.result()
                    await ws.send_text(json.dumps(msg))
        except WebSocketDisconnect:
            pass
        except Exception as e:
            logger.warning("Alert WS error: %s", e)
        finally:
            for cp, q in zip(pipelines.values(), queues):
                cp.alert_hub.remove(q)

    return app


def _parse_args():
    ap = argparse.ArgumentParser(description="CyberEye AI server")
    ap.add_argument("--config", default=None, help="Path to YAML config")
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--source", default=None,
                    help="Override first camera source (webcam index or file path)")
    return ap.parse_args()


def main() -> None:
    import uvicorn
    args = _parse_args()
    if args.source is not None:
        os.environ["CYBEREYE_SOURCE"] = args.source
    cfg = Config.load(args.config)
    host = args.host or cfg.server.get("host", "0.0.0.0")
    port = args.port or int(cfg.server.get("port", 8000))
    app = create_app(args.config)
    # Send uvicorn's own logs to stdout as well.
    log_config = uvicorn.config.LOGGING_CONFIG
    for h in log_config.get("handlers", {}).values():
        h["stream"] = "ext://sys.stdout"
    uvicorn.run(app, host=host, port=port, log_level="info", log_config=log_config)


if __name__ == "__main__":
    main()
