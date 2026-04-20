"""Launch the CyberEye AI server + open browser. Also generates siren clips if missing."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def ensure_sounds() -> None:
    sounds = ROOT / "web" / "sounds"
    need = not sounds.exists() or not all((sounds / f).exists() for f in
                                          ("beep.wav", "siren.wav", "klaxon.wav"))
    if need:
        print("Generating siren clips...")
        subprocess.check_call([sys.executable, str(ROOT / "scripts" / "generate_sounds.py")])


def ensure_deps() -> None:
    """Pre-install packages that Ultralytics would otherwise fetch lazily,
    which causes the first frame to fail until the process is restarted."""
    try:
        import lap  # noqa: F401
    except ImportError:
        print("Installing missing dependency: lap (required for ByteTrack)...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "lap>=0.5.12"])


def banner(host: str, port: int) -> None:
    url = f"http://{host}:{port}/"
    bar = "=" * (len(url) + 20)
    print(bar)
    print(f"  CyberEye AI is LIVE")
    print(f"  Open in your browser:  {url}")
    print(bar)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=None, help="Camera source (0 for webcam, path to video, or rtsp://...)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    ensure_sounds()
    ensure_deps()

    if args.source is not None:
        os.environ["CYBEREYE_SOURCE"] = args.source

    # Launch server in-process via uvicorn.
    import uvicorn
    # Make sure repo root is importable.
    sys.path.insert(0, str(ROOT))
    from app.api.server import create_app

    app = create_app()

    banner(args.host, args.port)

    if not args.no_browser:
        def _open():
            time.sleep(1.5)
            webbrowser.open(f"http://{args.host}:{args.port}/")
        threading.Thread(target=_open, daemon=True).start()

    log_config = uvicorn.config.LOGGING_CONFIG
    for h in log_config.get("handlers", {}).values():
        h["stream"] = "ext://sys.stdout"
    uvicorn.run(app, host=args.host, port=args.port, log_level="info", log_config=log_config)


if __name__ == "__main__":
    main()
