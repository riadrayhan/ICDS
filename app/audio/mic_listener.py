"""Microphone-based distress/shout detector.

Listens to the default input device, computes short-window RMS loudness, and
emits a HIGH-severity alert when loudness stays above threshold for a sustained
period (e.g. shouting "HELP! HELP!").

Gracefully no-ops if sounddevice or a mic are unavailable.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from typing import Callable

import numpy as np

from ..agent.severity import Alert

logger = logging.getLogger(__name__)


class MicListener:
    def __init__(
        self,
        cam_id: str,
        emit: Callable[[Alert], None],
        samplerate: int = 16000,
        block_ms: int = 100,
        rms_threshold: float = 0.08,
        sustain_seconds: float = 0.3,
        cooldown_seconds: float = 6.0,
        device: int | str | None = None,
    ) -> None:
        self.cam_id = cam_id
        self.emit = emit
        self.samplerate = int(samplerate)
        self.block_size = max(1, int(self.samplerate * block_ms / 1000))
        self.rms_threshold = float(rms_threshold)
        self.sustain_seconds = float(sustain_seconds)
        self.cooldown_seconds = float(cooldown_seconds)
        self.device = device

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_emit = 0.0
        self._above_since: float | None = None
        self._latest_rms = 0.0

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="mic-listener", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def latest_rms(self) -> float:
        return self._latest_rms

    # ------------------------------------------------------------------ #

    def _run(self) -> None:
        try:
            import sounddevice as sd  # noqa
        except Exception as e:
            logger.warning("Audio disabled: sounddevice not available (%s). "
                           "Run `pip install sounddevice` to enable shout detection.", e)
            return
        try:
            with sd.InputStream(
                channels=1, samplerate=self.samplerate,
                blocksize=self.block_size, dtype="float32", device=self.device,
            ) as stream:
                logger.info("Mic listener started (device=%s, rate=%d, thr=%.3f)",
                            self.device, self.samplerate, self.rms_threshold)
                while not self._stop.is_set():
                    data, _ = stream.read(self.block_size)
                    if data is None or len(data) == 0:
                        continue
                    mono = data[:, 0] if data.ndim > 1 else data
                    rms = float(np.sqrt(np.mean(np.square(mono)) + 1e-12))
                    self._latest_rms = rms
                    self._process_rms(rms)
        except Exception as e:
            logger.warning("Mic listener stopped: %s", e)

    def _process_rms(self, rms: float) -> None:
        now = time.time()
        if rms >= self.rms_threshold:
            if self._above_since is None:
                self._above_since = now
            elif (now - self._above_since) >= self.sustain_seconds:
                if now - self._last_emit >= self.cooldown_seconds:
                    self._last_emit = now
                    self._above_since = now  # keep timer so repeats require new sustain
                    alert = Alert(
                        cam_id=self.cam_id,
                        ts=now,
                        label="distress_audio",
                        severity="high",
                        message=f"[HIGH] Distress shout detected (loudness {rms:.2f})",
                        evidence={"rms": round(rms, 3),
                                  "threshold": self.rms_threshold,
                                  "sustain_s": self.sustain_seconds},
                        track_ids=[],
                    )
                    try:
                        self.emit(alert)
                    except Exception as e:
                        logger.warning("Audio alert emit failed: %s", e)
        else:
            self._above_since = None
