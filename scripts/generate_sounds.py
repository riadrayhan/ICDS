"""Generate simple siren WAV clips for the dashboard (no external deps)."""
from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

SR = 22050


def _write_wav(path: Path, samples: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(b"".join(struct.pack("<h", s) for s in samples))


def _tone(freq: float, ms: int, amp: float = 0.4) -> list[int]:
    n = int(SR * ms / 1000)
    out = []
    for i in range(n):
        # Simple raised-cosine envelope to avoid clicks
        env = 0.5 - 0.5 * math.cos(2 * math.pi * i / max(1, n - 1))
        v = amp * env * math.sin(2 * math.pi * freq * i / SR)
        out.append(max(-32767, min(32767, int(v * 32767))))
    return out


def _silence(ms: int) -> list[int]:
    return [0] * int(SR * ms / 1000)


def _sweep(f0: float, f1: float, ms: int, amp: float = 0.45) -> list[int]:
    n = int(SR * ms / 1000)
    out = []
    for i in range(n):
        t = i / SR
        # linear freq sweep
        freq = f0 + (f1 - f0) * (i / max(1, n - 1))
        env = 0.5 - 0.5 * math.cos(2 * math.pi * i / max(1, n - 1))
        v = amp * env * math.sin(2 * math.pi * freq * t)
        out.append(max(-32767, min(32767, int(v * 32767))))
    return out


def main() -> None:
    root = Path(__file__).resolve().parent.parent / "web" / "sounds"
    # Low (beep): single short beep
    _write_wav(root / "beep.wav", _tone(880, 150) + _silence(60) + _tone(880, 150))
    # Medium (siren): alternating two-tone
    sir: list[int] = []
    for _ in range(4):
        sir += _tone(700, 220)
        sir += _tone(1000, 220)
    _write_wav(root / "siren.wav", sir)
    # High (klaxon): rapid sweep repeated
    kl: list[int] = []
    for _ in range(5):
        kl += _sweep(500, 1400, 180)
        kl += _silence(40)
    _write_wav(root / "klaxon.wav", kl)
    print("Wrote siren clips to", root)


if __name__ == "__main__":
    main()
