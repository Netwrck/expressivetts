"""Optional room render from a mono stem. Never label this native spatial speech."""

import argparse
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf


def render(x: np.ndarray, rate: int, channels: int) -> np.ndarray:
    if (
        x.ndim != 1
        or channels not in (2, 6)
        or rate < 16000
        or not np.isfinite(x).all()
    ):
        raise ValueError("expected finite mono audio at 16 kHz or higher")

    def tap(ms: int):
        delay = round(ms * rate / 1000)
        return np.pad(x, (delay, 0))[: len(x)]

    left = 0.12 * tap(17) + 0.045 * tap(43)
    right = 0.105 * tap(21) + 0.06 * tap(39)
    stems = (
        [0.82 * x + left, 0.82 * x + right]
        if channels == 2
        else [left, right, 0.96 * x, np.zeros_like(x), 0.065 * tap(55), 0.06 * tap(62)]
    )
    y = np.stack(stems, axis=1)
    return y / max(1.0, np.max(np.abs(y)) / 0.95)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--channels", type=int, choices=(2, 6), default=2)
    a = p.parse_args()
    x, sr = sf.read(a.input, dtype="float32")
    y = render(x, sr, a.channels)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-n",
            "-f",
            "f32le",
            "-ar",
            str(sr),
            "-ac",
            str(a.channels),
            "-channel_layout",
            "stereo" if a.channels == 2 else "5.1",
            "-i",
            "pipe:0",
            "-c:a",
            "pcm_s24le",
            "-f",
            "wav",
            str(a.out.resolve()),
        ],
        input=y.astype("<f4").tobytes(),
        check=True,
    )
