"""Prepare mono audition WAVs without compression or sample-rate changes."""

import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf


def levels(path: Path):
    p = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "info",
            "-threads",
            "1",
            "-i",
            str(path.resolve()),
            "-af",
            "loudnorm=I=-19:TP=-2:LRA=11:print_format=json",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=25,
    )
    stats = json.loads(p.stderr[p.stderr.rindex("{") : p.stderr.rindex("}") + 1])
    loudness, peak = float(stats["input_i"]), float(stats["input_tp"])
    if not math.isfinite(loudness) or not math.isfinite(peak):
        raise ValueError("not enough audible speech for metering")
    return loudness, peak


def master(src: Path, dst: Path):
    if src.resolve() == dst.resolve() or dst.exists():
        raise ValueError("choose a new destination")
    if dst.suffix.lower() != ".wav":
        raise ValueError("expected WAV output")
    x, sr = sf.read(src, dtype="float64")
    if x.ndim != 1 or not 0.5 <= len(x) / sr <= 30 or not np.isfinite(x).all():
        raise ValueError("expected short finite mono speech")
    loudness, peak = levels(src)
    gain = min(-19.0 - loudness, -2.1 - peak)
    x *= 10 ** (gain / 20)
    edge = round(sr * 0.005)
    ramp = np.sin(np.linspace(0, np.pi / 2, edge)) ** 2
    x[:edge] *= ramp
    x[-edge:] *= ramp[::-1]
    if np.max(np.abs(x)) >= 1:
        raise ValueError("clipped render")
    import tempfile

    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        path = Path(tmp) / "render.wav"
        sf.write(path, x, sr, subtype="PCM_24")
        output_i, output_tp = levels(path)
        if output_tp > -2.0:
            raise ValueError("true peak above ceiling")
        path.replace(dst)
    return {
        "gain_db": round(gain, 2),
        "lufs": output_i,
        "dbtp": output_tp,
        "rate": sr,
        "seconds": round(len(x) / sr, 3),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    print(json.dumps(master(args.source, args.output)))
