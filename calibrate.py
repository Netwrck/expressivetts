"""One-shot residual pitch/pace calibration. No access to target recordings."""

import argparse
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from ear import features, load
from paired import ACTORS, DIRECTIONS


def adjustment(teacher, teacher_neutral, take, take_neutral):
    # A within-speaker log ratio cancels much of the difference in sentence length.
    time_ratio = (take["seconds"] / take_neutral["seconds"]) / (
        teacher["seconds"] / teacher_neutral["seconds"]
    )
    semitones = (teacher["median_st"] - teacher_neutral["median_st"]) - (
        take["median_st"] - take_neutral["median_st"]
    )
    tempo = math.exp(float(np.clip(0.5 * math.log(time_ratio), -0.12, 0.12)))
    pitch = 2 ** (float(np.clip(0.5 * semitones, -1.5, 1.5)) / 12)
    return tempo, pitch


def calibrate(refs: Path, source: Path, out: Path):
    if out.resolve() == source.resolve():
        raise ValueError("do not overwrite baseline")
    receipts = []
    for actor in ACTORS:
        (out / actor).mkdir(exist_ok=True, parents=True)
        for i, style in enumerate(DIRECTIONS):
            path = source / actor / f"{i}.wav"
            target = out / actor / path.name
            teacher = features(load(refs / style / (actor + ".wav")))
            take = features(load(path))
            if not i:
                teacher_neutral, take_neutral = teacher, take
            tempo, pitch = adjustment(teacher, teacher_neutral, take, take_neutral)
            if abs(math.log(tempo)) < 0.015 and abs(math.log(pitch)) < 0.01:
                shutil.copyfile(path, target)
                tempo = pitch = 1.0
            else:
                fx = f"rubberband=tempo={tempo}:pitch={pitch}:formant=preserved"
                subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-v",
                        "error",
                        "-threads",
                        "1",
                        "-y",
                        "-i",
                        str(path),
                        "-af",
                        fx,
                        "-c:a",
                        "pcm_f32le",
                        str(target),
                    ],
                    check=True,
                    timeout=15,
                )
                x, sr = sf.read(target)
                if not np.isfinite(x).all() or np.max(np.abs(x)) < 0.01:
                    raise ValueError("invalid calibrated clip")
                sf.write(
                    target, x / max(1.0, np.max(np.abs(x)) / 0.96), sr, subtype="PCM_16"
                )
            receipts.append(
                {"actor": actor, "style": style, "tempo": tempo, "pitch": pitch}
            )
    (out / "settings.json").write_text(json.dumps(receipts, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("refs", "source", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    calibrate(args.refs, args.source, args.output)
