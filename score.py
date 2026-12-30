"""English corpus WER. Inputs: JSONL {audio,input}, paths relative to manifest."""

import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np


def words(text: str) -> list[str]:
    return re.findall("[a-z0-9]+", text.lower().replace("'", "").replace("’", ""))


def distance(ref: list[str], hyp: list[str]) -> int:
    prev = list(range(len(hyp) + 1))
    for i, x in enumerate(ref):
        row = [i + 1]
        for j, y in enumerate(hyp):
            row.append(min(prev[j] + (x != y), prev[j + 1] + 1, row[-1] + 1))
        prev = row
    return prev[-1]


def main():
    from faster_whisper import WhisperModel

    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = p.parse_args()
    model = WhisperModel(
        "small.en",
        device=args.device,
        compute_type="int8" if args.device == "cpu" else "float16",
        cpu_threads=2,
        local_files_only=True,
    )
    errors = total = 0
    for line in args.manifest.read_text().splitlines():
        r = json.loads(line)
        path = (args.manifest.parent / r["audio"]).resolve()
        if (
            not path.is_relative_to(args.manifest.parent.resolve())
            or not path.is_file()
        ):
            raise ValueError("expected local audio within corpus")
        raw = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-threads",
                "1",
                "-i",
                str(path),
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "f32le",
                "-",
            ],
            timeout=20,
        )
        segments, _ = model.transcribe(
            np.frombuffer(raw, dtype="<f4").copy(),
            language="en",
            beam_size=3,
            condition_on_previous_text=False,
        )
        text = " ".join(s.text.strip() for s in segments)
        ref = words(r["input"])
        d = distance(ref, words(text))
        print(
            json.dumps(
                {"audio": r["audio"], "hyp": text, "errors": d, "words": len(ref)}
            ),
            flush=True,
        )
        errors += d
        total += len(ref)
    print(json.dumps({"wer": errors / total, "errors": errors, "words": total}))


if __name__ == "__main__":
    main()
