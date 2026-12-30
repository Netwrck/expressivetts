"""Matched prompts for a small reference-based English delivery benchmark."""

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path

DIRECTIONS = {
    "story": "Natural, unhurried, neutral audiobook narration.",
    "happy": "Delighted, with a bright smile and rising energy. Good news at last!",
    "sad": "Quiet grief, voice heavy, measured and falling away.",
    "panic": "Breathless and urgent, as if seconds remain to escape. Speak clearly.",
    "suspense": "Hushed, close and secretive. Almost whisper. Someone may hear you.",
    "angry": "Furious and forceful. Sharp consonants, clipped words. Do not scream.",
    "wry": "Dry and sardonic, with a small ironic lift at the end.",
    "tender": "Soft and affectionate. Speak gently to someone you love.",
    "serious": "Firm and solemn, deliberate and authoritative.",
}
ACTORS = {"serena": "longanhuan_v3.1", "ryan": "xunanchuan_v3.1"}
LINES = {
    "support": "I checked the clock twice. We still have time.",
    "holdout": "I saw the light upstairs. Someone came back.",
}


def design():
    for split, text in LINES.items():
        for actor, voice in ACTORS.items():
            for style, direction in DIRECTIONS.items():
                yield {
                    "split": split,
                    "actor": actor,
                    "style": style,
                    "input": text,
                    "voice": voice,
                    "instructions": "Read only the supplied English words. "
                    + direction,
                }


def plan(root: Path, model: str):
    root.mkdir(exist_ok=True, parents=True, mode=0o700)
    for actor in ACTORS:
        jobs = [
            {
                "seed": 819,
                "graph": True,
                "request": {
                    "model": model,
                    "voice": actor,
                    "style": r["style"],
                    "input": r["input"],
                },
            }
            for r in design()
            if r["split"] == "holdout" and r["actor"] == actor
        ]
        (root / (actor + ".json")).write_text(json.dumps(jobs, indent=2) + "\n")


def bake(root: Path):
    import requests
    import soundfile as sf

    root.mkdir(exist_ok=True, parents=True, mode=0o700)
    rows = list(design())
    if len(rows) > 36 or sum(len(r["input"]) for r in rows) > 2000:
        raise ValueError("review cost before expanding")
    with requests.Session() as session:
        for i, r in enumerate(rows):
            body = {k: r[k] for k in ("input", "voice", "instructions")}
            body.update(
                model="alibaba/qwen-audio-3.1-tts-plus",
                response_format="wav",
                sample_rate=44100,
                language="en",
            )
            uid = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
            wav = root / (uid + ".wav")
            if not wav.exists():
                resp = session.post(
                    "https://openpaths.io/v1/audio/speech",
                    json=body,
                    headers={
                        "Authorization": "Bearer " + os.environ["OPENPATHS_API_KEY"]
                    },
                    timeout=60,
                    allow_redirects=False,
                )
                if resp.status_code != 200:
                    raise RuntimeError(f"speech status {resp.status_code} on row {i}")
                raw = base64.b64decode(resp.json()["audio"], validate=True)
                wav.with_suffix(".tmp").write_bytes(raw)
                wav.with_suffix(".tmp").replace(wav)
            info = sf.info(wav)
            if (
                info.channels != 1
                or info.samplerate != 44100
                or not 1 <= info.duration <= 10
            ):
                raise ValueError(f"review row {i}")
            r.update(
                audio=wav.name,
                sha256=hashlib.sha256(wav.read_bytes()).hexdigest(),
                seconds=info.duration,
                model=body["model"],
            )
            print(i, r["split"], r["style"], info.duration, flush=True)
            if r["split"] == "support":
                folder = root / "refs" / r["style"]
                folder.mkdir(exist_ok=True, parents=True)
                (folder / (r["actor"] + ".wav")).write_bytes(wav.read_bytes())
                (folder / (r["actor"] + ".txt")).write_text(r["input"])
    (root / "pairs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument(
        "--jobs",
        action="store_true",
        help="write decoder batch requests locally, no provider call",
    )
    p.add_argument(
        "--bill", action="store_true", help="authorize up to 36 paid speech calls"
    )
    p.add_argument("--model", help="local decoder ID for batch jobs")
    args = p.parse_args()
    if args.jobs:
        if not args.model:
            p.error("--jobs requires --model")
        plan(args.root, args.model)
    if args.bill:
        os.umask(0o077)
        bake(args.root)
    elif not args.jobs:
        for row in design():
            print(json.dumps(row))
