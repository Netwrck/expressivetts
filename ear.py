"""Paired, transcript-controlled delivery probes. Not MOS or emotion recognition."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from paired import ACTORS, DIRECTIONS, design

REVISION = "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e"
STYLES = list(DIRECTIONS)


def load(path: Path):
    x, sr = sf.read(path, dtype="float64")
    if x.ndim != 1 or not 0.35 <= len(x) / sr <= 15 or not np.isfinite(x).all():
        raise ValueError(f"invalid mono sample: {path.name}")
    x = resample_poly(x, 16000, sr)
    x -= x.mean()
    n = len(x) // 160
    rms = np.sqrt(np.mean(x[: 160 * n].reshape(n, 160) ** 2, axis=1))
    active = np.flatnonzero(rms > max(1e-4, rms.max() * 0.018))
    if len(active) < 10:
        raise ValueError(f"silent: {path.name}")
    return x[max(0, active[0] - 3) * 160 : (active[-1] + 4) * 160]


def features(x):
    import parselmouth

    f0 = (
        parselmouth.Sound(x, 16000)
        .to_pitch(time_step=0.01, pitch_floor=65, pitch_ceiling=500)
        .selected_array["frequency"]
    )
    voiced = f0 > 0
    if voiced.sum() < 5:
        raise ValueError(
            "insufficient voiced frames; check whisper or tracking failure"
        )
    pitch = 12 * np.log2(f0[voiced] / 100.0)
    q10, q50, q90 = np.percentile(pitch, [10, 50, 90])
    rms = np.sqrt(np.mean(x[: len(x) // 160 * 160].reshape(-1, 160) ** 2, axis=1))
    db = 20 * np.log10(np.maximum(1e-6, rms))
    db = np.clip(db - np.percentile(db, 90), -40, 6)
    return {
        "seconds": len(x) / 16000,
        "median_st": q50,
        "span_st": q90 - q10,
        "voiced": voiced.mean(),
        "contour": np.interp(
            np.linspace(0, len(f0) - 1, 16), np.flatnonzero(voiced), pitch - q50
        ).tolist(),
        "energy": [float(z.mean()) for z in np.array_split(db, 16)],
    }


class Extractor:
    def __init__(self, cache: Path):
        self.cache = cache
        cache.mkdir(exist_ok=True)
        self.model = None

    def __call__(self, path: Path):
        key = hashlib.sha256(path.read_bytes()).hexdigest()
        f = self.cache / (key + ".json")
        if f.exists():
            return json.loads(f.read_text())
        import torch

        if self.model is None:
            from transformers import WavLMForXVector

            torch.set_num_threads(2)
            self.model = WavLMForXVector.from_pretrained(
                "microsoft/wavlm-base-plus-sv", revision=REVISION, local_files_only=True
            ).eval()
        x = load(path)
        r = features(x)
        with torch.inference_mode():
            inp = torch.from_numpy((x / np.sqrt(x.var() + 1e-7)).astype("float32"))[
                None
            ]
            emb = self.model(inp).embeddings[0]
            if not torch.isfinite(emb).all() or not emb.norm().item():
                raise ValueError("invalid embedding")
            r["speaker"] = (emb / emb.norm()).tolist()
        f.write_text(json.dumps(r, allow_nan=False))
        return r


def compare(a, b):
    def mae(name):
        return float(np.abs(np.asarray(a[name]) - b[name]).mean())

    return {
        "speaker": float(np.dot(a["speaker"], b["speaker"])),
        "time_pct": 100 * abs(a["seconds"] / b["seconds"] - 1),
        "pitch_st": mae("median_st"),
        "span_st": mae("span_st"),
        "voiced_pp": 100 * mae("voiced"),
        "contour_st": mae("contour"),
        "energy_db": mae("energy"),
    }


def style_vector(a):
    # Fixed scales, not fitted to this holdout. Exclude speaker and lexical contours.
    return np.array(
        [
            np.log(a["seconds"]) / 0.2,
            a["median_st"] / 3,
            a["span_st"] / 4,
            a["voiced"] / 0.15,
        ]
    )


def style_matrix(a, b):
    def relative(rows):
        v = np.stack([style_vector(r) for r in rows])
        return v - v[0]

    return np.abs(relative(a)[1:, None, :] - relative(b)[None, 1:, :]).mean(axis=-1)


def measure(candidate, teacher, other):
    matrix = style_matrix(candidate, teacher)
    rows = []
    for i, style in enumerate(STYLES):
        c, t = candidate[i], teacher[i]
        r = compare(c, t)
        r["speaker_margin"] = r["speaker"] - float(
            np.dot(c["speaker"], other[i]["speaker"])
        )
        if i:
            correct = matrix[i - 1, i - 1]
            wrong = np.delete(matrix[i - 1], i - 1)
            r.update(
                style_error=float(correct),
                better_than_wrong=float(
                    np.mean((correct < wrong) + 0.5 * (correct == wrong))
                ),
            )
        rows.append({"style": style, **r})
    return rows


def summarize(rows):
    return {
        k: round(float(np.mean([r[k] for r in rows if k in r])), 5)
        for k in rows[-1]
        if k not in ("style", "actor")
    }


def check(root):
    pairs = [json.loads(s) for s in (root / "pairs.jsonl").read_text().splitlines()]
    if len(pairs) != len(list(design())):
        raise ValueError("incomplete panel")
    hashes = set()
    for actual, expected in zip(pairs, design(), strict=True):
        if not expected.items() <= actual.items():
            raise ValueError("prompt or row order changed")
        p = (root / actual["audio"]).resolve()
        if (
            p.parent != root.resolve()
            or hashlib.sha256(p.read_bytes()).hexdigest() != actual["sha256"]
            or actual["sha256"] in hashes
        ):
            raise ValueError("duplicate, missing or changed reference")
        hashes.add(actual["sha256"])
        if actual["split"] == "support":
            ref = root / "refs" / actual["style"] / actual["actor"]
            if (
                ref.with_suffix(".txt").read_text().strip() != actual["input"]
                or ref.with_suffix(".wav").read_bytes() != p.read_bytes()
            ):
                raise ValueError("support reference does not match manifest")
    return pairs


def manifest(root, pairs, modes):
    if {"control", "matched"} <= set(modes):
        for actor in ACTORS:
            control = (root / "control" / actor / "0.wav").read_bytes()
            if control != (root / "matched" / actor / "0.wav").read_bytes():
                raise ValueError(
                    f"neutral control changed for {actor}; investigate before comparing"
                )
    rows = []
    references = {r["sha256"] for r in pairs}
    for mode in modes:
        if mode == "support":
            continue
        if not mode.isidentifier() or (root / mode).resolve().parent != root.resolve():
            raise ValueError("expected candidate folder name")
        for r in pairs:
            if r["split"] != "holdout":
                continue
            path = Path(mode) / r["actor"] / f"{STYLES.index(r['style'])}.wav"
            sha = hashlib.sha256((root / path).read_bytes()).hexdigest()
            if sha in references:
                raise ValueError("candidate copies a reference")
            rows.append(
                {
                    "audio": str(path),
                    "input": r["input"],
                    "style": r["style"],
                    "sha256": sha,
                }
            )
    return rows


def evaluate(root: Path, modes: list[str]):
    pairs = check(root)
    targets = manifest(root, pairs, modes)
    if targets:
        (root / "candidates.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in targets)
        )
    get = Extractor(root / ("ear-v1-" + REVISION[:8]))
    teachers = {
        actor: [
            get(root / r["audio"])
            for r in pairs
            if r["actor"] == actor and r["split"] == "holdout"
        ]
        for actor in ACTORS
    }
    report = {}
    for mode in modes:
        rows = []
        for actor in ACTORS:
            if mode == "support":
                clips = [
                    get(root / r["audio"])
                    for r in pairs
                    if r["actor"] == actor and r["split"] == "support"
                ]
            else:
                clips = [
                    get(root / mode / actor / f"{i}.wav") for i in range(len(STYLES))
                ]
            other = next(a for a in ACTORS if a != actor)
            for r in measure(clips, teachers[actor], teachers[other]):
                rows.append({"actor": actor, **r})
        report[mode] = {"mean": summarize(rows), "rows": rows}
        print(mode, report[mode]["mean"], flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("modes", nargs="+")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.write_text(
        json.dumps(evaluate(args.root, args.modes), indent=2, allow_nan=False) + "\n"
    )
