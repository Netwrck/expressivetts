"""Report paired measurements without inventing a preference or MOS score."""

import argparse
import json
import statistics
from pathlib import Path

from ear import STYLES
from paired import ACTORS


def report(metrics, asr):
    scored = {r["audio"]: r for r in asr if "audio" in r}
    systems = [name for name in metrics if name != "support"]
    lines = [
        "# Delivery panel",
        "",
        "Two synthetic voices. One common evaluation sentence per voice; the demonstration is a different sentence. All style aggregates below exclude neutral story. WER and voice cosine include story. Lower error is better.",
        "",
        "| System | WER (edits / words) | Voice cosine | Other-voice margin | Duration error | Pitch error (st) | Style error | Beats wrong style |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in systems:
        stats = metrics[name]["mean"]
        subset = [
            scored[f"{name}/{actor}/{i}.wav"]
            for actor in ACTORS
            for i in range(len(STYLES))
        ]
        edits = sum(r["errors"] for r in subset)
        words = sum(r["words"] for r in subset)
        lines.append(
            f"| {name} | {edits / words:.2%} ({edits}/{words}) | {stats['speaker']:.3f} | {stats['speaker_margin']:.3f} | {stats['time_pct']:.1f}% | {stats['pitch_st']:.2f} | {stats['style_error']:.3f} | {stats['better_than_wrong']:.1%} |"
        )
    lines += [
        "",
        "## Relative delivery error by tag",
        "",
        "| Direction | " + " | ".join(systems) + " |",
        "|---|" + "---:|" * len(systems),
    ]
    for style in STYLES[1:]:
        vals = []
        for name in systems:
            v = [r["style_error"] for r in metrics[name]["rows"] if r["style"] == style]
            vals.append(f"{statistics.mean(v):.3f}")
        lines.append("| " + style + " | " + " | ".join(vals) + " |")
    lines += [
        "",
        "**Interpretation.** Compare each performance to its own story reading, then compare that change to Qwen's change. Average absolute differences in log duration, median pitch, pitch spread and voiced fraction, scaled by 0.2, 3 semitones, 4 semitones and 0.15 respectively. Beats wrong style compares each intended match against seven incorrect tags of that same voice, awarding half for ties. A constant delivery is not evidence of control. These comparisons are correlated; this is not an emotion recognition accuracy, MOS, or proof of listener preference.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("metrics", type=Path)
    p.add_argument("asr", type=Path)
    args = p.parse_args()
    print(
        report(
            json.loads(args.metrics.read_text()),
            [json.loads(s) for s in args.asr.read_text().splitlines()],
        )
    )
