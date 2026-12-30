# Delivery panel

**Recommendation: keep testing matched support, not automatic pitch correction.**
The same text and tags were synthesized by the same frozen 8-bit semantic decoder, seed 819.
One English Qwen 3.1 Plus reference per voice and direction (18 clips,
67.28 s total) was available for conditioning. No gradient updates or
previously trained adapter were used. A separate sentence was reserved
for scoring. The first neutral-only load changed the story outputs despite
fixed seeds, so the comparison below preloads identical packs in identical
order. Both story controls then matched their counterparts byte for byte.

- control: always prompt with the story demonstration and the requested tag.
- matched: use the requested style's demonstration and the same tag.
- calibrated: apply bounded support-derived pitch and tempo adjustment
  to matched. This improves a measure it directly optimizes, while reducing
  speaker cosine. Not a blind listener win.

Two synthetic voices. One common evaluation sentence per voice; the demonstration is a different sentence. All style aggregates below exclude neutral story. WER and voice cosine include story. Lower error is better.

| System | WER (edits / words) | Voice cosine | Other-voice margin | Duration error | Pitch error (st) | Style error | Beats wrong style |
|---|---:|---:|---:|---:|---:|---:|---:|
| control | 0.00% (0/144) | 0.911 | 0.423 | 14.3% | 3.33 | 0.808 | 52.7% |
| matched | 0.00% (0/144) | 0.929 | 0.450 | 13.6% | 3.01 | 0.770 | 79.5% |
| calibrated | 0.00% (0/144) | 0.895 | 0.411 | 13.7% | 3.11 | 0.747 | 83.0% |

## Relative delivery error by tag

| Direction | control | matched | calibrated |
|---|---:|---:|---:|
| happy | 0.641 | 0.482 | 0.431 |
| sad | 1.023 | 0.593 | 0.747 |
| panic | 1.118 | 0.554 | 0.617 |
| suspense | 1.010 | 1.725 | 1.692 |
| angry | 0.882 | 0.706 | 0.731 |
| wry | 0.601 | 0.856 | 0.806 |
| tender | 0.439 | 0.536 | 0.473 |
| serious | 0.755 | 0.704 | 0.477 |

## Checks and limitations

The biggest relative improvements were panic and sadness; suspense,
wry and tender regressed. The wrong-style comparison rose from 55.4%
to 66.1% for voice one, and 50.0% to 92.9% for voice two. Different
speakers can behave very differently. As a cross-text sanity check,
the teacher's support delivery beat the wrong teacher tag in 92.0%
of comparisons. This isn't a theoretical ceiling.

Whisper small.en CUDA FP16, English, beam 3 measured the final WERs.
It made one tense substitution on the teacher support line and none
on the teacher evaluation line. The repeated sentence is only eight
distinct word positions; zero edits here says little about general
intelligibility. Human preference remains unmeasured.

Warm median generation plus codec seconds per audio second, 16 lines
per condition excluding graph capture, on a shared RTX 5090: 0.373
control and 0.368 matched. Peak allocated 5,128 and 5,136 MiB. Matched
produced 62.0 s of speech vs 51.2 s, so similar real-time factors do
not imply similar wall time. Excludes startup, swaps and evaluation.
No throughput improvement claimed. See [procedure](LISTENER.md).

**Interpretation.** Compare each performance to its own story reading, then compare that change to Qwen's change. Average absolute differences in log duration, median pitch, pitch spread and voiced fraction, scaled by 0.2, 3 semitones, 4 semitones and 0.15 respectively. Beats wrong style compares each intended match against seven incorrect tags of that same voice, awarding half for ties. A constant delivery is not evidence of control. These comparisons are correlated; this is not an emotion recognition accuracy, MOS, or proof of listener preference.
