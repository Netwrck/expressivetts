# One-shot listening bench

[First paired results and limitations](PANEL.md)

The question is **does changing the tag cause the same delivery change as
the teacher, and do people prefer it?** Speaker identity, pronunciation,
acting and audio quality are distinct. The machine probes below answer
narrower questions than the listener panel. In particular a speaker verifier
does not rate how well a line was acted.

## Fixed development panel

Two preset synthetic voices, nine styles, two different sentences, 36 teacher
reads. One support sentence serves as a demonstration per voice/style; an
unseen sentence with the same wording across all styles removes a big lexical
confound. The support clips are never the targets. This is an English pilot,
not a generalization result. After looking at scores, treat this panel as
development data. Freeze the policy and use new speakers and sentences for
confirmation. Never tune to one reference waveform.

Run on authorized material only. Paired generation is opt-in, billed and
sends the two fixed synthetic prompts to OpenPaths. Keep this entire directory
private, outside any web root or Git repo. The measurement cache contains
voice embeddings. No participant data or recordings are uploaded by the
scoring or listening tools.

Dependencies in addition to the main README: requests, scipy, praat-parselmouth,
transformers and an already cached microsoft/wavlm-base-plus-sv at the revision
in ear.py. Calibration uses FFmpeg with the rubberband filter. To run:

```sh
python paired.py "$LAB"                     # dry run; view all prompts
python paired.py "$LAB" --bill --jobs       # only if authorized
python score.py "$LAB/pairs.jsonl" --cache "$LAB/transcripts" > "$LAB/teacher.wer"
```

Generate two batches per system using serena.json and ryan.json. The names
are local slot identifiers, not a claim about real speakers. Use the same
seed, text, speaker, model, decode settings and corresponding style tag for
both conditions. The neutral arm uses refs/story for every tag. The matched
arm uses refs/<style> for that tag, not a concatenation. Only the support
reference changes. Supply one numbered mono WAV per request under
$LAB/{neutral,matched}/{serena,ryan}/{0..8}.wav in DIRECTIONS order.
Do not silently drop unsuccessful generations. Preserve failures, truncation,
seed and latency logs separately.

**Use a matched-load control for comparisons.** Pre-encode the same nine
references in the same order as matched, but feed only the neutral prompt
to the decoder. Store it under control instead of neutral. The scorer
requires identical story WAVs when comparing control and matched. Loading
just one reference in the initial neutral experiment changed both story
readings despite equal seeds. Replaying the full load fixed that confound.
This doesn't prove that the codec is stateless, so test new seeds and
different reference orders before production.

```sh
python calibrate.py "$LAB/refs" "$LAB/matched" "$LAB/calibrated"
python ear.py "$LAB" support control matched calibrated --out "$LAB/metrics.json"
python score.py "$LAB/candidates.jsonl" --cache "$LAB/transcripts" > "$LAB/decode.wer"
python findings.py "$LAB/metrics.json" "$LAB/decode.wer" > "$LAB/report.md"
python audition.py "$LAB" control matched "$LAB/listen.html"
```

Calibration is a cheap third arm: fit half the discrepancy between the
demonstration and generated changes from neutral in log duration and median
pitch. Restrict correction to 0.12 log tempo units and 1.5 semitones. No
target audio or gradients involved. Pitch shifting can introduce artifacts;
never accept a render solely because the features it directly manipulates
improved.

## Reading the scores

- WER counts insertions, deletions and substitutions, pooled over words.
  Read the hypotheses: homophones and punctuation can fool ASR.
- [WavLM X-vector](https://huggingface.co/microsoft/wavlm-base-plus-sv)
  cosine against the same voice and style; subtract the other voice for a
  margin. A positive margin is a useful sanity check, not an identity claim.
- Use Praat pitch, voiced fraction and speech duration. Compare changes
  from each voice's own neutral take. See findings.py for fixed scales.
  Lower style error is better. Compare against every wrong style with
  ties worth a half. The same voice and line are reused, so these are
  dependent pairs. Neither metric is a probability of emotion recognition.
- For same-text clips only, compare 16-bin centered pitch and energy
  contours; these are rough diagnostics without phoneme alignment.
  Very breathy or whispered takes can break F0 tracking. The support row
  uses different words; do not compare its lexical contours to candidates.
- The listening page randomizes trial and candidate order, normalizes
  audition loudness and requires playback of all three. Listeners can
  choose ties or neither, and rate naturalness separately. Download the
  JSON after each session. These are single-blind UI trials, not a
  security boundary. Recruit independent listeners before making claims.
  See [limits of automatic TTS rewards](https://arxiv.org/abs/2609.13150).
- Repeated analysis reuses WAV-content hashes, not file names. Clear
  caches after changing feature definitions or model files. Report cached
  analysis time separately from synthesis.
