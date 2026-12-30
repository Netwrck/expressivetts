# Training and inference

## Rendering the gallery

The README samples use our two-expert head at gain 0.35 with a
frozen 8-bit decoder and one style-matched synthetic reference per
voice and tag. Seed 613. Only the waveform decoder runs in FP32,
loaded from the original checkpoint rather than upcasting BF16 weights.
Use `python master.py dry.wav new.wav` for the final 24-bit master.
This applies constant gain toward -19 LUFS, reserves 2 dB true-peak
headroom and tapers the first and last 5 ms. It does not change tempo,
pitch, sample rate or dynamic range within the line.

In a 12-line check, we decoded the same semantic codes in both
precisions, then applied the same mastering procedure. Mean speaker
cosine against the conditioning clip rose from 0.929 to 0.934, improving
on 10 of 12 lines. Both conditions had one ASR substitution in 114 words.
The gallery is a selection of 10 cleanly transcribed lines, not a random
test set. Speaker similarity is not a perceptual fidelity score.

## Design

A rank-16 linear residual is divided into 1, 2 or 4 equal expert blocks.
A learned softmax over blocks is indexed by a delivery tag; it is not sparse
top-k routing. The input is the final normalized hidden vector, scaled to unit
RMS. A zero-initialized output keeps the baseline intact at step zero.
The correction is clamped to one logit before gain. It never edits the
stop token, speaker embedding, text logits or waveform. The CUDA kernel
fuses the FP32 up-projection, clamp, scale and BF16 residual add for a single
decode step. Routing folds into the down-projection when the tag changes.


## Train on authorized audio

Python 3.12, PyTorch, NumPy, soundfile. Optional: faster-whisper, FFmpeg,
a locally cached small.en checkpoint and CUDA toolkit. From this directory:

```sh
python -m unittest -v
python expressive.py features.pt head.pt --experts 2 --seed 42
nvcc -O3 -arch=sm_120 -shared -Xcompiler -fPIC residual.cu -o residual.so
```

Use a trusted local torch.save list of per-utterance dicts. Each has
hidden [T,D], logits [T,V] (semantic vocabulary only, before sampling),
target [T] zero-based token IDs, style (one of STYLES in expressive.py),
group (story ID) and split (train or validation). Do not split adjacent
lines of one story across train and validation. Keep an untouched listening
set and track reference consent and synthetic provenance. Never train on
player sessions without separate consent.

For compatible decoders, decoder_bridge.record(model, prefix, codes, group=...,
style=..., split=...) constructs a row. It expects an already loaded eval
model with caches allocated, a text-only prompt including the assistant voice
header [1+codebooks,P] and codec indices [codebooks,T] on the same device
as the prefix. Use integer tensors and the matching tokenizer. No target
audio should be embedded in the prefix. The helper shifts targets by one
step and uses causal prefill. Pass prefill=your_bound_method if the default forward_generate does not accept return_all=True.
Other backbones can export the same tensors directly.

```python
from runtime import Adapter
from decoder_bridge import attach
adapter = Adapter("head.pt", "cuda", "./residual.so")  # omit library for torch
adapter.select("suspense")
detach = attach(model, adapter, gain=0.35)
try:
    pass  # call the existing decoder here, under inference_mode()
finally:
    detach()
```

Single-request stream only. Attach before graph capture, update the same
projection buffer between requests, and destroy captured graphs before
detaching. Never reuse the adapter concurrently across voices. Use a matching
checkpoint, vocabulary and device. Use only trusted native libraries.

## Evaluation and playback

See the [one-shot listening bench](LISTENER.md) to run a balanced,
reference-matched experiment across all nine style labels. It includes
separate voice and prosody measurements, an incorrect-tag control, a
bounded pitch/pace calibration experiment and an offline listening panel.

- python score.py pairs.jsonl scores English speech using small.en on CPU
  int8 or --device cuda for FP16. Each line contains input and a relative
  audio path. Corpus WER uses lowercase ASCII words, removes apostrophes,
  and does not equate numerals, names, accents or homophones.
- python listen.py jobs.json audition.html base moe2 builds a self-contained
  randomized panel. Each folder holds 0.wav, 1.wav, etc. The JSON array has
  one object per line with request containing voice, style and input.
  Files are embedded; do not publish private auditions.
- python room.py dry.wav room.wav --channels 6 makes a 5.1 render with a
  dry center, quiet early reflections and silent LFE. Use 2 for stereo.
  These are postprocessed mono takes, not binaural recordings or a model
  trained on multichannel audio.

## First experiment: shared RTX 5090

English fiction, synthetic Qwen 3.1 Plus teacher, 123 cues (122 unique
waveforms). One 11.52-second line exceeded the codec experiment's 10-second
limit. 8,513 training and 1,934 validation semantic positions, held out by
story. The emotion labels describe intended delivery, not verified affect.
Six epochs per run, seed 42; epoch 1 minimized validation loss for all
three. No private tensors or speaker references are in this repo.

| Head | Validation NLL | Probe word errors / 71 | Warm compute RTF |
|---|---:|---:|---:|
| Frozen 8-bit decoder | 3.9273 | 0 | 0.377 |
| One block | 3.8334 | 1 | 0.383 |
| Two experts | 3.8471 | 0 | 0.407 |
| Four experts | 3.8572 | 1 | 0.380 |

NLL measures teacher-forced semantic tokens at training gain 1.
Free-running synthesis used gain 0.35, seed 41, two synthetic reference
voices and eight new prompts. WER uses small.en CPU int8. RTF is median
generation plus codec time per audio second after graph capture, seven
lines, excluding startup and model swaps. The adapted runs peaked near
5,137 MiB allocated, excluding CUDA context. Timings are not service
percentiles. The two-expert validation NLL with tags shifted by 100
positions was 3.8480; that tiny gap is not proof of emotional control.
No preference or speed win established. Next test: more balanced parallel
reads, held-out speakers, forced tag swaps and listener ratings for
naturalness, emotion recognition and text fidelity.
