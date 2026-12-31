# Single-token GPU decoding

Experimental, off by default. Choose attention alone or also run the
packed linear layers, rotary embeddings and decoder block norms in Mojo.
The optional [second round](#second-round) also accelerates cache updates,
feed-forward gating, the sampling draw and waveform activations. PyTorch
still runs the model, top-k filtering, RNG and convolutions. No model
weights or generated binaries are included.

## Build and verify

Tested with Mojo 1.2.0.dev2026092905, matching MAX GPU packages, Linux,
PyTorch and an RTX 5090. Use a fresh trusted directory. Build without a GPU;
run the benchmark only on an admitted GPU. It loads the emitted PTX through
the CUDA driver and uses PyTorch's current stream.

```sh
export BUILD=$(mktemp -d)
CUDA_VISIBLE_DEVICES='' mojo build -j1 --target-accelerator sm_120 \
  --emit asm decode.mojo -o "$BUILD/decode.s"
python bench_decode.py "$BUILD"
CUDA_VISIBLE_DEVICES='' mojo build -j1 --target-accelerator sm_120 \
  --emit asm projection.mojo -o "$BUILD/projection.s"
python bench_projection.py "$BUILD"
```

For a compatible model, install the patch **before** capturing a new graph.
Use an exclusive worker. Don't reuse graphs captured under another backend:
restoring the Python methods does not rewrite an existing graph.

```python
import os
from pathlib import Path
import torch
from mojo_decode import Decode, patch_decode

engine = Decode(Path(os.environ["BUILD"]))
layers = [*model.layers, *model.fast_layers]
with torch.inference_mode(), patch_decode(layers, engine, apply_rotary_emb):
    # Call the decoder with its usual token, position and KV cache.
    result = model.forward_generate(token, position)
```

Supply the model's own rotary function and an eval-mode decoder with
packed QKV, optional Q/K norm and head-major cache. Single-stream BF16
only: query [1,32,1,128], K/V [1,8,N,128], contiguous boolean keep mask
[1,1,1,N], 1 <= N <= 2048. Multi-token prefill uses the original method.
Use the same CUDA device throughout. Keep the engine alive for graph replay.

## Full decoder path

Instead of the attention-only example, use the following with a compatible
packed model. Supply the actual class of its bias-free quantized linear
layers, not a general base class. Each layer must expose contiguous
`q` (INT8 rows by columns, rows divisible by 4, columns by 512) and
`scale` (FP32 per row). Block RMSNorm is width 2560 with BF16 rounding
before the gain. Q/K RMSNorm, where enabled, is width 128. Both require
epsilon 1e-6 and BF16 weights. RoPE uses 64 interleaved BF16 cosine/sine
pairs. Enter once per generation, not once per token.

```python
from mojo_projection import ProjectedDecode

engine = ProjectedDecode(Path(os.environ["BUILD"]))
with torch.inference_mode(), engine.activate(model.eval(), PackedLinear) as count:
    print("packed projections:", count)
    result = model.forward_generate(token, position)
```

### RTX 5090 results, cumulative

Five graph captures on one loaded decoder. Median CUDA time for a fixed
single-token step including sampling and the codebook loop, ten rotating
rounds of five replays. No loading, capture, prefill or waveform decoding.

| Enabled | ms/step |
| --- | ---: |
| Original decoder with custom CUDA W8 | 13.419 |
| + Mojo attention | 11.548 |
| + fused Q/K normalization and rotation | 9.515 |
| + block RMSNorm | 8.666 |
| + 201 Mojo W8 projections | 8.612 |

In 32 matched-input, paired-RNG steps, switching attention changed one
semantic token and many later codes. Adding Q/K fusion changed one late
code, then block normalization changed two. Switching just the projections
changed none. These are adjacent comparisons, not guarantees of parity.

**Speech check.** Six matched English prompts, two voices, five styles,
seed 613, two experts, gain 0.35 and FP32 waveform decoding. After the
first pair (graph capture), the original path took 5.84 s of generation
plus waveform decoding for 15.46 s of audio. The full Mojo path took
4.06 s for 15.60 s. That's a compute real-time factor of 0.378 vs 0.260,
excluding model/codec loading and reference encoding. Peak allocated
memory with both graphs resident was 5,137 MiB.

CPU small.en (INT8, beam 3) transcribed 0/59 words incorrectly on
the original path and 1/59 on Mojo ("ruin" for "ruined"). This tiny
test cannot distinguish ASR error from a pronunciation change. Do not
assume equivalent fidelity or enable this by default.

The first 4-wide projection loop was slower than custom CUDA (13.99 vs
7.74 us for 2560 x 9728). Unrolling 512 columns at a time reduced that
to 7.61 us. The default four-value accumulation matched the CUDA reference
exactly on five random shape tests; eight values changed two outputs and
did not save enough time to justify the difference. The standalone
projection benchmark checks against FP32 PyTorch. For a native comparison
pass a callable `native(x, w, scale)` to `bench_projection.run` on a
non-default CUDA stream.

## Second round

[Listen to 12 matched pairs](https://netwrckstatic.netwrck.com/static/expressivetts/5090-round2/index.html).
Add to the two builds above. Keep the engine alive during replay.

```sh
CUDA_VISIBLE_DEVICES='' mojo build -j1 --target-accelerator sm_120 \
  --fp-mode contract=off --emit asm extra.mojo -o "$BUILD/extra.s"
python bench_extra.py "$BUILD"
```

```python
from mojo_extra import ExtraDecode

with torch.inference_mode():
    engine = ExtraDecode(Path(os.environ["BUILD"]))
    step = engine.sampler(decode_one_token)
    with engine.activate(model.eval(), PackedLinear), engine.blocks(model):
        # Capture a fresh graph here, including the codebook loop.
        token = step(**step_inputs)
    # Optional: only for a compatible FP32 waveform decoder.
    with engine.waveform(codec.decoder, Snake1d):
        audio = codec.from_indices(codes)
```

Wrap the entire generation, including the first eager codebook step.
The sampler expects a Python function calling global `sample` and
`logits_to_probs` functions. It binds a private copy, keeps the original
top-k and nucleus filtering and draws the same shape of PyTorch uniforms.
Only the final BF16 exponential race and token lookup are fused (k <= 32).
The cache expects a valid zero-based device position (INT32 or INT64);
out-of-bounds stores are suppressed, not a supported decoding mode.
Feed-forward layers must use a 9728-wide SiLU gate and two input projections.
The waveform path requires contiguous single-clip FP32 activations and fixed
per-channel gains. It is approximate and separately optional.

On the same loaded RTX 5090 model, medians across eight rotating rounds of
five fixed-input CUDA graph replays:

| Cumulative change | ms/step |
| --- | ---: |
| Previous full Mojo path | 8.660 |
| + fused KV writes | 8.218 |
| + SiLU lookup and multiply | 8.148 |
| + sampling draw | 8.061 |

The four paths agreed on all 32 matched steps, including codebook tokens.
The draw test matched 1,024 cases including ties. This is not parity with
the original decoder. The FP32 Snake kernel took 4.89 vs 22.93 us on
one synthetic tensor, but a whole 64-frame waveform decode measured
33.85 vs 34.09 ms (six warm pairs; 117 dB signal-to-error ratio). No
meaningful whole-codec speedup established.

**Worker check.** Two synthetic voices, nine styles, same 12 prompts
per backend, two experts, gain 0.35, FP32 audio, seeds 613 then 917
for six prompts each. Separate batches on a shared host, excluding the
first clip per backend for warm timing. Generation plus waveform decoding
took 13.04 s for 33.81 s of original audio and 8.27 s for 32.88 s with
all kernels enabled (compute RTF 0.386 vs 0.251). Excludes loading and
reference processing. Peak PyTorch allocation was about 5,137 MiB each.
CPU small.en INT8 beam 3 returned 0/117 word errors for the original
and 1/117 for Mojo: "ruined" transcribed as "ruin" on line 4. The first
six original WAVs matched the previous round byte-for-byte; their ASR
results were reused. These are small clarity checks, not listening scores.

## Attention-only results

A warp handles 16 positions without expanding K/V across query heads.
For longer caches a second kernel combines partial softmax results using
their local maxima and denominators. Empty tiles contribute zero. Mask
values are read on device so captured graphs can advance the prefix.

Median CUDA graph replay time per call in microseconds, seven alternating
rounds, random BF16 inputs, full mask. Tested empty, single, half and full
prefixes against FP32 attention (atol 0.004, rtol 0.012).

| Positions | PyTorch repeat + SDPA | PyTorch grouped SDPA | Mojo |
| ---: | ---: | ---: | ---: |
| 10 | 18.67 | 16.35 | 5.06 |
| 16 | 17.06 | 14.59 | 6.60 |
| 128 | 20.60 | 16.65 | 7.89 |
| 672 | 65.74 | 56.15 | 11.13 |

These are attention timings, not speech throughput. On one private
two-expert adapter run with an 8-bit decoder, replaying a fixed input
through the full token step (including sampling and the codebook loop)
took 13.38 ms unmodified vs 11.49 ms patched. Median of eight groups of
six replays, excluding capture, prefill and audio decoding.

**Not bit-exact.** With paired random state and matching input tokens,
3 of 24 sampled semantic tokens changed, with larger differences in later
codebooks. Keep the original path for seed reproducibility.

In a separate paired render, both paths transcribed with zero errors
on 27 words each (small.en, CPU INT8, beam 3). Three short prompts:
story, sad and panic, two synthetic voices, seed 613, gain 0.35, FP32
waveform decoding. With both graphs resident the allocator peaked at
5,137 MiB allocated, 5,576 MiB reserved. This small check tests clarity,
not voice identity, expressiveness or listener preference.
