# Single-token GPU attention

Experimental, off by default. Mojo replaces grouped-query attention in
the semantic and codebook decoder blocks. PyTorch still runs the model,
projection layers, cache updates, sampling and waveform decoder. No model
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

## Results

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
