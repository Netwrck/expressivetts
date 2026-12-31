# ExpressiveTTS with Mojo

For decoder attention on the RTX 5090 see [GPU inference](GPU.md).

## CPU adapter

Two optional paths run the **rank-16 style adapter**, not the speech decoder.
Use the handwritten kernel for single-token inference. Use the mojo-torch
export for a standalone executable or to train all three parameter tensors.
Neither path moves decoder states off a GPU.

## Run

Tested on Linux with Mojo 1.2.0.dev2026092605 and mojo-torch at
`fdeecf3`. Use an activated Mojo environment, PyTorch and NumPy. Put
the mojo-torch checkout on PYTHONPATH. Supply a [trained checkpoint
and feature file](TRAINING.md). Use a new private directory outside
the repository: generated projects contain model weights.

```sh
export PYTHONPATH="/path/to/mojo-torch:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python bench_mojo.py head.pt features.pt --out /private/run --build
EXPRESSIVE_MOJO_LIB=/private/run/expressive16.so python -m unittest test_mojo
```

Omit `--build` to repeat with the same checkpoint. Only reuse a trusted
directory: the harness loads native code. The standalone binary takes
a mojo-torch input file with FP32 hidden state [1, width] and one-hot
style [1, 9] in `expressive.STYLES` order. No Python runtime is needed
for this command, but the binary still links to Mojo runtime libraries:

```sh
cd /private/run/export
./expressive_cpu weights.bin example_inputs.bin output.bin
```

For the faster in-process path, build just the kernel with
`mojo build --num-threads=1 -O3 --emit shared-lib residual.mojo -o expressive16.so`.
The wrapper snapshots weights once. Recreate it after training and keep
one instance per stream. The buffers must be contiguous CPU FP32, with
width divisible by 4 and vocabulary divisible by 16.

```python
from pathlib import Path
from mojo_backend import MojoHead, load_head

adapter = MojoHead(load_head(Path("head.pt")), Path("expressive16.so"))
adapter.select("tender")
adapter.apply(hidden, semantic_logits, 0.35)  # one token, in place
```

## What the benchmark measures

Single CPU thread, FP32, Xeon E5-2697 v4, width 2560, vocabulary 4096,
two experts. Median of seven rounds after one warmup, alternating order.
Includes Python calls, excludes compilation, packing and data loading.
Inference uses 256 preloaded rows with a fixed story style. Compare
head-only calls separately from adding a correction to existing logits.

| Operation | PyTorch | mojo-torch | Handwritten Mojo |
| --- | ---: | ---: | ---: |
| Head only | 270.28 us | 126.27 us | 55.46 us |
| In-place correction vs folded PyTorch | 201.45 us | — | 45.57 us |
| Training step including optimizer | 9.72 ms | 3.00 ms | — |

On 1,934 validation positions, max absolute correction error was
4.12e-6 or less for both paths. Neither changed the top semantic token
at gain 0.35. This does not imply identical stochastic sampling.

Training uses 32 preloaded positions per step (not the regular trainer's
128), with styles already encoded. Both paths include forward, regularized
cross-entropy, backward, norm clipping and AdamW. The Mojo path uses
`expressive_loss` for the loss and its derivative and mojo-torch for the
graph and optimizer. The benchmark repeats 16 batches and discards both
models. This checks numerical agreement, not learning quality or speech
fidelity. First-step max differences were 5.52e-7 for clipped gradients
and 2.41e-5 for updated weights. After 129 steps, validation NLL was
3.937352 for PyTorch and 3.937351 for mojo-torch.
