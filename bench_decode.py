"""Run under GPU admission. Single-token attention, not model throughput."""

import sys
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F

from mojo_decode import Decode


def graph(fn):
    for _ in range(4):
        fn()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        for _ in range(16):
            y = fn()
    return g, y


def measure(g):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(20):
        g.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) * 1000 / 320


@torch.inference_mode()
def run(directory):
    torch.manual_seed(419)
    engine = Decode(directory)
    for n in (1, 10, 16, 17, 128, 672):
        compare(engine, n)


def compare(engine, n):
    def rand(heads, length):
        return torch.randn(1, heads, length, 128, device="cuda", dtype=torch.bfloat16)

    q, k, v = rand(32, 1), rand(8, n), rand(8, n)
    mask = torch.ones((1, 1, 1, n), device="cuda", dtype=torch.bool)

    def repeat():
        return F.scaled_dot_product_attention(
            q, k.repeat_interleave(4, 1), v.repeat_interleave(4, 1), attn_mask=mask
        )

    def grouped():
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)

    def mojo():
        return engine(q, k, v, mask)

    graphs = [graph(fn) for fn in (repeat, grouped, mojo)]
    worst = 0.0
    for valid in (0, 1, n // 2, n):
        mask.copy_(torch.arange(n, device="cuda") < valid)
        ref = F.scaled_dot_product_attention(
            q.float(),
            k.float().repeat_interleave(4, 1),
            v.float().repeat_interleave(4, 1),
            attn_mask=mask,
        )
        for g, y in graphs:
            g.replay()
            torch.testing.assert_close(y.float(), ref, atol=0.004, rtol=0.012)
        worst = max(worst, float((graphs[-1][1].float() - ref).abs().max()))
    samples = [[] for _ in graphs]
    for i in range(7):
        for j in range(3):
            idx = (i + j) % 3
            samples[idx].append(measure(graphs[idx][0]))
    print(
        n,
        "max_abs",
        round(worst, 6),
        "us repeat/grouped/mojo",
        *[round(median(s), 3) for s in samples],
    )


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        run(Path(sys.argv[1]))
