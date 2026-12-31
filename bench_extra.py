"""Validate before enabling. Requires an admitted sm_120a GPU."""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from bench_projection import compare
from mojo_extra import ExtraDecode


def cache(engine, n, dtype):
    def rand(length):
        return torch.randn(1, 8, length, 128, device="cuda", dtype=torch.bfloat16)

    k, v = rand(1), rand(1)
    a, b = rand(n), rand(n)
    c, d = a.clone(), b.clone()
    pos = torch.tensor([0], device="cuda", dtype=dtype)

    def base():
        a[:, :, pos] = k
        b[:, :, pos] = v
        return a, b

    def fused():
        return engine.append(c, d, pos, k, v)

    for p in (0, n // 2, n - 1):
        pos.fill_(p)
        base()
        fused()
        assert torch.equal(a, c) and torch.equal(b, d)
    print("append", n, compare([base, fused]))


def draws(engine):
    def rand():
        return torch.rand(30, device="cuda", dtype=torch.bfloat16)

    p, noise = rand(), rand()
    ids = torch.randperm(4096, device="cuda")[:30]

    def base():
        i = torch.argmax(p / (-torch.log(noise)), keepdim=True)
        return ids.gather(0, i).int()

    def fused():
        return engine.draw(p, ids, noise)

    references = []
    results = []
    for i in range(1024):
        p.copy_(rand().softmax(-1))
        noise.copy_(rand())
        if i == 0:
            noise.zero_()
        if i == 1:
            p.fill_(0.5)
            noise.fill_(0.5)
        references.append(base())
        results.append(fused())
    torch.testing.assert_close(
        torch.cat(results), torch.cat(references), atol=0, rtol=0
    )
    print("draw", compare([base, fused]))


@torch.inference_mode()
def run(directory):
    torch.manual_seed(612)
    engine = ExtraDecode(directory)
    cache(engine, 10, torch.int64)
    cache(engine, 672, torch.int32)
    draws(engine)
    a, b = torch.randn(2, 9728, dtype=torch.bfloat16, device="cuda")

    def gate():
        return F.silu(a) * b

    def fused():
        return engine.gate(a, b)

    torch.testing.assert_close(gate(), fused(), atol=0, rtol=0)
    print("gate", compare([gate, fused]))
    x = torch.randn(1, 64, 32769, device="cuda")
    alpha = torch.rand(1, 64, 1, device="cuda") * 3 + 0.1
    inv = (alpha + 1e-9).reciprocal()

    def snake():
        return x + (alpha + 1e-9).reciprocal() * torch.sin(alpha * x).square()

    def fast():
        return engine.snake(x, alpha, inv)

    err = (snake() - fast()).abs().max().item()
    print("snake", compare([snake, fast]), "abs", err)
    torch.testing.assert_close(snake(), fast(), atol=2e-6, rtol=1e-6)


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        run(Path(sys.argv[1]))
