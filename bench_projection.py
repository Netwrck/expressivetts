"""Admitted RTX 5090 only. Optionally pass a matching native W8 reference callable."""

import sys
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch

from bench_decode import graph, measure
from mojo_projection import ProjectedDecode


def compare(functions):
    graphs = [graph(fn) for fn in functions]
    times = [[] for _ in graphs]
    for i in range(5):
        for j in range(len(graphs)):
            index = (j + i) % len(graphs)
            times[index].append(measure(graphs[index][0]))
    return [round(median(t), 3) for t in times]


def gemv(engine, rows, cols, native):
    x = torch.randn(1, 1, cols, device="cuda", dtype=torch.bfloat16)
    w = torch.randint(-127, 128, (rows, cols), device="cuda", dtype=torch.int8)
    scale = torch.rand(rows, device="cuda") / cols**0.5 / 127

    def narrow():
        return engine.project(x, w, scale)

    def wide():
        return engine.project(x, w, scale, 8)

    ref = (torch.nn.functional.linear(x.float(), w.float()) * scale).bfloat16()
    funcs = [narrow, wide]
    if native is not None:

        def baseline():
            return native(x, w, scale)

        funcs.insert(0, baseline)
        ref = baseline()
        torch.testing.assert_close(narrow(), ref, atol=0, rtol=0)
    for fn in (narrow, wide):
        torch.testing.assert_close(fn(), ref, atol=0.0001, rtol=0.009)
    print(
        rows, cols, "us", compare(funcs), "wide differences", int((wide() != ref).sum())
    )


def rotation(engine, norm):
    packed = torch.randn(1, 1, 6144, device="cuda", dtype=torch.bfloat16)
    freqs = torch.randn(64, device="cuda")
    f = torch.stack((freqs.cos(), freqs.sin()), -1).bfloat16()

    def rms():
        layer = torch.nn.RMSNorm(128, eps=1e-6, device="cuda", dtype=torch.bfloat16)
        layer.weight.uniform_(0.5, 1.5)
        return layer

    mod = SimpleNamespace(attention_qk_norm=norm, q_norm=rms(), k_norm=rms())

    def rotate(t):
        a, b = t.float().reshape(1, -1, 1, 64, 2).unbind(-1)
        c, s = f.unbind(-1)
        return torch.stack((a * c - b * s, a * s + b * c), -1).flatten(-2).bfloat16()

    def base():
        q, k, _ = packed.view(1, 48, 1, 128).split((32, 8, 8), 1)
        if norm:
            q, k = mod.q_norm(q), mod.k_norm(k)
        return rotate(q), rotate(k)

    def fused():
        return engine.rotate_qk(packed, f, mod)[:2]

    ref = torch.cat(base(), 1)
    got = torch.cat(fused(), 1)
    print(
        "norm",
        norm,
        "us base/mojo",
        compare([base, fused]),
        "max",
        float((got - ref).abs().max()),
        "diff",
        int((ref != got).sum()),
    )
    torch.testing.assert_close(got, ref, atol=0.02, rtol=0.01)


@torch.inference_mode()
def run(directory, native=None):
    torch.manual_seed(491)
    engine = ProjectedDecode(directory)
    for dims in [(6144, 2560), (2560, 4096), (9728, 2560), (2560, 9728), (4096, 2560)]:
        gemv(engine, *dims, native)
    x = torch.randn(1, 1, 2560, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(2560, device="cuda", dtype=torch.bfloat16)

    def base():
        t = x.float()
        return (t * torch.rsqrt((t * t).mean(-1, keepdim=True) + 1e-6)).bfloat16() * w

    def fused():
        return engine.normalize(x, w)

    torch.testing.assert_close(base(), fused(), rtol=0.01, atol=0.0001)
    print("rms us", compare([base, fused]), "diff", int((base() != fused()).sum()))
    for norm in (False, True):
        rotation(engine, norm)


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        run(Path(sys.argv[1]))
