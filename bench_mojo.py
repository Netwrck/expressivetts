"""Build and check the CPU speech adapter. Use a private output directory."""

import argparse
import copy
import statistics
import subprocess
from pathlib import Path
from time import perf_counter_ns

import mojo_torch as mt
import numpy as np
import torch
import torch.nn.functional as F

from expressive import STYLES, split
from mojo_backend import ExportHead, MojoHead, MojoLoss, export, load_head, train_step
from runtime import Adapter

BATCH = 32


def build(head, root):
    root.mkdir(parents=True, mode=0o700, exist_ok=False)
    subprocess.run(
        [
            mt.find_mojo(),
            "build",
            "--num-threads=1",
            "-O3",
            "--emit",
            "shared-lib",
            str(Path(__file__).with_name("residual.mojo")),
            "-o",
            str(root / "expressive16.so"),
        ],
        check=True,
    )
    graph = export(head, root / "export")
    graph.build(shared_lib=True)
    graph.build(embed_weights=False)
    export(head, root / "training", True, BATCH).build(shared_lib=True)


def measure(cases, count):
    timings = {key: [] for key in cases}
    for r in range(8):
        for key in cases if r % 2 else reversed(cases):
            f = cases[key]
            start = perf_counter_ns()
            for i in range(count):
                f(i)
            if r:
                timings[key].append((perf_counter_ns() - start) / count / 1000)
    print("median us", {k: round(statistics.median(v), 2) for k, v in timings.items()})


@torch.inference_mode()
def inference(head, baseline, native, graph, val, root):
    x, b, _, ids = val
    tags = F.one_hot(ids, len(STYLES)).float()
    ref = head(x, ids)
    fast = torch.empty_like(ref)
    for i, style in enumerate(STYLES):
        native.select(style)
        for j in torch.where(ids == i)[0].tolist():
            fast[j] = native(x[j])
        torch.testing.assert_close(
            native(x[0]), head(x[:1], torch.tensor([i]))[0], rtol=0, atol=2e-5
        )
    generated = torch.from_numpy(
        np.concatenate(
            [graph(x[j : j + 1], tags[j : j + 1])[0].copy() for j in range(len(x))]
        )
    )
    cli = mt.run(root / "export", "expressive_cpu", (x[:1], tags[:1]))[0]
    np.testing.assert_allclose(cli, ref[:1].numpy(), atol=2e-5)
    for key, value in (("pure", fast), ("export", generated)):
        torch.testing.assert_close(value, ref, atol=2e-5, rtol=0)
        flips = ((b + 0.35 * ref).argmax(1) != (b + 0.35 * value).argmax(1)).sum()
        print(
            key,
            len(x),
            "max error",
            float((value - ref).abs().max()),
            "argmax changes",
            int(flips),
        )
    n = min(256, len(x))
    inputs = [x[i : i + 1] for i in range(n)]
    baseline.select("story")
    native.select("story")
    a, c = b[:n].clone(), b[:n].clone()
    for j in range(n):
        baseline.apply(x[j], a[j], 0.35)
        native.apply(x[j], c[j], 0.35)
    torch.testing.assert_close(a, c, atol=2e-5, rtol=0)
    # Both in-place paths reuse their own logit buffers. No style changes in the timed loop.
    rows = [(x[i], a[i], c[i]) for i in range(n)]
    story = ids.new_zeros(1)
    tag = F.one_hot(story, len(STYLES)).float()
    measure(
        {
            "torch head": lambda i: head(inputs[i], story),
            "mojo-torch head": lambda i: graph(inputs[i], tag),
            "pure head": lambda i: native(rows[i][0]),
            "torch folded apply": lambda i: baseline.apply(
                rows[i][0], rows[i][1], 0.35
            ),
            "pure apply": lambda i: native.apply(rows[i][0], rows[i][2], 0.35),
        },
        n,
    )


def training(head, model, loss, data, val):
    params = dict(ExportHead(head).named_parameters())
    for k, w in model.get_weights(as_dict=True).items():
        np.testing.assert_array_equal(w, params[k].detach().numpy())
    opt = torch.optim.AdamW(head.parameters(), lr=0.002)
    order = torch.randperm(len(data[0]), generator=torch.Generator().manual_seed(42))
    batches = []
    for idx in order[: 17 * BATCH].split(BATCH):
        if len(idx) == BATCH:
            x, b, y, ids = (t[idx] for t in data)
            batches.append(
                (
                    x,
                    b,
                    y,
                    ids,
                    F.one_hot(ids, len(STYLES)).float(),
                    b.numpy(),
                    y.numpy(),
                )
            )
    if len(batches) < 2:
        raise ValueError("need at least 64 training positions")

    def eager(i):
        x, b, y, ids, *_ = batches[i]
        opt.zero_grad(set_to_none=True)
        z = head(x, ids)
        value = F.cross_entropy(b + z, y) + 0.08 * z.square().mean()
        value.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        if i == 0:
            return value.item(), {k: p.grad.numpy() for k, p in params.items()}

    def compiled(i):
        x, _, _, _, tags, b, y = batches[i]
        return train_step(model, loss, x, tags, b, y)

    value, grads = eager(0)
    result = compiled(0)
    print("first loss", value, result)
    np.testing.assert_allclose(result, value, atol=1e-5)
    for label, got, ref, tol in [
        ("clipped gradient", model.get_grads(as_dict=True), grads, 1e-5),
        (
            "update",
            model.get_weights(as_dict=True),
            {k: p.detach().numpy() for k, p in params.items()},
            1e-4,
        ),
    ]:
        err = max(float(abs(got[k] - ref[k]).max()) for k in ref)
        print(label, "max error", err)
        for k in ref:
            np.testing.assert_allclose(got[k], ref[k], atol=tol, rtol=0)
    measure(
        {
            "torch train": lambda i: eager(i + 1),
            "mojo-torch train": lambda i: compiled(i + 1),
        },
        len(batches) - 1,
    )
    trained = copy.deepcopy(head)
    ExportHead(trained).load_state_dict(
        {k: torch.from_numpy(v) for k, v in model.get_weights(as_dict=True).items()}
    )
    x, b, y, ids = val
    with torch.no_grad():
        scores = [float(F.cross_entropy(b + net(x, ids), y)) for net in (head, trained)]
    print("validation NLL after", 1 + 8 * (len(batches) - 1), "steps", scores)
    np.testing.assert_allclose(*scores, atol=1e-3, rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("features", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    head = load_head(args.checkpoint)
    train, val = split(torch.load(args.features, weights_only=True, map_location="cpu"))
    root = args.out.resolve()
    if args.build:
        build(head, root)
    lib = root / "expressive16.so"
    with mt.SharedLibModel.from_dir(root / "export") as graph:
        inference(head, Adapter(args.checkpoint), MojoHead(head, lib), graph, val, root)
    with mt.TrainableMojoModel.from_dir(root / "training") as model:
        training(head, model, MojoLoss(lib), train, val)


if __name__ == "__main__":
    main()
