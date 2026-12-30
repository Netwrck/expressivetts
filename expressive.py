"""A small routed residual head for semantic speech decoders."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

STYLES = (
    "story",
    "happy",
    "sad",
    "panic",
    "suspense",
    "angry",
    "wry",
    "tender",
    "serious",
)


class Head(nn.Module):
    def __init__(self, width: int, vocab: int, experts: int = 4):
        super().__init__()
        if 16 % experts:
            raise ValueError("expert count must divide 16")
        self.route = nn.Embedding(len(STYLES), experts)
        self.down = nn.Linear(width, 16, bias=False)
        self.up = nn.Linear(16, vocab, bias=False)
        nn.init.zeros_(self.up.weight)

    def gates(self, style):
        probs = self.route(style).softmax(-1)
        return probs.repeat_interleave(16 // probs.size(-1), dim=-1) * probs.size(-1)

    def forward(self, x, style):
        latent = self.down(F.normalize(x, dim=-1) * x.size(-1) ** 0.5)
        return self.up(latent * self.gates(style)).clamp(-1, 1)

    def projection(self, style: str):
        i = torch.tensor(STYLES.index(style), device=self.down.weight.device)
        return self.down.weight * self.gates(i)[:, None]


def split(records: list):
    train = [x for x in records if x["split"] == "train"]
    val = [x for x in records if x["split"] == "validation"]
    if not train or not val or {x["group"] for x in train} & {x["group"] for x in val}:
        raise ValueError("need disjoint train/validation story groups")

    def batch(rows):
        return tuple(
            torch.cat([r[k] for r in rows]).float() for k in ("hidden", "logits")
        ) + (
            torch.cat([r["target"].long() for r in rows]),
            torch.cat(
                [
                    torch.full_like(
                        r["target"], STYLES.index(r["style"]), dtype=torch.long
                    )
                    for r in rows
                ]
            ),
        )

    return batch(train), batch(val)


def train(records: list, dest: Path, experts: int, seed: int):
    torch.manual_seed(seed)
    (x, b, y, s), (xv, bv, yv, sv) = split(records)
    net = Head(x.size(1), b.size(1), experts)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    base = F.cross_entropy(bv, yv).item()
    print(
        json.dumps(
            {
                "seed": seed,
                "experts": experts,
                "train": len(y),
                "validation": len(yv),
                "baseline": base,
            }
        )
    )
    best = float("inf")
    for epoch in range(6):
        for idx in torch.randperm(len(y)).split(128):
            delta = net(x[idx], s[idx])
            loss = (
                F.cross_entropy(b[idx] + delta, y[idx]) + 0.08 * delta.square().mean()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        with torch.no_grad():
            score = F.cross_entropy(bv + net(xv, sv), yv).item()
            wrong = F.cross_entropy(bv + net(xv, sv.roll(100)), yv).item()
        print(json.dumps({"epoch": epoch + 1, "nll": score, "shifted": wrong}))
        if score < best:
            best = score
            torch.save(
                {
                    "weights": net.state_dict(),
                    "experts": experts,
                    "width": x.size(1),
                    "vocab": b.size(1),
                    "baseline": base,
                    "nll": score,
                },
                dest,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("features", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--experts", type=int, choices=(1, 2, 4), default=4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    torch.set_num_threads(2)
    train(
        torch.load(args.features, weights_only=True, map_location="cpu"),
        args.output,
        args.experts,
        args.seed,
    )
