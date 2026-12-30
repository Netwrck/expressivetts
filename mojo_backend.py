"""CPU-only AOT backends for the expressive residual, not the speech decoder."""

import ctypes as ct
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from expressive import STYLES, Head


def load_head(path: Path) -> Head:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    h = Head(ck["width"], ck["vocab"], ck["experts"])
    h.load_state_dict(ck["weights"])
    return h.eval()


class ExportHead(nn.Module):
    """One-hot styles keep the exported graph and gradients entirely FP32."""

    def __init__(self, head: Head):
        super().__init__()
        self.route = head.route.weight
        self.down = head.down
        self.up = head.up
        self.experts = head.route.embedding_dim

    def forward(self, x, styles):
        weights = torch.softmax(styles @ self.route, dim=1) * self.experts
        norm = torch.rsqrt((x * x).sum(1, keepdim=True).clamp_min(1e-24)) * (
            x.size(1) ** 0.5
        )
        z = self.down(x * norm).reshape(-1, self.experts, 16 // self.experts)
        return self.up((z * weights.unsqueeze(-1)).reshape(-1, 16)).clamp(-1.0, 1.0)


def export(head: Head, directory: Path, trainable: bool = False, batch: int = 1):
    import mojo_torch

    x = torch.ones(batch, head.down.in_features)
    tags = F.one_hot(torch.arange(batch) % len(STYLES), len(STYLES)).float()
    model = ExportHead(head)
    if trainable:
        return mojo_torch.export_trainable(
            model, (x, tags), directory, name="expressive_train"
        )
    return mojo_torch.export(
        model, (x, tags), directory, name="expressive_cpu", emit_shared_lib=True
    )


class MojoHead:
    """Snapshot of an FP32 head. Keep one instance per active stream."""

    @torch.no_grad()
    def __init__(self, head: Head, library: Path):
        self.net = head
        self.width = head.down.in_features
        self.vocab = head.up.out_features
        if self.width % 4 or self.vocab % 16 or self.width < 4 or self.vocab < 16:
            raise ValueError("expected width divisible by 4, vocab divisible by 16")
        self.down = head.down.weight.T.cpu().float().contiguous().clone()
        self.up = (
            head.up.weight.reshape(-1, 16, 16)
            .transpose(1, 2)
            .cpu()
            .float()
            .contiguous()
            .clone()
        )
        self.gates = (
            head.gates(torch.arange(len(STYLES), device=head.route.weight.device))
            .cpu()
            .float()
            .contiguous()
        )
        self.select("story")
        self.run = ct.CDLL(str(library.resolve())).expressive16
        self.run.argtypes = [ct.c_void_p] * 6 + [ct.c_ssize_t, ct.c_ssize_t, ct.c_float]
        self.run.restype = ct.c_int32

    def select(self, style: str):
        self.gate = self.gates[STYLES.index(style)]

    def _call(self, hidden, out, gain, add):
        if (
            hidden.numel() != self.width
            or out.numel() != self.vocab
            or not 0 <= gain <= 1
            or any(
                t.device.type != "cpu"
                or t.dtype != torch.float32
                or not t.is_contiguous()
                or t.requires_grad
                or t.is_neg()
                for t in (hidden, out)
            )
        ):
            raise ValueError(
                "expected contiguous inference-only CPU float32 buffers and gain in [0,1]"
            )
        code = self.run(
            hidden.data_ptr(),
            self.down.data_ptr(),
            self.gate.data_ptr(),
            self.up.data_ptr(),
            out.data_ptr() if add else None,
            out.data_ptr(),
            self.width,
            self.vocab,
            gain,
        )
        if code:
            raise RuntimeError(f"expressive16 failed: {code}")

    def apply(self, hidden, logits, gain: float):
        self._call(hidden, logits, gain, True)

    def __call__(self, hidden):
        result = torch.empty(self.vocab, dtype=torch.float32, device="cpu")
        self._call(hidden, result, 1.0, False)
        return result


class MojoLoss:
    """CE(base + delta, y) + 0.08 * mean(delta**2), and dL/ddelta."""

    def __init__(self, library):
        self.run = ct.CDLL(str(Path(library).resolve())).expressive_loss
        self.run.argtypes = [ct.c_void_p] * 5 + [ct.c_ssize_t, ct.c_ssize_t]
        self.run.restype = ct.c_int32

    def __call__(self, base, delta, targets):
        if (
            base.ndim != 2
            or base.shape != delta.shape
            or targets.shape != (len(base),)
            or base.dtype != np.float32
            or delta.dtype != np.float32
            or targets.dtype != np.int64
            or not all(
                a.flags.c_contiguous and a.flags.aligned for a in (base, delta, targets)
            )
        ):
            raise ValueError(
                "expected contiguous FP32 matrices and int64 target vector"
            )
        grad = np.empty_like(delta)
        loss = ct.c_float()
        status = self.run(
            base.ctypes.data,
            delta.ctypes.data,
            targets.ctypes.data,
            grad.ctypes.data,
            ct.byref(loss),
            *base.shape,
        )
        if status:
            raise ValueError(f"expressive_loss failed: {status}")
        return loss.value, grad


def train_step(
    model, loss: MojoLoss, x, tags, base, targets, lr: float = 0.002
) -> float:
    """Update a trainable mojo-torch export using a prepacked CPU batch."""
    model.zero_grad()
    delta = model.forward_train(x, tags)[0]
    value, grad = loss(base, delta, targets)
    if not np.isfinite(value):
        raise FloatingPointError("non-finite training loss")
    model.backward_custom(grad)
    model.optim_step(optimizer="adamw", lr=lr, wd=0.01, clip_norm=1.0)
    return value
