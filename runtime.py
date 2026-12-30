"""Opt-in rank-16 decoder patch for a batch of one, one step at a time."""

import ctypes as ct
from pathlib import Path

import torch
from torch.nn import functional as F

from expressive import Head


class Adapter:
    def __init__(self, path: Path, device: str = "cpu", library: str | None = None):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        self.net = Head(ck["width"], ck["vocab"], ck["experts"])
        self.net.load_state_dict(ck["weights"])
        self.net.eval().requires_grad_(False).to(device)
        self.proj = torch.zeros_like(self.net.down.weight)
        self.kernel = None
        if library:
            self.kernel = ct.CDLL(library).apply16
            self.kernel.argtypes = [ct.c_void_p] * 3 + [
                ct.c_float,
                ct.c_int,
                ct.c_void_p,
            ]
            self.kernel.restype = ct.c_int

    def select(self, style: str):
        self.proj.copy_(self.net.projection(style))

    def apply(self, hidden, logits, gain: float):
        up = self.net.up.weight
        if (
            hidden.numel() != self.proj.size(1)
            or logits.numel() != up.size(0)
            or not logits.is_contiguous()
            or up.device != logits.device
            or not 0 <= gain <= 1
        ):
            raise ValueError("invalid one-step buffers or gain")
        x = F.normalize(hidden.float().reshape(-1), dim=0) * hidden.numel() ** 0.5
        z = F.linear(x, self.proj)
        if self.kernel:
            if (
                not logits.is_cuda
                or logits.dtype != torch.bfloat16
                or z.dtype != torch.float32
            ):
                raise TypeError("CUDA BF16 logits and FP32 projection required")
            if self.kernel(
                logits.data_ptr(),
                z.data_ptr(),
                up.data_ptr(),
                gain,
                up.size(0),
                torch.cuda.current_stream(logits.device).cuda_stream,
            ):
                raise RuntimeError("apply16 failed")
        else:
            logits.copy_(
                logits.float() + gain * F.linear(z, up).clamp(-1, 1).reshape_as(logits)
            )
