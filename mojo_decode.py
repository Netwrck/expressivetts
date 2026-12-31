"""Opt-in single-token decoder attention on sm_120a. Load only trusted PTX."""

import ctypes as ct
import re
from contextlib import contextmanager
from pathlib import Path

import torch


def check(status):
    if status:
        raise RuntimeError(f"CUDA driver error {status}")


class Decode:
    def __init__(self, directory: Path):
        self.device = torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.get_device_capability() != (12, 0):
            raise ValueError("requires sm_120a")
        torch.empty(1, device=self.device)
        self.driver = ct.CDLL("libcuda.so.1")
        self.modules = []
        self.tile = self.load(directory, "tile", 7)
        self.merge = self.load(directory, "merge", 3)

    def load(self, directory, name, arity):
        (path,) = directory.glob(f"*voice_{name}_*.ptx")
        code = path.read_bytes()
        (entry,) = re.findall(rb"\.visible\s+\.entry\s+(\w+)\(", code)
        if b".target sm_120a" not in code or code.count(b".param .u64") != arity:
            raise ValueError("unexpected PTX signature")
        module, fn = ct.c_void_p(), ct.c_void_p()
        check(self.driver.cuModuleLoadData(ct.byref(module), ct.c_char_p(code)))
        self.modules.append(module)
        check(self.driver.cuModuleGetFunction(ct.byref(fn), module, ct.c_char_p(entry)))
        return fn

    def launch(self, fn, stream, gx, gy, threads, *values):
        args = (ct.c_uint64 * len(values))(*values)
        params = (ct.c_void_p * len(values))(
            *(ct.addressof(args) + 8 * i for i in range(len(values)))
        )
        check(
            self.driver.cuLaunchKernel(
                fn,
                gx,
                gy,
                1,
                threads,
                1,
                1,
                0,
                ct.c_void_p(stream.cuda_stream),
                params,
                None,
            )
        )

    def __call__(self, q, k, v, mask):
        n = k.size(2)
        if (
            not 1 <= n <= 2048
            or q.shape != (1, 32, 1, 128)
            or k.shape != (1, 8, n, 128)
            or v.shape != k.shape
            or mask.shape != (1, 1, 1, n)
            or mask.dtype != torch.bool
            or any(t.dtype != torch.bfloat16 or t.requires_grad for t in (q, k, v))
            or any(
                t.device != self.device or not t.is_contiguous()
                for t in (q, k, v, mask)
            )
            or torch.cuda.current_device() != self.device.index
        ):
            raise ValueError(
                "expected single-token CUDA BF16 GQA and contiguous boolean mask"
            )
        stream = torch.cuda.current_stream()
        for t in (q, k, v, mask):
            t.record_stream(stream)
        dst = torch.empty_like(q)
        tiles = (n + 15) // 16
        scratch = (
            torch.empty((32, tiles, 132), device=self.device, dtype=torch.float32)
            if tiles > 1
            else None
        )
        ptr = scratch.data_ptr() if scratch is not None else 0
        self.launch(
            self.tile,
            stream,
            tiles,
            32,
            32,
            q.data_ptr(),
            k.data_ptr(),
            v.data_ptr(),
            mask.data_ptr(),
            ptr,
            dst.data_ptr(),
            n,
        )
        if tiles > 1:
            self.launch(self.merge, stream, 32, 1, 128, ptr, dst.data_ptr(), tiles)
        return dst


@contextmanager
def patch_decode(layers, attention, rotate, *, fused_qk=None):
    """Exclusive inference only. Pass compatible decoder blocks and the model's RoPE."""
    saved = []

    def wrap(mod, original):
        def forward(x, freqs_cis, mask, input_pos=None):
            if (
                x.shape[:2] != (1, 1)
                or mod.training
                or torch.is_grad_enabled()
                or mod.kv_cache is None
                or input_pos is None
                or mask is None
            ):
                return original(x, freqs_cis, mask, input_pos)
            packed = mod.wqkv(x)
            if fused_qk is not None:
                q, k, v = fused_qk(packed, freqs_cis, mod)
            else:
                q, k, v = (
                    t.view(1, 1, -1, 128) for t in packed.split((4096, 1024, 1024), -1)
                )
                if mod.attention_qk_norm:
                    q, k = mod.q_norm(q), mod.k_norm(k)
                q = rotate(q, freqs_cis).transpose(1, 2)
                k = rotate(k, freqs_cis).transpose(1, 2)
                v = v.transpose(1, 2)
            k, v = mod.kv_cache.update(input_pos, k, v)
            return mod.wo(attention(q, k, v, mask).view(1, 1, 4096))

        return forward

    try:
        for layer in layers:
            mod = layer.attention
            if (mod.n_head, mod.n_local_heads, mod.head_dim) != (32, 8, 128):
                raise ValueError("incompatible decoder")
            saved.append((mod, mod.__dict__.get("forward")))
            mod.forward = wrap(mod, mod.forward)
        yield
    finally:
        for mod, old in reversed(saved):
            if old is None:
                del mod.forward
            else:
                mod.forward = old
