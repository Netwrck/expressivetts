"""sm_120a single-token paths for compatible packed decoder projections."""

from contextlib import contextmanager
from pathlib import Path

import torch

from mojo_decode import Decode, patch_decode


class ProjectedDecode(Decode):
    def __init__(self, directory: Path):
        super().__init__(directory)
        self.gemv = {w: self.load(directory, f"w{w}", 5) for w in (4, 8)}
        self.rms = self.load(directory, "rms", 3)
        self.rotation = self.load(directory, "rotate", 6)

    def _stream(self, *tensors):
        if (
            torch.cuda.current_device() != self.device.index
            or torch.is_grad_enabled()
            or any(
                t.device != self.device or not t.is_contiguous() or t.is_neg()
                for t in tensors
            )
        ):
            raise ValueError(
                "expected contiguous inference tensors on the original GPU"
            )
        stream = torch.cuda.current_stream()
        for t in tensors:
            t.record_stream(stream)
        return stream

    def project(self, x, w, scale, width=4):
        rows, cols = w.shape
        if (
            x.ndim == 0
            or width not in (4, 8)
            or not 0 < rows <= 2**24
            or rows % 4
            or not 0 < cols <= 2**20
            or cols % 512
            or x.shape[-1] != cols
            or x.numel() != cols
            or scale.shape != (rows,)
            or scale.dtype != torch.float32
            or w.dtype != torch.int8
            or x.dtype != torch.bfloat16
            or w.data_ptr() % width
            or x.data_ptr() % (width * 2)
        ):
            raise ValueError("invalid W8A16 shape, dtype or alignment")
        stream = self._stream(x, w, scale)
        dst = x.new_empty((*x.shape[:-1], rows))
        self.launch(
            self.gemv[width],
            stream,
            rows // 4,
            1,
            128,
            w.data_ptr(),
            scale.data_ptr(),
            x.data_ptr(),
            dst.data_ptr(),
            cols,
        )
        return dst

    def normalize(self, x, weight):
        if (
            x.numel() != 2560
            or x.shape[-1] != 2560
            or weight.shape != (2560,)
            or any(t.dtype != torch.bfloat16 or t.data_ptr() % 8 for t in (x, weight))
        ):
            raise ValueError("expected BF16 width 2560")
        stream = self._stream(x, weight)
        dst = torch.empty_like(x)
        self.launch(
            self.rms, stream, 1, 1, 128, x.data_ptr(), weight.data_ptr(), dst.data_ptr()
        )
        return dst

    def rotate_qk(self, packed, freqs, mod):
        norm = mod.attention_qk_norm
        if norm:
            if any(
                layer.eps != 1e-6 or layer.weight.shape != (128,)
                for layer in (mod.q_norm, mod.k_norm)
            ):
                raise ValueError("expected 128-wide RMSNorm with eps 1e-6")
            qw, kw = mod.q_norm.weight, mod.k_norm.weight
        else:
            qw = kw = packed
        tensors = (packed, freqs, qw, kw)
        if (
            packed.shape != (1, 1, 6144)
            or freqs.numel() != 128
            or any(t.dtype != torch.bfloat16 or t.data_ptr() % 8 for t in tensors)
        ):
            raise ValueError("invalid packed BF16 QKV, RoPE or norm weights")
        stream = self._stream(*tensors)
        dst = packed.new_empty((1, 40, 1, 128))
        self.launch(
            self.rotation,
            stream,
            40,
            1,
            32,
            packed.data_ptr(),
            freqs.data_ptr(),
            qw.data_ptr(),
            kw.data_ptr(),
            dst.data_ptr(),
            int(norm),
        )
        return dst[:, :32], dst[:, 32:], packed[..., 5120:].view(1, 8, 1, 128)

    @contextmanager
    def activate(self, model, packed_type):
        """Use all four kernels for compatible single-token decoder blocks."""
        layers = [*model.layers, *model.fast_layers]
        with (
            patch_decode(layers, self, None, fused_qk=self.rotate_qk),
            patch_norms(layers, self),
            patch_projections(model, self, packed_type) as count,
        ):
            yield count


@contextmanager
def patch_projections(model, engine, packed_type, *, width=4):
    """Patch only explicitly identified W8 modules. Preserve multi-token prefill."""
    saved = []

    def wrap(mod, original):
        def forward(x):
            if torch.is_grad_enabled() or mod.training or x.numel() != mod.q.shape[1]:
                return original(x)
            return engine.project(x, mod.q, mod.scale, width)

        return forward

    try:
        for mod in model.modules():
            if isinstance(mod, packed_type):
                saved.append((mod, mod.__dict__.get("forward")))
                mod.forward = wrap(mod, mod.forward)
        if not saved:
            raise ValueError("no packed W8 modules")
        yield len(saved)
    finally:
        for mod, old in reversed(saved):
            if old is None:
                del mod.forward
            else:
                mod.forward = old


@contextmanager
def patch_norms(layers, engine):
    """Custom decoder norms round normalized values to BF16 before scaling."""
    saved = []

    def wrap(mod, original):
        def forward(x):
            if torch.is_grad_enabled() or mod.training or x.numel() != 2560:
                return original(x)
            return engine.normalize(x, mod.weight)

        return forward

    try:
        for layer in layers:
            for mod in (layer.attention_norm, layer.ffn_norm):
                if mod.eps != 1e-6 or mod.weight.shape != (2560,):
                    raise ValueError("unexpected decoder RMSNorm")
                saved.append((mod, mod.__dict__.get("forward")))
                mod.forward = wrap(mod, mod.forward)
        yield
    finally:
        for mod, old in reversed(saved):
            if old is None:
                del mod.forward
            else:
                mod.forward = old
