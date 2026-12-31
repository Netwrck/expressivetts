"""Extra capture-safe decode kernels. Optional FP32 waveform experiment."""

from contextlib import ExitStack, contextmanager
from types import FunctionType

import torch
import torch.nn.functional as F

from mojo_projection import ProjectedDecode


@contextmanager
def override(obj, name, fn):
    owned = name in vars(obj)
    old = getattr(obj, name)
    setattr(obj, name, fn)
    try:
        yield
    finally:
        if owned:
            setattr(obj, name, old)
        else:
            delattr(obj, name)


class ExtraDecode(ProjectedDecode):
    def __init__(self, directory):
        super().__init__(directory)
        self.append_kernel = self.load(directory, "append", 7)
        self.gate_kernel = self.load(directory, "gate", 4)
        self.draw_kernel = self.load(directory, "draw", 6)
        self.snake_kernel = self.load(directory, "snake", 5)
        bits = (
            torch.arange(65536, device=self.device, dtype=torch.int32)
            .short()
            .view(torch.bfloat16)
        )
        self.silu = F.silu(bits)
        self.neglog = -torch.log(bits)

    def append(self, keys, values, pos, k, v):
        n = keys.size(2)
        if (
            keys.shape != (1, 8, n, 128)
            or values.shape != keys.shape
            or not 1 <= n <= 2048
            or k.shape != (1, 8, 1, 128)
            or k.shape != v.shape
            or pos.numel() != 1
            or pos.dtype not in (torch.int32, torch.int64)
            or any(
                t.dtype != torch.bfloat16 or t.data_ptr() % 8
                for t in (keys, values, k, v)
            )
        ):
            raise ValueError("bad single-position cache buffers")
        stream = self._stream(keys, values, pos, k, v)
        self.launch(
            self.append_kernel,
            stream,
            8,
            1,
            32,
            k.data_ptr(),
            v.data_ptr(),
            keys.data_ptr(),
            values.data_ptr(),
            pos.data_ptr(),
            n,
            int(pos.dtype == torch.int64),
        )
        torch.autograd.graph.increment_version((keys, values))
        return keys, values

    def gate(self, a, b):
        if (
            a.shape != b.shape
            or a.numel() != 9728
            or any(t.dtype != torch.bfloat16 or t.data_ptr() % 8 for t in (a, b))
        ):
            raise ValueError("expected one 9728-wide BF16 gate")
        stream = self._stream(a, b, self.silu)
        dst = torch.empty_like(a)
        self.launch(
            self.gate_kernel,
            stream,
            19,
            1,
            128,
            a.data_ptr(),
            b.data_ptr(),
            self.silu.data_ptr(),
            dst.data_ptr(),
        )
        return dst

    def draw(self, probs, ids, noise):
        if (
            probs.ndim != 1
            or not 1 <= len(probs) <= 32
            or probs.shape != noise.shape
            or probs.shape != ids.shape
            or probs.dtype != torch.bfloat16
            or noise.dtype != torch.bfloat16
            or ids.dtype != torch.int64
        ):
            raise ValueError("expected one BF16 top-k vector and int64 token IDs")
        stream = self._stream(probs, ids, noise, self.neglog)
        dst = ids.new_empty(1, dtype=torch.int32)
        self.launch(
            self.draw_kernel,
            stream,
            1,
            1,
            32,
            probs.data_ptr(),
            ids.data_ptr(),
            noise.data_ptr(),
            self.neglog.data_ptr(),
            dst.data_ptr(),
            len(probs),
        )
        return dst

    def sampler(self, decode):
        """Bind a private sample function; do not change the decoder module globals."""
        original = decode.__globals__["sample"]
        normalize = decode.__globals__["logits_to_probs"]

        def sample(logits, temperature, top_p, top_k):
            if logits.dtype != torch.bfloat16 or not 1 <= top_k <= 32:
                return original(logits, temperature, top_p, top_k)
            probs, ids = normalize(
                logits=logits[0, -1], temperature=temperature, top_p=top_p, top_k=top_k
            )
            return self.draw(probs, ids, torch.rand_like(probs)), probs

        if "sample" not in decode.__code__.co_names:
            raise ValueError("decoder does not call a global sample function")
        fn = FunctionType(
            decode.__code__,
            dict(decode.__globals__, sample=sample),
            decode.__name__,
            decode.__defaults__,
            decode.__closure__,
        )
        fn.__kwdefaults__ = decode.__kwdefaults__
        return fn

    def snake(self, x, alpha, inv):
        if (
            x.ndim != 3
            or x.size(0) != 1
            or not 0 < x.size(1) <= 65535
            or x.size(2) < 1
            or alpha.shape != (1, x.size(1), 1)
            or inv.shape != alpha.shape
            or any(t.dtype != torch.float32 for t in (x, alpha, inv))
        ):
            raise ValueError("expected single FP32 waveform and per-channel gains")
        stream = self._stream(x, alpha, inv)
        dst = torch.empty_like(x)
        n = x.size(2)
        self.launch(
            self.snake_kernel,
            stream,
            (n + 255) // 256,
            x.size(1),
            256,
            x.data_ptr(),
            alpha.data_ptr(),
            inv.data_ptr(),
            dst.data_ptr(),
            n,
        )
        return dst

    @contextmanager
    def waveform(self, decoder, snake_type):
        def wrap(mod):
            inv = (mod.alpha + 1e-9).reciprocal()
            original = mod.forward

            def forward(x):
                if mod.training or torch.is_grad_enabled() or not x.is_contiguous():
                    return original(x)
                return self.snake(x, mod.alpha, inv)

            return forward

        with ExitStack() as stack:
            count = 0
            for mod in decoder.modules():
                if isinstance(mod, snake_type):
                    stack.enter_context(override(mod, "forward", wrap(mod)))
                    count += 1
            if not count:
                raise ValueError("no compatible waveform activations")
            yield count

    @contextmanager
    def blocks(self, model, *, cache=True, ffn=True):
        def update(mod):
            original = mod.update

            def call(input_pos, k_val, v_val):
                if input_pos.numel() != 1 or torch.is_grad_enabled() or model.training:
                    return original(input_pos, k_val, v_val)
                return self.append(mod.k_cache, mod.v_cache, input_pos, k_val, v_val)

            return call

        def gate(mod):
            original = mod.forward

            def call(x):
                if x.shape != (1, 1, 2560) or torch.is_grad_enabled() or mod.training:
                    return original(x)
                return mod.w2(self.gate(mod.w1(x), mod.w3(x)))

            return call

        with ExitStack() as stack:
            for layer in [*model.layers, *model.fast_layers]:
                if cache:
                    kv = layer.attention.kv_cache
                    stack.enter_context(override(kv, "update", update(kv)))
                if ffn:
                    mlp = layer.feed_forward
                    stack.enter_context(override(mlp, "forward", gate(mlp)))
            yield
