import unittest
from types import SimpleNamespace

import torch

from mojo_decode import Decode, patch_decode


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.n_head, self.n_local_heads, self.head_dim = 32, 8, 128
        self.kv_cache = SimpleNamespace(update=self.update)
        self.attention_qk_norm = False

    def update(self, pos, k, v):
        return k, v

    def wqkv(self, x):
        return torch.arange(6144).reshape(1, 1, -1)

    def wo(self, x):
        return x

    def forward(self, x, freqs_cis, mask, input_pos=None):
        return x


class TestDecode(unittest.TestCase):
    def test_patch_scope(self):
        layer = SimpleNamespace(attention=Block().eval())
        x = torch.zeros(1, 1, 2560)
        mask = torch.ones(1, 1, 1, 1, dtype=torch.bool)

        def attention(q, k, v, m):
            self.assertEqual(k.shape, (1, 8, 1, 128))
            self.assertEqual(v[0, 0, 0, 0], 5120)
            self.assertIs(m, mask)
            return q

        with patch_decode([layer], attention, lambda t, _: t):
            self.assertIs(layer.attention(x, None, mask, 0), x)
            with torch.inference_mode():
                self.assertEqual(layer.attention(x, None, mask, 0).shape, (1, 1, 4096))
                prefill = x.repeat(1, 3, 1)
                self.assertIs(layer.attention(prefill, None, mask, 0), prefill)
        self.assertNotIn("forward", vars(layer.attention))

    def test_partial_setup_restores_methods(self):
        a, b = Block(), Block()
        b.n_head = 16
        with (
            self.assertRaises(ValueError),
            patch_decode([SimpleNamespace(attention=m) for m in (a, b)], None, None),
        ):
            self.fail()
        self.assertNotIn("forward", vars(a))

    def test_wrong_device_never_launches(self):
        engine = Decode.__new__(Decode)
        engine.device = torch.device("cuda:0")
        q = torch.zeros(1, 32, 1, 128, dtype=torch.bfloat16)
        k = q[:, :8]
        with self.assertRaises(ValueError):
            engine(q, k, k, torch.ones(1, 1, 1, 1, dtype=torch.bool))
