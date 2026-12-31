import unittest
from types import SimpleNamespace

import torch

from mojo_projection import ProjectedDecode, patch_norms, patch_projections


class Packed(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q = torch.zeros(4, 512, dtype=torch.int8)
        self.scale = torch.ones(4)

    def forward(self, x):
        return x


class TestProjection(unittest.TestCase):
    def test_activate_restores_decoder_on_error(self):
        model = torch.nn.Module()
        block = torch.nn.Module()
        block.attention = torch.nn.Module()
        block.attention.n_head = 32
        block.attention.n_local_heads = 8
        block.attention.head_dim = 128
        block.attention.wqkv = Packed()
        block.attention_norm = torch.nn.RMSNorm(2560, eps=1e-6)
        block.ffn_norm = torch.nn.RMSNorm(2560, eps=1e-6)
        model.layers = torch.nn.ModuleList([block])
        model.fast_layers = torch.nn.ModuleList()
        engine = ProjectedDecode.__new__(ProjectedDecode)
        with (
            self.assertRaisesRegex(RuntimeError, "capture"),
            engine.activate(model, Packed) as count,
        ):
            self.assertEqual(count, 1)
            self.assertIn("forward", vars(block.attention))
            self.assertIn("forward", vars(block.ffn_norm))
            self.assertIn("forward", vars(block.attention.wqkv))
            raise RuntimeError("capture")
        for mod in model.modules():
            self.assertNotIn("forward", vars(mod))

    def test_scope_prefill_and_autograd(self):
        layer = Packed().eval()
        engine = SimpleNamespace(project=lambda x, w, s, width: width)
        x = torch.zeros(1, 1, 512)
        with patch_projections(layer, engine, Packed) as count:
            self.assertEqual(count, 1)
            self.assertIs(layer(x), x)
            with torch.inference_mode():
                self.assertEqual(layer(x), 4)
                prefill = x.repeat(1, 2, 1)
                self.assertIs(layer(prefill), prefill)
                layer.train()
                self.assertIs(layer(x), x)
        self.assertNotIn("forward", vars(layer))

    def test_unwind(self):
        layer = SimpleNamespace(
            attention_norm=torch.nn.RMSNorm(2560, eps=1e-6),
            ffn_norm=torch.nn.RMSNorm(2560, eps=1e-5),
        )
        with self.assertRaises(ValueError), patch_norms([layer], None):
            self.fail()
        self.assertNotIn("forward", vars(layer.attention_norm))

    def test_invalid_alignment_and_geometry(self):
        engine = ProjectedDecode.__new__(ProjectedDecode)
        engine.device = torch.device("cuda:0")
        layer = Packed()
        for x in (
            torch.zeros(513, dtype=torch.bfloat16)[1:],
            torch.ones(512),
            torch.ones(512, dtype=torch.bfloat16),
        ):
            with self.assertRaises(ValueError):
                engine.project(x, layer.q, layer.scale)
        with self.assertRaises(ValueError):
            engine.project(
                torch.ones(128, dtype=torch.bfloat16), layer.q[:, :128], layer.scale
            )
        with self.assertRaises(ValueError):
            engine.normalize(torch.ones(128), torch.ones(128))
        with self.assertRaises(ValueError):
            engine.rotate_qk(
                torch.zeros(1, 1, 6144),
                torch.ones(128),
                SimpleNamespace(attention_qk_norm=False),
            )
