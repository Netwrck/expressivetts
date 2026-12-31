import unittest
from types import SimpleNamespace

import torch

from mojo_extra import ExtraDecode


def sample(logits, temperature, top_p, top_k):
    return "original"


def logits_to_probs(logits, temperature, top_p, top_k):
    return logits[:top_k], torch.arange(top_k)


def step(x, k=30):
    return sample(x, 1.0, 1.0, k)


class TestExtra(unittest.TestCase):
    def setUp(self):
        self.engine = ExtraDecode.__new__(ExtraDecode)

    def test_private_sampler_and_rng(self):
        self.engine.draw = lambda probs, ids, noise: noise
        fn = self.engine.sampler(step)
        x = torch.ones(1, 1, 4096, dtype=torch.bfloat16)
        torch.manual_seed(491)
        noise, p = fn(x)
        after = torch.rand(1)
        torch.manual_seed(491)
        self.assertTrue(torch.equal(noise, torch.rand_like(p)))
        self.assertTrue(torch.equal(after, torch.rand(1)))
        self.assertEqual(fn(x, 33), "original")
        self.assertEqual(fn(x.float()), "original")
        self.assertEqual(step(x), "original")

    def test_scope_and_prefill(self):
        kv = SimpleNamespace(
            k_cache=None, v_cache=None, update=lambda *args: "original"
        )
        mlp = torch.nn.Identity().eval()
        mlp.w1 = mlp.w2 = mlp.w3 = lambda x: x
        layer = SimpleNamespace(
            attention=SimpleNamespace(kv_cache=kv), feed_forward=mlp
        )
        model = SimpleNamespace(training=False, layers=[layer], fast_layers=[])
        self.engine.append = lambda *args: "append"
        self.engine.gate = lambda x, y: x + y
        x = torch.ones(1, 1, 2560)
        with torch.inference_mode(), self.engine.blocks(model):
            self.assertEqual(kv.update(torch.arange(3), None, None), "original")
            self.assertEqual(kv.update(torch.arange(1), None, None), "append")
            self.assertTrue(torch.equal(mlp(x), 2 * x))
            prefill = x.repeat(1, 3, 1)
            self.assertIs(mlp(prefill), prefill)
        self.assertEqual(kv.update(None), "original")
        self.assertNotIn("forward", vars(mlp))

    def test_invalid_shapes(self):
        q = torch.zeros(1, 8, 1, 128, dtype=torch.bfloat16)
        with self.assertRaises(ValueError):
            self.engine.append(q, q, torch.arange(2), q, q)
        with self.assertRaises(ValueError):
            self.engine.gate(q, q)
        with self.assertRaises(ValueError):
            self.engine.draw(q, q, q)
        with self.assertRaises(ValueError):
            self.engine.snake(q, q, q)
