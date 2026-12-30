import os
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from expressive import STYLES, Head
from mojo_backend import ExportHead, MojoHead, MojoLoss


def fixture(experts):
    torch.manual_seed(712)
    head = Head(68, 112, experts)
    with torch.no_grad():
        head.up.weight.normal_(std=0.6)
    x = torch.randn(len(STYLES), 68)
    x[0].zero_()
    return head, x, torch.arange(len(STYLES))


class GraphTest(unittest.TestCase):
    def test_styles_and_grads(self):
        for experts in (1, 2, 4, 8, 16):
            head, x, ids = fixture(experts)
            z = head(x, ids)
            out = ExportHead(head)(x, F.one_hot(ids, len(STYLES)).float())
            torch.testing.assert_close(out, z, atol=2e-6, rtol=1e-5)
            for a, b in zip(
                torch.autograd.grad(z.square().mean(), head.parameters()),
                torch.autograd.grad(out.square().mean(), head.parameters()),
            ):
                torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)


@unittest.skipUnless(
    os.getenv("EXPRESSIVE_MOJO_LIB"), "set EXPRESSIVE_MOJO_LIB to compiled residual.so"
)
class KernelTest(unittest.TestCase):
    def setUp(self):
        self.library = Path(os.environ["EXPRESSIVE_MOJO_LIB"])

    def test_in_place(self):
        head, x, ids = fixture(4)
        native = MojoHead(head, self.library)
        expected = head(x, ids).detach()
        for i, style in enumerate(STYLES):
            native.select(style)
            torch.testing.assert_close(native(x[i]), expected[i])
            for gain in (0.0, 0.35, 1.0):
                logits = torch.randn(1, 1, 116)
                ref = logits.clone()
                ref[..., 2:-2] += gain * expected[i]
                native.apply(x[i], logits[..., 2:-2], gain)
                torch.testing.assert_close(logits, ref)
        for invalid in (
            x[0].double(),
            x[0, :-1],
            torch.zeros(136)[::2],
            x[0].requires_grad_(),
        ):
            with self.assertRaises(ValueError):
                native(invalid)
        with self.assertRaises(ValueError):
            native.apply(x[0], torch.zeros(112), 1.01)

    def test_loss_and_derivative(self):
        loss = MojoLoss(self.library)
        torch.manual_seed(117)
        b = torch.randn(5, 112) * 30
        d = torch.randn_like(b, requires_grad=True)
        y = torch.tensor([0, 111, 5, 19, 74])
        expected = F.cross_entropy(b + d, y) + 0.08 * d.square().mean()
        expected.backward()
        value, grad = loss(b.numpy(), d.detach().numpy(), y.numpy())
        np.testing.assert_allclose(value, expected.item(), rtol=1e-6)
        np.testing.assert_allclose(grad, d.grad.numpy(), atol=1e-7)
        for invalid in (y.int(), y + 1, y - 1):
            with self.assertRaises(ValueError):
                loss(b.numpy(), d.detach().numpy(), invalid.numpy())
