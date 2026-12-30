import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from expressive import STYLES, Head, split
from room import render
from runtime import Adapter
from score import distance, words


class TestHead(unittest.TestCase):
    def test_zero_start_and_fold(self):
        torch.manual_seed(11)
        h = Head(32, 48, 4)
        x = torch.randn(32)
        self.assertEqual(h(x, torch.tensor(1)).count_nonzero(), 0)
        torch.nn.init.normal_(h.up.weight)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "trial.pt"
            torch.save(
                {"width": 32, "vocab": 48, "experts": 4, "weights": h.state_dict()},
                path,
            )
            a = Adapter(path)
            for i, style in enumerate(STYLES):
                a.select(style)
                out = torch.zeros(48)
                a.apply(x, out, 0.35)
                torch.testing.assert_close(out, 0.35 * h(x, torch.tensor(i)))
                self.assertLessEqual(out.abs().max(), 0.35)

    def test_leak(self):
        with self.assertRaises(ValueError):
            split([{"group": "same", "split": s} for s in ("train", "validation")])

    def test_room(self):
        x = np.ones(8000, dtype=np.float32)
        y = render(x, 44100, 6)
        self.assertEqual(y.shape, (8000, 6))
        self.assertTrue((y[:, 3] == 0).all())
        self.assertLessEqual(np.max(np.abs(y)), 0.95001)
        self.assertEqual(render(x, 44100, 2).shape, (8000, 2))

    def test_wer(self):
        self.assertEqual(distance(words("Don't run!"), words("dont walk")), 1)
        self.assertEqual(distance([], ["hello"]), 1)
        self.assertEqual(distance(["hey"], []), 1)


if __name__ == "__main__":
    unittest.main()
