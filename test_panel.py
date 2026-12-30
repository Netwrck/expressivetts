import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from calibrate import adjustment
from ear import STYLES, compare, features, load, manifest, measure
from expressive import STYLES as HEAD
from paired import LINES, design, plan


class TestPanel(unittest.TestCase):
    def test_control_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for mode in ("matched", "control"):
                folder = root / mode / "serena"
                folder.mkdir(parents=True)
                (folder / "0.wav").write_bytes(mode.encode())
            with self.assertRaisesRegex(ValueError, "control changed"):
                manifest(root, [], ["matched", "control"])

    def test_design(self):
        rows = list(design())
        self.assertEqual(set(STYLES), set(HEAD))
        self.assertEqual(len({(r["actor"], r["style"], r["split"]) for r in rows}), 36)
        self.assertNotEqual(LINES["support"], LINES["holdout"])
        with tempfile.TemporaryDirectory() as d:
            plan(Path(d), "test-decoder")
            self.assertNotIn(LINES["support"], (Path(d) / "ryan.json").read_text())

    def test_ear(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "tone.wav"
            sf.write(
                path, np.sin(2 * np.pi * 200 * np.arange(44100) / 44100) * 0.5, 44100
            )
            feat = features(load(path))
            self.assertAlmostEqual(feat["median_st"], 12, places=1)
            sf.write(path, np.zeros(44100), 44100)
            with self.assertRaises(ValueError):
                load(path)

    def test_negative_control(self):
        def row(i):
            return {
                "seconds": 1,
                "median_st": float(i),
                "span_st": 1,
                "voiced": 0.7,
                "speaker": [1, 0],
                "contour": [0],
                "energy": [0],
            }

        rows = [row(i) for i in range(len(STYLES))]
        self.assertEqual(compare(rows[0], rows[0])["speaker"], 1.0)
        same = measure(rows, rows, rows)
        swapped = measure([rows[0], *rows[:0:-1]], rows, rows)
        self.assertTrue(
            all(r["style_error"] == 0 and r["better_than_wrong"] == 1 for r in same[1:])
        )
        self.assertTrue(all(r["style_error"] > 0 for r in swapped[1:]))
        tied = measure(rows, [row(1)] * len(rows), rows)
        self.assertTrue(all(r["better_than_wrong"] == 0.5 for r in tied[1:]))

    def test_bounds(self):
        a = {"seconds": 2, "median_st": 12}
        b = {"seconds": 10, "median_st": 25}
        self.assertEqual(adjustment(a, a, b, b), (1.0, 1.0))
        rate, pitch = adjustment(a, b, b, a)
        self.assertAlmostEqual(rate, np.exp(0.12))
        self.assertAlmostEqual(pitch, 2 ** (-1.5 / 12))
