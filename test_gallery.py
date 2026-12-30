import re
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf
import torch
from torch import nn

from decoder_bridge import record
from master import master


class TestGallery(unittest.TestCase):
    def test_readme_audio(self):
        root = Path(__file__).resolve().parent
        clips = re.findall(
            r"\((examples/[\w-]+\.wav)\?raw=true\)", (root / "README.md").read_text()
        )
        self.assertEqual(len(set(clips)), 10)
        for name in clips:
            info = sf.info(root / name)
            self.assertEqual(
                (info.samplerate, info.subtype, info.channels), (44100, "PCM_24", 1)
            )
            self.assertGreater(info.duration, 1)

    def test_injected_prefill(self):
        model = nn.Module()
        model.norm = nn.LayerNorm(8)
        model.config = SimpleNamespace(
            num_codebooks=2, codebook_size=4, semantic_begin_id=3, semantic_end_id=6
        )
        codes = torch.tensor([[2, 1, 0], [3, 1, 0]])

        def run(x, pos, return_all):
            self.assertTrue(return_all)
            self.assertEqual(pos.tolist(), [0, 1, 2, 3])
            self.assertEqual(x[0, 0].tolist(), [0, 0, 5, 4])
            model.norm(torch.randn(1, 4, 8))
            return SimpleNamespace(logits=torch.zeros(1, 4, 12))

        row = record(
            model,
            torch.zeros(3, 2, dtype=torch.long),
            codes,
            group="one",
            style="happy",
            split="train",
            prefill=run,
        )
        self.assertEqual(row["hidden"].shape, (3, 8))
        self.assertEqual(row["logits"].shape, (3, 4))
        self.assertEqual(row["target"].tolist(), [2, 1, 0])
        self.assertEqual(len(model.norm._forward_hooks), 0)

    @unittest.skipUnless(shutil.which("ffmpeg"), "requires FFmpeg")
    def test_master_preserves_geometry_and_limits_true_peak(self):
        with tempfile.TemporaryDirectory() as d:
            source = Path(d) / "in.wav"
            dest = Path(d) / "out.wav"
            x = 0.03 * np.sin(2 * np.pi * 320 * np.arange(44100) / 44100)
            x[1000] = 0.98
            sf.write(source, x, 44100)
            stats = master(source, dest)
            self.assertLessEqual(stats["dbtp"], -2)
            info = sf.info(dest)
            self.assertEqual(
                (info.samplerate, info.frames, info.channels, info.subtype),
                (44100, 44100, 1, "PCM_24"),
            )
            with self.assertRaises(ValueError):
                master(source, dest)
