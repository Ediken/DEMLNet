from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path

import torch
from PIL import Image

from inference import predict_image


ROOT = Path(__file__).resolve().parents[1]


class InferenceCliTests(unittest.TestCase):
    def test_single_image_inference(self):
        temporary_root = ROOT / "tmp" / "tests" / "inference_cli"
        temporary_root.mkdir(parents=True, exist_ok=True)
        input_path = temporary_root / "low.png"
        output_dir = temporary_root / "output"
        Image.new("RGB", (56, 48), color=(18, 24, 31)).save(input_path)

        environment = os.environ.copy()
        environment["CUDA_VISIBLE_DEVICES"] = "-1"
        completed = subprocess.run(
            [
                sys.executable,
                str(ROOT / "inference.py"),
                "--input",
                str(input_path),
                "--output",
                str(output_dir),
                "--weight",
                str(ROOT / "pretrain" / "demlnet_swen.pth"),
                "--strict",
            ],
            cwd=ROOT,
            env=environment,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, msg=completed.stderr)
        output_path = output_dir / "low.png"
        self.assertTrue(output_path.is_file())
        with Image.open(output_path) as output:
            self.assertEqual(output.size, (56, 48))
            self.assertEqual(output.mode, "RGB")


    def test_large_image_defaults_to_overlapping_tiles(self):
        patch_shapes = []

        def model(patch):
            patch_shapes.append(tuple(patch.shape[-2:]))
            return patch

        image = torch.rand(1, 3, 35, 617, generator=torch.Generator().manual_seed(42))
        result = predict_image(model, image, torch.device("cpu"), pad_multiple=8)
        self.assertEqual(patch_shapes, [(40, 512), (40, 512)])
        torch.testing.assert_close(result, image)


if __name__ == "__main__":
    unittest.main()
