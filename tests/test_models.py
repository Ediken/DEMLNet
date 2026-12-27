from __future__ import annotations

import hashlib
import unittest
from pathlib import Path

import torch
import yaml

from models.degradation.illumination_modulation_block import IMB
from models.degradation.wdg import WDG, WaveletDegradationGenerator
from models.enhancement.swen import (
    SWEN,
    SNRGuidedWaveletEnhancementNetwork,
)
from models.enhancement.haar_wavelet_transform import HaarDWT, HaarIWT
from trainers.utils import repeat_loader


ROOT = Path(__file__).resolve().parents[1]
WEIGHT = ROOT / "pretrain" / "demlnet_swen.pth"
WEIGHT_SHA256 = "40d782e3eafe3a0c6bee9e9108185f6f3f8de9341a616b649f78969efafa4e11"


class ModelAlignmentTests(unittest.TestCase):
    def test_public_aliases_use_manuscript_names(self):
        self.assertIs(SWEN, SNRGuidedWaveletEnhancementNetwork)
        self.assertIs(WDG, WaveletDegradationGenerator)

    def test_haar_round_trip(self):
        torch.manual_seed(1)
        image = torch.rand(1, 3, 65, 73)
        subbands = HaarDWT()(image)
        restored = HaarIWT()(*subbands)[..., :65, :73]
        torch.testing.assert_close(restored, image, atol=1e-6, rtol=0)

    def test_wdg_decoder_applies_imb_before_iwt(self):
        model = WDG().eval()
        events = []
        hooks = []
        for decoder, count in zip((model.up3, model.up2, model.up1), (1, 2, 3)):
            blocks = [m for m in decoder.modules() if isinstance(m, IMB)]
            self.assertEqual(len(blocks), count)
            for block in blocks:
                hooks.append(block.register_forward_hook(lambda *_: events.append("IMB")))
            hooks.append(decoder.iwt.register_forward_hook(lambda *_: events.append("IWT")))

        with torch.inference_mode():
            model(torch.rand(1, 3, 64, 72))
        for hook in hooks:
            hook.remove()
        self.assertEqual(
            events, ["IMB", "IWT", "IMB", "IMB", "IWT", "IMB", "IMB", "IMB", "IWT"]
        )

    def test_wdg_factor_shapes_and_bounds(self):
        torch.manual_seed(2)
        model = WDG().eval()
        with torch.inference_mode():
            output, factors = model(torch.rand(2, 3, 64, 72), return_aux=True)
        self.assertEqual(tuple(output.shape), (2, 3, 64, 72))
        self.assertEqual(set(factors), {"A", "A_uav", "C", "N", "V"})
        self.assertTrue(torch.isfinite(output).all().item())
        self.assertAlmostEqual(model.uav_prior.vignetting.strength.item(), 0.035)
        self.assertLess(float(factors["V"].min()), 1.0)
        self.assertGreaterEqual(float(factors["A"].min()), model.a_min)
        self.assertLessEqual(float(factors["A"].max()), model.a_max)

    def test_archived_wdg_checkpoint_loads_strictly(self):
        state = WDG().state_dict()
        legacy = {}
        for key, value in state.items():
            old_key = key.replace(".low_frequency_blocks.", ".l_blk.")
            old_key = old_key.replace(".channel_attn.1.body.1.", ".channel_attn.1.conv_du.0.")
            old_key = old_key.replace(".channel_attn.1.body.3.", ".channel_attn.1.conv_du.2.")
            legacy[old_key] = value
        legacy["up3.conv.weight"] = torch.zeros(3, 48, 3, 3)
        legacy["up3.conv.bias"] = torch.zeros(3)

        model = WDG()
        model.load_state_dict(legacy, strict=True)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, state[key], rtol=0, atol=0)

    def test_legacy_checkpoint_loads_strictly(self):
        digest = hashlib.sha256(WEIGHT.read_bytes()).hexdigest()
        self.assertEqual(digest, WEIGHT_SHA256)
        checkpoint = torch.load(WEIGHT, map_location="cpu", weights_only=True)
        model = SWEN(nf=16).eval()
        result = model.load_state_dict(checkpoint, strict=True)
        self.assertEqual(result.missing_keys, [])
        self.assertEqual(result.unexpected_keys, [])
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 63_444)
        self.assertTrue(
            next(iter(model.state_dict())).startswith("low_frequency_enhancement.")
        )

    def test_swen_preserves_odd_image_size(self):
        torch.manual_seed(3)
        model = SWEN(nf=16).eval()
        with torch.inference_mode():
            enhanced, transform_map, stage1, snr = model(
                torch.rand(1, 3, 65, 73)
            )
        self.assertEqual(tuple(enhanced.shape), (1, 3, 65, 73))
        self.assertEqual(tuple(transform_map.shape), (1, 1, 33, 37))
        self.assertEqual(tuple(stage1.shape), (1, 3, 65, 73))
        self.assertEqual(tuple(snr.shape), (1, 1, 65, 73))
        self.assertTrue(torch.isfinite(enhanced).all().item())
        self.assertGreaterEqual(float(enhanced.min()), 0.0)
        self.assertLessEqual(float(enhanced.max()), 1.0)

    def test_training_config_matches_paper_schedule(self):
        config = yaml.safe_load((ROOT / "configs" / "train.yml").read_text("utf-8"))
        self.assertEqual(config["data"]["img_size"], 256)
        self.assertEqual(config["data"]["batch_size"], 8)
        self.assertEqual(config["epochs"]["degradation"], 80)
        self.assertEqual(config["epochs"]["enhancement"], 80)
        self.assertEqual(config["epochs"]["mutual"], 500)
        self.assertEqual(config["epochs"]["freeze_e_epochs"], 20)
        self.assertEqual(config["loss"]["degradation"]["lambda_lum"], 2.0)
        self.assertEqual(config["loss"]["degradation"]["lambda_black"], 2.0)
        self.assertEqual(config["loss"]["degradation"]["lambda_chroma"], 0.05)
        self.assertEqual(config["loss"]["enhancement"]["lambda_e_exp"], 0.2)

    def test_repeat_loader_restarts_without_cycle_cache(self):
        class CountingLoader:
            def __init__(self):
                self.iterations = 0

            def __iter__(self):
                self.iterations += 1
                yield 1
                yield 2

        loader = CountingLoader()
        repeated = repeat_loader(loader)
        self.assertEqual([next(repeated) for _ in range(5)], [1, 2, 1, 2, 1])
        self.assertEqual(loader.iterations, 3)


if __name__ == "__main__":
    unittest.main()
