"""Fast, data-free validation of DEMLNet models and checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from models.degradation.illumination_modulation_block import IMB
from models.degradation.wdg import WDG
from models.enhancement.swen import SWEN
from models.enhancement.haar_wavelet_transform import HaarDWT, HaarIWT


EXPECTED_PARAMETER_COUNT = 63_444
PUBLIC_WEIGHT_SHA256 = (
    "40d782e3eafe3a0c6bee9e9108185f6f3f8de9341a616b649f78969efafa4e11"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run data-free DEMLNet architecture and checkpoint checks."
    )
    parser.add_argument(
        "--weight",
        type=Path,
        default=PROJECT_ROOT / "pretrain" / "demlnet_swen.pth",
    )
    parser.add_argument(
        "--skip-hash",
        action="store_true",
        help="Skip the published-checkpoint SHA-256 check.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(3407)
    device = torch.device("cpu")

    if not args.weight.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.weight}")
    if not args.skip_hash:
        actual_hash = sha256(args.weight)
        if actual_hash != PUBLIC_WEIGHT_SHA256:
            raise RuntimeError(
                "Checkpoint SHA-256 mismatch: "
                f"expected {PUBLIC_WEIGHT_SHA256}, got {actual_hash}"
            )

    enhancer = SWEN(nf=16).to(device).eval()
    parameter_count = sum(parameter.numel() for parameter in enhancer.parameters())
    if parameter_count != EXPECTED_PARAMETER_COUNT:
        raise AssertionError(
            f"Unexpected S-WEN parameter count: {parameter_count}"
        )

    checkpoint = torch.load(
        args.weight,
        map_location=device,
        weights_only=True,
    )
    incompatible = enhancer.load_state_dict(checkpoint, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise AssertionError(f"Checkpoint mismatch: {incompatible}")

    degradation = WDG().to(device).eval()
    decoder_imb_counts = tuple(
        sum(isinstance(module, IMB) for module in decoder.modules())
        for decoder in (degradation.up3, degradation.up2, degradation.up1)
    )
    if decoder_imb_counts != (1, 2, 3):
        raise AssertionError(f"Unexpected WDG decoder IMB counts: {decoder_imb_counts}")

    dwt = HaarDWT()
    iwt = HaarIWT()
    wavelet_input = torch.rand(1, 3, 65, 73, device=device)
    subbands = dwt(wavelet_input)
    wavelet_reconstruction = iwt(*subbands)[..., :65, :73]
    wavelet_error = (wavelet_reconstruction - wavelet_input).abs().max().item()
    if wavelet_error > 1e-6:
        raise AssertionError(f"Haar round-trip max error: {wavelet_error}")

    with torch.inference_mode():
        enhancement_input = torch.rand(1, 3, 65, 73, device=device)
        enhanced, transform_map, stage1, snr = enhancer(enhancement_input)
        degradation_input = torch.rand(1, 3, 64, 72, device=device)
        pseudo_low, factors = degradation(degradation_input, return_aux=True)

    expected_shapes = {
        "enhanced": (1, 3, 65, 73),
        "transform_map": (1, 1, 33, 37),
        "stage1": (1, 3, 65, 73),
        "snr": (1, 1, 65, 73),
        "pseudo_low": (1, 3, 64, 72),
    }
    actual_shapes = {
        "enhanced": tuple(enhanced.shape),
        "transform_map": tuple(transform_map.shape),
        "stage1": tuple(stage1.shape),
        "snr": tuple(snr.shape),
        "pseudo_low": tuple(pseudo_low.shape),
    }
    if actual_shapes != expected_shapes:
        raise AssertionError(
            f"Shape mismatch: expected {expected_shapes}, got {actual_shapes}"
        )

    tensors = [enhanced, transform_map, stage1, snr, pseudo_low, *factors.values()]
    if not all(torch.isfinite(tensor).all().item() for tensor in tensors):
        raise AssertionError("A model output contains NaN or Inf")
    if float(enhanced.min()) < 0.0 or float(enhanced.max()) > 1.0:
        raise AssertionError("S-WEN final output is outside the expected [0, 1] range")

    print("PASS: checkpoint SHA-256 and strict state-dict loading")
    print(f"PASS: S-WEN parameter count = {parameter_count}")
    print(f"PASS: WDG architecture and factors = {sorted(factors)}")
    print(f"PASS: Haar round-trip max error = {wavelet_error:.3e}")
    print(f"PASS: finite forward outputs = {actual_shapes}")


if __name__ == "__main__":
    main()
