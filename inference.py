"""Run S-WEN inference on one image or a directory of UAV images."""

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml
import torch
import torch.nn.functional as F
from PIL import Image

# Add the project root when the script is executed directly.
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.enhancement.swen import SWEN


TILE_SIZE = 512
TILE_OVERLAP = 64

IMG_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def is_image_file(path):
    return Path(path).suffix.lower() in IMG_EXTENSIONS


def collect_images(input_path):
    input_path = Path(input_path)

    if input_path.is_file():
        if not is_image_file(input_path):
            raise ValueError(f"Input file is not a supported image: {input_path}")
        return [input_path]

    if input_path.is_dir():
        image_paths = [
            p for p in sorted(input_path.rglob("*"))
            if p.is_file() and is_image_file(p)
        ]
        if len(image_paths) == 0:
            raise FileNotFoundError(f"No images found in: {input_path}")
        return image_paths

    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def extract_state_dict(ckpt, preferred_key="E"):
    """
    Compatible with:
        1. checkpoint["E"]                 # stage3 / stage4 checkpoint
        2. checkpoint["params"]
        3. checkpoint["state_dict"]
        4. checkpoint["model"]
        5. raw state_dict
    """
    if isinstance(ckpt, dict):
        if preferred_key is not None and preferred_key in ckpt:
            state = ckpt[preferred_key]
        elif "params" in ckpt:
            state = ckpt["params"]
        elif "state_dict" in ckpt:
            state = ckpt["state_dict"]
        elif "model" in ckpt:
            state = ckpt["model"]
        else:
            state = ckpt
    else:
        state = ckpt

    clean_state = {}
    for k, v in state.items():
        clean_state[k.replace("module.", "")] = v

    return clean_state


def load_swen_weights(model, weight_path, device, strict=False):
    weight_path = Path(weight_path)
    if not weight_path.exists():
        raise FileNotFoundError(f"Weight file not found: {weight_path}")

    ckpt = torch.load(str(weight_path), map_location=device, weights_only=True)
    state = extract_state_dict(ckpt, preferred_key="E")

    missing, unexpected = model.load_state_dict(state, strict=strict)

    print(f"[E] Loaded weight: {weight_path}")
    print(f"[E] Missing keys: {len(missing)}")
    print(f"[E] Unexpected keys: {len(unexpected)}")

    if len(missing) > 0:
        print("[E] First missing keys:", missing[:10])
    if len(unexpected) > 0:
        print("[E] First unexpected keys:", unexpected[:10])


def pad_to_multiple(x, multiple=8):
    """
    Pad tensor to a multiple of 8 for wavelet/downsample safety.

    Args:
        x: [B, C, H, W]
    Returns:
        padded tensor, original H, original W
    """
    _, _, h, w = x.shape

    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple

    if pad_h == 0 and pad_w == 0:
        return x, h, w

    mode = "reflect" if pad_h < h and pad_w < w else "replicate"
    x = F.pad(x, (0, pad_w, 0, pad_h), mode=mode)
    return x, h, w


def unpack_swen_output(e_out):
    """
    S-WEN returns:
        final, M_LL, x_s1, snr
    """
    if isinstance(e_out, (tuple, list)):
        return e_out[0]
    return e_out


def predict_patch(model, image, device, pad_multiple):
    padded, height, width = pad_to_multiple(image.to(device), multiple=pad_multiple)
    enhanced = unpack_swen_output(model(padded))
    return enhanced[:, :, :height, :width].float().clamp(0, 1).cpu()


def tile_starts(length, tile_size, overlap):
    last_start = length - tile_size
    if last_start == 0:
        return [0]
    return sorted(set(range(0, last_start + 1, tile_size - overlap)) | {last_start})


def linear_blend_weights(length, overlap):
    positions = torch.arange(length, dtype=torch.float32)
    return (torch.minimum(positions + 1, length - positions) / overlap).clamp(max=1)


def predict_image(model, image, device, pad_multiple, tile_size=TILE_SIZE, overlap=TILE_OVERLAP):
    """Enhance an image using the paper's overlapping tiles and weighted average."""
    height, width = image.shape[-2:]
    patch_h, patch_w = min(tile_size, height), min(tile_size, width)
    if (patch_h, patch_w) == (height, width):
        return predict_patch(model, image, device, pad_multiple)

    # Accumulate on CPU so the full-resolution image does not occupy GPU memory.
    enhanced = torch.zeros_like(image, device="cpu", dtype=torch.float32)
    mass = torch.zeros((1, 1, height, width), dtype=torch.float32)
    weight = linear_blend_weights(patch_h, overlap)[:, None] * linear_blend_weights(patch_w, overlap)[None, :]
    for y in tile_starts(height, patch_h, overlap):
        for x in tile_starts(width, patch_w, overlap):
            rows = slice(y, y + patch_h)
            cols = slice(x, x + patch_w)
            patch = predict_patch(model, image[..., rows, cols].contiguous(), device, pad_multiple)
            enhanced[..., rows, cols] += patch * weight
            mass[..., rows, cols] += weight
    return enhanced / mass


def load_image(path):
    img = Image.open(path).convert("RGB")
    array = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)


def save_result(tensor, save_path):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    array = tensor.detach().clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy()
    array = np.rint(array * 255.0).astype(np.uint8)
    Image.fromarray(array).save(save_path)


def build_output_path(img_path, input_root, output_dir, suffix=".png"):
    img_path = Path(img_path)
    input_root = Path(input_root)
    output_dir = Path(output_dir)

    if input_root.is_file():
        return output_dir / f"{img_path.stem}{suffix}"

    rel_path = img_path.relative_to(input_root)
    return output_dir / rel_path.with_suffix(suffix)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Inference script for DEMLNet (S-WEN inference branch)."
    )

    parser.add_argument(
        "--opt",
        type=str,
        default="",
        help="Path to the inference YAML config, e.g. configs/test.yml"
    )

    parser.add_argument("--input", type=str, default="")
    parser.add_argument("--output", type=str, default="")
    parser.add_argument("--weight", type=str, default="")

    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--nf", type=int, default=16)
    parser.add_argument("--pad_multiple", type=int, default=8)
    parser.add_argument("--save_compare", action="store_true")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--suffix", type=str, default=".png")

    args = parser.parse_args()

    args.tile_size = TILE_SIZE
    args.tile_overlap = TILE_OVERLAP
    if args.opt:
        cfg = load_yaml(args.opt)

        project_cfg = cfg.get("project", {})
        model_cfg = cfg.get("model", {})
        path_cfg = cfg.get("path", {})
        test_cfg = cfg.get("test", {})

        args.gpu = project_cfg.get("gpu", args.gpu)

        args.nf = model_cfg.get("nf", args.nf)

        args.input = path_cfg.get("input", args.input)
        args.output = path_cfg.get("output", args.output)
        args.weight = path_cfg.get("weight", args.weight)

        args.pad_multiple = test_cfg.get("pad_multiple", args.pad_multiple)
        args.tile_size = test_cfg.get("tile_size", args.tile_size)
        args.tile_overlap = test_cfg.get("tile_overlap", args.tile_overlap)
        args.save_compare = test_cfg.get("save_compare", args.save_compare)
        args.strict = test_cfg.get("strict", args.strict)
        args.suffix = test_cfg.get("suffix", args.suffix)

    if args.pad_multiple < 1:
        parser.error("pad_multiple must be positive")
    if not 0 < args.tile_overlap < args.tile_size:
        parser.error("tile_overlap must be positive and less than tile_size")

    if not args.input:
        raise ValueError("Please provide input path by --input or path.input in yaml.")
    if not args.output:
        raise ValueError("Please provide output path by --output or path.output in yaml.")
    if not args.weight:
        raise ValueError("Please provide weight path by --weight or path.weight in yaml.")

    return args


def main():
    args = parse_args()

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")

    print(f"Device: {device}")

    model = SWEN(nf=args.nf).to(device)

    load_swen_weights(
        model=model,
        weight_path=args.weight,
        device=device,
        strict=args.strict,
    )

    model.eval()

    input_path = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = collect_images(input_path)

    print(f"Found {len(image_paths)} image(s).")
    print(f"Input : {input_path}")
    print(f"Output: {output_dir}")

    with torch.no_grad():
        for idx, img_path in enumerate(image_paths, 1):
            x = load_image(img_path)
            y = predict_image(
                model, x, device, args.pad_multiple, args.tile_size, args.tile_overlap
            )

            save_path = build_output_path(
                img_path=img_path,
                input_root=input_path,
                output_dir=output_dir,
                suffix=args.suffix,
            )

            save_result(y, save_path)

            if args.save_compare:
                compare = torch.cat([x, y], dim=3)
                compare_path = save_path.parent / f"{save_path.stem}_compare{args.suffix}"
                save_result(compare, compare_path)

            print(f"[{idx:04d}/{len(image_paths):04d}] {img_path} -> {save_path}")

    print("Inference finished.")


if __name__ == "__main__":
    main()
