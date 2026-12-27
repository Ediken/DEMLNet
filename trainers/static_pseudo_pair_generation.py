from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import save_image
from tqdm import tqdm

from data.image_dataset import UnpairedImageDataset
from models.degradation.wdg import WDG
from trainers.utils import get_device, load_model_weight
# Stage 2: generate static pseudo-paired data with the pre-trained WDG.
def generate_static_pseudo_pairs(args):
    device = get_device(args.gpu)
    out_low = Path(args.pseudo_low_dir)
    out_gt = Path(args.pseudo_gt_dir)
    out_low.mkdir(parents=True, exist_ok=True)
    out_gt.mkdir(parents=True, exist_ok=True)

    transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
    ])

    dataset = UnpairedImageDataset(args.normal_dir, transform, return_name=True)
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )

    wdg = WDG().to(device)
    if not args.d_weight:
        raise ValueError("--d_weight is required for stage2_generate")
    load_model_weight(wdg, args.d_weight, device, name="D", preferred_key="D", strict=False)
    wdg.eval()

    with torch.no_grad():
        for img, name in tqdm(loader, desc="[Stage2] Generating pseudo pairs"):
            img = img.to(device)
            fake_low = wdg(img).clamp(0, 1)

            stem = Path(name[0]).stem + ".png"
            save_image(fake_low[0].cpu(), out_low / stem)
            save_image(img[0].cpu(), out_gt / stem)

    print(f"[Stage2] Saved pseudo low to: {out_low}")
    print(f"[Stage2] Saved pseudo gt  to: {out_gt}")
