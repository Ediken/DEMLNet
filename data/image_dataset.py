import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


IMG_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


class UnpairedImageDataset(Dataset):

    def __init__(self, root, transform=None, return_name=False):
        self.root = Path(root)
        self.transform = transform
        self.return_name = return_name
        self.imgs = [
            p for p in self.root.glob("*")
            if p.suffix.lower() in IMG_EXTENSIONS
        ]
        self.imgs = sorted(self.imgs)
        if not self.imgs:
            raise FileNotFoundError(f"No images found in {root}")

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        path = self.imgs[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        if self.return_name:
            return img, path.name
        return img, str(path)


class PairedImageDataset(Dataset):
    def __init__(self, low_dir, gt_dir, transform=None):
        self.low_dir = Path(low_dir)
        self.gt_dir = Path(gt_dir)
        self.transform = transform

        self.low_paths = sorted([
            p for p in self.low_dir.glob("*")
            if p.suffix.lower() in IMG_EXTENSIONS
        ])
        if not self.low_paths:
            raise FileNotFoundError(f"No images found in {low_dir}")

        pairs = []
        for lp in self.low_paths:
            gp = self.gt_dir / lp.name
            if gp.exists():
                pairs.append((lp, gp))
        if not pairs:
            raise FileNotFoundError(f"No matched pairs found in {low_dir} and {gt_dir}")
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        lp, gp = self.pairs[idx]
        low = Image.open(lp).convert("RGB")
        gt = Image.open(gp).convert("RGB")
        if self.transform:
            seed = random.randint(0, 999999)
            random.seed(seed)
            torch.manual_seed(seed)
            low = self.transform(low)
            random.seed(seed)
            torch.manual_seed(seed)
            gt = self.transform(gt)
        return low, gt, lp.name


def build_unpaired_loaders(args, train=True):
    if train:
        transform = transforms.Compose([
            transforms.Resize((args.img_size, args.img_size)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.ToTensor(),
        ])
    else:
        transform = transforms.Compose([
            transforms.Resize((args.img_size, args.img_size)),
            transforms.ToTensor(),
        ])

    normal_dataset = UnpairedImageDataset(args.normal_dir, transform)
    low_dataset = UnpairedImageDataset(args.low_dir, transform)

    normal_loader = DataLoader(
        normal_dataset,
        batch_size=args.batch_size,
        shuffle=train,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=train
    )
    low_loader = DataLoader(
        low_dataset,
        batch_size=args.batch_size,
        shuffle=train,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=train
    )
    return normal_loader, low_loader


def build_paired_loader(args):
    transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.ToTensor(),
    ])
    dataset = PairedImageDataset(args.pseudo_low_dir, args.pseudo_gt_dir, transform)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )
    return loader