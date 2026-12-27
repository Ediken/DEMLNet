
import csv
import time
from pathlib import Path

import torch
import torch.nn as nn
from torchvision.utils import save_image
from tqdm import tqdm

from data.image_dataset import build_unpaired_loaders
from models.degradation.wdg import WDG
from models.degradation.discriminator import Discriminator
from losses import (
    HighFrequencyConsistencyLoss,
    luminance_and_black_level_losses,
    chromaticity_and_total_variation_losses,
)
from trainers.utils import (
    get_device,
    set_requires_grad,
    load_model_weight,
    AverageMeter,
    repeat_loader,
    save_checkpoint,
)
# Stage 1: pre-train WDG with unpaired normal/real-low data.
def pretrain_wdg(args):
    device = get_device(args.gpu)
    save_dir = Path(args.save_dir)
    (save_dir / "weights").mkdir(parents=True, exist_ok=True)
    (save_dir / "samples").mkdir(parents=True, exist_ok=True)
    (save_dir / "logs").mkdir(parents=True, exist_ok=True)

    normal_loader, low_loader = build_unpaired_loaders(args, train=True)
    steps_per_epoch = max(len(normal_loader), len(low_loader))

    wdg = WDG().to(device)
    discriminator = Discriminator().to(device)

    if args.d_weight:
        load_model_weight(wdg, args.d_weight, device, name="D", preferred_key="D", strict=False)

    opt_D = torch.optim.Adam(wdg.parameters(), lr=args.lr_dg, betas=(0.5, 0.999))
    opt_Disc = torch.optim.Adam(discriminator.parameters(), lr=args.lr_disc, betas=(0.5, 0.999))

    gan_loss = nn.BCEWithLogitsLoss().to(device)
    hf_loss = HighFrequencyConsistencyLoss().to(device)

    use_amp = (device.type == "cuda") and args.amp
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    log_csv = save_dir / "logs" / "stage1_d_log.csv"
    if not log_csv.exists():
        with open(log_csv, "w", newline="") as f:
            csv.writer(f).writerow([
                "epoch", "time_sec", "loss_D_total", "loss_Disc",
                "loss_adv", "loss_lum", "loss_struct_hf", "loss_black", "loss_chroma", "loss_tv"
            ])

    best_score = float("inf")
    global_step = 0

    normal_iter = repeat_loader(normal_loader)
    low_iter = repeat_loader(low_loader)

    for epoch in range(1, args.epochs + 1):
        wdg.train()
        discriminator.train()

        meters = {k: AverageMeter() for k in [
            "D_total", "Disc", "adv", "lum", "struct_hf", "black", "chroma", "tv"
        ]}
        epoch_start = time.time()

        pbar = tqdm(range(steps_per_epoch), desc=f"[Stage1-D] Epoch {epoch:03d}/{args.epochs:03d}")
        for _ in pbar:
            norm_img, _ = next(normal_iter)
            low_img, _ = next(low_iter)
            norm_img = norm_img.to(device, non_blocking=True)
            low_img = low_img.to(device, non_blocking=True)
            bsz = norm_img.size(0)

            # Update the discriminator.
            set_requires_grad(discriminator, True)
            set_requires_grad(wdg, False)

            with torch.cuda.amp.autocast(enabled=use_amp):
                with torch.no_grad():
                    fake_low_detach = wdg(norm_img).clamp(0, 1)

                real_pred = discriminator(low_img)
                fake_pred = discriminator(fake_low_detach)

                loss_d = 0.5 * (
                    gan_loss(real_pred, torch.ones_like(real_pred))
                    + gan_loss(fake_pred, torch.zeros_like(fake_pred))
                )

            opt_Disc.zero_grad()
            scaler.scale(loss_d).backward()
            scaler.step(opt_Disc)

            # Update the degradation generator.
            set_requires_grad(discriminator, False)
            set_requires_grad(wdg, True)

            with torch.cuda.amp.autocast(enabled=use_amp):
                fake_low = wdg(norm_img).clamp(0, 1)

                pred_fake = discriminator(fake_low)
                loss_adv = gan_loss(pred_fake, torch.ones_like(pred_fake))

                loss_lum, loss_black = luminance_and_black_level_losses(fake_low, low_img)

                # Preserve high-frequency structure from the normal-light source.
                loss_hf = hf_loss(fake_low, norm_img)

                loss_chroma, loss_tv_value = chromaticity_and_total_variation_losses(fake_low, norm_img)

                loss_g_pre = (
                    args.lambda_d_adv * loss_adv
                    + args.lambda_lum * loss_lum
                    + args.lambda_struct_hf * loss_hf
                    + args.lambda_black * loss_black
                    + args.lambda_chroma * loss_chroma
                    + args.lambda_tv * loss_tv_value
                )

            opt_D.zero_grad()
            scaler.scale(loss_g_pre).backward()
            scaler.unscale_(opt_D)
            torch.nn.utils.clip_grad_norm_(wdg.parameters(), max_norm=1.0)
            scaler.step(opt_D)
            scaler.update()

            global_step += 1

            meters["D_total"].update(loss_g_pre.item(), bsz)
            meters["Disc"].update(loss_d.item(), bsz)
            meters["adv"].update(loss_adv.item(), bsz)
            meters["lum"].update(loss_lum.item(), bsz)
            meters["struct_hf"].update(loss_hf.item(), bsz)
            meters["black"].update(loss_black.item(), bsz)
            meters["chroma"].update(loss_chroma.item(), bsz)
            meters["tv"].update(loss_tv_value.item(), bsz)

            pbar.set_postfix(
                D=f"{meters['D_total'].avg:.3f}",
                Disc=f"{meters['Disc'].avg:.3f}",
                Adv=f"{meters['adv'].avg:.3f}",
                Lum=f"{meters['lum'].avg:.3f}",
            )

        epoch_time = time.time() - epoch_start

        if epoch % args.sample_every == 0:
            wdg.eval()
            with torch.no_grad():
                s_norm, _ = next(iter(normal_loader))
                s_low, _ = next(iter(low_loader))
                s_norm = s_norm.to(device)
                s_low = s_low.to(device)
                s_fake = wdg(s_norm).clamp(0, 1)

                grid = torch.cat([s_norm[:4], s_fake[:4], s_low[:4]], dim=0)
                save_image(grid, save_dir / "samples" / f"stage1_epoch_{epoch:04d}.png", nrow=4)

        with open(log_csv, "a", newline="") as f:
            csv.writer(f).writerow([
                epoch, round(epoch_time, 3),
                meters["D_total"].avg, meters["Disc"].avg,
                meters["adv"].avg, meters["lum"].avg, meters["struct_hf"].avg,
                meters["black"].avg, meters["chroma"].avg, meters["tv"].avg
            ])

        save_checkpoint(
            save_dir / "weights", "latest.pth", epoch, global_step,
            D=wdg.state_dict(),
            Disc=discriminator.state_dict(),
            opt_D=opt_D.state_dict(),
            opt_Disc=opt_Disc.state_dict(),
            scaler=scaler.state_dict() if scaler else None,
            args=vars(args)
        )

        score = meters["D_total"].avg
        if score < best_score:
            best_score = score
            save_checkpoint(
                save_dir / "weights", "best.pth", epoch, global_step,
                D=wdg.state_dict(),
                Disc=discriminator.state_dict(),
                opt_D=opt_D.state_dict(),
                opt_Disc=opt_Disc.state_dict(),
                scaler=scaler.state_dict() if scaler else None,
                args=vars(args)
            )
            print(f"  New best D! score={best_score:.6f}")

        if epoch % args.save_every == 0:
            save_checkpoint(
                save_dir / "weights", f"epoch_{epoch:04d}.pth", epoch, global_step,
                D=wdg.state_dict(),
                Disc=discriminator.state_dict(),
                opt_D=opt_D.state_dict(),
                opt_Disc=opt_Disc.state_dict(),
                scaler=scaler.state_dict() if scaler else None,
                args=vars(args)
            )

        print(
            f"[Stage1-D] Epoch {epoch:03d}/{args.epochs:03d} | "
            f"D_total {meters['D_total'].avg:.4f} | "
            f"Disc {meters['Disc'].avg:.4f} | "
            f"Adv {meters['adv'].avg:.4f} | "
            f"Lum {meters['lum'].avg:.4f}"
        )
