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
from models.enhancement.swen import SWEN
from losses import (
    L1Loss,
    SSIM,
    HighFrequencyConsistencyLoss,
    exposure_regularization_loss,
    luminance_and_black_level_losses,
    chromaticity_and_total_variation_losses,
)
from trainers.utils import (
    get_device,
    set_requires_grad,
    load_model_weight,
    unpack_swen_output,
    AverageMeter,
    repeat_loader,
    save_checkpoint,
)

# Stage 4: dynamic degradation-enhancement mutual optimization.
def train_dynamic_mutual_learning(args):
    device = get_device(args.gpu)
    save_dir = Path(args.save_dir)
    (save_dir / "weights").mkdir(parents=True, exist_ok=True)
    (save_dir / "samples").mkdir(parents=True, exist_ok=True)
    (save_dir / "logs").mkdir(parents=True, exist_ok=True)

    normal_loader, low_loader = build_unpaired_loaders(args, train=True)
    steps_per_epoch = max(len(normal_loader), len(low_loader))

    wdg = WDG().to(device)
    swen = SWEN(nf=16).to(device)
    discriminator = Discriminator().to(device)

    if args.d_weight:
        load_model_weight(wdg, args.d_weight, device, name="D", preferred_key="D", strict=False)
    if args.e_weight:
        load_model_weight(swen, args.e_weight, device, name="E", preferred_key="E", strict=False)

    opt_D = torch.optim.Adam(wdg.parameters(), lr=args.lr_dg, betas=(0.5, 0.999))
    opt_E = torch.optim.Adam(swen.parameters(), lr=args.lr_e, betas=(0.5, 0.999))
    opt_Disc = torch.optim.Adam(discriminator.parameters(), lr=args.lr_disc, betas=(0.5, 0.999))

    gan_loss = nn.BCEWithLogitsLoss().to(device)
    l1_loss = L1Loss(loss_weight=1.0, reduction="mean").to(device)
    ssim_loss = SSIM(weight=0.5).to(device)
    hf_loss = HighFrequencyConsistencyLoss().to(device)

    use_amp = (device.type == "cuda") and args.amp
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    log_csv = save_dir / "logs" / "stage4_mutual_log.csv"
    if not log_csv.exists():
        with open(log_csv, "w", newline="") as f:
            csv.writer(f).writerow([
                "epoch", "time_sec",
                "D_total", "Disc", "E_total",
                "D_adv", "D_feedback", "D_hf", "D_lum", "D_black", "D_chroma", "D_tv",
                "E_recon", "E_hf", "E_s1", "E_exp", "E_l1", "E_ssim",
            ])

    best_score = float("inf")
    global_step = 0
    normal_iter = repeat_loader(normal_loader)
    low_iter = repeat_loader(low_loader)

    for epoch in range(1, args.epochs + 1):
        wdg.train()
        swen.train()
        discriminator.train()

        meters = {k: AverageMeter() for k in [
            "D_total", "Disc", "E_total",
            "D_adv", "D_feedback", "D_hf", "D_lum", "D_black", "D_chroma", "D_tv",
            "E_recon", "E_hf", "E_s1", "E_exp", "E_l1", "E_ssim",
        ]}

        train_swen_this_epoch = epoch > args.freeze_e_epochs
        epoch_start = time.time()

        pbar = tqdm(range(steps_per_epoch), desc=f"[Stage4-Mutual] Epoch {epoch:03d}/{args.epochs:03d}")
        for _ in pbar:
            norm_img, _ = next(normal_iter)
            low_img, _ = next(low_iter)
            norm_img = norm_img.to(device, non_blocking=True)
            low_img = low_img.to(device, non_blocking=True)
            bsz = norm_img.size(0)

            # Update the discriminator.
            set_requires_grad(discriminator, True)
            set_requires_grad(wdg, False)
            set_requires_grad(swen, False)
            discriminator.train()
            wdg.eval()
            swen.eval()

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

            # Update WDG while S-WEN provides frozen reconstruction feedback.
            set_requires_grad(discriminator, False)
            set_requires_grad(wdg, True)
            set_requires_grad(swen, False)
            discriminator.eval()
            wdg.train()
            swen.eval()

            with torch.cuda.amp.autocast(enabled=use_amp):
                fake_low = wdg(norm_img).clamp(0, 1)
                rec_D, _ = unpack_swen_output(swen(fake_low))
                rec_D = rec_D.clamp(0, 1)

                pred_fake_for_D = discriminator(fake_low)
                loss_adv = gan_loss(pred_fake_for_D, torch.ones_like(pred_fake_for_D))

                loss_D_l1 = l1_loss(rec_D, norm_img)
                loss_D_ssim = ssim_loss(rec_D, norm_img)
                loss_fb = loss_D_l1 + loss_D_ssim
                loss_dhf = hf_loss(rec_D, norm_img)
                loss_lum, loss_black = luminance_and_black_level_losses(fake_low, low_img)
                loss_chroma, loss_tv = chromaticity_and_total_variation_losses(fake_low, norm_img)

                loss_g_m = (
                    args.lambda_d_adv * loss_adv
                    + args.lambda_feedback * loss_fb
                    + args.lambda_d_hf * loss_dhf
                    + args.lambda_lum * loss_lum
                    + args.lambda_black * loss_black
                    + args.lambda_chroma * loss_chroma
                    + args.lambda_tv * loss_tv
                )

            opt_D.zero_grad()
            scaler.scale(loss_g_m).backward()
            scaler.unscale_(opt_D)
            torch.nn.utils.clip_grad_norm_(wdg.parameters(), max_norm=1.0)
            scaler.step(opt_D)

            # Update S-WEN using pseudo pairs generated by the frozen WDG.
            if train_swen_this_epoch:
                set_requires_grad(discriminator, False)
                set_requires_grad(wdg, False)
                set_requires_grad(swen, True)
                discriminator.eval()
                wdg.eval()
                swen.train()

                with torch.cuda.amp.autocast(enabled=use_amp):
                    with torch.no_grad():
                        fake_low_for_E = wdg(norm_img).clamp(0, 1)

                    rec_E_raw, s1_E = unpack_swen_output(swen(fake_low_for_E))
                    rec_E_vis = rec_E_raw.clamp(0, 1)

                    loss_E_l1 = l1_loss(rec_E_raw, norm_img)
                    loss_E_ssim = ssim_loss(rec_E_vis, norm_img)
                    loss_rec = loss_E_l1 + loss_E_ssim
                    loss_ehf = hf_loss(rec_E_vis, norm_img)

                    loss_exp, exp_dict_E = exposure_regularization_loss(
                        fake_low_for_E,
                        rec_E_raw,
                        bright_thr=args.exp_bright_thr,
                        white_thr=args.exp_white_thr,
                        max_gain=args.exp_max_gain,
                        max_delta=args.exp_max_delta,
                        lambda_highlight=1.0,
                        lambda_over=2.0,
                        lambda_gain=1.0,
                    )

                    if s1_E is not None and args.lambda_e_s1 > 0:
                        loss_s1 = l1_loss(s1_E.clamp(0, 1), norm_img)
                    else:
                        loss_s1 = torch.tensor(0.0, device=device)

                    loss_e = (
                            args.lambda_e_recon * loss_rec
                            + args.lambda_e_hf * loss_ehf
                            + args.lambda_e_s1 * loss_s1
                            + args.lambda_e_exp * loss_exp
                    )

                opt_E.zero_grad()
                scaler.scale(loss_e).backward()
                scaler.unscale_(opt_E)
                torch.nn.utils.clip_grad_norm_(swen.parameters(), max_norm=1.0)
                scaler.step(opt_E)
            else:
                loss_e = torch.tensor(0.0, device=device)
                loss_rec = torch.tensor(0.0, device=device)
                loss_ehf = torch.tensor(0.0, device=device)
                loss_s1 = torch.tensor(0.0, device=device)
                loss_E_l1 = torch.tensor(0.0, device=device)
                loss_E_ssim = torch.tensor(0.0, device=device)
                loss_exp = torch.tensor(0.0, device=device)

            scaler.update()
            global_step += 1

            meters["D_total"].update(loss_g_m.item(), bsz)
            meters["Disc"].update(loss_d.item(), bsz)
            meters["E_total"].update(loss_e.item(), bsz)

            meters["D_adv"].update(loss_adv.item(), bsz)
            meters["D_feedback"].update(loss_fb.item(), bsz)
            meters["D_hf"].update(loss_dhf.item(), bsz)
            meters["D_lum"].update(loss_lum.item(), bsz)
            meters["D_black"].update(loss_black.item(), bsz)
            meters["D_chroma"].update(loss_chroma.item(), bsz)
            meters["D_tv"].update(loss_tv.item(), bsz)

            meters["E_recon"].update(loss_rec.item(), bsz)
            meters["E_hf"].update(loss_ehf.item(), bsz)
            meters["E_s1"].update(loss_s1.item(), bsz)
            meters["E_exp"].update(loss_exp.item(), bsz)
            meters["E_l1"].update(loss_E_l1.item(), bsz)
            meters["E_ssim"].update(loss_E_ssim.item(), bsz)

            pbar.set_postfix(
                D=f"{meters['D_total'].avg:.3f}",
                Disc=f"{meters['Disc'].avg:.3f}",
                E=f"{meters['E_total'].avg:.3f}",
                Adv=f"{meters['D_adv'].avg:.3f}",
                Fb=f"{meters['D_feedback'].avg:.3f}",
                Lum=f"{meters['D_lum'].avg:.3f}",
            )

        epoch_time = time.time() - epoch_start

        if epoch % args.sample_every == 0:
            wdg.eval()
            swen.eval()
            with torch.no_grad():
                s_norm, _ = next(iter(normal_loader))
                s_low, _ = next(iter(low_loader))
                s_norm = s_norm.to(device)
                s_low = s_low.to(device)

                s_fake = wdg(s_norm).clamp(0, 1)
                s_rec, _ = unpack_swen_output(swen(s_fake))
                s_rec = s_rec.clamp(0, 1)

                grid = torch.cat([s_norm[:4], s_fake[:4], s_rec[:4], s_low[:4]], dim=0)
                save_image(grid, save_dir / "samples" / f"stage4_epoch_{epoch:04d}.png", nrow=4)

        with open(log_csv, "a", newline="") as f:
            csv.writer(f).writerow([
                epoch, round(epoch_time, 3),
                meters["D_total"].avg, meters["Disc"].avg, meters["E_total"].avg,
                meters["D_adv"].avg, meters["D_feedback"].avg, meters["D_hf"].avg,
                meters["D_lum"].avg, meters["D_black"].avg, meters["D_chroma"].avg, meters["D_tv"].avg,
                meters["E_recon"].avg, meters["E_hf"].avg, meters["E_s1"].avg,
                meters["E_exp"].avg,
                meters["E_l1"].avg, meters["E_ssim"].avg,
            ])

        save_checkpoint(
            save_dir / "weights", "latest.pth", epoch, global_step,
            D=wdg.state_dict(), E=swen.state_dict(), Disc=discriminator.state_dict(),
            opt_D=opt_D.state_dict(), opt_E=opt_E.state_dict(), opt_Disc=opt_Disc.state_dict(),
            scaler=scaler.state_dict() if scaler else None, args=vars(args)
        )

        score = meters["D_feedback"].avg + meters["E_recon"].avg
        if train_swen_this_epoch and score < best_score:
            best_score = score
            save_checkpoint(
                save_dir / "weights", "best.pth", epoch, global_step,
                D=wdg.state_dict(), E=swen.state_dict(), Disc=discriminator.state_dict(),
                opt_D=opt_D.state_dict(), opt_E=opt_E.state_dict(), opt_Disc=opt_Disc.state_dict(),
                scaler=scaler.state_dict() if scaler else None, args=vars(args)
            )
            print(f"  New best mutual model! score={best_score:.6f}")

        if epoch % args.save_every == 0:
            save_checkpoint(
                save_dir / "weights", f"epoch_{epoch:04d}.pth", epoch, global_step,
                D=wdg.state_dict(), E=swen.state_dict(), Disc=discriminator.state_dict(),
                opt_D=opt_D.state_dict(), opt_E=opt_E.state_dict(), opt_Disc=opt_Disc.state_dict(),
                scaler=scaler.state_dict() if scaler else None, args=vars(args)
            )

        print(
            f"[Stage4-Mutual] Epoch {epoch:03d}/{args.epochs:03d} | "
            f"D_total {meters['D_total'].avg:.4f} | "
            f"Disc {meters['Disc'].avg:.4f} | "
            f"E_total {meters['E_total'].avg:.4f} | "
            f"D_adv {meters['D_adv'].avg:.4f} | "
            f"D_fb {meters['D_feedback'].avg:.4f} | "
            f"D_lum {meters['D_lum'].avg:.4f} | "
            f"E_rec {meters['E_recon'].avg:.4f}"
        )

