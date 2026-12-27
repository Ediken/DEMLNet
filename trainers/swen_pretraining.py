import csv
import time
from pathlib import Path

import torch
from torchvision.utils import save_image
from tqdm import tqdm

from data.image_dataset import build_paired_loader
from models.enhancement.swen import SWEN
from losses import (
    L1Loss,
    SSIM,
    HighFrequencyConsistencyLoss,
    exposure_regularization_loss,
)
from trainers.utils import (
    get_device,
    load_model_weight,
    unpack_swen_output,
    AverageMeter,
    save_checkpoint,
)
# Stage 3: pre-train S-WEN on static pseudo-paired data.
def pretrain_swen(args):
    device = get_device(args.gpu)
    save_dir = Path(args.save_dir)
    (save_dir / "weights").mkdir(parents=True, exist_ok=True)
    (save_dir / "samples").mkdir(parents=True, exist_ok=True)
    (save_dir / "logs").mkdir(parents=True, exist_ok=True)

    loader = build_paired_loader(args)

    swen = SWEN(nf=16).to(device)
    if args.e_weight:
        load_model_weight(swen, args.e_weight, device, name="E", preferred_key="E", strict=False)

    opt_E = torch.optim.Adam(swen.parameters(), lr=args.lr_e, betas=(0.5, 0.999))

    l1_loss = L1Loss(loss_weight=1.0, reduction="mean").to(device)
    ssim_loss = SSIM(weight=0.5).to(device)
    hf_loss = HighFrequencyConsistencyLoss().to(device)

    use_amp = (device.type == "cuda") and args.amp
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    log_csv = save_dir / "logs" / "stage3_e_log.csv"
    if not log_csv.exists():
        with open(log_csv, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "time_sec", "E_total", "recon", "hf", "s1", "exp", "l1", "ssim"])

    best_score = float("inf")
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        swen.train()

        meters = {k: AverageMeter() for k in ["E_total", "recon", "hf", "s1", "exp", "l1", "ssim"]}
        epoch_start = time.time()

        pbar = tqdm(loader, desc=f"[Stage3-E] Epoch {epoch:03d}/{args.epochs:03d}")
        for low, gt, _ in pbar:
            low = low.to(device, non_blocking=True)
            gt = gt.to(device, non_blocking=True)
            bsz = low.size(0)

            with torch.cuda.amp.autocast(enabled=use_amp):
                e_out = swen(low)
                rec_raw, s1 = unpack_swen_output(e_out)

                rec_vis = rec_raw.clamp(0, 1)

                loss_l1 = l1_loss(rec_raw, gt)
                loss_ssim = ssim_loss(rec_vis, gt)
                loss_rec = loss_l1 + loss_ssim
                loss_ehf = hf_loss(rec_vis, gt)

                loss_exp, exp_dict = exposure_regularization_loss(
                    low,
                    rec_raw,
                    bright_thr=args.exp_bright_thr,
                    white_thr=args.exp_white_thr,
                    max_gain=args.exp_max_gain,
                    max_delta=args.exp_max_delta,
                    lambda_highlight=1.0,
                    lambda_over=2.0,
                    lambda_gain=1.0,
                )

                if s1 is not None and args.lambda_e_s1 > 0:
                    loss_s1 = l1_loss(s1.clamp(0, 1), gt)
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
            scaler.update()

            global_step += 1

            meters["E_total"].update(loss_e.item(), bsz)
            meters["recon"].update(loss_rec.item(), bsz)
            meters["hf"].update(loss_ehf.item(), bsz)
            meters["s1"].update(loss_s1.item(), bsz)
            meters["l1"].update(loss_l1.item(), bsz)
            meters["ssim"].update(loss_ssim.item(), bsz)
            meters["exp"].update(loss_exp.item(), bsz)

            pbar.set_postfix(E=f"{meters['E_total'].avg:.3f}", Rec=f"{meters['recon'].avg:.3f}")

        epoch_time = time.time() - epoch_start

        if epoch % args.sample_every == 0:
            swen.eval()
            with torch.no_grad():
                low, gt, _ = next(iter(loader))
                low = low.to(device)
                gt = gt.to(device)
                rec, s1 = unpack_swen_output(swen(low))
                rec = rec.clamp(0, 1)
                if s1 is None:
                    s1 = rec
                s1 = s1.clamp(0, 1)

                grid = torch.cat([low[:4], s1[:4], rec[:4], gt[:4]], dim=0)
                save_image(grid, save_dir / "samples" / f"stage3_epoch_{epoch:04d}.png", nrow=4)

        with open(log_csv, "a", newline="") as f:
            csv.writer(f).writerow([
                epoch, round(epoch_time, 3),
                meters["E_total"].avg,
                meters["recon"].avg,
                meters["hf"].avg,
                meters["s1"].avg,
                meters["exp"].avg,
                meters["l1"].avg,
                meters["ssim"].avg,
            ])

        save_checkpoint(
            save_dir / "weights", "latest.pth", epoch, global_step,
            E=swen.state_dict(),
            opt_E=opt_E.state_dict(),
            scaler=scaler.state_dict() if scaler else None,
            args=vars(args)
        )

        score = meters["E_total"].avg
        if score < best_score:
            best_score = score
            save_checkpoint(
                save_dir / "weights", "best.pth", epoch, global_step,
                E=swen.state_dict(),
                opt_E=opt_E.state_dict(),
                scaler=scaler.state_dict() if scaler else None,
                args=vars(args)
            )
            print(f"  New best E! score={best_score:.6f}")

        if epoch % args.save_every == 0:
            save_checkpoint(
                save_dir / "weights", f"epoch_{epoch:04d}.pth", epoch, global_step,
                E=swen.state_dict(),
                opt_E=opt_E.state_dict(),
                scaler=scaler.state_dict() if scaler else None,
                args=vars(args)
            )

        print(
            f"[Stage3-E] Epoch {epoch:03d}/{args.epochs:03d} | "
            f"E_total {meters['E_total'].avg:.4f} | "
            f"Recon {meters['recon'].avg:.4f} | "
            f"HF {meters['hf'].avg:.4f}"
        )
