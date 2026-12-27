import functools
from math import exp

import torch
import torch.nn as nn
import torch.nn.functional as F


def reduce_loss(loss, reduction):
    if reduction == "none":
        return loss
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    raise ValueError(f"Unsupported reduction mode: {reduction}")


def weight_reduce_loss(loss, weight=None, reduction="mean"):
    if weight is not None:
        assert weight.dim() == loss.dim()
        assert weight.size(1) == 1 or weight.size(1) == loss.size(1)
        loss = loss * weight

    if weight is None or reduction == "sum":
        loss = reduce_loss(loss, reduction)
    elif reduction == "mean":
        if weight.size(1) > 1:
            weight_sum = weight.sum()
        else:
            weight_sum = weight.sum() * loss.size(1)
        loss = loss.sum() / torch.clamp(weight_sum, min=1e-6)

    return loss


def weighted_loss(loss_func):
    @functools.wraps(loss_func)
    def wrapper(pred, target, weight=None, reduction="mean", **kwargs):
        loss = loss_func(pred, target, **kwargs)
        return weight_reduce_loss(loss, weight, reduction)

    return wrapper


@weighted_loss
def l1_loss(pred, target):
    return F.l1_loss(pred, target, reduction="none")


class L1Loss(nn.Module):
    def __init__(self, loss_weight=1.0, reduction="mean"):
        super().__init__()
        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred, target, weight=None, **kwargs):
        return self.loss_weight * l1_loss(
            pred,
            target,
            weight=weight,
            reduction=self.reduction,
        )


def gaussian(window_size, sigma):
    values = [
        exp(-((x - window_size // 2) ** 2) / float(2 * sigma ** 2))
        for x in range(window_size)
    ]
    gauss = torch.tensor(values, dtype=torch.float32)
    return gauss / gauss.sum()


def create_window(window_size, channel=1):
    one_d = gaussian(window_size, 1.5).unsqueeze(1)
    two_d = one_d.mm(one_d.t()).float().unsqueeze(0).unsqueeze(0)
    window = two_d.expand(channel, 1, window_size, window_size).contiguous()
    return window


def map_ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = (
        F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel)
        - mu1_sq
    )
    sigma2_sq = (
        F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel)
        - mu2_sq
    )
    sigma12 = (
        F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel)
        - mu1_mu2
    )

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )

    if size_average:
        return ssim_map.mean()
    return ssim_map.mean(1).mean(1).mean(1)


class SSIM(nn.Module):
    def __init__(self, window_size=11, size_average=True, weight=1.0):
        super().__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = 1
        self.weight = weight
        self.register_buffer("window", create_window(window_size, self.channel))

    def forward(self, img1, img2):
        _, channel, _, _ = img1.size()

        if channel == self.channel and self.window.dtype == img1.dtype:
            window = self.window
        else:
            window = create_window(self.window_size, channel)
            window = window.to(device=img1.device, dtype=img1.dtype)
            self.window = window
            self.channel = channel

        return (
            1.0
            - map_ssim(
                img1,
                img2,
                window,
                self.window_size,
                channel,
                self.size_average,
            )
        ) * self.weight


class ReconstructionLoss(nn.Module):
    def __init__(self, l1_weight=1.0, ssim_weight=0.5):
        super().__init__()
        self.l1_loss = L1Loss(loss_weight=l1_weight, reduction="mean")
        self.ssim_loss = SSIM(weight=ssim_weight)

    def forward(self, pred_raw, pred_vis, target):
        loss_l1 = self.l1_loss(pred_raw, target)
        loss_ssim = self.ssim_loss(pred_vis, target)
        loss_recon = loss_l1 + loss_ssim

        return loss_recon, {
            "recon": loss_recon,
            "l1": loss_l1,
            "ssim": loss_ssim,
        }


class AdversarialLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.criterion = nn.BCEWithLogitsLoss()

    def generator_loss(self, pred_fake):
        return self.criterion(pred_fake, torch.ones_like(pred_fake))

    def discriminator_loss(self, pred_real, pred_fake):
        loss_real = self.criterion(pred_real, torch.ones_like(pred_real))
        loss_fake = self.criterion(pred_fake, torch.zeros_like(pred_fake))
        return 0.5 * (loss_real + loss_fake)
