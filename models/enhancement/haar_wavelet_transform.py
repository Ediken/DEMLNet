"""Haar discrete and inverse wavelet transforms used by S-WEN."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class HaarDWT(nn.Module):
    """Two-dimensional Haar wavelet transform."""

    def __init__(self):
        super(HaarDWT, self).__init__()

    def forward(self, x):
        # Reflect-pad odd spatial dimensions before downsampling.
        B, C, H, W = x.shape
        pad_h = H % 2
        pad_w = W % 2

        if pad_h != 0 or pad_w != 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')

        # Split the input into the four spatial sampling positions.
        x01 = x[:, :, 0::2, :] / 2.0
        x02 = x[:, :, 1::2, :] / 2.0

        x1 = x01[:, :, :, 0::2]
        x2 = x02[:, :, :, 0::2]
        x3 = x01[:, :, :, 1::2]
        x4 = x02[:, :, :, 1::2]

        LL = x1 + x2 + x3 + x4
        LH = -x1 + x2 - x3 + x4
        HL = -x1 - x2 + x3 + x4
        HH = x1 - x2 - x3 + x4

        return LL, LH, HL, HH


class HaarIWT(nn.Module):
    """Inverse two-dimensional Haar wavelet transform."""

    def __init__(self):
        super(HaarIWT, self).__init__()

    def forward(self, LL, LH, HL, HH):
        B, C, H, W = LL.shape

        x = torch.zeros(
            B, C, H * 2, W * 2,
            dtype=LL.dtype,
            device=LL.device
        )

        x[:, :, 0::2, 0::2] = (LL - LH - HL + HH) / 2.0
        x[:, :, 1::2, 0::2] = (LL + LH - HL - HH) / 2.0
        x[:, :, 0::2, 1::2] = (LL - LH + HL - HH) / 2.0
        x[:, :, 1::2, 1::2] = (LL + LH + HL + HH) / 2.0

        return x
