"""SNR-guided wavelet refinement in S-WEN (Eqs. 18–21)."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.enhancement.haar_wavelet_transform import HaarDWT, HaarIWT


class SNRGuidedWaveletRefinement(nn.Module):
    """
    S2: SNR-guided Wavelet Refinement.

    This parameter-free stage implements Eqs. (38)-(45): dark low-SNR
    regions receive stronger low-frequency compensation, while unreliable
    high-frequency responses are attenuated by an SNR-derived gate.
    """
    def __init__(self, alpha=0.35, hf_min=0.5):
        super(SNRGuidedWaveletRefinement, self).__init__()

        self.dwt = HaarDWT()
        self.iwt = HaarIWT()

        self.alpha = alpha
        self.hf_min = hf_min

    def forward(self, x_s1, snr):
        B, C, H, W = x_s1.shape

        # Decompose the stage-one output into Haar subbands.
        LL, LH, HL, HH = self.dwt(x_s1)

        # Resize the SNR map to the subband resolution.
        snr_down = F.interpolate(
            snr,
            size=LL.shape[-2:],
            mode='bilinear',
            align_corners=False
        )
        snr_down = torch.clamp(snr_down, 0.0, 1.0)

        # Haar LL is normalized to [0, 1] before Eq. (42), then restored.
        LL_norm = torch.clamp(LL / 2.0, 0.0, 1.0)

        # Dark, low-SNR regions receive stronger low-frequency compensation.
        gray = x_s1[:, 0:1, :, :] * 0.299 + x_s1[:, 1:2, :, :] * 0.587 + x_s1[:, 2:3, :, :] * 0.114
        dark_map = torch.clamp((0.6 - gray) / 0.6, 0.0, 1.0)
        dark_down = F.interpolate(
            dark_map,
            size=LL.shape[-2:],
            mode='bilinear',
            align_corners=False
        )

        low_guidance = dark_down * (1.0 - snr_down)

        LL_refine_norm = LL_norm + self.alpha * low_guidance * LL_norm * (1.0 - LL_norm)

        LL_refine = LL_refine_norm * 2.0

        # High-SNR regions retain more detail; low-SNR responses are gated.
        hf_gate = self.hf_min + (1.0 - self.hf_min) * snr_down

        LH_refine = LH * hf_gate
        HL_refine = HL * hf_gate
        HH_refine = HH * hf_gate

        # Reconstruct the refined subbands.
        out = self.iwt(LL_refine, LH_refine, HL_refine, HH_refine)

        # Remove any padding introduced for odd input dimensions.
        out = out[:, :, :H, :W]

        info = {
            'snr_down': snr_down,
            'low_guidance': low_guidance,
            'hf_gate': hf_gate,
            'LL_refine': LL_refine,
            'LH_refine': LH_refine,
            'HL_refine': HL_refine,
            'HH_refine': HH_refine
        }

        return out, info
