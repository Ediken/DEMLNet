"""Low-frequency subband enhancement in S-WEN (Eqs. 15–16)."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.enhancement.haar_wavelet_transform import HaarDWT, HaarIWT


class LightweightResidualBlock(nn.Module):
    """Lightweight residual block with depthwise spatial filtering."""

    def __init__(self, channels):
        super(LightweightResidualBlock, self).__init__()

        hidden = channels * 2

        self.body = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, stride=1, padding=0, bias=True),
            nn.LeakyReLU(0.1, inplace=True),

            nn.Conv2d(
                hidden, hidden,
                kernel_size=3,
                stride=1,
                padding=1,
                groups=hidden,
                bias=True
            ),
            nn.LeakyReLU(0.1, inplace=True),

            nn.Conv2d(hidden, channels, kernel_size=1, stride=1, padding=0, bias=True)
        )

    def forward(self, x):
        return x + self.body(x)


class LowFrequencyTransformMapEstimator(nn.Module):
    """Estimate the illumination transform map for the LL subband."""

    def __init__(self, mid_channels=16, num_blocks=4, m_min=0.25, m_max=1.0):
        super(LowFrequencyTransformMapEstimator, self).__init__()

        self.m_min = m_min
        self.m_max = m_max

        self.stem = nn.Sequential(
            nn.Conv2d(6, mid_channels, kernel_size=3, stride=1, padding=1, bias=True),
            nn.LeakyReLU(0.1, inplace=True)
        )

        self.blocks = nn.Sequential(
            *[LightweightResidualBlock(mid_channels) for _ in range(num_blocks)]
        )

        self.head = nn.Conv2d(mid_channels, 1, kernel_size=3, stride=1, padding=1, bias=True)

        # Bias M_LL toward one to limit brightening early in training.
        nn.init.constant_(self.head.bias, 1.5)

    def forward(self, LL, LH, HL, HH):
        hf_energy = torch.abs(LH) + torch.abs(HL) + torch.abs(HH)

        feat = torch.cat([LL, hf_energy], dim=1)

        out = self.stem(feat)
        out = self.blocks(out)
        raw = self.head(out)

        M_LL = self.m_min + (self.m_max - self.m_min) * torch.sigmoid(raw)

        return M_LL

class LowFrequencySubbandEnhancement(nn.Module):
    def __init__(self, mid_channels=16, num_blocks=4, m_min=0.25, m_max=1.0):
        super().__init__()
        self.dwt = HaarDWT()
        self.iwt = HaarIWT()
        self.ll_map_net = LowFrequencyTransformMapEstimator(
            mid_channels=mid_channels,
            num_blocks=num_blocks,
            m_min=m_min,
            m_max=m_max
        )

    def forward(self, x, return_intermediate=False):
        B, C, H, W = x.shape

        LL, LH, HL, HH = self.dwt(x)

        M_LL = self.ll_map_net(LL, LH, HL, HH)


        # Normalize the LL subband before computing highlight protection.
        ll_norm = torch.clamp(LL / 2.0, 0.0, 1.0)
        # The quadratic mask provides a smooth transition in bright regions.
        highlight_mask = torch.pow(ll_norm, 2.0)

        # Apply the learned illumination transform.
        LL_boosted = LL / (M_LL + 1e-8)

        # Preserve the original LL response in highlighted regions.
        LL_enh = (1.0 - highlight_mask) * LL_boosted + highlight_mask * LL


        out = self.iwt(LL_enh, LH, HL, HH)
        out = out[:, :, :H, :W]

        if return_intermediate:
            return out, {
                'LL': LL,
                'LH': LH,
                'HL': HL,
                'HH': HH,
                'M_LL': M_LL,
                'LL_enh': LL_enh
            }

        return out
