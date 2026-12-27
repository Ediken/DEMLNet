"""Wavelet encoder and decoder blocks used by WDG."""

import torch
import torch.nn as nn

from models.degradation.illumination_modulation_block import IMB
from models.degradation.wavelet import DWT, IWT


class WaveletDownBlock(nn.Module):
    def __init__(self, channels, num_imb=1):
        super().__init__()
        self.dwt = DWT()
        self.low_frequency_blocks = nn.Sequential(
            *[IMB(channels) for _ in range(num_imb)]
        )

    def forward(self, x):
        low, high_hl, high_lh, high_hh = self.dwt(x)
        low = self.low_frequency_blocks(low)
        return low, high_hl, high_lh, high_hh


class WaveletUpBlock(nn.Module):
    """Modulate the low-frequency input with IMBs before IWT reconstruction."""

    def __init__(self, channels, num_imb=1):
        super().__init__()
        self.low_frequency_blocks = nn.Sequential(
            *[IMB(channels) for _ in range(num_imb)]
        )
        self.iwt = IWT()

    def forward(self, low, high_hl, high_lh, high_hh):
        low = self.low_frequency_blocks(low)
        subbands = torch.cat((low, high_hl, high_lh, high_hh), dim=1)
        return self.iwt(subbands)
