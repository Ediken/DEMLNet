"""SNR-guided Wavelet Enhancement Network (S-WEN) from DEMLNet."""

import functools

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.enhancement import residual_blocks
from models.enhancement.low_frequency_subband_enhancement import LowFrequencySubbandEnhancement
from models.enhancement.snr_guided_wavelet_refinement import SNRGuidedWaveletRefinement


def gaussian_blur_2d(x, kernel_size=5, sigma=1.5):
    """Apply a fixed per-channel Gaussian blur without an external dependency."""
    radius = kernel_size // 2
    coordinates = torch.arange(
        -radius, radius + 1, device=x.device, dtype=x.dtype
    )
    kernel_1d = torch.exp(-(coordinates**2) / (2.0 * sigma**2))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    kernel_2d = kernel_2d.expand(x.shape[1], 1, kernel_size, kernel_size)
    padded = F.pad(x, (radius, radius, radius, radius), mode="reflect")
    return F.conv2d(padded, kernel_2d, groups=x.shape[1])

class SNRGuidedWaveletEnhancementNetwork(nn.Module):
    """Enhance low-light UAV images; this is the inference branch of DEMLNet."""

    def __init__(self, nf=16):
        super().__init__()

        self.low_frequency_enhancement = LowFrequencySubbandEnhancement(
            mid_channels=16,
            num_blocks=4,
            m_min=0.16,
            m_max=1.0,
        )
        self.snr_guided_refinement = SNRGuidedWaveletRefinement(
            alpha=0.35,
            hf_min=0.5,
        )

        self.nf = nf
        residual_block = functools.partial(residual_blocks.ResidualBlockNoBN, nf=nf)

        self.conv_first_1 = nn.Conv2d(3 * 2, nf, 3, 1, 1, bias=True)
        self.conv_first_2 = nn.Conv2d(nf, nf, 3, 2, 1, bias=True)
        self.conv_first_3 = nn.Conv2d(nf, nf, 3, 2, 1, bias=True)

        self.feature_extraction = residual_blocks.make_layer(residual_block, 1)
        self.recon_trunk = residual_blocks.make_layer(residual_block, 1)

        self.upconv1 = nn.Conv2d(nf * 2, nf * 4, 3, 1, 1, bias=True)
        self.upconv2 = nn.Conv2d(nf * 2, nf * 4, 3, 1, 1, bias=True)
        self.pixel_shuffle = nn.PixelShuffle(2)
        self.HRconv = nn.Conv2d(nf * 2, nf, 3, 1, 1, bias=True)
        self.conv_last = nn.Conv2d(nf, 3, 3, 1, 1, bias=True)

        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

    @staticmethod
    def _remap_legacy_state_dict(state_dict):
        """Map legacy module prefixes to the current S-WEN names."""
        remapped = {}
        for key, value in state_dict.items():
            if key.startswith("WaveS1."):
                key = "low_frequency_enhancement." + key[len("WaveS1.") :]
            elif key.startswith("WaveS2."):
                key = "snr_guided_refinement." + key[len("WaveS2.") :]
            remapped[key] = value
        return remapped

    def load_state_dict(self, state_dict, strict=True, assign=False):
        state_dict = self._remap_legacy_state_dict(state_dict)
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def compute_snr_guidance_map(self, I_s1):
        """Compute the image-wise normalized reliability map M_snr (Eq. 17)."""
        smooth = gaussian_blur_2d(I_s1, kernel_size=5, sigma=1.5)
        Y = I_s1[:, 0:1] * 0.299 + I_s1[:, 1:2] * 0.587 + I_s1[:, 2:3] * 0.114
        Y_smooth = smooth[:, 0:1] * 0.299 + smooth[:, 1:2] * 0.587 + smooth[:, 2:3] * 0.114

        M_snr = torch.div(Y_smooth, torch.abs(Y - Y_smooth) + 0.015)
        image_max = torch.max(M_snr.view(M_snr.shape[0], -1), dim=1)[0]
        M_snr = M_snr / (image_max.view(-1, 1, 1, 1) + 0.0001)
        return M_snr.clamp(0.0, 1.0).float()

    def spatial_domain_residual_reconstruction(self, I_c, X_l):
        """Reconstruct I_e from the wavelet-refined result and original input (Eq. 22)."""
        _, _, height, width = X_l.shape
        pad_h = -height % 8
        pad_w = -width % 8
        if pad_h or pad_w:
            I_c = F.pad(I_c, (0, pad_w, 0, pad_h), "reflect")
            X_l = F.pad(X_l, (0, pad_w, 0, pad_h), "reflect")

        features_1 = self.lrelu(self.conv_first_1(torch.cat((I_c, X_l), dim=1)))
        features_2 = self.lrelu(self.conv_first_2(features_1))
        features_3 = self.lrelu(self.conv_first_3(features_2))

        residual = self.recon_trunk(self.feature_extraction(features_3))
        residual = torch.cat([residual, features_3], dim=1)
        residual = self.lrelu(self.pixel_shuffle(self.upconv1(residual)))
        residual = torch.cat([residual, features_2], dim=1)
        residual = self.lrelu(self.pixel_shuffle(self.upconv2(residual)))
        residual = torch.cat([residual, features_1], dim=1)
        residual = self.conv_last(self.lrelu(self.HRconv(residual)))

        I_e = I_c + residual
        return I_e[:, :, :height, :width].clamp(0.0, 1.0)

    def forward(self, x):
        """Return the enhanced image I_e, M_LL, I_s1, and M_snr."""
        I_s1, wavelet_info = self.low_frequency_enhancement(x, return_intermediate=True)
        M_snr = self.compute_snr_guidance_map(I_s1)
        I_c, _ = self.snr_guided_refinement(I_s1, M_snr)
        I_e = self.spatial_domain_residual_reconstruction(I_c, x)
        return I_e, wavelet_info["M_LL"], I_s1, M_snr


SWEN = SNRGuidedWaveletEnhancementNetwork
