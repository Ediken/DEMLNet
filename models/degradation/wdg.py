"""Wavelet Degradation Generator (WDG) from DEMLNet."""

import torch
import torch.nn as nn

from models.degradation.udp import UDP
from models.degradation.wavelet_encoding_decoding import WaveletDownBlock, WaveletUpBlock

class WaveletDegradationGenerator(nn.Module):
    """Generate recoverable pseudo-low-light images from normal-light inputs."""

    def __init__(
        self,
        in_chn=3,
        wf=48,
        num_imb=(3, 2, 1),
        a_min=0.16,
        a_max=0.75,
        color_strength=0.04,
        noise_strength=0.01,
    ):
        super().__init__()

        self.a_min = a_min
        self.a_max = a_max
        self.color_strength = color_strength
        self.noise_strength = noise_strength

        # Three encoder stages use IMB depths of 3, 2, and 1 by default.
        self.conv_01 = nn.Conv2d(in_chn, wf, 3, 1, 1)
        self.down1 = WaveletDownBlock(wf, num_imb=num_imb[0])
        self.down2 = WaveletDownBlock(wf, num_imb=num_imb[1])
        self.down3 = WaveletDownBlock(wf, num_imb=num_imb[2])

        # Apply IMBs to the low-frequency stream before each inverse wavelet step.
        self.up3 = WaveletUpBlock(wf, num_imb=num_imb[2])
        self.up2 = WaveletUpBlock(wf, num_imb=num_imb[1])
        self.up1 = WaveletUpBlock(wf, num_imb=num_imb[0])

        # Predict the bounded brightness attenuation, color modulation, and additive residual perturbation.
        self.head_A = nn.Conv2d(wf, 1, 3, 1, 1)
        self.head_C = nn.Conv2d(wf, in_chn, 3, 1, 1)
        self.head_N = nn.Conv2d(wf, in_chn, 3, 1, 1)

        self.uav_prior = UDP(vignette_strength=0.035)

        self._initialize_degradation_factor_heads()

    def _initialize_degradation_factor_heads(self):
        """Initialize WDG as mild darkening without color/noise shifts."""
        nn.init.zeros_(self.head_A.weight)
        nn.init.constant_(self.head_A.bias, 0.0)
        nn.init.zeros_(self.head_C.weight)
        nn.init.zeros_(self.head_C.bias)
        nn.init.zeros_(self.head_N.weight)
        nn.init.zeros_(self.head_N.bias)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        """Map training archive keys to the named IMB modules."""
        remapped = {}
        for key, value in state_dict.items():
            if key in ("up3.conv.weight", "up3.conv.bias"):
                # The archived bottleneck projection was only used for visualization.
                continue
            mapped = key.replace(".l_blk.", ".low_frequency_blocks.")
            mapped = mapped.replace(".channel_attn.1.conv_du.0.", ".channel_attn.1.body.1.")
            mapped = mapped.replace(".channel_attn.1.conv_du.2.", ".channel_attn.1.body.3.")
            if mapped in remapped:
                raise ValueError(f"Duplicate WDG checkpoint key after remapping: {mapped}")
            remapped[mapped] = value
        return super().load_state_dict(remapped, strict=strict, assign=assign)

    def wavelet_degradation_feature_generation(self, I_n):
        """Compute the degradation feature F_d with the wavelet encoder and decoder."""
        F_0 = self.conv_01(I_n)
        low1, h_HL1, h_LH1, h_HH1 = self.down1(F_0)
        low2, h_HL2, h_LH2, h_HH2 = self.down2(low1)
        low3, h_HL3, h_LH3, h_HH3 = self.down3(low2)

        rec3 = self.up3(low3, h_HL3, h_LH3, h_HH3)
        rec2 = self.up2(rec3, h_HL2, h_LH2, h_HH2)
        return self.up1(rec2, h_HL1, h_LH1, h_HH1)

    def factorized_degradation_synthesis(self, I_n, F_d, return_aux=False):
        """Predict A, C, and N and apply UDP to synthesize I_l (Eqs. 2–6)."""
        A = self.a_min + (self.a_max - self.a_min) * torch.sigmoid(self.head_A(F_d))
        C = 1.0 + self.color_strength * torch.tanh(self.head_C(F_d))
        N = self.noise_strength * torch.tanh(self.head_N(F_d))
        I_l, udp_factors = self.uav_prior(I_n, A, C, N)
        if return_aux:
            return I_l, {"A": A, "C": C, "N": N, **udp_factors}
        return I_l

    def forward(self, x, return_aux=False):
        """Map a normal-light input I_n to synthetic low light I_l."""
        F_d = self.wavelet_degradation_feature_generation(x)
        return self.factorized_degradation_synthesis(x, F_d, return_aux=return_aux)


WDG = WaveletDegradationGenerator
