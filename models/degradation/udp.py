"""Fixed UAV degradation prior (UDP)."""

import torch
import torch.nn as nn


class UAVVignetting(nn.Module):
    """Generate the fixed quadratic mild-vignetting map in Eq. (5)."""

    def __init__(self, strength=0.18, learnable=False):
        super(UAVVignetting, self).__init__()

        if learnable:
            self.strength = nn.Parameter(torch.tensor(float(strength)))
        else:
            self.register_buffer("strength", torch.tensor(float(strength)))

    def forward(self, x):
        b, c, h, w = x.shape
        device = x.device
        dtype = x.dtype

        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype),
            torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype),
            indexing="ij"
        )

        rr = torch.sqrt(xx ** 2 + yy ** 2)
        rr = rr / (rr.max() + 1e-6)

        strength = torch.clamp(self.strength, 0.0, 0.5)

        V = 1.0 - strength * (rr ** 2)
        V = torch.clamp(V, 0.5, 1.0)

        return V.view(1, 1, h, w).repeat(b, 1, 1, 1)


class UAVDegradationPrior(nn.Module):
    """Apply a fixed spatial illumination prior.

    Mild quadratic vignetting modulates the predicted attenuation map. The
    bounded factor ``N`` represents additive residual perturbation.
    """

    def __init__(self, vignette_strength=0.035):
        super().__init__()
        self.vignetting = UAVVignetting(
            strength=vignette_strength,
            learnable=False,
        )

    def forward(self, x, A, C, N):
        V = self.vignetting(x)
        A_uav = A * V
        A_uav = torch.clamp(A_uav, 0.0, 1.0)
        fake_low = torch.clamp(x * A_uav * C + N, 0.0, 1.0)

        aux = {
            "V": V,
            "A_uav": A_uav,
        }

        return fake_low, aux

UDP = UAVDegradationPrior
