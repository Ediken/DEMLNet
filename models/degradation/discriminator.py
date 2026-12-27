import torch.nn as nn
from torch.nn.utils import spectral_norm

class Discriminator(nn.Module):
    """PatchGAN discriminator used during degradation training."""

    def __init__(self, in_chn=3, nf=64):
        super().__init__()
        self.model = nn.Sequential(
            spectral_norm(nn.Conv2d(in_chn, nf, 4, 2, 1)), nn.LeakyReLU(0.2, True),
            spectral_norm(nn.Conv2d(nf, nf * 2, 4, 2, 1)), nn.LeakyReLU(0.2, True),
            spectral_norm(nn.Conv2d(nf * 2, nf * 4, 4, 2, 1)), nn.LeakyReLU(0.2, True),
            spectral_norm(nn.Conv2d(nf * 4, nf * 8, 4, 1, 1)), nn.LeakyReLU(0.2, True),
            spectral_norm(nn.Conv2d(nf * 8, 1, 4, 1, 1))
        )

    def forward(self, x):
        return self.model(x)
