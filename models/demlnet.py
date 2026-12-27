"""DEMLNet model composition."""

import torch.nn as nn

from models.degradation.discriminator import Discriminator
from models.degradation.wdg import WDG
from models.enhancement.swen import SWEN


class DEMLNet(nn.Module):
    """Container for the three training-time components of DEMLNet.

    During inference, :meth:`enhance` evaluates S-WEN only. WDG and the
    discriminator are used during training.
    """

    def __init__(self, swen_features=16):
        super().__init__()
        self.wdg = WDG()
        self.swen = SWEN(nf=swen_features)
        self.discriminator = Discriminator()

    def degrade(self, normal_light, return_aux=False):
        return self.wdg(normal_light, return_aux=return_aux)

    def enhance(self, low_light):
        return self.swen(low_light)

    def discriminate(self, image):
        return self.discriminator(image)

    def forward(self, low_light):
        """Run the inference path (S-WEN only)."""
        return self.enhance(low_light)
