import torch.nn as nn
from models.degradation.wavelet import DWT


class HighFrequencyConsistencyLoss(nn.Module):
    """Measure high-frequency consistency across Haar subbands."""

    def __init__(self):
        super().__init__()
        self.dwt = DWT()
        self.l1 = nn.L1Loss()

    def forward(self, fake, real):
        _, fhl, flh, fhh = self.dwt(fake)
        _, rhl, rlh, rhh = self.dwt(real)
        return self.l1(fhl, rhl) + self.l1(flh, rlh) + self.l1(fhh, rhh)
