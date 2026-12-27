"""Degradation modules for DEMLNet."""

from .discriminator import Discriminator
from .illumination_modulation_block import IMB, IlluminationModulationBlock
from .udp import UDP, UAVDegradationPrior
from .wdg import WDG, WaveletDegradationGenerator

__all__ = [
    "Discriminator",
    "IMB",
    "IlluminationModulationBlock",
    "UDP",
    "UAVDegradationPrior",
    "WDG",
    "WaveletDegradationGenerator",
]
