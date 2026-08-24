import torch
import torch.nn as nn

from ldm.modules.diffusionmodules.model import Encoder
from ldm.modules.distributions.distributions import DiagonalGaussianDistribution


class AutoencoderKLEncoder(nn.Module):
    """Encoder-only subset of AutoencoderKL used by RobustHAC.

    State-dict names for ``encoder`` and ``quant_conv`` match the original
    AutoencoderKL, so those checkpoint weights load without renaming.
    """

    def __init__(self, ddconfig, embed_dim: int, **_unused):
        super().__init__()
        if not bool(ddconfig.get("double_z", False)):
            raise ValueError("AutoencoderKLEncoder requires ddconfig.double_z=true")
        self.encoder = Encoder(**ddconfig)
        self.quant_conv = nn.Conv2d(2 * int(ddconfig["z_channels"]), 2 * int(embed_dim), kernel_size=1)
        self.embed_dim = int(embed_dim)

    def encode(self, image: torch.Tensor) -> DiagonalGaussianDistribution:
        moments = self.quant_conv(self.encoder(image))
        return DiagonalGaussianDistribution(moments)
