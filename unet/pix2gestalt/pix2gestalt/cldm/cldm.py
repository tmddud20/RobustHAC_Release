from typing import Mapping

import numpy as np
import torch
import torch.nn as nn

from ldm.modules.diffusionmodules.openaimodel import UNetModel
from ldm.modules.diffusionmodules.util import extract_into_tensor, make_beta_schedule, timestep_embedding
from ldm.modules.distributions.distributions import DiagonalGaussianDistribution
from ldm.util import instantiate_from_config


class DPControlledUnet(UNetModel):
    """Original Pix2Gestalt multiscale-feature U-Net contract.

    It returns four decoder features instead of a 4-channel epsilon prediction:
    ``[320@32, 640@16, 1280@8, 1280@4]`` for a 256px input.
    """

    def forward(self, x, timesteps=None, context=None, y=None, **_unused):
        if (y is not None) != (self.num_classes is not None):
            raise ValueError("y must be provided iff the U-Net is class-conditional")

        skip_features = []
        with torch.no_grad():
            time_embedding = timestep_embedding(timesteps, self.model_channels, repeat_only=False)
            embedding = self.time_embed(time_embedding)
            if self.num_classes is not None:
                embedding = embedding + self.label_emb(y)

            hidden = x.type(self.dtype)
            for block in self.input_blocks:
                hidden = block(hidden, embedding, context)
                skip_features.append(hidden)
            hidden = self.middle_block(hidden, embedding, context)

        multiscale = []
        for output_index, block in enumerate(self.output_blocks):
            hidden = torch.cat([hidden, skip_features.pop()], dim=1)
            hidden = block(hidden, embedding, context)
            if output_index in (1, 4, 7):
                multiscale.append(hidden)

        hidden = hidden.type(x.dtype)
        multiscale.append(hidden)
        return multiscale[::-1]


class DiffusionWrapper(nn.Module):
    """Keeps the original ``model.diffusion_model`` checkpoint key layout."""

    def __init__(self, unet_config):
        super().__init__()
        self.diffusion_model = instantiate_from_config(unet_config)


class ControlLDM(nn.Module):
    """Feature-only Pix2Gestalt model used by RobustHAC.

    Removed: ControlNet, DDIM/PLMS sampling, image decoding, Lightning training,
    datasets, logging, EMA, callbacks, losses, and optimizer code.
    """

    def __init__(
        self,
        unet_config,
        first_stage_config,
        cond_stage_config,
        timesteps: int = 1000,
        beta_schedule: str = "linear",
        linear_start: float = 1e-4,
        linear_end: float = 2e-2,
        cosine_s: float = 8e-3,
        scale_factor: float = 1.0,
        channels: int = 4,
        **_unused,
    ):
        super().__init__()
        self.model = DiffusionWrapper(unet_config)
        self.first_stage_model = instantiate_from_config(first_stage_config)
        self.cond_stage_model = instantiate_from_config(cond_stage_config)
        self.cc_projection = nn.Linear(768, 768)
        nn.init.eye_(self.cc_projection.weight)
        nn.init.zeros_(self.cc_projection.bias)

        self.scale_factor = float(scale_factor)
        self.channels = int(channels)
        self.num_timesteps = int(timesteps)
        self._register_schedule(beta_schedule, linear_start, linear_end, cosine_s)

    def _register_schedule(self, beta_schedule: str, linear_start: float, linear_end: float, cosine_s: float) -> None:
        betas = make_beta_schedule(
            beta_schedule,
            self.num_timesteps,
            linear_start=linear_start,
            linear_end=linear_end,
            cosine_s=cosine_s,
        )
        alphas_cumprod = np.cumprod(1.0 - betas, axis=0)
        self.register_buffer("betas", torch.tensor(betas, dtype=torch.float32))
        self.register_buffer("alphas_cumprod", torch.tensor(alphas_cumprod, dtype=torch.float32))
        self.register_buffer("sqrt_alphas_cumprod", torch.tensor(np.sqrt(alphas_cumprod), dtype=torch.float32))
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod",
            torch.tensor(np.sqrt(1.0 - alphas_cumprod), dtype=torch.float32),
        )

    def encode_first_stage(self, image: torch.Tensor) -> DiagonalGaussianDistribution:
        return self.first_stage_model.encode(image)

    def get_first_stage_encoding(self, posterior_or_tensor):
        if isinstance(posterior_or_tensor, DiagonalGaussianDistribution):
            latent = posterior_or_tensor.sample()
        elif torch.is_tensor(posterior_or_tensor):
            latent = posterior_or_tensor
        else:
            raise TypeError(f"Unsupported first-stage output: {type(posterior_or_tensor).__name__}")
        return self.scale_factor * latent

    def get_learned_conditioning(self, image: torch.Tensor) -> torch.Tensor:
        if hasattr(self.cond_stage_model, "encode"):
            return self.cond_stage_model.encode(image)
        return self.cond_stage_model(image)

    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return (
            extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

    def apply_model(self, x_noisy: torch.Tensor, timestep: torch.Tensor, condition: Mapping[str, list]):
        if not isinstance(condition, Mapping):
            raise TypeError("condition must be a mapping with c_concat and c_crossattn")
        concat = condition.get("c_concat")
        cross = condition.get("c_crossattn")
        if not concat or not cross:
            raise ValueError("Both c_concat and c_crossattn are required")
        x_conditioned = torch.cat([x_noisy] + list(concat), dim=1)
        context = torch.cat(list(cross), dim=1).float()
        return self.model.diffusion_model(x_conditioned, timestep, context=context)
