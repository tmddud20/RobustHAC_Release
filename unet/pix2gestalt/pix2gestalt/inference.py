from typing import Dict, Optional

import torch
import torch.nn.functional as F

from ldm.util import instantiate_from_config


def load_model_from_config(config, ckpt: str, device, verbose: bool = False):
    """Load the feature-extraction-only Pix2Gestalt model."""
    device = torch.device(device)
    print(f"Loading model from {ckpt}")
    checkpoint = torch.load(ckpt, map_location="cpu")

    state_dict = checkpoint.get("state_dict", checkpoint)
    model = instantiate_from_config(config.model)
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)

    if verbose and missing_keys:
        print("Missing keys:")
        print(missing_keys)
    if verbose and unexpected_keys:
        print("Unexpected keys:")
        print(unexpected_keys)

    model = model.to(device).eval()
    model.requires_grad_(False)
    return model


def _make_noise(reference: torch.Tensor, seed: Optional[int]) -> torch.Tensor:
    if seed is None:
        return torch.randn_like(reference)
    generator = torch.Generator(device=reference.device)
    generator.manual_seed(int(seed))
    return torch.randn(reference.shape, device=reference.device, dtype=reference.dtype, generator=generator)


def _validate_features(features) -> Dict[int, torch.Tensor]:
    if not isinstance(features, (list, tuple)) or len(features) != 4:
        description = type(features).__name__
        if torch.is_tensor(features):
            description += f"{tuple(features.shape)}"
        raise RuntimeError(
            "Pix2Gestalt must use cldm.cldm.DPControlledUnet and return four "
            f"multiscale features; got {description}"
        )

    expected_channels = (320, 640, 1280, 1280)
    validated: Dict[int, torch.Tensor] = {}
    for level, (feature, channels) in enumerate(zip(features, expected_channels)):
        if not torch.is_tensor(feature):
            raise TypeError(f"Feature level {level} is {type(feature).__name__}, not a tensor")
        if feature.ndim != 4 or feature.shape[1] != channels:
            raise RuntimeError(
                f"Feature level {level} expects [B,{channels},H,W], got {tuple(feature.shape)}"
            )
        validated[level] = feature.detach().float()
    return validated


@torch.no_grad()
def extract_pix2gestalt_features(
    model,
    rgb: torch.Tensor,
    visible_mask: torch.Tensor,
    prior_img_res: int = 256,
    timestep: int = 41,
    seed: Optional[int] = 42,
) -> Dict[int, torch.Tensor]:
    if rgb.ndim != 4 or rgb.shape[1] != 3:
        raise ValueError(f"rgb must be [B,3,H,W], got {tuple(rgb.shape)}")
    if visible_mask.ndim != 4 or visible_mask.shape[1] != 1:
        raise ValueError(f"visible_mask must be [B,1,H,W], got {tuple(visible_mask.shape)}")
    if rgb.shape[0] != visible_mask.shape[0]:
        raise ValueError("RGB and visible-mask batch sizes differ")

    resolution = int(prior_img_res)
    input_image = F.interpolate(rgb, size=(resolution, resolution), mode="bilinear", align_corners=False)
    mask_image = F.interpolate(
        (visible_mask > 0.5).to(rgb.dtype) * 2.0 - 1.0,
        size=(resolution, resolution),
        mode="nearest",
    ).repeat(1, 3, 1, 1)

    input_encoding = model.encode_first_stage(input_image).mode().detach()
    mask_encoding = model.encode_first_stage(mask_image).mode().detach()
    condition = {
        "c_crossattn": [model.cc_projection(model.get_learned_conditioning(input_image))],
        "c_concat": [torch.cat([input_encoding, mask_encoding], dim=1)],
    }

    x_start = model.get_first_stage_encoding(input_encoding).detach()
    timestep_tensor = torch.full(
        (x_start.shape[0],), int(timestep), device=x_start.device, dtype=torch.long
    )
    x_noisy = model.q_sample(
        x_start=x_start,
        t=timestep_tensor,
        noise=_make_noise(x_start, seed),
    )
    return _validate_features(model.apply_model(x_noisy, timestep_tensor, condition))


__all__ = ["load_model_from_config", "extract_pix2gestalt_features"]
