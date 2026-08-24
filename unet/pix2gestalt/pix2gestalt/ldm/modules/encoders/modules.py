import clip
import kornia
import torch
import torch.nn as nn


class FrozenCLIPImageEmbedder(nn.Module):
    """CLIP ViT-L/14 image encoder used by Pix2Gestalt conditioning."""

    def __init__(self, model: str = "ViT-L/14", jit: bool = False, device: str = "cpu", antialias: bool = False):
        super().__init__()
        self.model, _ = clip.load(name=model, device=device, jit=jit)
        if hasattr(self.model, "transformer"):
            del self.model.transformer
        self.antialias = bool(antialias)
        self.register_buffer("mean", torch.tensor([0.48145466, 0.4578275, 0.40821073]), persistent=False)
        self.register_buffer("std", torch.tensor([0.26862954, 0.26130258, 0.27577711]), persistent=False)

    def preprocess(self, image: torch.Tensor) -> torch.Tensor:
        image = kornia.geometry.resize(
            image,
            (224, 224),
            interpolation="bicubic",
            align_corners=True,
            antialias=self.antialias,
        )
        image = (image + 1.0) / 2.0
        return kornia.enhance.normalize(image, self.mean, self.std)

    def forward(self, image):
        if isinstance(image, list):
            device = self.model.visual.conv1.weight.device
            return torch.zeros(1, 768, device=device)
        return self.model.encode_image(self.preprocess(image)).float()

    def encode(self, image: torch.Tensor) -> torch.Tensor:
        return self(image).unsqueeze(1)
