import torch
import torch.nn as nn


class CLIPTextEncoderOnly(nn.Module):
    def __init__(self, clip_model):
        super().__init__()

        self.token_embedding = clip_model.token_embedding
        self.positional_embedding = clip_model.positional_embedding
        self.transformer = clip_model.transformer
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection

        self.context_length = clip_model.context_length
        self.vocab_size = clip_model.vocab_size

    @property
    def dtype(self):
        try:
            return next(self.parameters()).dtype
        except StopIteration:
            return torch.float32

    @property
    def device(self):
        try:
            return next(self.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    def encode_text(self, text):
        dtype = self.token_embedding.weight.dtype
        device = text.device

        x = self.token_embedding(text).to(dtype=dtype)
        pos_embed = self.positional_embedding.to(device=device, dtype=dtype)

        x = x + pos_embed
        x = x.permute(1, 0, 2)
        x = self.transformer(x)
        x = x.permute(1, 0, 2)
        x = self.ln_final(x).to(dtype=dtype)
        x = x[torch.arange(x.shape[0], device=x.device), text.argmax(dim=-1)]

        text_projection = self.text_projection.to(device=x.device, dtype=x.dtype)

        x = x @ text_projection
        return x

    def forward(self, text):
        return self.encode_text(text)