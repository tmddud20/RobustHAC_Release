# Copyright 2024 HuggingFace Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import clip
import warnings
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from diffusers.utils.torch_utils import randn_tensor
from diffusers.schedulers import KarrasDiffusionSchedulers
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from diffusers.utils import is_accelerate_available, is_accelerate_version
from diffusers.pipelines.controlnet.multicontrolnet import MultiControlNetModel
from diffusers.models import AutoencoderKL, ControlNetModel, UNet2DConditionModel
from diffusers.loaders import FromSingleFileMixin, LoraLoaderMixin, TextualInversionLoaderMixin


class Pipeline(
    DiffusionPipeline, TextualInversionLoaderMixin, LoraLoaderMixin, FromSingleFileMixin
):

    _optional_components = [
        "safety_checker",
        "feature_extractor",
        "clip_text_encoder",
        "clip_image_encoder",
        "controlnet",
    ]

    def __init__(
        self,
        vae: AutoencoderKL,
        clip_text_encoder=None,
        unet: UNet2DConditionModel = None,
        controlnet: Union[
            ControlNetModel,
            List[ControlNetModel],
            Tuple[ControlNetModel],
            MultiControlNetModel,
            None,
        ] = None,
        scheduler: KarrasDiffusionSchedulers = None,
        refer_clip_proj: Optional[nn.Linear] = None,
        clip_image_encoder=None,
        use_image_clip: bool = False,
        torch_dtype: torch.dtype = torch.float32,
    ):
        super().__init__()

        if isinstance(controlnet, (list, tuple)):
            controlnet = MultiControlNetModel(controlnet)

        self.register_modules(
            vae=vae,
            clip_text_encoder=clip_text_encoder,
            clip_image_encoder=clip_image_encoder,
            unet=unet,
            controlnet=controlnet,
            refer_clip_proj=refer_clip_proj,
            scheduler=scheduler,
        )
        self.register_to_config(use_image_clip=use_image_clip)
        self.torch_dtype = torch_dtype
        self.vae_scale_factor = 2 ** (len(self.vae.config.block_out_channels) - 1)
        self.last_dft_stats = self._empty_dft_stats()

    def _first_param_dtype(self, module, fallback=torch.float32):
        if module is None:
            return fallback
        try:
            return next(module.parameters()).dtype
        except StopIteration:
            return fallback

    def _first_param_device(self, module, fallback=None):
        if module is None:
            return fallback
        try:
            return next(module.parameters()).device
        except StopIteration:
            return fallback

    def _main_device(self, generator=None):
        devices = []
        for module in [
            self.unet,
            self.vae,
            self.clip_image_encoder,
            self.clip_text_encoder,
            self.refer_clip_proj,
            self.controlnet,
        ]:
            module_device = self._first_param_device(module, fallback=None)
            if module_device is not None:
                devices.append(torch.device(module_device))

        if generator is not None:
            if isinstance(generator, list) and len(generator) > 0:
                gen_device = getattr(generator[0], "device", None)
            else:
                gen_device = getattr(generator, "device", None)
            if gen_device is not None:
                devices.append(torch.device(gen_device))

        for d in devices:
            if d.type == "cuda":
                return d
        if devices:
            return devices[0]

        device = getattr(self, "device", None)
        return torch.device(device) if device is not None else torch.device("cpu")

    def enable_model_cpu_offload(self, gpu_id=0):
        if is_accelerate_available() and is_accelerate_version(">=", "0.17.0.dev0"):
            from accelerate import cpu_offload_with_hook
        else:
            raise ImportError("`enable_model_cpu_offload` requires `accelerate v0.17.0` or higher.")

        device = torch.device(f"cuda:{gpu_id}")
        hook = None
        for module in [
            self.clip_text_encoder,
            self.clip_image_encoder,
            self.unet,
            self.vae,
            self.refer_clip_proj,
        ]:
            if module is not None:
                _, hook = cpu_offload_with_hook(module, device, prev_module_hook=hook)

        if self.controlnet is not None:
            cpu_offload_with_hook(self.controlnet, device)

        self.final_offload_hook = hook

    def decode_latents(self, latents):
        warnings.warn(
            "The decode_latents method is deprecated and will be removed in a future version. "
            "Please use VaeImageProcessor instead.",
            FutureWarning,
        )
        latents = 1 / self.vae.config.scaling_factor * latents
        image = self.vae.decode(latents, return_dict=False)[0]
        image = (image / 2 + 0.5).clamp(0, 1)
        image = image.cpu().permute(0, 2, 3, 1).float().numpy()
        return image

    def prepare_latents(self, batch_size, num_channels_latents, height, width, dtype, device, generator, latents=None):
        shape = (
            batch_size,
            num_channels_latents,
            height // self.vae_scale_factor,
            width // self.vae_scale_factor,
        )
        if isinstance(generator, list) and len(generator) != batch_size:
            raise ValueError(
                f"Generator list length {len(generator)} does not match requested batch size {batch_size}."
            )

        if latents is None:
            latents = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
        else:
            latents = latents.to(device=device, dtype=dtype)

        return latents * self.scheduler.init_noise_sigma

    def prepare_img_latents(self, image, batch_size, dtype, device, do_classifier_free_guidance=False):
        image = image.to(device=device, dtype=dtype)
        init_latents = self.vae.encode(image).latent_dist.mode()
        init_latents = init_latents * self.vae.config.scaling_factor

        if batch_size > init_latents.shape[0]:
            num_images_per_prompt = batch_size // init_latents.shape[0]
            bs_embed, emb_c, emb_h, emb_w = init_latents.shape
            init_latents = init_latents.unsqueeze(1)
            init_latents = init_latents.repeat(1, num_images_per_prompt, 1, 1, 1)
            init_latents = init_latents.view(bs_embed * num_images_per_prompt, emb_c, emb_h, emb_w)

        if do_classifier_free_guidance:
            zero_latents = torch.zeros_like(init_latents, device=device, dtype=dtype)
            init_latents = torch.cat([zero_latents, init_latents], dim=0)

        return init_latents.to(device=device, dtype=dtype)

    def encode_caption_local(
        self,
        captions,
        device,
        num_images_per_prompt=1,
        do_classifier_free_guidance=False,
    ):
        if self.clip_text_encoder is None:
            raise ValueError("use_image_clip=False requires clip_text_encoder, but clip_text_encoder is None.")
        if self.refer_clip_proj is None:
            raise ValueError("refer_clip_proj is required for text conditioning.")

        if isinstance(captions, str):
            captions = [captions]
        elif not isinstance(captions, (list, tuple)):
            captions = list(captions)

        def _encode(caps):
            text_device = self._first_param_device(self.clip_text_encoder, fallback=device)
            text_tokens = clip.tokenize(caps, truncate=True).to(text_device)
            embeds = self.clip_text_encoder.encode_text(text_tokens).float().unsqueeze(1)

            proj_device = self._first_param_device(self.refer_clip_proj, fallback=device)
            proj_dtype = self._first_param_dtype(self.refer_clip_proj, fallback=self.torch_dtype)
            embeds = embeds.to(device=proj_device, dtype=proj_dtype)
            embeds = self.refer_clip_proj(embeds)
            embeds = embeds.to(device=device, dtype=self.torch_dtype)

            bs, seq_len, dim = embeds.shape
            embeds = embeds.repeat(1, num_images_per_prompt, 1)
            embeds = embeds.view(bs * num_images_per_prompt, seq_len, dim)
            return embeds

        cond_embeds = _encode(captions)
        if do_classifier_free_guidance:
            uncond_embeds = torch.zeros_like(cond_embeds)
            cond_embeds = torch.cat([uncond_embeds, cond_embeds], dim=0)
        return cond_embeds

    def encode_image_local(
        self,
        clip_images,
        device,
        num_images_per_prompt=1,
        do_classifier_free_guidance=False,
    ):
        if self.clip_image_encoder is None:
            raise ValueError("use_image_clip=True requires clip_image_encoder, but clip_image_encoder is None.")
        if self.refer_clip_proj is None:
            raise ValueError("refer_clip_proj is required for image conditioning.")

        clip_device = self._first_param_device(self.clip_image_encoder, fallback=device)
        clip_dtype = self._first_param_dtype(self.clip_image_encoder, fallback=self.torch_dtype)
        clip_images = clip_images.to(device=clip_device, dtype=clip_dtype, non_blocking=True)

        embeds = self.clip_image_encoder.encode_image(clip_images).float().unsqueeze(1)

        proj_device = self._first_param_device(self.refer_clip_proj, fallback=device)
        proj_dtype = self._first_param_dtype(self.refer_clip_proj, fallback=self.torch_dtype)
        embeds = embeds.to(device=proj_device, dtype=proj_dtype)
        embeds = self.refer_clip_proj(embeds)
        embeds = embeds.to(device=device, dtype=self.torch_dtype)

        bs, seq_len, dim = embeds.shape
        embeds = embeds.repeat(1, num_images_per_prompt, 1)
        embeds = embeds.view(bs * num_images_per_prompt, seq_len, dim)

        if do_classifier_free_guidance:
            uncond_embeds = torch.zeros_like(embeds)
            embeds = torch.cat([uncond_embeds, embeds], dim=0)
        return embeds

    def encode_condition(
        self,
        inputs,
        device,
        num_images_per_prompt=1,
        do_classifier_free_guidance=False,
    ):
        if self.config.use_image_clip:
            return self.encode_image_local(
                inputs["occ_src_clip_img"],
                device=device,
                num_images_per_prompt=num_images_per_prompt,
                do_classifier_free_guidance=do_classifier_free_guidance,
            )

        return self.encode_caption_local(
            inputs["occ_src_caption"],
            device=device,
            num_images_per_prompt=num_images_per_prompt,
            do_classifier_free_guidance=do_classifier_free_guidance,
        )

    @torch.no_grad()
    def forward_enc_dec(self, inputs):
        image = inputs["tgt_imgs"]
        latent = self.image_encoder(image)
        gen_img = self.image_decoder(latent)
        return gen_img

    def set_gradient(self, training=True):
        modules = [self.unet, self.controlnet, self.refer_clip_proj]
        for module in modules:
            if module is None:
                continue
            module.train() if training else module.eval()

    @staticmethod
    def _empty_dft_stats():
        return {
            "enabled": False,
            "elapsed_sec": 0.0,
            "num_inputs": 0,
            "num_samples": 0,
            "steps": 0,
            "final_loss": None,
        }

    @staticmethod
    def _cuda_synchronize(device):
        device = torch.device(device)
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device=device)

    def _decode_vae_raw(self, latents):
        """Decode scheduler latents to the VAE output range, normally [-1, 1]."""
        scaled_latents = latents / self.vae.config.scaling_factor
        return self.vae.decode(scaled_latents, return_dict=False)[0]

    @torch.no_grad()
    def forward(
        self,
        inputs,
        generator=None,
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        num_images_per_prompt: int = 1,
        controlnet_conditioning_scale=1.0,
        guess_mode: bool = False,
        control_guidance_start=0.0,
        control_guidance_end=1.0,
        optim_decoder: bool = False,
        dft_steps: int = 50,
        dft_lr: float = 1e-4,
        dft_preservation_ratio: float = 100.0,
        dft_micro_batch_size: int = 4,
    ):
        device = self._main_device(generator=generator)
        self.last_dft_stats = self._empty_dft_stats()

        has_controlnet = self.controlnet is not None
        do_classifier_free_guidance = guidance_scale > 1.0

        if has_controlnet and not isinstance(control_guidance_start, list) and not isinstance(control_guidance_end, list):
            mult = len(self.controlnet.nets) if isinstance(self.controlnet, MultiControlNetModel) else 1
            control_guidance_start = mult * [control_guidance_start]
            control_guidance_end = mult * [control_guidance_end]

        occ_src_img = inputs["occ_src_img"].to(device=device, dtype=self.torch_dtype)
        occ_src_mask = inputs["occ_src_mask"].to(device=device, dtype=self.torch_dtype)
        batch_size, _, height, width = occ_src_img.shape

        encoder_hidden_states = self.encode_condition(
            inputs,
            device=device,
            num_images_per_prompt=num_images_per_prompt,
            do_classifier_free_guidance=do_classifier_free_guidance,
        ).to(dtype=self.torch_dtype)

        cond_input = None
        if has_controlnet:
            if "occ_src_control" not in inputs:
                raise KeyError("occ_src_control is required when controlnet is enabled.")
            cond_input = inputs["occ_src_control"].to(device=device, dtype=self.torch_dtype)
            cond_input = cond_input.repeat_interleave(num_images_per_prompt, dim=0)
            if do_classifier_free_guidance and not guess_mode:
                # Match the original pipeline behavior: do not apply CFG to
                # the ControlNet condition. The unconditional and conditional
                # branches receive the same prepared binary control image.
                cond_input = torch.cat([cond_input] * 2, dim=0)

        self.scheduler.set_timesteps(num_inference_steps, device=device)
        timesteps = self.scheduler.timesteps

        num_channels_latents = self.vae.config.latent_channels
        latents = self.prepare_latents(
            batch_size * num_images_per_prompt,
            num_channels_latents,
            height,
            width,
            encoder_hidden_states.dtype,
            device,
            generator,
        )

        img_latents = self.prepare_img_latents(
            occ_src_img,
            batch_size * num_images_per_prompt,
            encoder_hidden_states.dtype,
            device,
            do_classifier_free_guidance=do_classifier_free_guidance,
        )
        mask_latents = self.prepare_img_latents(
            occ_src_mask.repeat(1, 3, 1, 1),
            batch_size * num_images_per_prompt,
            encoder_hidden_states.dtype,
            device,
            do_classifier_free_guidance=do_classifier_free_guidance,
        )

        controlnet_keep = None
        if has_controlnet:
            controlnet_keep = []
            for i in range(len(timesteps)):
                keeps = [
                    1.0 - float(i / len(timesteps) < s or (i + 1) / len(timesteps) > e)
                    for s, e in zip(control_guidance_start, control_guidance_end)
                ]
                controlnet_keep.append(keeps[0] if isinstance(self.controlnet, ControlNetModel) else keeps)

        num_warmup_steps = len(timesteps) - num_inference_steps * self.scheduler.order
        with self.progress_bar(total=num_inference_steps) as progress_bar:
            for i, t in enumerate(timesteps):
                latent_model_input = torch.cat([latents] * 2, dim=0) if do_classifier_free_guidance else latents
                latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)

                if self.unet.config.in_channels == 12:
                    latent_model_input = torch.cat([latent_model_input, img_latents, mask_latents], dim=1)
                elif self.unet.config.in_channels == 8:
                    latent_model_input = torch.cat([latent_model_input, img_latents], dim=1)

                if has_controlnet:
                    if guess_mode and do_classifier_free_guidance:
                        control_model_input = latent_model_input.chunk(2, dim=0)[1]
                        controlnet_prompt_embeds = encoder_hidden_states.chunk(2, dim=0)[1]
                    else:
                        control_model_input = latent_model_input
                        controlnet_prompt_embeds = encoder_hidden_states

                    if isinstance(controlnet_keep[i], list):
                        cond_scale = [
                            c * s for c, s in zip(controlnet_conditioning_scale, controlnet_keep[i])
                        ]
                    else:
                        controlnet_cond_scale = controlnet_conditioning_scale
                        if isinstance(controlnet_cond_scale, list):
                            controlnet_cond_scale = controlnet_cond_scale[0]
                        cond_scale = controlnet_cond_scale * controlnet_keep[i]

                    down_block_res_samples, mid_block_res_sample = self.controlnet(
                        control_model_input,
                        t,
                        encoder_hidden_states=controlnet_prompt_embeds,
                        controlnet_cond=cond_input,
                        conditioning_scale=cond_scale,
                        guess_mode=guess_mode,
                        return_dict=False,
                    )

                    if guess_mode and do_classifier_free_guidance:
                        down_block_res_samples = [
                            torch.cat([torch.zeros_like(d), d], dim=0) for d in down_block_res_samples
                        ]
                        mid_block_res_sample = torch.cat(
                            [torch.zeros_like(mid_block_res_sample), mid_block_res_sample], dim=0
                        )

                    noise_pred = self.unet(
                        latent_model_input,
                        t,
                        encoder_hidden_states=encoder_hidden_states,
                        down_block_additional_residuals=down_block_res_samples,
                        mid_block_additional_residual=mid_block_res_sample,
                        return_dict=False,
                    )[0]
                else:
                    noise_pred = self.unet(
                        latent_model_input,
                        t,
                        encoder_hidden_states=encoder_hidden_states,
                        return_dict=False,
                    )[0]

                if do_classifier_free_guidance:
                    noise_pred_uncond, noise_pred_text = noise_pred.chunk(2, dim=0)
                    noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

                latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

                if i == len(timesteps) - 1 or (
                    (i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0
                ):
                    progress_bar.update()

        return self.decode_latents(latents)
