"""
1) Copyright (C) 2024  ETH Zurich, Hsuan-I Ho
2) KWU CVLAB, SY Noh
"""

import os
import re
import yaml
import clip
import shutil
import argparse
import numpy as np
from PIL import Image
from pathlib import Path
from tqdm.auto import tqdm

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data.distributed import DistributedSampler
from accelerate.utils import set_seed

from diffusers import (
    AutoencoderKL,
    ControlNetModel,
    DDPMScheduler,
    UNet2DConditionModel,
    UniPCMultistepScheduler
    )
from diffusers.pipelines.stable_diffusion.convert_from_ckpt import convert_ldm_vae_checkpoint

from diffusion.lib.pipeline import Pipeline
from diffusion.lib.config import parse_options
from diffusion.lib.test_diffusion_dataset import AHPDataset
from diffusion.lib.clip_text_encoder import CLIPTextEncoderOnly


IMAGE_EXTS = {".png", ".jpg", ".jpeg"}
_RANK_DIR_RE = re.compile(r"^rank\d+$")
_OUTPUT_RE = re.compile(r"^(?P<fname>.+)_r(?P<rank>\d+)_(?P<idx>\d{3})\.png$")


def _resolve_from_config(config_path, value):
    path = Path(value).expanduser()
    if path.is_absolute():
        return str(path)
    return str((Path(config_path).resolve().parent / path).resolve())

def _load_train_defaults(config_path):
    parser = parse_options()
    defaults = parser.parse_args([])

    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}

    for values in config.values():
        if not isinstance(values, dict):
            continue
        for field, value in values.items():
            if hasattr(defaults, field):
                setattr(defaults, field, value)

    return defaults

def _build_parser():
    parser = argparse.ArgumentParser(description="Inference.")
    parser.add_argument("--config", default="diffusion/config.yaml")
    parser.add_argument("--ckpt_path", required=True)
    parser.add_argument("--input_path", required=True)
    parser.add_argument("--vis_prob_root", type=str, default=None)
    parser.add_argument("--invis_prob_root", type=str, default=None)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--num_validation_images", type=int, default=1)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--use_image_clip", action="store_true")
    return parser

def _batch_names(batch):
    names = batch["filename"]
    if isinstance(names, str):
        return [names]
    if isinstance(names, (list, tuple)):
        return [str(name) for name in names]
    return [str(name) for name in list(names)]

def _filter_batch_by_indices(batch, keep_indices, batch_size):
    keep_indices = list(keep_indices)
    if len(keep_indices) == batch_size:
        return batch

    filtered = {}
    for key, value in batch.items():
        if torch.is_tensor(value) and value.ndim > 0 and value.shape[0] == batch_size:
            filtered[key] = value[keep_indices]
        elif isinstance(value, tuple) and len(value) == batch_size:
            filtered[key] = tuple(value[index] for index in keep_indices)
        elif isinstance(value, list) and len(value) == batch_size:
            filtered[key] = [value[index] for index in keep_indices]
        else:
            filtered[key] = value
    return filtered

def _numpy_to_uint8_pil(array):
    array = np.asarray(array)
    array = np.nan_to_num(array)
    if array.dtype != np.uint8:
        if array.size > 0 and array.max() <= 1.0 and array.min() >= 0.0:
            array = (array * 255.0).round()
        array = np.clip(array, 0, 255).astype(np.uint8)
    return Image.fromarray(array)

def _clip_xyxy_bbox(crop_bbox, orig_w, orig_h):
    left, top, right, bottom = [int(value) for value in crop_bbox]
    orig_w, orig_h = int(orig_w), int(orig_h)
    left = max(0, min(left, max(orig_w - 1, 0)))
    top = max(0, min(top, max(orig_h - 1, 0)))
    right = max(left + 1, min(right, orig_w))
    bottom = max(top + 1, min(bottom, orig_h))
    return left, top, right, bottom


def parse_args():
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config", default="diffusion/config.yaml")
    bootstrap_args, _ = bootstrap.parse_known_args()

    config_path = str(Path(bootstrap_args.config).expanduser().resolve())
    train_defaults = _load_train_defaults(config_path)

    args = _build_parser().parse_args()
    args.config = str(Path(args.config).expanduser().resolve())
    args.ckpt_path = str(Path(args.ckpt_path).expanduser().resolve())
    args.base_model_path = _resolve_from_config(
        args.config,
        train_defaults.pretrained_model_name_or_path,
    )
    args.seed = train_defaults.seed
    args.resolution = train_defaults.resolution
    args.guidance_scale = train_defaults.guidance_scale
    args.mask_threshold = train_defaults.mask_threshold
    args.num_workers = train_defaults.dataloader_num_workers
    args.conditioning_scale = train_defaults.conditioning_scale
    return args

def prepare_test_batch_masks(batch, args, device, dtype):
    batch = dict(batch)
    pred_vis = batch["pred_vis_mask_01"].to(device=device, dtype=dtype).clamp(0.0, 1.0)
    pred_invis = batch["pred_invis_mask_01"].to(device=device, dtype=dtype).clamp(0.0, 1.0)

    batch["occ_src_mask"] = (pred_vis >= args.mask_threshold).to(dtype=dtype) * 2.0 - 1.0
    batch["occ_src_control"] = torch.cat([pred_vis, pred_invis], dim=1) * 2.0 - 1.0
    return batch

def load_pix2gestalt_state(args):
    checkpoint = torch.load(args.base_model_path, map_location="cpu")
    return checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint

def build_vae_from_pix2gestalt(state_dict):
    vae_config = dict(
        sample_size=256,
        in_channels=3,
        out_channels=3,
        down_block_types=["DownEncoderBlock2D"] * 4,
        up_block_types=["UpDecoderBlock2D"] * 4,
        block_out_channels=[128, 256, 512, 512],
        latent_channels=4,
        layers_per_block=2,
        norm_num_groups=32,
        scaling_factor=0.18215,
    )
    vae_state = convert_ldm_vae_checkpoint(state_dict, vae_config)
    vae = AutoencoderKL(**vae_config)
    vae.load_state_dict(vae_state, strict=True)
    return vae

# def build_text_encoder(device, dtype):
#     clip_model, _ = clip.load("ViT-L/14", device="cpu", jit=False)
#     clip_text_encoder = CLIPTextEncoderOnly(clip_model)
#     del clip_model
#     return clip_text_encoder.float().to(device=device, dtype=dtype).eval()

def build_condition_encoder(args, state_dict, device, dtype):
    clip_text_encoder = None
    clip_image_encoder = None

    if args.use_image_clip:
        clip_state_dict = {
            key.replace("cond_stage_model.model.", ""): value
            for key, value in state_dict.items()
            if key.startswith("cond_stage_model.model.")
        }

        clip_image_encoder, _ = clip.load("ViT-L/14", device="cpu", jit=False)

        if hasattr(clip_image_encoder, "transformer"):
            del clip_image_encoder.transformer

        missing, unexpected = clip_image_encoder.load_state_dict(clip_state_dict, strict=True)
        clip_image_encoder = clip_image_encoder.float().to(device=device, dtype=dtype).eval()

    else:
        clip_model, _ = clip.load("ViT-L/14", device="cpu", jit=False)
        clip_text_encoder = CLIPTextEncoderOnly(clip_model)
        del clip_model

        clip_text_encoder = clip_text_encoder.float().to(device=device, dtype=dtype).eval()

    return clip_text_encoder, clip_image_encoder

def load_refer_clip_proj(args, device, dtype):
    state_dict = torch.load(os.path.join(args.ckpt_path, "Linear.pth"), map_location="cpu")
    layer = torch.nn.Linear(768, 768)
    layer.load_state_dict(state_dict, strict=True)
    return layer.to(device=device, dtype=dtype).eval()

def save_crop_numpy_image_to_original(
    array,
    path,
    crop_bbox,
    orig_size,
    square_pad_info,
    background_color=(255, 255, 255),
):
    orig_w, orig_h = [int(value) for value in orig_size]
    left, top, right, bottom = _clip_xyxy_bbox(crop_bbox, orig_w, orig_h)
    crop_w, crop_h = right - left, bottom - top

    resample = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
    generated = _numpy_to_uint8_pil(array)

    if square_pad_info is not None:
        pad_left, pad_top, pad_right, pad_bottom, square_side = [
            int(value) for value in square_pad_info
        ]
        square_side = max(square_side, crop_w, crop_h, 1)
        generated = generated.resize((square_side, square_side), resample=resample)
        valid_left = max(0, min(pad_left, square_side - 1))
        valid_top = max(0, min(pad_top, square_side - 1))
        valid_right = max(valid_left + 1, min(square_side - max(pad_right, 0), square_side))
        valid_bottom = max(valid_top + 1, min(square_side - max(pad_bottom, 0), square_side))
        generated = generated.crop((valid_left, valid_top, valid_right, valid_bottom))

    if generated.size != (crop_w, crop_h):
        generated = generated.resize((crop_w, crop_h), resample=resample)

    canvas = Image.new("RGB", (orig_w, orig_h), color=background_color)
    canvas.paste(generated, (left, top))
    canvas.save(path)



def _normalize_rel_output_name(path, base_logging_dir):
    relative = os.path.relpath(path, base_logging_dir).replace(os.sep, "/")
    parts = relative.split("/", 1)
    if len(parts) == 2 and _RANK_DIR_RE.match(parts[0]):
        return parts[1]
    return relative

def _build_existing_output_index(base_logging_dir):
    existing_outputs = {}
    if not os.path.isdir(base_logging_dir):
        return existing_outputs

    for root, _, files in os.walk(base_logging_dir):
        relative_root = os.path.relpath(root, base_logging_dir).replace(os.sep, "/")
        sample_dir = relative_root if relative_root.isdigit() else None

        for filename in files:
            path = os.path.join(root, filename)
            if not os.path.isfile(path) or os.path.getsize(path) <= 0:
                continue

            match = _OUTPUT_RE.match(_normalize_rel_output_name(path, base_logging_dir))
            if match is not None:
                output_name = _build_merged_output_name(match.group("fname"))
                existing_outputs.setdefault(output_name, set()).add(int(match.group("idx")))
                continue

            # Legacy .jpg/.jpeg outputs do not replace the required PNG output.
            if sample_dir is not None and filename.endswith(".png"):
                sample_index = int(sample_dir)
                existing_outputs.setdefault(filename, set()).add(sample_index)

    return existing_outputs

def _sample_output_exists(existing_outputs, name, output_index):
    if existing_outputs is None:
        return False
    return int(output_index) in existing_outputs.get(_build_merged_output_name(name), set())

def _sample_outputs_complete(existing_outputs, name, count):
    if existing_outputs is None:
        return False
    existing = existing_outputs.get(_build_merged_output_name(name), set())
    return all(index in existing for index in range(count))

def _save_outputs(
    outputs,
    names,
    orig_sizes,
    crop_bboxes,
    square_pad_infos,
    logging_dir,
    rank,
    existing_outputs,
):
    batch_size = len(names)
    outputs = outputs if isinstance(outputs, np.ndarray) else np.stack(list(outputs), axis=0)
    images_per_input = outputs.shape[0] // batch_size
    outputs = outputs.reshape(batch_size, images_per_input, *outputs.shape[1:])

    for batch_index, name in enumerate(names):
        orig_w, orig_h = orig_sizes[batch_index]
        for output_index in range(images_per_input):
            if _sample_output_exists(existing_outputs, name, output_index):
                continue
            output_name = f"{name}_r{rank}_{output_index:03d}.png"
            output_path = os.path.join(logging_dir, output_name)
            save_crop_numpy_image_to_original(
                outputs[batch_index, output_index],
                output_path,
                crop_bbox=crop_bboxes[batch_index],
                orig_size=(orig_w, orig_h),
                square_pad_info=square_pad_infos[batch_index],
            )
            if existing_outputs is not None:
                existing_outputs.setdefault(_build_merged_output_name(name), set()).add(output_index)

def _build_merged_output_name(base_name):
    base_path = Path(base_name)
    if base_path.suffix.lower() in IMAGE_EXTS:
        return str(base_path.with_suffix(".png"))
    return f"{base_name}.png"


def _validate_output_names(names):
    sources = {}
    for name in names:
        output_name = _build_merged_output_name(name)
        previous = sources.setdefault(output_name, name)
        if previous != name:
            raise ValueError(
                f"PNG output collision: {previous!r} and {name!r} both map to "
                f"{output_name!r}. Use unique input stems and matching data filenames."
            )


def merge_rank_outputs(base_logging_dir, num_ranks, num_images):
    pending = []
    for rank in range(num_ranks):
        rank_dir = os.path.join(base_logging_dir, f"rank{rank}")
        if not os.path.isdir(rank_dir):
            continue

        for filename in sorted(os.listdir(rank_dir)):
            source_path = os.path.join(rank_dir, filename)
            if not os.path.isfile(source_path):
                continue

            match = _OUTPUT_RE.match(filename)
            if match is None:
                continue

            image_index = int(match.group("idx"))
            if image_index < 0 or image_index >= num_images:
                continue

            target_name = _build_merged_output_name(match.group("fname"))
            target_path = os.path.join(base_logging_dir, str(image_index), target_name)
            pending.append((source_path, target_path, match.group("fname")))

    # Check every rank before copying anything. Repeated inputs from sampler
    # padding are allowed; distinct input names must not share a PNG output.
    _validate_output_names(name for _, _, name in pending)
    for image_index in range(num_images):
        os.makedirs(os.path.join(base_logging_dir, str(image_index)), exist_ok=True)

    for source_path, target_path, _ in tqdm(pending, desc="Merging images", unit="image"):
        shutil.copy2(source_path, target_path)
        os.remove(source_path)

    for rank in range(num_ranks):
        rank_dir = os.path.join(base_logging_dir, f"rank{rank}")
        if os.path.isdir(rank_dir) and not os.listdir(rank_dir):
            os.rmdir(rank_dir)

    print(f"merged images: {len(pending)}", flush=True)


def _build_pipeline(args, device, dtype):
    scheduler = DDPMScheduler(
        num_train_timesteps=1000,
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        clip_sample=False,
        prediction_type="epsilon",
        steps_offset=1,
    )

    unet = UNet2DConditionModel.from_pretrained(args.ckpt_path, subfolder="unet")
    controlnet = ControlNetModel.from_pretrained(args.ckpt_path, subfolder="controlnet")

    state_dict = load_pix2gestalt_state(args)
    vae = build_vae_from_pix2gestalt(state_dict)
    # clip_text_encoder = build_text_encoder(device, dtype)
    clip_text_encoder, clip_image_encoder = build_condition_encoder(
        args=args,
        state_dict=state_dict,
        device=device,
        dtype=dtype,
    )
    refer_clip_proj = load_refer_clip_proj(args, device, dtype)

    vae = vae.to(device=device, dtype=dtype).eval()
    unet = unet.to(device=device, dtype=dtype).eval()
    controlnet = controlnet.to(device=device, dtype=dtype).eval()

    pipeline = Pipeline(
        vae=vae,
        clip_text_encoder=clip_text_encoder,
        clip_image_encoder=clip_image_encoder,
        unet=unet,
        controlnet=controlnet,
        scheduler=scheduler,
        refer_clip_proj=refer_clip_proj,
        use_image_clip=args.use_image_clip,
        torch_dtype=dtype,
    )
    pipeline.scheduler = UniPCMultistepScheduler.from_config(pipeline.scheduler.config)
    pipeline = pipeline.to(device)
    pipeline.set_progress_bar_config(disable=True)
    return pipeline


def main(args):
    dataset = AHPDataset(args)
    _validate_output_names(dataset.file_list)

    os.makedirs(args.output_path, exist_ok=True)
    base_logging_dir = os.path.join(args.output_path, "all_images")
    os.makedirs(base_logging_dir, exist_ok=True)

    is_distributed = "LOCAL_RANK" in os.environ and torch.cuda.is_available()
    if is_distributed:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="gloo")
        device = torch.device(f"cuda:{local_rank}")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        rank = 0
        world_size = 1

    logging_dir = os.path.join(base_logging_dir, f"rank{rank}")
    os.makedirs(logging_dir, exist_ok=True)

    existing_outputs = _build_existing_output_index(base_logging_dir) if args.skip_existing else None

    generator = None
    if args.seed is not None:
        rank_seed = int(args.seed) + rank
        set_seed(rank_seed)
        generator_device = device if device.type == "cuda" else "cpu"
        generator = torch.Generator(device=generator_device).manual_seed(rank_seed)

    dtype = torch.float32
    pipeline = _build_pipeline(args, device, dtype)

    sampler = DistributedSampler(dataset, shuffle=False, drop_last=False) if is_distributed else None
    context = mp.get_context("spawn") if args.num_workers > 0 else None
    dataloader = torch.utils.data.DataLoader(
        dataset=dataset,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=sampler,
        num_workers=args.num_workers,
        multiprocessing_context=context,
    )

    progress = tqdm(dataloader, disable=rank != 0)
    for data in progress:
        batch_size = data["occ_src_img"].shape[0]
        names = _batch_names(data)

        if existing_outputs is not None:
            keep_indices = [
                index
                for index, name in enumerate(names)
                if not _sample_outputs_complete(existing_outputs, name, args.num_validation_images)
            ]
            if not keep_indices:
                continue
            data = _filter_batch_by_indices(data, keep_indices, batch_size)
            names = [names[index] for index in keep_indices]

        data = prepare_test_batch_masks(data, args, device, dtype)
        orig_sizes = data["orig_size"].cpu().tolist()
        crop_bboxes = data["crop_bbox"].cpu().tolist()
        square_pad_infos = data["square_pad_info"].cpu().tolist()

        outputs = pipeline.forward(
            data,
            num_inference_steps=args.num_inference_steps,
            generator=generator,
            guidance_scale=args.guidance_scale,
            controlnet_conditioning_scale=args.conditioning_scale,
            num_images_per_prompt=args.num_validation_images,
        )

        _save_outputs(
            outputs,
            names,
            orig_sizes,
            crop_bboxes,
            square_pad_infos,
            logging_dir,
            rank,
            existing_outputs,
        )

    if is_distributed and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()

    if rank == 0:
        merge_rank_outputs(
            base_logging_dir=base_logging_dir,
            num_ranks=world_size,
            num_images=args.num_validation_images,
        )

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main(parse_args())
