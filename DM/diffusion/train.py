"""
1) Copyright (C) 2024  ETH Zurich, Hsuan-I Ho
2_ KWU CVLAB, SY Noh
"""
import logging
import math
import os
import random
import shutil
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from datetime import datetime, timedelta
from packaging import version
from tqdm.auto import tqdm

import accelerate
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed, InitProcessGroupKwargs

import diffusers
from diffusers import (
    AutoencoderKL,
    ControlNetModel,
    DDPMScheduler,
    UNet2DConditionModel,
)
from diffusers.optimization import get_scheduler
from diffusers.utils import check_min_version
from diffusers.utils.import_utils import is_xformers_available
from diffusers.pipelines.stable_diffusion.convert_from_ckpt import (
    convert_ldm_unet_checkpoint,
    convert_ldm_vae_checkpoint,
)

import transformers
import clip
from lib.clip_text_encoder import CLIPTextEncoderOnly

from lib.config import parse_options, argparse_to_str
from lib.train_diffusion_dataset import AHPDataset
import torch.distributed as dist

check_min_version("0.24.0")
logger = get_logger(__name__)


def get_synced_drop_condition(accelerator, drop_prob):
    if drop_prob <= 0:
        return False

    x = torch.rand((), device=accelerator.device)

    if dist.is_available() and dist.is_initialized():
        dist.broadcast(x, src=0)

    return bool(x.item() <= drop_prob)

def build_mask_filename_sets(file_list, args):
    filenames = list(file_list)
    n = len(filenames)

    seed = args.seed if args.seed is not None else 0
    rng = random.Random(seed)
    indices = list(range(n))
    rng.shuffle(indices)

    n_gt = int(round(n * args.gt_modal_ratio))
    n_gt = max(0, min(n_gt, n))
    gt_indices = set(indices[:n_gt])

    gt_modal_filenames = {filenames[i] for i in gt_indices}

    summary = {
        "total": n,
        "gt_modal": len(gt_modal_filenames),
        "pred_modal": n - len(gt_modal_filenames),
    }
    return gt_modal_filenames, summary

def _filename_membership_mask(filenames, filename_set, device):
    values = [name in filename_set for name in filenames]
    return torch.tensor(values, device=device, dtype=torch.bool).view(-1, 1, 1, 1)

def build_train_masks_from_batch(batch, args, gt_modal_filenames, device, dtype):
    filenames = batch["filename"]
    gt_modal_mask_01 = batch["gt_modal_mask_01"].to(device=device, dtype=dtype)
    pred_vis_mask_01 = batch["pred_vis_mask_01"].to(device=device, dtype=dtype)
    pred_invis_mask_01 = batch["pred_invis_mask_01"].to(device=device, dtype=dtype)

    use_gt_modal = _filename_membership_mask(filenames, gt_modal_filenames, device)
    selected_vis_mask_01 = torch.where(use_gt_modal, gt_modal_mask_01, pred_vis_mask_01).clamp(0.0, 1.0)
    pred_invis_mask_01 = pred_invis_mask_01.clamp(0.0, 1.0)

    occ_src_control = torch.cat([selected_vis_mask_01, pred_invis_mask_01], dim=1)
    occ_src_control = occ_src_control * 2.0 - 1.0
    occ_src_mask = (selected_vis_mask_01 >= args.mask_threshold).to(dtype=dtype) * 2.0 - 1.0

    return occ_src_mask, occ_src_control

def main(args, args_str):
    project_dir =  os.path.join(
            args.output_dir,
            args.exp_name
        )

    logging_dir = os.path.join(
            project_dir,
            f'{datetime.now().strftime("%Y%m%d-%H%M%S")}'
        )

    accelerator_project_config = ProjectConfiguration(project_dir=project_dir, logging_dir=logging_dir)
    kwargs = InitProcessGroupKwargs(timeout=timedelta(seconds=18000))
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        log_with=args.report_to,
        project_config=accelerator_project_config,
        kwargs_handlers=[kwargs]
    )

    ##################  Prepare logger and set verbosity ##################
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(f"Info: \n{args_str}")
    logger.info(accelerator.state, main_process_only=False)

    if accelerator.is_local_main_process:
        transformers.utils.logging.set_verbosity_warning()
        diffusers.utils.logging.set_verbosity_info()
    else:
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()

    # If passed along, set the training seed now.
    if args.seed is not None:
        set_seed(args.seed)

    # Handle the repository creation
    if accelerator.is_main_process:
        if logging_dir is not None:
            os.makedirs(logging_dir, exist_ok=True)

    ##################  Dataset preparation ##################
    train_dataset = AHPDataset(args)
    gt_modal_filenames, mask_data_summary = build_mask_filename_sets(train_dataset.file_list, args)
    logger.info(f"Mask data setting: {mask_data_summary}")

    train_dataloader =  torch.utils.data.DataLoader(dataset=train_dataset, 
                        batch_size=args.train_batch_size, 
                        shuffle=True, 
                        num_workers=args.dataloader_num_workers,
                        pin_memory=True)

    ##################  Model preparation ##################
    ## Load scheduler and models
    noise_scheduler = DDPMScheduler(
        num_train_timesteps=1000,
        beta_start=0.00085,
        beta_end=0.0120,
        beta_schedule="scaled_linear",
        prediction_type="epsilon",
        clip_sample=False,
        thresholding=False,
        rescale_betas_zero_snr=False)

    ## add a block to load pix2gestalt weights
    ckpt = torch.load(args.pretrained_model_name_or_path, map_location="cpu")
    sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt

    ## load VAE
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

    vae_state = convert_ldm_vae_checkpoint(sd, vae_config)
    vae = AutoencoderKL(**vae_config)
    missing, unexpected = vae.load_state_dict(vae_state, strict=True)
    # print("VAE missing:", len(missing), "unexpected:", len(unexpected))

    ## load U-Net
    unet_config = {
        "sample_size": 64,
        "in_channels": 12,
        "out_channels": 4,
        "layers_per_block": 2,
        "block_out_channels": [320, 640, 1280, 1280],
        "down_block_types": ["CrossAttnDownBlock2D","CrossAttnDownBlock2D","CrossAttnDownBlock2D","DownBlock2D"],
        "up_block_types":   ["UpBlock2D","CrossAttnUpBlock2D","CrossAttnUpBlock2D","CrossAttnUpBlock2D"],
        "cross_attention_dim": 768,
        "attention_head_dim": [5, 10, 20, 20],
        "norm_num_groups": 32,
        "mid_block_type": "UNetMidBlock2DCrossAttn",

        "class_embed_type": None,
        "num_class_embeds": None,
        "addition_time_embed_dim": None,
        "addition_embed_type": None,
        "time_cond_proj_dim": None,
    }

    converted = convert_ldm_unet_checkpoint(sd, unet_config)
    unet = UNet2DConditionModel(**unet_config)
    missing, unexpected = unet.load_state_dict(converted, strict=True)
    # print("U-Net missing:", len(missing), "unexpected:", len(unexpected))

    ## load CLIP encoder / condition projection
    clip_text_encoder = None
    refer_clip_proj = torch.nn.Linear(768, 768)

    clip_model, _ = clip.load("ViT-L/14", jit=False)
    clip_text_encoder = CLIPTextEncoderOnly(clip_model)
    del clip_model

    torch.nn.init.eye_(refer_clip_proj.weight)
    torch.nn.init.zeros_(refer_clip_proj.bias)
    # print("CC_Projection initialized as identity for text CLIP")

    logger.info("Initializing controlnet weights from unet")
    controlnet = ControlNetModel.from_unet(unet, conditioning_channels=args.conditioning_channels)

    # `accelerate` 0.16.0 will have better support for customized saving
    if version.parse(accelerate.__version__) >= version.parse("0.16.0"):

        def save_model_hook(models, weights, output_dir):
            i = len(weights) - 1
            while len(weights) > 0:
                weights.pop()
                model = models[i]
                if isinstance(model, UNet2DConditionModel):
                    sub_dir = "unet"
                    model.save_pretrained(os.path.join(output_dir, sub_dir))
                elif isinstance(model, ControlNetModel):
                    sub_dir = "controlnet"
                    model.save_pretrained(os.path.join(output_dir, sub_dir))
                else:
                    name = getattr(model, "__class__", type(model)).__name__
                    path = os.path.join(output_dir, f"{name}.pth")
                    torch.save(model.state_dict() if hasattr(model, "state_dict") else model, path)
                i -= 1

        def load_model_hook(models, input_dir):
            while len(models) > 0:
                model = models.pop()
                load_out = True
                if isinstance(model, UNet2DConditionModel):
                    load_model = UNet2DConditionModel.from_pretrained(input_dir, subfolder="unet")
                elif isinstance(model, ControlNetModel):
                    load_model = ControlNetModel.from_pretrained(input_dir, subfolder="controlnet")
                elif isinstance(model, torch.nn.Linear):
                    path = os.path.join(input_dir, "Linear.pth")
                    state_dict = torch.load(path, map_location="cpu")
                    model.load_state_dict(state_dict, strict=True)
                    print("load refer_clip_proj from Linear.pth")
                    load_out = False
                else:
                    name = getattr(model, "__class__", type(model)).__name__
                    path = os.path.join(input_dir, f"{name}.pth")
                    load_model = torch.load(path, map_location="cpu")

                if load_out:
                    model.register_to_config(**load_model.config)
                    model.load_state_dict(load_model.state_dict())
                    del load_model

        accelerator.register_save_state_pre_hook(save_model_hook)
        accelerator.register_load_state_pre_hook(load_model_hook)

    ## Freeze the weights of the vae, unet and text_encoder
    ## Only train the controlnet and the transformer blocks in the unet
    vae.requires_grad_(False)
    unet.requires_grad_(False)
    clip_text_encoder.requires_grad_(False)
    controlnet.train()
    refer_clip_proj.train()

    for param_name, param in unet.named_parameters():
        if 'transformer_blocks' not in param_name:
            param.requires_grad_(False)
        else:
            param.requires_grad_(True)

    if args.enable_xformers_memory_efficient_attention:
        if is_xformers_available():
            import xformers

            xformers_version = version.parse(xformers.__version__)
            if xformers_version == version.parse("0.0.16"):
                logger.warn(
                    "xFormers 0.0.16 cannot be used for training in some GPUs. If you observe problems during training, please update xFormers to at least 0.0.17. See https://huggingface.co/docs/diffusers/main/en/optimization/xformers for more details."
                )
            unet.enable_xformers_memory_efficient_attention()
            controlnet.enable_xformers_memory_efficient_attention()
        else:
            raise ValueError("xformers is not available. Make sure it is installed correctly")

    if args.gradient_checkpointing and controlnet is not None:
        controlnet.enable_gradient_checkpointing()

    ##################  Optimizer creation ##################
    scale = 1.0
    if args.scale_lr:
        scale =  args.gradient_accumulation_steps * args.train_batch_size * accelerator.num_processes

    params_to_optimize = []
    optimizer_class = torch.optim.AdamW

    if controlnet is not None:
        params_to_optimize.append({
            'params': controlnet.parameters(),
            'lr': args.lr_controlnet * scale,
        })
    params_to_optimize.append({'params': refer_clip_proj.parameters(),
                                'lr': args.lr * scale,
                                'weight_decay': args.adam_weight_decay})    
    params_to_optimize.append({'params': unet.parameters(),
                                'lr': args.lr * scale,
                                'weight_decay': args.adam_weight_decay}) 

    #params_to_optimize = controlnet.parameters()
    optimizer = optimizer_class(
        params_to_optimize,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=args.adam_epsilon,
    )

    ##################  Scheduler creation ##################

    # Scheduler and math around the number of training steps.
    overrode_max_train_steps = False
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
        num_cycles=args.lr_num_cycles,
        power=args.lr_power,
    )

    ##################  Training preparation ##################

    # Prepare everything with our `accelerator`.
    unet, refer_clip_proj, controlnet, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        unet, refer_clip_proj, controlnet, optimizer, train_dataloader, lr_scheduler
    )

    # For mixed precision training we cast the text_encoder and vae weights to half-precision
    # as these models are only used for inference, keeping weights in full precision is not required.
    weight_dtype = torch.float32

    # Move vae, unet and text_encoder to device and cast to weight_dtype
    vae.to(accelerator.device, dtype=weight_dtype)
    unet.to(accelerator.device, dtype=weight_dtype)
    clip_text_encoder.to(accelerator.device, dtype=weight_dtype)

    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    # Afterwards we recalculate our number of training epochs
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    ##################  Trackers preparation ##################

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if accelerator.is_main_process:
        tracker_config = dict(vars(args))

        # tensorboard cannot handle list types for config
        init_kwargs = {"wandb": {'name': os.path.basename(logging_dir), 'dir': logging_dir}}
        accelerator.init_trackers(args.exp_name, config=tracker_config, init_kwargs=init_kwargs)

        for tracker in accelerator.trackers:
            if tracker.name == "wandb":
                tracker.run.watch(unet)
                tracker.run.watch(refer_clip_proj)
                if controlnet is not None:
                    tracker.run.watch(controlnet)

    # Train!
    total_batch_size = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps

    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num batches each epoch = {len(train_dataloader)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")

    global_step = 0
    first_epoch = 0

    # Potentially load in the weights and states from a previous save
    if args.resume_from_checkpoint:
        path = args.resume_from_checkpoint

        if path is None:
            accelerator.print(
                f"Checkpoint '{args.resume_from_checkpoint}' does not exist. Starting a new training run."
            )
            args.resume_from_checkpoint = None
            initial_global_step = 0
        else:
            accelerator.print(f"Resuming from checkpoint {path}")
            accelerator.load_state(path)
            global_step = int(path.split("-")[-1])

            initial_global_step = global_step
            first_epoch = global_step // num_update_steps_per_epoch
    else:
        initial_global_step = 0


    progress_bar = tqdm(
        range(0, args.max_train_steps),
        initial=initial_global_step,
        desc="Steps",
        # Only show the progress bar once on each machine.
        disable=not accelerator.is_local_main_process,
    )

    for _ in range(first_epoch, args.num_train_epochs):
        for _, batch in enumerate(train_dataloader):
            with accelerator.accumulate(controlnet if controlnet is not None else unet):
                # Convert images to latent space
                latents = vae.encode(batch["deocc_tgt_img"].to(dtype=weight_dtype)).latent_dist.sample()
                latents = latents * vae.config.scaling_factor

                # Sample noise that we'll add to the latents
                noise = torch.randn_like(latents)
                bsz = latents.shape[0]
                # Sample a random timestep for each image
                timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=latents.device)
                timesteps = timesteps.long()

                # Add noise to the latents according to the noise magnitude at each timestep
                # (this is the forward diffusion process)
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                # Get the text embedding for conditioning
                captions = batch["occ_src_caption"]
                occ_src_img = batch["occ_src_img"]
                occ_src_mask, controlnet_image = build_train_masks_from_batch(
                    batch=batch,
                    args=args,
                    gt_modal_filenames=gt_modal_filenames,
                    device=accelerator.device,
                    dtype=weight_dtype,
                )
                occ_src_mask = occ_src_mask.repeat(1, 3, 1, 1)
                drop_condition = get_synced_drop_condition(accelerator, args.drop_prob)

                # image/mask condition
                img_latents = vae.encode(occ_src_img.to(dtype=weight_dtype)).latent_dist.mode()
                img_latents = img_latents * vae.config.scaling_factor
                mask_latents = vae.encode(occ_src_mask.to(dtype=weight_dtype)).latent_dist.mode()
                mask_latents = mask_latents * vae.config.scaling_factor


                text_tokens = clip.tokenize(captions, truncate=True).to(accelerator.device)
                encoder_hidden_states = clip_text_encoder.encode_text(text_tokens).float().unsqueeze(1)
                encoder_hidden_states = refer_clip_proj(encoder_hidden_states)

                # Match the original training behavior: drop CLIP/text and
                # source-image/mask latent conditions, but keep the ControlNet
                # conditioning image unchanged. In other words, ControlNet is
                # not included in classifier-free condition dropout.
                if drop_condition:
                    encoder_hidden_states = encoder_hidden_states * 0.0
                    img_latents = img_latents * 0.0
                    mask_latents = mask_latents * 0.0

                concat_latents = torch.cat((img_latents, mask_latents), dim=1)
                noisy_latents = torch.cat([noisy_latents, concat_latents], dim=1)

                down_block_res_samples, mid_block_res_sample = controlnet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                    controlnet_cond=controlnet_image,
                    conditioning_scale=args.conditioning_scale,
                    return_dict=False,
                )

                model_pred = unet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                    down_block_additional_residuals=[
                        sample.to(dtype=weight_dtype) for sample in down_block_res_samples
                    ],
                    mid_block_additional_residual=mid_block_res_sample.to(dtype=weight_dtype),
                ).sample

                # Get the target for loss depending on the prediction type
                if noise_scheduler.config.prediction_type == "epsilon":
                    target = noise
                elif noise_scheduler.config.prediction_type == "v_prediction":
                    target = noise_scheduler.get_velocity(latents, noise, timesteps)
                else:
                    raise ValueError(f"Unknown prediction type {noise_scheduler.config.prediction_type}")
                loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")

                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    models_to_clip = [unet, refer_clip_proj]
                    if controlnet is not None:
                        models_to_clip.append(controlnet)

                    params_to_clip = [
                        p
                        for model in models_to_clip
                        for p in model.parameters()
                        if p.requires_grad and p.grad is not None
                    ]

                    if len(params_to_clip) > 0:
                        accelerator.clip_grad_norm_(params_to_clip, args.max_grad_norm)

                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            # Checks if the accelerator has performed an optimization step behind the scenes
            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1

                if accelerator.is_main_process:
                    if global_step % args.checkpointing_steps == 0:
                        # _before_ saving state, check if this save would set us over the `checkpoints_total_limit`
                        if args.checkpoints_total_limit is not None:
                            checkpoints = os.listdir(logging_dir)
                            checkpoints = [d for d in checkpoints if d.startswith("checkpoint")]
                            checkpoints = sorted(checkpoints, key=lambda x: int(x.split("-")[1]))

                            # before we save the new checkpoint, we need to have at _most_ `checkpoints_total_limit - 1` checkpoints
                            if len(checkpoints) >= args.checkpoints_total_limit:
                                num_to_remove = len(checkpoints) - args.checkpoints_total_limit + 1
                                removing_checkpoints = checkpoints[0:num_to_remove]

                                logger.info(
                                    f"{len(checkpoints)} checkpoints already exist, removing {len(removing_checkpoints)} checkpoints"
                                )
                                logger.info(f"removing checkpoints: {', '.join(removing_checkpoints)}")

                                for removing_checkpoint in removing_checkpoints:
                                    removing_checkpoint = os.path.join(logging_dir, removing_checkpoint)
                                    shutil.rmtree(removing_checkpoint)

                        os.makedirs(os.path.join(logging_dir, f"checkpoint-{global_step}"), exist_ok=True)
                        save_path = os.path.join(logging_dir, f"checkpoint-{global_step}")
                        accelerator.save_state(save_path)
                        logger.info(f"Saved state to {save_path}")

            logs = {"loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0]}
            progress_bar.set_postfix(**logs)
            accelerator.log(logs, step=global_step)

            if global_step >= args.max_train_steps:
                break

    accelerator.wait_for_everyone()
    final_save_path = os.path.join(logging_dir, f"checkpoint-{global_step}")

    if accelerator.is_main_process:
        os.makedirs(final_save_path, exist_ok=True)
        accelerator.save_state(final_save_path)
        logger.info(f"Saved final state to {final_save_path}")

    accelerator.wait_for_everyone()
    accelerator.end_training()


if __name__ == "__main__":
    parser = parse_options()
    args, args_str = argparse_to_str(parser)
    main(args, args_str)
