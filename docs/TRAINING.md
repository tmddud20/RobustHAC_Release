# Training

Complete [installation](INSTALLATION.md) and [preprocessing](PREPROCESSING.md), then follow the five stages below. Start each command block from the project root.

## 1. Mask Completion Training

In `unet/experiments/AHP/pcnet_m/robusthac/config_mask.yaml`, set `data.train_root_dir` to the training dataset and `model.dm_ckpt` to the [pix2gestalt checkpoint](PREPROCESSING.md#1-download-pretrained-weights). Keep the bundled `model.dm_config` path.

In `train_mask.sh`, set `CUDA_VISIBLE_DEVICES` and `--nproc_per_node` to matching GPU and process counts.

```bash
cd unet
bash experiments/AHP/pcnet_m/robusthac/train_mask.sh
```

The default final checkpoint is `unet/experiments/AHP/pcnet_m/robusthac/mask_completion/checkpoints/ckpt_iter_12000.pth.tar`.

## 2. Generate Mask Probability Maps

Follow [Mask Completion inference](INFERENCE.md#1-mask-completion) with these settings in the selected script's Python command:

- Set `--load_model` to the trained Mask Completion checkpoint.
- Point the RGB, predicted modal mask, pose JSON, and GT mask paths to the training dataset. Provide both GT paths to use GT amodal bounding boxes.
- Set `--num_samples 1`, enable `--save_vis_invis_prob_map`, and use a training output prefix such as `--output ./output/mask/train_pred05_final`.

Place the image files from `train_pred05_final_vis_prob/0/` and `train_pred05_final_invis_prob/0/` directly in the following directories, preserving filenames. Do not add a `0/` subdirectory inside them.

```text
Dataset/
├── pred_vis_prob/
│   └── A.png             # Visible probability, mask sample 0
└── pred_invis_prob/
    └── A.png             # Invisible probability, mask sample 0
```

## 3. Diffusion Model Training

In `DM/diffusion/config.yaml`, set `global.pretrained_model_name_or_path` to the pix2gestalt checkpoint and `dataset.train_data_dir` to the training dataset containing the prepared probability maps.

```bash
cd DM/diffusion
bash train.sh
```

Checkpoints are saved under `DM/checkpoints/coarse_rgb_completion/<timestamp>/checkpoint-<step>/` with the default configuration.

### Optional xFormers Support

For memory-efficient attention, you may optionally install [xFormers](https://github.com/facebookresearch/xformers) and add the following argument to the diffusion training command configured in `train.sh`:

```bash
--enable_xformers_memory_efficient_attention
```

## 4. Generate Coarse RGB Images

Follow [Coarse RGB Completion inference](INFERENCE.md#2-coarse-rgb-completion) with these settings:

- Set `--ckpt_path` to the trained `checkpoint-<step>/` directory containing `unet/`, `controlnet/`, and `Linear.pth`.
- Set `--input_path` to the training dataset and `--vis_prob_root` / `--invis_prob_root` to its prepared `pred_vis_prob/` / `pred_invis_prob/` directories.
- Generate four samples per image with `--num_validation_images 4`, using a training output path such as `--output_path ./output/train_pred05_final`.

Place the generated `all_images/0/` through `3/` directories under `Dataset/coarse_rgb/`:

```text
Dataset/coarse_rgb/
├── 0/A.png
├── 1/A.png
├── 2/A.png
└── 3/A.png
```

Prepare all four coarse samples for every training image using the same mask probability maps as DM training.

## 5. RGB Refinement Training

In `unet/experiments/AHP/pcnet_m/robusthac/config_rgb.yaml`, set `data.train_root_dir` to the prepared training dataset. RGB Refinement does not require a pix2gestalt checkpoint.

Set `CUDA_VISIBLE_DEVICES` and `--nproc_per_node` in `train_rgb.sh` as in Section 1.

```bash
cd unet
bash experiments/AHP/pcnet_m/robusthac/train_rgb.sh
```

RGB Refinement training randomly selects one of the four coarse RGB samples (`0`, `1`, `2`, `3`) for each image. The default final checkpoint is `unet/experiments/AHP/pcnet_m/robusthac/rgb_refinement/checkpoints/ckpt_iter_10000.pth.tar`.
