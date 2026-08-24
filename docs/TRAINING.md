# Training

Complete the [installation](INSTALLATION.md) and [preprocessing](PREPROCESSING.md) steps before training.

## 1. U-Net Training

Run the following commands from the `unet/` directory.

Before training:

- In both `train_26tip_mask.sh` and `train_26tip_rgb.sh`, set `CUDA_VISIBLE_DEVICES` and `--nproc_per_node` according to your GPU environment. The value of `--nproc_per_node` must match the number of GPUs listed in `CUDA_VISIBLE_DEVICES`.
- In the corresponding YAML configuration file, set `model.dm_ckpt` to the downloaded [pix2gestalt checkpoint](PREPROCESSING.md#1-download-pretrained-weights) and set `data.train_root_dir` to the `Dataset/` directory organized as described in [Preprocessing Section 5](PREPROCESSING.md#5-dataset-structure).

The `model.dm_config` field is preconfigured to use `pix2gestalt/pix2gestalt/configs/sd-finetune-pix2gestalt-c_concat-256.yaml` included in this repository.

### Mask Completion U-Net

```bash
cd unet
bash experiments/AHP/pcnet_m/26tip/train_26tip_mask.sh
```

### RGB Refinement U-Net

```bash
cd unet
bash experiments/AHP/pcnet_m/26tip/train_26tip_rgb.sh
```

## 2. Diffusion Model Training

In `DM/diffusion/config.yaml`, set `global.pretrained_model_name_or_path` to the downloaded [pix2gestalt checkpoint](PREPROCESSING.md#1-download-pretrained-weights) and set `dataset.train_data_dir` to the `Dataset/` directory organized as described in [Preprocessing Section 5](PREPROCESSING.md#5-dataset-structure).

Run the following command from the `DM/diffusion/` directory:

```bash
cd DM/diffusion
bash train_26tip.sh
```

### Optional xFormers Support

For memory-efficient attention, you may optionally install [xFormers](https://github.com/facebookresearch/xformers) and add the following argument to the diffusion training command configured in `train_26tip.sh`:

```bash
--enable_xformers_memory_efficient_attention
```
