# Inference

The RobustHAC inference pipeline consists of three stages:

1. mask completion,
2. coarse RGB completion,
3. RGB refinement.

## 1. Mask Completion

Place the pretrained mask completion U-Net checkpoint at:

```text
unet/experiments/AHP/pcnet_m/26tip/26tip_mask_com_final
```

Alternatively, modify the checkpoint path directly in the corresponding shell scripts under `unet/test/`.

The following scripts are provided:

```text
unet/test/
├── 26tip_mask_com_ahp_test.sh
├── 26tip_mask_com_ahp_syn.sh
└── 26tip_mask_com_itw.sh
```

- `26tip_mask_com_ahp_test.sh`: AHP test set
- `26tip_mask_com_ahp_syn.sh`: AHP synthetic set
- `26tip_mask_com_itw.sh`: in-the-wild images

When `--gt_modal_root` and `--amodal_root` are provided, evaluation metrics are computed automatically. Otherwise, the script performs inference only.

The number of stochastic amodal-mask samples is controlled by:

```bash
--num_samples NUM_SAMPLES
```

Visible- and invisible-region probability maps can optionally be saved using:

```bash
--save_vis_invis_prob_map
--save_vis_invis_prob_heatmap
```

Run the scripts from the `unet/` directory:

```bash
cd unet
bash test/26tip_mask_com_ahp_test.sh
bash test/26tip_mask_com_ahp_syn.sh
bash test/26tip_mask_com_itw.sh
```

## 2. Coarse RGB Completion

Place the pretrained diffusion-model checkpoint at:

```text
DM/checkpoints/26tip_rgb_final
```

The following scripts are provided under `DM/`:

```text
DM/
├── 26tip_coarse_ahp_test.sh
├── 26tip_coarse_ahp_syn.sh
└── 26tip_coarse_itw.sh
```

- `26tip_coarse_ahp_test.sh`: AHP test set
- `26tip_coarse_ahp_syn.sh`: AHP synthetic set
- `26tip_coarse_itw.sh`: in-the-wild images

The number of stochastic outputs is controlled by:

```bash
--num_validation_images NUM_IMAGES
```

The number and selection of GPUs can be configured through `NUM_RANKS` and `CUDA_VISIBLE_DEVICES` in the shell scripts.

To skip the VQA-based preprocessing step, use:

```bash
--use_image_clip
```

This option uses CLIP features extracted from the input image instead of VQA-based CLIP features.

Run the scripts from the `DM/` directory:

```bash
cd DM
bash 26tip_coarse_ahp_test.sh
bash 26tip_coarse_ahp_syn.sh
bash 26tip_coarse_itw.sh
```

## 3. RGB Refinement

Place the pretrained RGB refinement U-Net checkpoint at:

```text
unet/experiments/AHP/pcnet_m/26tip/26tip_rgb_refine_final
```

Alternatively, modify the checkpoint path directly in the corresponding shell scripts under `unet/test/`.

The following scripts are provided:

```text
unet/test/
├── 26tip_rgb_ref_ahp_test.sh
├── 26tip_rgb_ref_ahp_syn.sh
└── 26tip_rgb_ref_itw.sh
```

- `26tip_rgb_ref_ahp_test.sh`: AHP test set
- `26tip_rgb_ref_ahp_syn.sh`: AHP synthetic set
- `26tip_rgb_ref_itw.sh`: in-the-wild images

The number of stochastic refined outputs is controlled by:

```bash
--num_samples NUM_SAMPLES
```

Run the scripts from the `unet/` directory:

```bash
cd unet
bash test/26tip_rgb_ref_ahp_test.sh
bash test/26tip_rgb_ref_ahp_syn.sh
bash test/26tip_rgb_ref_itw.sh
```
