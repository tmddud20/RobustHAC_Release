# Inference

The RobustHAC inference pipeline consists of Mask Completion, Coarse RGB Completion, and RGB Refinement.

Complete [preprocessing](PREPROCESSING.md) and configure the checkpoint paths before inference. Start each command block from the project root and run the script for your dataset: `ahp_test` (AHP test), `ahp_syn` (AHP synthetic), or `itw` (in-the-wild). For an end-to-end demo, see [Quick Demo](../README.md#quick-demo).

Mask Completion, RGB Refinement, and `demo.sh` use a single GPU. Coarse RGB Completion supports multiple GPUs; match `NUM_RANKS` to the number of GPUs selected by `CUDA_VISIBLE_DEVICES`.

## 1. Mask Completion

Place the pretrained checkpoint at:

```text
unet/experiments/AHP/pcnet_m/robusthac/mask_completion/checkpoints/ckpt_iter_12000.pth.tar
```

In the selected script under `unet/test/`, set `GPU`, `CKPT`, and the data paths `--image_root`, `--modal_root`, and `--json_root`. For GT-based evaluation, also set `--gt_modal_root` and `--amodal_root`. In `unet/experiments/AHP/pcnet_m/robusthac/config_mask.yaml`, set `model.dm_ckpt` to the downloaded pix2gestalt checkpoint path.

```bash
cd unet
bash test/mask_com_ahp_test.sh
bash test/mask_com_ahp_syn.sh
bash test/mask_com_itw.sh
```

The AHP scripts provide `--gt_modal_root` and `--amodal_root`, using the GT amodal bbox and computing evaluation metrics. Omit both for inference without GT, which uses the input modal bbox, as in the ITW script.

The scripts use `--num_samples 16` and enable `--save_vis_invis_prob_map` for the following stages. Edit these Python arguments inside the script as needed. With `--output ./output/mask/<experiment>`, outputs are:

```text
unet/output/mask/
├── <experiment>/<sample_idx>/<stem>.png             # Amodal mask
├── <experiment>_vis_prob/<sample_idx>/<stem>.png     # Visible probability
└── <experiment>_invis_prob/<sample_idx>/<stem>.png   # Invisible probability
```

The scripts use experiments `ahp_test_pred05_final`, `ahp_syn_pred05_final`, and `itw_pred05_final`.

## 2. Coarse RGB Completion

Place the pretrained checkpoint directory, including `unet/`, `controlnet/`, and `Linear.pth`, at:

```text
DM/checkpoints/coarse_rgb_completion
```

In the selected script under `DM/`, set `CUDA_VISIBLE_DEVICES`, `NUM_RANKS`, and `--ckpt_path`. Set `--input_path` to your dataset root containing `rgb/` and `vqa_blip_all.csv`. In `DM/diffusion/config.yaml`, set `global.pretrained_model_name_or_path` to the downloaded pix2gestalt checkpoint path.

The scripts pass Mask Completion outputs directly through `--vis_prob_root` and `--invis_prob_root`, using `MASK_SAMPLE_IDX=0` by default. Both paths must select the same mask sample. For AHP test, the paths relative to `DM/` are:

```text
../unet/output/mask/ahp_test_pred05_final_vis_prob/0/
../unet/output/mask/ahp_test_pred05_final_invis_prob/0/
```

```bash
cd DM
bash coarse_ahp_test.sh
bash coarse_ahp_syn.sh
bash coarse_itw.sh
```

The scripts default to four GPUs and four RGB samples. Set `NUM_VALIDATION_IMAGES` in the script, or use the supported shell options. For one GPU with 16 samples:

```bash
cd DM
CUDA_VISIBLE_DEVICES=0 bash coarse_ahp_test.sh --num_ranks 1 --num_validation_images 16
```

Diffusion inference uses 50 steps by default. To use image CLIP features instead of VQA-based features, add `--use_image_clip` to the Python command inside the script.

Outputs are saved to `DM/output/<experiment>/all_images/<sample_idx>/<stem>.png`, regardless of the input RGB extension.

## 3. RGB Refinement

Place the pretrained checkpoint at:

```text
unet/experiments/AHP/pcnet_m/robusthac/rgb_refinement/checkpoints/ckpt_iter_10000.pth.tar
```

In the selected script under `unet/test/`, set `GPU`, `IMAGE_ROOT`, and `CKPT`. No changes to `unet/experiments/AHP/pcnet_m/robusthac/config_rgb.yaml` are required for inference. The scripts read Mask Completion and DM outputs directly. For AHP test, the paths relative to `unet/` are:

```text
PRED_VIS_ROOT:   output/mask/ahp_test_pred05_final_vis_prob/
PRED_INVIS_ROOT: output/mask/ahp_test_pred05_final_invis_prob/
COARSE_RGB_ROOT: ../DM/output/ahp_test_pred05_final/all_images/
```

DM and RGB Refinement must use the same `MASK_SAMPLE_IDX`, which defaults to `0`. DM receives the selected mask sample directory (`..._vis_prob/0/`); RGB Refinement receives its parent (`..._vis_prob/`).

Set `--num_samples` in the script's Python command to match DM's `--num_validation_images` (4 by default).

```bash
cd unet
bash test/rgb_ref_ahp_test.sh
bash test/rgb_ref_ahp_syn.sh
bash test/rgb_ref_itw.sh
```

Final results are saved to `unet/output/rgb/<experiment>/<sample_idx>/<stem>.png`, preserving the coarse RGB sample indices.
