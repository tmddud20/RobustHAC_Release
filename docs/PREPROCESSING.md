# Preprocessing

VQA results for human-specific text features and imperfect modal masks must be generated before training or testing.

## 1. Download Pretrained Weights

Download the [SAM](https://github.com/facebookresearch/segment-anything) ViT-H checkpoint (`sam_vit_h_4b8939.pth`) and the [pix2gestalt pretrained weights](https://huggingface.co/cvlab/pix2gestalt-weights).

Set the checkpoint paths:

- SAM: `SAM_CKPT` in `preprocess/run_predict_modal_kp.sh` or `preprocess/run_predict_modal_mask.sh`.
- pix2gestalt (Mask Completion): `model.dm_ckpt` in `unet/experiments/AHP/pcnet_m/robusthac/config_mask.yaml`.
- pix2gestalt (Diffusion Model): `global.pretrained_model_name_or_path` in `DM/diffusion/config.yaml`.

Mask Completion and the Diffusion Model require pix2gestalt for training and inference. RGB Refinement does not use a diffusion prior.

## 2. Generate Pose Results

We use [OpenPose](https://github.com/CMU-Perceptual-Computing-Lab/openpose) with the [BODY_25 pose format](https://github.com/CMU-Perceptual-Computing-Lab/openpose/blob/master/doc/02_output.md#pose-output-format-body_25) to generate pose annotations in our method. Other pose estimators, such as [RTMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) and [AlphaPose](https://github.com/MVIG-SJTU/AlphaPose), can also be used if their outputs are converted to the same BODY_25 format.

Refer to the corresponding project documentation for installation and execution instructions.

Create a `pose_json` directory and save the generated JSON files in it. These pose annotations are used as conditioning inputs for the mask completion model, independently of the SAM-based modal mask prediction.

## 3. Predict Imperfect Modal Masks

Run from `preprocess/` (`cd preprocess` from the project root). Set `IMAGE_ROOT`, `OUT_ROOT`, and `GPU`, plus `NPZ_ROOT` for keypoint prompts or `MASK_ROOT` for mask-based prompts.

Two preprocessing methods are provided:

- Use a pose-based bounding box as the SAM prompt:

  Requires a `.npz` file containing `imgname` (image paths) and `part` (2D keypoints). Output names include annotation indices (e.g., `A_0.png`) to distinguish person instances.

  ```bash
  bash run_predict_modal_kp.sh
  ```

- Use a mask-based bounding box as the SAM prompt:

  ```bash
  bash run_predict_modal_mask.sh
  ```

You may also provide bounding boxes directly or use other SAM prompts, such as masks or points, by modifying `preprocess/predict_modal.py`.

The default output is `pred_modal_mask05` with `BBOX_NOISE=0.05`. For `pred_modal_mask20`, set `BBOX_NOISE=0.2` and update `OUT_ROOT`.

## 4. Generate VQA Results

We use [BLIP](https://github.com/salesforce/BLIP) as the VQA model in our method. However, the method is not restricted to BLIP, and more advanced VQA models, such as [BLIP-2](https://github.com/salesforce/LAVIS/tree/main/projects/blip2), can also be used.

In `preprocess/run_generate_vqa_csv.sh`, set `RGB_DIR`, `MODAL_DIR`, `OUT_CSV`, and `DEVICE`. Use GT or predicted modal masks for `MODAL_DIR`; use predicted masks when GT is unavailable. Run from `preprocess/`:

```bash
bash run_generate_vqa_csv.sh
```

Save the output as `vqa_blip_all.csv` with columns `file_name` (filename stem) and `vqa_caption`, one row per person instance.

## 5. Dataset Structure

The dataset directory name can be changed. The expected training and testing dataset structure is:

```text
Dataset/
├── rgb/
│   ├── A.png
│   └── B.png
├── pred_modal_mask05/
│   ├── A.png
│   └── B.png
├── pose_json/
│   ├── A.json
│   └── B.json
├── vqa_blip_all.csv
├── modal_mask/          # Training and GT-based evaluation
│   ├── A.png
│   └── B.png
├── amodal_mask/         # Training and GT-based evaluation
│   ├── A.png
│   └── B.png
└── rgb_gt_masked/       # Training only
    ├── A.png
    └── B.png
```

RGB images may use either `.png` or `.jpg`. Files corresponding to the same person instance must share the same filename stem.

For training probability maps and coarse RGB images, see [Training](TRAINING.md).

## 6. Download Precomputed Imperfect Modal Masks

For convenience, we provide the following precomputed imperfect modal masks in the [HITL-AHP Hugging Face repository](https://huggingface.co/datasets/tmddud20/HITL-AHP/tree/main):

- HITL-AHP training set:
  - [`train/pred_modal_mask05.tar`](https://huggingface.co/datasets/tmddud20/HITL-AHP/blob/main/train/pred_modal_mask05.tar)

- AHP test set:
  - [`test/pred_modal_mask05.tar`](https://huggingface.co/datasets/tmddud20/HITL-AHP/blob/main/test/pred_modal_mask05.tar)
  - [`test/pred_modal_mask20.tar`](https://huggingface.co/datasets/tmddud20/HITL-AHP/blob/main/test/pred_modal_mask20.tar)

- `syn_val` set:
  - [`syn_val/pred_modal_mask05.tar`](https://huggingface.co/datasets/tmddud20/HITL-AHP/blob/main/syn_val/pred_modal_mask05.tar)
  - [`syn_val/pred_modal_mask20.tar`](https://huggingface.co/datasets/tmddud20/HITL-AHP/blob/main/syn_val/pred_modal_mask20.tar)

`pred_modal_mask05` and `pred_modal_mask20` denote predicted imperfect modal masks generated with $\eta_{\mathrm{bbox}} = 0.05$ and $\eta_{\mathrm{bbox}} = 0.2$, respectively.

Download and extract the required `.tar` archives, then organize the extracted directories according to the dataset structure described in [Section 5](#5-dataset-structure).
