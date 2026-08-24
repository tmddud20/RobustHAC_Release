# Preprocessing

VQA results for human-specific text features and imperfect modal masks must be generated before training or testing.

## 1. Download Pretrained Weights

Download a checkpoint from [Segment Anything (SAM)](https://github.com/facebookresearch/segment-anything) and the [pix2gestalt pretrained weights](https://huggingface.co/cvlab/pix2gestalt-weights), then configure their paths in the relevant scripts. We use the ViT-H model (`sam_vit_h_4b8939.pth`) in our method.

## 2. Generate Pose Results

We use [OpenPose](https://github.com/CMU-Perceptual-Computing-Lab/openpose) with the [BODY_25 pose format](https://github.com/CMU-Perceptual-Computing-Lab/openpose/blob/master/doc/02_output.md#pose-output-format-body_25) to generate pose annotations in our method. Other pose estimators, such as [RTMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) and [AlphaPose](https://github.com/MVIG-SJTU/AlphaPose), can also be used if their outputs are converted to the same BODY_25 format.

Refer to the corresponding project documentation for installation and execution instructions.

Create a `pose_json` directory and save the generated JSON files in it.

## 3. Predict Imperfect Modal Masks

Two preprocessing methods are provided:

- Use a pose-based bounding box as the SAM prompt:

  ```bash
  bash run_predict_modal_kp.sh
  ```

- Use a mask-based bounding box as the SAM prompt:

  ```bash
  bash run_predict_modal_mask.sh
  ```

You may also provide bounding boxes directly or use other SAM prompts, such as masks or points.

The default output directory is:

```text
pred_modal_mask05
```

## 4. Generate VQA Results

We use [BLIP](https://github.com/salesforce/BLIP) as the VQA model in our method. However, the method is not restricted to BLIP, and more advanced VQA models, such as [BLIP-2](https://github.com/salesforce/LAVIS/tree/main/projects/blip2), can also be used.

```bash
bash run_generate_vqa_csv.sh
```

The output must be saved as:

```text
vqa_blip_all.csv
```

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
├── modal_mask/          # Training only
│   ├── A.png
│   └── B.png
├── amodal_mask/         # Training only
│   ├── A.png
│   └── B.png
└── rgb_gt_masked/       # Training only
    ├── A.png
    └── B.png
```

RGB images may use either `.png` or `.jpg`. Files corresponding to the same sample must share the same base filename across all directories.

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
