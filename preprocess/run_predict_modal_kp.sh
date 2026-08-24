#!/usr/bin/env bash
set -euo pipefail
PYTHON_FILE="predict_modal.py"
IMAGE_ROOT="/path/to/user/dataset/rgb"
NPZ_ROOT="/path/to/user/dataset/pose.npz"
OUT_ROOT="/path/to/user/dataset/pred_modal_mask05"
SAM_CKPT="/path/to/user/ckpt/sam_vit_h_4b8939.pth"
SAM_TYPE="vit_h"
DEVICE="cuda"
GPU=0
BATCH_SIZE=4
BBOX_NOISE=0.05
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python "$SCRIPT_DIR/$PYTHON_FILE" --image_root "$IMAGE_ROOT" --npz_root "$NPZ_ROOT" --out_root "$OUT_ROOT" --sam_ckpt "$SAM_CKPT" --use_keypoints true --sam_type "$SAM_TYPE" --device "$DEVICE" --gpu "$GPU" --batch_size "$BATCH_SIZE" --bbox_noise "$BBOX_NOISE"
