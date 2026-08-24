#!/bin/bash
set -euo pipefail

GPU="0"
EXP="26tip_rgb_refine_final"
CONFIG="experiments/AHP/pcnet_m/26tip/config_26tip_rgb.yaml"
ITER=10000

IMAGE_ROOT="/path/to/user/itw_dataset/rgb"
MODAL_ROOT="output/mask/itw_pred05_final_vis_prob/"
PRED_INVIS_ROOT="output/mask/itw_pred05_final_invis_prob/"
COARSE_RGB_ROOT="../DM/output/itw_pred05_final/all_images/"

CKPT="experiments/AHP/pcnet_m/26tip/${EXP}/checkpoints/ckpt_iter_${ITER}.pth.tar"

if [[ ! -f "${CKPT}" ]]; then
    echo "Missing checkpoint: ${CKPT}"
    exit 1
fi

CUDA_VISIBLE_DEVICES="${GPU}" python test_rgb_refine_sto.py \
    --config "${CONFIG}" \
    --load_model "${CKPT}" \
    --image_root "${IMAGE_ROOT}" \
    --pred_vis_root "${MODAL_ROOT}" \
    --pred_invis_root "${PRED_INVIS_ROOT}" \
    --coarse_rgb_root "${COARSE_RGB_ROOT}" \
    --output ./output/rgb/itw_pred05_final \
    --num_samples 16 \
