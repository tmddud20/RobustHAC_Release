#!/bin/bash
set -euo pipefail

GPU="0"
EXP="26tip_rgb_refine_final"
CONFIG="experiments/AHP/pcnet_m/26tip/config_26tip_rgb.yaml"
ITER=10000

# IMAGE_ROOT="/path/to/user/AHP_syn_val_dataset/rgb"
# MODAL_ROOT="output/mask/ahp_syn_pred05_final_vis_prob/"
# PRED_INVIS_ROOT="output/mask/ahp_syn_pred05_final_invis_prob/"
# COARSE_RGB_ROOT="../DM/output/ahp_syn_pred05_final/all_images/"

# IMAGE_ROOT="/path/to/user/AHP_test_dataset/rgb"
IMAGE_ROOT="/media/cvlab/data/datasets/AHP/26TIP/syn_val/rgb"
MODAL_ROOT="output/mask/ahp_syn_pred05_final_vis_prob/"
PRED_INVIS_ROOT="output/mask/ahp_syn_pred05_final_invis_prob/"
# COARSE_RGB_ROOT="../DM/output/ahp_test_pred05_final/all_images/"
COARSE_RGB_ROOT="/home/cvlab/projects/26TIP_results/ours_ab/syn_17.5k/32_gt75_wC12_textT_hitl_crw/all_images/"
if [[ ! -d "${COARSE_RGB_ROOT}" ]]; then
    for candidate in /home/cvlab/projects/26*_results/ours_ab/syn_17.5k/32_gt75_wC12_textT_hitl_crw/all_images/; do
        if [[ -d "${candidate}" ]]; then
            COARSE_RGB_ROOT="${candidate}"
            break
        fi
    done
fi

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
    --output ./output/rgb/ahp_syn_pred05_final \
    --num_samples 16 \
