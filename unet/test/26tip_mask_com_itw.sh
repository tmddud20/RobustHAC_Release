#!/bin/bash
set -euo pipefail

GPU="0"
EXP="26tip_mask_com_final"
ITER=12000

CKPT="experiments/AHP/pcnet_m/26tip/${EXP}/checkpoints/ckpt_iter_${ITER}.pth.tar"

if [[ ! -f "${CKPT}" ]]; then
    echo "Missing checkpoint: ${CKPT}"
    exit 1
fi

CUDA_VISIBLE_DEVICES="${GPU}" python test_mask_com_sto.py \
    --config experiments/AHP/pcnet_m/26tip/config_26tip_mask.yaml \
    --load_model "${CKPT}" \
    --amodal_th 0.5 \
    --image_root "/path/to/user/itw_dataset/rgb" \
    --modal_root "/path/to/user/itw_dataset/pred_modal_mask05" \
    --json_root "/path/to/user/itw_dataset/pose_json" \
    --iter "${ITER}" \
    --exp "${EXP}" \
    --num_samples 16 \
    --output ./output/mask/itw_pred05_final \
    --save_vis_invis_prob_map

## args for save vis/invis prob/heatmap
# --save_vis_invis_prob_map
# --save_vis_invis_prob_heatmap
