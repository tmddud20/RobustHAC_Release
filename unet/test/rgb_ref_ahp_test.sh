#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."

GPU="0"
EXP="rgb_refinement"
CONFIG="experiments/AHP/pcnet_m/robusthac/config_rgb.yaml"
ITER=10000

# Use the same MASK_SAMPLE_IDX as the corresponding DM script.
MASK_SAMPLE_IDX="${MASK_SAMPLE_IDX:-0}"

IMAGE_ROOT="/path/to/user/AHP_test_dataset/rgb"
PRED_VIS_ROOT="output/mask/ahp_test_pred05_final_vis_prob/"
PRED_INVIS_ROOT="output/mask/ahp_test_pred05_final_invis_prob/"
COARSE_RGB_ROOT="../DM/output/ahp_test_pred05_final/all_images/"

CKPT="experiments/AHP/pcnet_m/robusthac/${EXP}/checkpoints/ckpt_iter_${ITER}.pth.tar"

for input_file in "${CONFIG}" "${CKPT}"; do
    if [[ ! -f "${input_file}" ]]; then
        echo "Missing input file: ${input_file}" >&2
        exit 1
    fi
done

for input_dir in "${IMAGE_ROOT}" "${PRED_VIS_ROOT}" "${PRED_INVIS_ROOT}" "${COARSE_RGB_ROOT}"; do
    if [[ ! -d "${input_dir}" ]]; then
        echo "Missing input directory: ${input_dir}" >&2
        exit 1
    fi
done

CUDA_VISIBLE_DEVICES="${GPU}" python test_rgb_refine_sto.py \
    --config "${CONFIG}" \
    --load_model "${CKPT}" \
    --image_root "${IMAGE_ROOT}" \
    --pred_vis_root "${PRED_VIS_ROOT}" \
    --pred_invis_root "${PRED_INVIS_ROOT}" \
    --coarse_rgb_root "${COARSE_RGB_ROOT}" \
    --input_mode single \
    --mask_sample_idx "${MASK_SAMPLE_IDX}" \
    --output ./output/rgb/ahp_test_pred05_final \
    --num_samples 4
