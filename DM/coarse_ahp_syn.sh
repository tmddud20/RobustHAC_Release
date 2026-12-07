#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

NUM_RANKS=4
NUM_VALIDATION_IMAGES=4

MASK_SAMPLE_IDX="${MASK_SAMPLE_IDX:-0}"
VIS_PROB_ROOT="../unet/output/mask/ahp_syn_pred05_final_vis_prob/${MASK_SAMPLE_IDX}/"
INVIS_PROB_ROOT="../unet/output/mask/ahp_syn_pred05_final_invis_prob/${MASK_SAMPLE_IDX}/"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --num_ranks)
      NUM_RANKS="$2"
      shift 2
      ;;
    --num_validation_images)
      NUM_VALIDATION_IMAGES="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1"
      exit 1
      ;;
  esac
done

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}" \
torchrun --nproc_per_node="${NUM_RANKS}" inference.py \
  --config diffusion/config.yaml \
  --ckpt_path ./checkpoints/coarse_rgb_completion/ \
  --input_path /path/to/user/AHP_syn_val_dataset/ \
  --vis_prob_root "$VIS_PROB_ROOT" \
  --invis_prob_root "$INVIS_PROB_ROOT" \
  --output_path ./output/ahp_syn_pred05_final \
  --num_validation_images "${NUM_VALIDATION_IMAGES}"

## optional args
# --use_image_clip
