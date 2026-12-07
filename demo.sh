#!/usr/bin/env bash
set -euo pipefail

# Edit these settings for your GPU and desired number of RGB samples.
GPU=0
RGB_SAMPLES=4
MASK_SAMPLE_IDX=0

if [[ $# -gt 0 ]]; then
    echo "Usage: bash demo.sh" >&2
    exit 1
fi

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DATA_ROOT="$ROOT/demo"
MODAL_ROOT="$DATA_ROOT/modal_mask"
OUTPUT_ROOT="$ROOT/output/demo"
UNET_CONFIG_ROOT="$ROOT/unet/experiments/AHP/pcnet_m/robusthac"
MASK_CKPT="$UNET_CONFIG_ROOT/mask_completion/checkpoints/ckpt_iter_12000.pth.tar"
RGB_CKPT="$UNET_CONFIG_ROOT/rgb_refinement/checkpoints/ckpt_iter_10000.pth.tar"
DM_CKPT="$ROOT/DM/checkpoints/coarse_rgb_completion"

for directory in "$DATA_ROOT/rgb" "$MODAL_ROOT" "$DATA_ROOT/pose_json" \
    "$DM_CKPT/unet" "$DM_CKPT/controlnet"; do
    if [[ ! -d "$directory" ]]; then
        echo "Missing input directory: $directory" >&2
        exit 1
    fi
done
for file in "$DATA_ROOT/vqa_blip_all.csv" "$MASK_CKPT" "$RGB_CKPT" \
    "$DM_CKPT/Linear.pth" "$UNET_CONFIG_ROOT/config_mask.yaml" \
    "$UNET_CONFIG_ROOT/config_rgb.yaml" "$ROOT/DM/diffusion/config.yaml"; do
    if [[ ! -f "$file" ]]; then
        echo "Missing input file: $file" >&2
        exit 1
    fi
done

export CUDA_VISIBLE_DEVICES="$GPU"

echo "[1/3] Mask Completion"
(
    cd "$ROOT/unet"
    python test_mask_com_sto.py \
        --config "$UNET_CONFIG_ROOT/config_mask.yaml" \
        --load_model "$MASK_CKPT" \
        --image_root "$DATA_ROOT/rgb" \
        --modal_root "$MODAL_ROOT" \
        --json_root "$DATA_ROOT/pose_json" \
        --num_samples 1 \
        --output "$OUTPUT_ROOT/mask" \
        --save_vis_invis_prob_map
)

echo "[2/3] Coarse RGB Completion"
(
    cd "$ROOT/DM"
    python inference.py \
        --config "$ROOT/DM/diffusion/config.yaml" \
        --ckpt_path "$DM_CKPT" \
        --input_path "$DATA_ROOT" \
        --vis_prob_root "$OUTPUT_ROOT/mask_vis_prob/$MASK_SAMPLE_IDX" \
        --invis_prob_root "$OUTPUT_ROOT/mask_invis_prob/$MASK_SAMPLE_IDX" \
        --output_path "$OUTPUT_ROOT/coarse" \
        --num_validation_images "$RGB_SAMPLES" \
        --batch_size 1
)

echo "[3/3] RGB Refinement"
(
    cd "$ROOT/unet"
    python test_rgb_refine_sto.py \
        --config "$UNET_CONFIG_ROOT/config_rgb.yaml" \
        --load_model "$RGB_CKPT" \
        --image_root "$DATA_ROOT/rgb" \
        --pred_vis_root "$OUTPUT_ROOT/mask_vis_prob" \
        --pred_invis_root "$OUTPUT_ROOT/mask_invis_prob" \
        --coarse_rgb_root "$OUTPUT_ROOT/coarse/all_images" \
        --input_mode single \
        --mask_sample_idx "$MASK_SAMPLE_IDX" \
        --num_samples "$RGB_SAMPLES" \
        --output "$OUTPUT_ROOT/refined"
)

echo "Demo results: $OUTPUT_ROOT/refined"
