#!/usr/bin/env bash
set -euo pipefail
PYTHON_FILE="generate_vqa_csv.py"
RGB_DIR="/path/to/user/dataset/rgb"
MODAL_DIR="/path/to/user/dataset/modal_mask"
OUT_CSV="/path/to/user/dataset/vqa_blip_all.csv"
DEVICE="cuda:0"
BATCH_SIZE=8
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python "$SCRIPT_DIR/$PYTHON_FILE" --rgb_dir "$RGB_DIR" --modal_dir "$MODAL_DIR" --out_csv "$OUT_CSV" --device "$DEVICE" --batch_size "$BATCH_SIZE"
