#!/usr/bin/env bash
set -euo pipefail

# Always run relative to the directory containing this script.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

accelerate launch train.py \
  --config config.yaml \
  --output_dir /data/noh/DM_res_journal/ \
  --enable_xformers_memory_efficient_attention

