#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

accelerate launch train.py \
  --config config.yaml \
  --output_dir ./../checkpoints \

## optional args
## --enable_xformers_memory_efficient_attention
