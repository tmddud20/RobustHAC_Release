#!/bin/bash
work_path=$(dirname $0)

## GPU
export CUDA_VISIBLE_DEVICES=2,3

python -m torch.distributed.launch --nproc_per_node=2 --master_port=10023 main.py \
    --config $work_path/config_26tip_rgb.yaml --launcher pytorch
