#!/bin/bash
work_path=$(dirname $0)

## GPU
export CUDA_VISIBLE_DEVICES=0,1

python -m torch.distributed.launch --nproc_per_node=2 --master_port=10001 main.py \
    --config $work_path/config_26tip_mask.yaml --launcher pytorch
