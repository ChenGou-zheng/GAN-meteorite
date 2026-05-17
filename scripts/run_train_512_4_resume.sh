#!/bin/bash
cd "$(dirname "$0")/.."  # 切换到项目根目录, 这个只有在单级目录结构下才有效

# 从已有的 .pkl checkpoint 续训
# CHECKPOINT = checkpoint 路径
# NEW_KIMG   = 本次续训的 kimg 总数 (新训练量, 从 0 开始计数)
source /opt/venv/bin/activate
export CUDA_HOME=/usr/local/cuda-12.8
export LD_LIBRARY_PATH=/opt/venv/lib/python3.12/site-packages/torch/lib:$LD_LIBRARY_PATH
export PYTORCH_ALLOC_CONF=expandable_segments:True
CHECKPOINT="/root/hw/asst3/training-runs/00002-meteorite_512-mirror-stylegan2-gamma10-kimg1000-batch8-ada/network-snapshot-000600.pkl"
setsid python -u stylegan2-ada-pytorch/train.py \
    --outdir=./training-runs \
    --data=./meteorite_512 \
    --gpus=1 \
    --cfg=stylegan2 \
    --aug=ada \
    --mirror=1 \
    --batch=16 \
    --gamma=3 \
    --kimg=600 \
    --snap=50 \
    --resume="$CHECKPOINT" \
    --metrics=none \
    > training_output_resume.log 2>&1 &