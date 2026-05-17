#!/bin/bash
source /opt/venv/bin/activate
export CUDA_HOME=/usr/local/cuda-12.8
export LD_LIBRARY_PATH=/opt/venv/lib/python3.12/site-packages/torch/lib:$LD_LIBRARY_PATH
export PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=expandable_segments:True

# 512x512, batch=24 — 最优配置 (VRAM 峰值 20.8GB, 稳态 20.1GB, 24GB GPU)
# 验证: sec/kimg=45.5, ETA=63h (比 512 的 111h 快 43%)
echo "Starting StyleGAN2-ADA at 512x512, batch=8, ETA 30h"

# 中断训练后后悔了.
CHECKPOINT="/root/hw/asst3/training-runs/00002-meteorite_512-mirror-stylegan2-gamma10-kimg1000-batch8-ada/network-snapshot-000600.pkl"

exec python -u stylegan2-ada-pytorch/train.py \
    --outdir=./training-runs \
    --data=./meteorite_512 \
    --gpus=1 \
    --cfg=stylegan2 \
    --aug=ada \
    --mirror=1 \
    --batch=8 \
    --gamma=10 \
    --kimg=1000 \
    --snap=50 \
    --metrics=none
    --resume="$CHECKPOINT" \
