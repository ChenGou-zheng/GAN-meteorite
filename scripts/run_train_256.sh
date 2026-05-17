#!/bin/bash
cd "$(dirname "$0")/.."  # 切换到项目根目录, 这个只有在单级目录结构下才有效
source /opt/venv/bin/activate
export CUDA_HOME=/usr/local/cuda-12.8
export LD_LIBRARY_PATH=/opt/venv/lib/python3.12/site-packages/torch/lib:$LD_LIBRARY_PATH
export PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=expandable_segments:True

# 256x256, batch=48 — 最优配置 (VRAM 峰值 20.8GB, 稳态 20.1GB, 24GB GPU)
# 验证: sec/kimg=45.5, ETA=63h (比 512 的 111h 快 43%)
echo "Starting StyleGAN2-ADA at 256x256, batch=48, ETA ~63h"

exec python -u stylegan2-ada-pytorch/train.py \
    --outdir=./training-runs \
    --data=./meteorite_256 \
    --gpus=1 \
    --cfg=stylegan2 \
    --aug=ada \
    --mirror=1 \
    --batch=48 \
    --gamma=10 \
    --kimg=5000 \
    --snap=50 \
    --metrics=none
