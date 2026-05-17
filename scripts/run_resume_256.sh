#!/bin/bash
cd "$(dirname "$0")/.."  # 切换到项目根目录, 这个只有在单级目录结构下才有效
source /opt/venv/bin/activate
export CUDA_HOME=/usr/local/cuda-12.8
export LD_LIBRARY_PATH=/opt/venv/lib/python3.12/site-packages/torch/lib:$LD_LIBRARY_PATH
export PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=expandable_segments:True

# Resume from best checkpoint (kimg=1008) with anti-overfitting parameters
# - pl_weight: 2 -> 0.5   (prevent gradient explosion)
# - style_mixing_prob: 0.9 -> 0.2   (stabilize textures)
# - LR: 0.002 -> 0.0005   (fine-tuning mode)
# - gamma: 10 -> 3   (reduce R1 regularization)
echo "Resuming from network-snapshot-001008.pkl with anti-overfitting params"

CHECKPOINT="training-runs/00000-meteorite_256-mirror-stylegan2-gamma10-kimg5000-batch48-ada/network-snapshot-001008.pkl"

exec python -u stylegan2-ada-pytorch/train.py \
    --outdir=./training-runs \
    --data=./meteorite_256 \
    --gpus=1 \
    --cfg=stylegan2 \
    --aug=ada \
    --mirror=1 \
    --batch=48 \
    --gamma=3 \
    --kimg=2000 \
    --snap=50 \
    --resume="$CHECKPOINT" \
    --metrics=none
