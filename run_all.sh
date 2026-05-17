#!/usr/bin/env bash
# ============================================================
# Master launcher: run FID experiments + 256 training in parallel
# ============================================================
set -euo pipefail

cd /root/hw/asst3
source /opt/venv/bin/activate

# ---- Launch FID experiments ----
echo "[$(date)] Starting FID experiments..."
bash run_fid_experiments.sh > /tmp/fid_experiments_output.log 2>&1 &
FID_PID=$!
echo "  FID PID: ${FID_PID}"

# ---- Launch 256 training ----
echo "[$(date)] Starting 256 training..."
python stylegan2-ada-pytorch/train.py \
    --outdir=./training-runs \
    --data=./meteorite_256 \
    --cfg=paper256 \
    --gamma=10 \
    --kimg=1500 \
    --aug=ada \
    --mirror=1 \
    --metrics=none \
    --snap=50 \
    > /tmp/training_256_output.log 2>&1 &
TRAIN_PID=$!
echo "  Train PID: ${TRAIN_PID}"

# ---- Wait ----
echo "[$(date)] Waiting for both to complete (FID:${FID_PID}, Train:${TRAIN_PID})..."
wait ${FID_PID} ${TRAIN_PID}
echo "[$(date)] All done."
