#!/usr/bin/env bash
# Regenerate multi-step datasets then relaunch FID experiments
set -euo pipefail
cd /root/hw/asst3
source /opt/venv/bin/activate

echo "[$(date)] Generating multi-step datasets..."
python3 generate_multistep.py
echo "[$(date)] Done generating."

echo "[$(date)] Relaunching FID experiments..."
bash run_fid_experiments.sh
echo "[$(date)] FID experiments done."
