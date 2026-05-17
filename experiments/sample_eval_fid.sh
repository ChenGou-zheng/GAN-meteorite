#!/usr/bin/env bash
# Randomly sample N images from real & generated dirs, then evaluate FID
# Usage: bash sample_eval_fid.sh [real_dir] [gen_dir] [num_samples] [output_dir] [seed]
#   real_dir     default: ./meteorite
#   gen_dir      default: ./generated_pictures
#   num_samples  default: 1000
#   output_dir   default: ./evaluation_results
#   seed         default: 42

set -euo pipefail

REAL_DIR="${1:-./meteorite}"
GEN_DIR="${2:-./generated_pictures}"
NUM_SAMPLES="${3:-1000}"
OUT_DIR="${4:-./evaluation_results}"
SEED="${5:-42}"

VENV_ACTIVATE="source /opt/venv/bin/activate"
TMPDIR="/tmp/fid_eval_$$"
# shellcheck disable=SC2064
trap "rm -rf '${TMPDIR}'" EXIT

mkdir -p "${TMPDIR}/real" "${TMPDIR}/gen" "${OUT_DIR}"
source /opt/venv/bin/activate

echo "=== FID Evaluation with Random Sampling ==="
echo "Real dir:      ${REAL_DIR}"
echo "Generated dir: ${GEN_DIR}"
echo "Sample count:  ${NUM_SAMPLES}"
echo "Output dir:    ${OUT_DIR}"
echo "Seed:          ${SEED}"
echo ""

# Randomly sample images to tmp directories
python3 -c "
import os, sys, random, shutil

real_dir = '${REAL_DIR}'
gen_dir = '${GEN_DIR}'
tmp_real = '${TMPDIR}/real'
tmp_gen = '${TMPDIR}/gen'
n = ${NUM_SAMPLES}
seed = ${SEED}

random.seed(seed)

for src, dst in [(real_dir, tmp_real), (gen_dir, tmp_gen)]:
    if not os.path.isdir(src):
        print(f'Warning: directory not found: {src}')
        continue
    files = sorted(f for f in os.listdir(src)
                   if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')))
    samples = random.sample(files, min(n, len(files)))
    for fname in samples:
        shutil.copy2(os.path.join(src, fname), os.path.join(dst, fname))
    print(f'Sampled {len(samples)} images from {src} -> {dst}')
"

echo ""

# Run FID evaluation
python evaluate_fid.py \
    --real-dir "${TMPDIR}/real" \
    --generated-dir "${TMPDIR}/gen" \
    --output-dir "${OUT_DIR}" \
    --seed "${SEED}"

echo ""
echo "Done. Results in ${OUT_DIR}/fid_metrics.json"
