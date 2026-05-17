#!/usr/bin/env bash
# ============================================================
# FID Experiments: Stability + Centering/Crop Impact
# ============================================================
# Task 2: FID stability (1k random subset vs full meteorite, 3 seeds)
# Task 3: Centering + crop impact (centered/resized vs raw)
# ============================================================
set -euo pipefail

source /opt/venv/bin/activate

REAL_DIR="./meteorite"
RESULTS_BASE="./fid_experiments"
TMPBASE="./tmp/fid_exp_$$"
trap "rm -rf '${TMPBASE}'" EXIT

mkdir -p "${RESULTS_BASE}"

# ---------------
# Helper: random sample and evaluate
# ---------------
run_fid() {
    local desc="$1"
    local gen_src="$2"
    local seed="$3"
    local num="$4"
    local out_json="$5"

    local tmp_gen="${TMPBASE}/gen_${seed}"

    rm -rf "${tmp_gen}"
    mkdir -p "${tmp_gen}"

    python3 -c "
import os, random
src='${gen_src}'; dst='${tmp_gen}'; n=${num}; s=${seed}
random.seed(s)
files=sorted(f for f in os.listdir(src) if f.lower().endswith(('.png','.jpg','.jpeg','.bmp','.tiff')))
samples=random.sample(files, min(n, len(files)))
import shutil
for f in samples: shutil.copy2(os.path.join(src,f), os.path.join(dst,f))
" 2>/dev/null

    python evaluate_fid.py \
        --real-dir "${REAL_DIR}" \
        --generated-dir "${tmp_gen}" \
        --output-dir "$(dirname "${out_json}")" \
        --seed "${seed}" \
        2>&1 | tail -3

    # Rename for record
    local auto_json="$(dirname "${out_json}")/fid_metrics.json"
    if [ -f "${auto_json}" ]; then
        mv "${auto_json}" "${out_json}"
        python3 -c "
import json
with open('${out_json}') as f: d=json.load(f)
print(f'  [${desc}] seed=${seed} n=${num} FID={d[\"fid\"]:.4f}')
"
    fi
}

# ============================================================
# TASK 2: Stability — 3 seeds, 1k samples vs full meteorite
# ============================================================
echo "=== TASK 2: FID Stability (same distribution) ==="
mkdir -p "${RESULTS_BASE}/task2_stability"

SEEDS=(42 123 999)
NUM=1000

for s in "${SEEDS[@]}"; do
    run_fid "stability" "${REAL_DIR}" "${s}" "${NUM}" "${RESULTS_BASE}/task2_stability/fid_seed${s}.json"
done

echo ""
echo "=== TASK 2 done ==="

# ============================================================
# TASK 3: Centering + crop impact
# ============================================================
echo ""
echo "=== TASK 3: Centering/Crop Impact ==="
mkdir -p "${RESULTS_BASE}/task3_center_crop"

declare -A GEN_DIRS
GEN_DIRS["centered"]="./meteorite_centered"
GEN_DIRS["size_128"]="./meteorite_128"
GEN_DIRS["size_256"]="./meteorite_256"
GEN_DIRS["size_512"]="./meteorite_512"
GEN_DIRS["size_1024"]="./meteorite_1024"
GEN_DIRS["1-process-1024"]="./meteorite-1-process-1024"
GEN_DIRS["1-process-512"]="./meteorite-1-process-512"
GEN_DIRS["2-process-1024"]="./meteorite-2-process-1024"

for label in centered size_128 size_256 size_512 size_1024 1-process-1024 1-process-512 2-process-1024; do
    gen_dir="${GEN_DIRS[$label]}"
    if [ ! -d "${gen_dir}" ]; then
        echo "  Skip ${label}: ${gen_dir} not found"
        continue
    fi

    subdir="${RESULTS_BASE}/task3_center_crop/${label}"
    mkdir -p "${subdir}"

    for s in "${SEEDS[@]}"; do
        run_fid "${label}" "${gen_dir}" "${s}" "${NUM}" "${subdir}/fid_seed${s}.json"
    done
done

echo ""
echo "=== TASK 3 done ==="
echo ""
echo "All results in: ${RESULTS_BASE}/"

# Clean up tmp
rm -rf "${TMPBASE}"
