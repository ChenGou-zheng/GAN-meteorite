#!/usr/bin/env bash
# Extract 30 images from meteorite_centered, resize to target size, output as PNG
# Usage: bash sample_30.sh [target_size] [output_dir] [seed]
#   target_size  default: 512
#   output_dir   default: ./data/meteorite_sample_30
#   seed         default: 42

set -euo pipefail

SIZE="${1:-512}"
OUT_DIR="${2:-./data/meteorite_sample_30}"
SEED="${3:-42}"
SOURCE="./meteorite_centered"
VENV_ACTIVATE="source /opt/venv/bin/activate"

mkdir -p "${OUT_DIR}"
source /opt/venv/bin/activate

echo "=== Sample 30 images from ${SOURCE} ==="
echo "Target size: ${SIZE}"
echo "Output dir: ${OUT_DIR}"
echo "Seed: ${SEED}"
echo ""

python3 -c "
import os, sys, random
from PIL import Image

source_dir = '${SOURCE}'
out_dir = '${OUT_DIR}'
size = ${SIZE}
seed = ${SEED}

random.seed(seed)

files = sorted(f for f in os.listdir(source_dir)
               if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')))
samples = random.sample(files, min(30, len(files)))

for fname in samples:
    img = Image.open(os.path.join(source_dir, fname)).convert('RGB')
    img = img.resize((size, size), Image.LANCZOS)
    stem = os.path.splitext(fname)[0]
    img.save(os.path.join(out_dir, f'{stem}.png'), format='png', compress_level=0)

print(f'Saved {len(samples)} images to {out_dir}')
"
echo ""
echo "Done."
