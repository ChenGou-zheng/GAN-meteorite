#!/usr/bin/env python3
"""Generate images with random offsets from the centering bbox data,
then evaluate FID against ./meteorite."""
import json, random, os, subprocess
from PIL import Image
import numpy as np

os.chdir("/root/hw/asst3")
VENV = "/opt/venv/bin/python"

# Load offsets
with open("meteorite_offsets.json") as f:
    raw_offsets = json.load(f)
offsets_list = [(v["dx"], v["dy"]) for v in raw_offsets.values() if "dx" in v]
print(f"Loaded {len(offsets_list)} offsets")

# Best checkpoint
CKPT = "training-runs/00016-meteorite_256-mirror-paper256-gamma1-kimg1500-batch32-ada-resumecustom-fine/network-snapshot-001360.pkl"
NUM = 1000
GEN_DIR = "./generated_pictures_offset"
OUT_DIR = "./evaluation_results_offset"
SEEDS_RANGE = "0-999"

# Generate 1000 images (centered)
print("Generating 1000 centered images...")
os.makedirs(GEN_DIR, exist_ok=True)
subprocess.run([VENV, "stylegan2-ada-pytorch/generate.py",
    "--network", CKPT, "--seeds", SEEDS_RANGE,
    "--trunc", "0.9", "--outdir", GEN_DIR],
    capture_output=True, text=True, timeout=600)

# Apply offsets
print("Applying random offsets...")
files = sorted(f for f in os.listdir(GEN_DIR)
               if f.endswith(".png") and f != "generated_grid.png")
random.seed(42)
sampled = random.choices(offsets_list, k=len(files))

for fname, (dx, dy) in zip(files, sampled):
    img = Image.open(os.path.join(GEN_DIR, fname)).convert("RGB")
    arr = np.array(img)
    # Shift image by (-round(dx), -round(dy)) on white canvas
    ix, iy = -int(round(dx)), -int(round(dy))
    canvas = np.full((256, 256, 3), 255, dtype=np.uint8)
    sx, sy = max(0, ix), max(0, iy)
    ex, ey = min(256, 256+ix), min(256, 256+iy)
    csx, csy = max(0, -ix), max(0, -iy)
    cex, cey = min(256, 256-ix), min(256, 256-iy)
    if sx < ex and sy < ey and csx < cex and csy < cey:
        canvas[sy:ey, sx:ex] = arr[csy:cey, csx:cex]
    Image.fromarray(canvas).save(os.path.join(GEN_DIR, fname))

# Evaluate FID
print("Evaluating FID...")
subprocess.run([VENV, "evaluate_fid.py",
    "--generated-dir", GEN_DIR, "--output-dir", OUT_DIR,
    "--num-workers", "2"], check=True)

# Show result
import json as j
with open(os.path.join(OUT_DIR, "fid_metrics.json")) as f:
    d = j.load(f)
print(f"\nFID with offset: {d['fid']:.4f}")
