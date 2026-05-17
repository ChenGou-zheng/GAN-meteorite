#!/usr/bin/env python3
"""Generate multi-step downscaled meteorite datasets.
Group 1: 1024 -> 512 -> 256  (meteorite-2-process-1024)
Group 2: 512 -> 256           (meteorite-1-process-512)
Group 3: 1024 -> 256          (meteorite-1-process-1024)
"""
import os
from PIL import Image
from tqdm import tqdm

SOURCE = "./meteorite_centered"
TMP_DIR = "./tmp/resize_steps"
os.makedirs(TMP_DIR, exist_ok=True)

files = sorted(f for f in os.listdir(SOURCE)
               if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tiff")))
print(f"Source: {SOURCE} ({len(files)} images)")

# ---- Group 1: 1024 -> 512 -> 256 ----
print("\n=== Group 1: 1024 -> 512 -> 256 (meteorite-2-process-1024) ===")
step1024_dir = os.path.join(TMP_DIR, "step_1024")
step512_dir = os.path.join(TMP_DIR, "step_512_from_1024")
out_dir_1 = "./meteorite-2-process-1024"
os.makedirs(step1024_dir, exist_ok=True)
os.makedirs(step512_dir, exist_ok=True)
os.makedirs(out_dir_1, exist_ok=True)

for fname in tqdm(files, desc="1024->512->256"):
    stem = os.path.splitext(fname)[0]
    img = Image.open(os.path.join(SOURCE, fname)).convert("RGB")
    img1024 = img.resize((1024, 1024), Image.LANCZOS)
    img512 = img1024.resize((512, 512), Image.LANCZOS)
    img256 = img512.resize((256, 256), Image.LANCZOS)
    img256.save(os.path.join(out_dir_1, f"{stem}.png"), format="png", compress_level=0)
print(f"Done: {out_dir_1}")

# ---- Group 2: 512 -> 256 ----
print("\n=== Group 2: 512 -> 256 (meteorite-1-process-512) ===")
step512b_dir = os.path.join(TMP_DIR, "step_512_direct")
out_dir_2 = "./meteorite-1-process-512"
os.makedirs(step512b_dir, exist_ok=True)
os.makedirs(out_dir_2, exist_ok=True)

for fname in tqdm(files, desc="512->256"):
    stem = os.path.splitext(fname)[0]
    img = Image.open(os.path.join(SOURCE, fname)).convert("RGB")
    img512 = img.resize((512, 512), Image.LANCZOS)
    img256 = img512.resize((256, 256), Image.LANCZOS)
    img256.save(os.path.join(out_dir_2, f"{stem}.png"), format="png", compress_level=0)
print(f"Done: {out_dir_2}")

# ---- Group 3: 1024 -> 256 (direct, single-step) ----
print("\n=== Group 3: 1024 -> 256 (meteorite-1-process-1024) ===")
out_dir_3 = "./meteorite-1-process-1024"
os.makedirs(out_dir_3, exist_ok=True)

for fname in tqdm(files, desc="1024->256"):
    stem = os.path.splitext(fname)[0]
    img = Image.open(os.path.join(SOURCE, fname)).convert("RGB")
    img1024 = img.resize((1024, 1024), Image.LANCZOS)
    img256 = img1024.resize((256, 256), Image.LANCZOS)
    img256.save(os.path.join(out_dir_3, f"{stem}.png"), format="png", compress_level=0)
print(f"Done: {out_dir_3}")

print("\nAll done.")
