#!/usr/bin/env python3
"""Resize centered meteorite images to a target square resolution using high-quality Lanczos filtering.

Usage:
    python resize.py --size 512
    python resize.py --source ./meteorite_centered --dest ./meteorite_512 --size 512
    python resize.py --size 256
"""

import os
import argparse
from PIL import Image
from tqdm import tqdm


def resize_images(source_dir: str, dest_dir: str, size: int):
    os.makedirs(dest_dir, exist_ok=True)

    files = sorted(f for f in os.listdir(source_dir)
                   if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tiff")))

    if not files:
        print(f"No images found in {source_dir}")
        return

    print(f"Source: {source_dir} ({len(files)} images)")
    print(f"Dest:   {dest_dir}")
    print(f"Target: {size}x{size}")

    for fname in tqdm(files, desc="Resizing"):
        img = Image.open(os.path.join(source_dir, fname)).convert("RGB")
        img = img.resize((size, size), Image.LANCZOS)
        stem = os.path.splitext(fname)[0]
        out_fname = f"{stem}.png"
        img.save(os.path.join(dest_dir, out_fname), format="png", compress_level=0)

    print(f"Done. {len(files)} images saved to {dest_dir}")


def main():
    parser = argparse.ArgumentParser(description="Resize square meteorite images to a target resolution.")
    parser.add_argument("--source", default="./meteorite_centered", help="Source directory with centered images")
    parser.add_argument("--dest", default="./meteorite_512", help="Output directory")
    parser.add_argument("--size", type=int, default=512, help="Target square resolution (default: 512)")
    args = parser.parse_args()

    resize_images(args.source, args.dest, args.size)


if __name__ == "__main__":
    main()
