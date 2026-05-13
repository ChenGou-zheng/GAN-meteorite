"""
Center meteorite images by detecting the meteorite's center of mass,
shifting it to the image center, and recording offset statistics.

Uses Otsu thresholding to separate the dark meteorite from the light
background, then morphological opening + largest connected component
to isolate the foreground.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import center_of_mass
from skimage.filters import threshold_otsu
from skimage.measure import label as sklabel
from skimage.morphology import disk, opening
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_REAL_DIR = SCRIPT_DIR / "meteorite"
DEFAULT_OUT_DIR = SCRIPT_DIR / "meteorite_centered"
DEFAULT_OFFSETS_FILE = SCRIPT_DIR / "meteorite_offsets.json"
TARGET_SIZE = 256
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def resize_with_white_padding(image: Image.Image, size: int) -> Image.Image:
    image = ImageOps.contain(image, (size, size), method=Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (size, size), "white")
    canvas.paste(
        image,
        ((size - image.width) // 2, (size - image.height) // 2),
    )
    return canvas


def find_meteorite_offset(image: Image.Image) -> tuple[float, float] | None:
    gray = image.convert("L")
    arr = np.array(gray)

    thresh = threshold_otsu(arr)
    mask = arr < thresh

    mask = opening(mask, disk(3))
    lbl, n_labels = sklabel(mask, return_num=True)

    if n_labels == 0:
        return None

    counts = np.bincount(lbl.flat)[1:]
    largest = lbl == (np.argmax(counts) + 1)

    cy, cx = center_of_mass(largest)
    dx = cx - TARGET_SIZE / 2
    dy = cy - TARGET_SIZE / 2

    return float(dx), float(dy)


def shift_image(
    image: Image.Image, dx: float, dy: float, size: int = TARGET_SIZE
) -> Image.Image:
    return image.transform(
        (size, size),
        Image.Transform.AFFINE,
        (1, 0, -dx, 0, 1, -dy),
        fillcolor="white",
        resample=Image.Resampling.BICUBIC,
    )


def main() -> None:
    real_dir = Path(DEFAULT_REAL_DIR)
    out_dir = Path(DEFAULT_OUT_DIR)
    offsets_file = Path(DEFAULT_OFFSETS_FILE)

    image_paths = sorted(
        p
        for p in real_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise FileNotFoundError(f"No images found in {real_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    offsets: dict[str, dict] = {}

    print(f"Source: {real_dir} ({len(image_paths)} images)")
    print(f"Output: {out_dir}")
    print(f"Offsets: {offsets_file}")

    no_foreground = 0
    dx_list = []
    dy_list = []

    for img_path in tqdm(image_paths, desc="Centering meteorite images"):
        original = Image.open(img_path).convert("RGB")
        orig_w, orig_h = original.size

        resized = resize_with_white_padding(original, TARGET_SIZE)
        result = find_meteorite_offset(resized)

        if result is None:
            no_foreground += 1
            dx, dy = 0.0, 0.0
        else:
            dx, dy = result

        centered = shift_image(resized, dx, dy)
        out_name = img_path.stem + ".png"
        centered.save(out_dir / out_name, format="PNG")

        offsets[img_path.name] = {
            "dx": dx,
            "dy": dy,
            "orig_width": orig_w,
            "orig_height": orig_h,
            "target_size": TARGET_SIZE,
        }
        dx_list.append(dx)
        dy_list.append(dy)

    dx_arr = np.array(dx_list)
    dy_arr = np.array(dy_list)

    offsets["_stats"] = {
        "count": len(image_paths),
        "no_foreground": no_foreground,
        "target_size": TARGET_SIZE,
        "dx_mean": float(dx_arr.mean()),
        "dx_std": float(dx_arr.std()),
        "dx_min": float(dx_arr.min()),
        "dx_max": float(dx_arr.max()),
        "dy_mean": float(dy_arr.mean()),
        "dy_std": float(dy_arr.std()),
        "dy_min": float(dy_arr.min()),
        "dy_max": float(dy_arr.max()),
    }

    with open(offsets_file, "w", encoding="utf-8") as f:
        json.dump(offsets, f, indent=2)

    print(f"\nCentered images saved: {out_dir}")
    print(f"Offsets saved: {offsets_file}")
    print(f"No foreground: {no_foreground}/{len(image_paths)}")
    print(
        f"Offset stats: dx=({dx_arr.mean():.1f} +/- {dx_arr.std():.1f})px, "
        f"dy=({dy_arr.mean():.1f} +/- {dy_arr.std():.1f})px"
    )


if __name__ == "__main__":
    main()
