#!/usr/bin/env python3
"""Center meteorites in square images using Otsu thresholding to detect bbox."""

import os
import numpy as np
from PIL import Image

INPUT_DIR = "./meteorite"
OUTPUT_DIR = "./meteorite_centered"


def otsu_threshold(gray: np.ndarray) -> int:
    """Compute Otsu's threshold for a grayscale image."""
    hist, _ = np.histogram(gray, bins=256, range=(0, 256))
    hist = hist.astype(float)
    total = hist.sum()
    if total == 0:
        return 128
    sum_all = np.dot(np.arange(256), hist)

    weight_bg = 0.0
    sum_bg = 0.0
    max_variance = 0.0
    best_thresh = 0

    for t in range(256):
        weight_bg += hist[t]
        if weight_bg == 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0:
            break
        sum_bg += t * hist[t]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_all - sum_bg) / weight_fg
        variance_between = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if variance_between > max_variance:
            max_variance = variance_between
            best_thresh = t

    return best_thresh


def get_background_color(img_rgb: np.ndarray, mask: np.ndarray) -> tuple:
    """Compute median color of background (non-mask) pixels."""
    bg_pixels = img_rgb[~mask]
    if len(bg_pixels) == 0:
        return (255, 255, 255)
    median_color = np.median(bg_pixels, axis=0).astype(np.uint8)
    return tuple(median_color.tolist())


def process_image(input_path: str, output_path: str) -> bool:
    """Center the meteorite in a single image."""
    try:
        img = Image.open(input_path).convert("RGB")
        arr = np.array(img)
        h, w = arr.shape[:2]

        gray = (0.2989 * arr[:, :, 0] + 0.5870 * arr[:, :, 1] + 0.1140 * arr[:, :, 2]).astype(np.uint8)

        thresh = otsu_threshold(gray)
        mask = gray < thresh

        if mask.sum() == 0:
            img.save(output_path)
            return True

        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)
        y_indices = np.where(rows)[0]
        x_indices = np.where(cols)[0]
        ymin, ymax = y_indices[0], y_indices[-1]
        xmin, xmax = x_indices[0], x_indices[-1]

        bbox_h = ymax - ymin + 1
        bbox_w = xmax - xmin + 1

        crop_rgb = arr[ymin : ymax + 1, xmin : xmax + 1]
        crop_mask = mask[ymin : ymax + 1, xmin : xmax + 1]

        bg_color = get_background_color(arr, mask)

        # 确定正方形的边长（取长边）
        square_size = max(w, h)

        # 计算在正方形中居中放置原图的位置
        offset_y = (square_size - h) // 2
        offset_x = (square_size - w) // 2

        # 创建正方形画布
        canvas = Image.new("RGB", (square_size, square_size), bg_color)
        canvas_arr = np.array(canvas)

        # 先把整张原图放到画布中央
        canvas_arr[offset_y : offset_y + h, offset_x : offset_x + w] = arr

        # 然后只保留bbox内的陨石部分，其余用背景色填充
        # 重新计算mask在全图中的位置（加上偏移量）
        full_mask = np.zeros((square_size, square_size), dtype=bool)
        full_mask[offset_y : offset_y + h, offset_x : offset_x + w] = mask

        # 用背景色覆盖非陨石区域
        canvas_arr[~full_mask] = bg_color
        Image.fromarray(canvas_arr).save(output_path)
        return True
    except Exception as e:
        print(f"  Error processing {input_path}: {e}")
        return False


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    files = sorted(f for f in os.listdir(INPUT_DIR) if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tiff")))

    print(f"Found {len(files)} images in {INPUT_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")

    success = 0
    for i, fname in enumerate(files):
        input_path = os.path.join(INPUT_DIR, fname)
        output_path = os.path.join(OUTPUT_DIR, fname)
        if process_image(input_path, output_path):
            success += 1
        if (i + 1) % 200 == 0:
            print(f"  Processed {i + 1}/{len(files)}...")

    print(f"Done. {success}/{len(files)} images processed successfully.")


if __name__ == "__main__":
    main()
