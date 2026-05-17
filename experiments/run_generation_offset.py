"""
Generate images from a StyleGAN2-ADA checkpoint with optional offset application.

Supports applying pre-recorded meteorite position offsets to generated images,
so that generated meteorites share the same off-center distribution as real images.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_GENERATE_SCRIPT = SCRIPT_DIR / "stylegan2-ada-pytorch" / "generate.py"
DEFAULT_OFFSETS_FILE = SCRIPT_DIR / "data" / "meteorite_offsets.json"
DEFAULT_OUTDIR = SCRIPT_DIR / "generated_pictures"
DEFAULT_SEEDS = 1000
DEFAULT_TRUNC = 0.7
IMAGE_SIZE = 256


def load_offsets(offsets_file: Path) -> list[dict]:
    with open(offsets_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [
        {"dx": v["dx"], "dy": v["dy"]}
        for k, v in data.items()
        if not k.startswith("_")
    ]


def shift_image(
    image: Image.Image, dx: float, dy: float, size: int = IMAGE_SIZE
) -> Image.Image:
    return image.transform(
        (size, size),
        Image.Transform.AFFINE,
        (1, 0, dx, 0, 1, dy),
        fillcolor="white",
        resample=Image.Resampling.BICUBIC,
    )


def generate_images(
    network: Path,
    outdir: Path,
    seeds: int,
    trunc: float,
    device: str = "cuda",
) -> None:
    import subprocess
    import sys

    cmd = [
        sys.executable,
        str(DEFAULT_GENERATE_SCRIPT),
        f"--network={network}",
        f"--seeds=0-{seeds - 1}",
        f"--outdir={outdir}",
        f"--trunc={trunc}",
    ]

    print(f"Generating {seeds} images from {network}...")
    print(f"Command: {' '.join(cmd)}")

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr, file=sys.stderr)
        raise RuntimeError(f"Generation failed with return code {proc.returncode}")
    print(proc.stdout.rsplit("\n", 2)[-3] if proc.stdout else "Done.")


def apply_offsets_to_generated(
    outdir: Path,
    offsets_list: list[dict],
    mode: str,
    seed: int,
) -> None:
    rng = np.random.RandomState(seed)
    n_offsets = len(offsets_list)

    image_paths = sorted(outdir.glob("seed*.png"))
    if not image_paths:
        raise FileNotFoundError(f"No seed*.png images found in {outdir}")

    for i, img_path in enumerate(image_paths):
        if mode == "sequential":
            offset_idx = i % n_offsets
        else:
            offset_idx = rng.randint(0, n_offsets)

        ox = offsets_list[offset_idx]["dx"]
        oy = offsets_list[offset_idx]["dy"]

        img = Image.open(img_path).convert("RGB")
        shifted = shift_image(img, ox, oy)
        shifted.save(img_path, format="PNG")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate StyleGAN2-ADA images with optional meteorite offset"
    )
    parser.add_argument(
        "--network",
        type=Path,
        required=True,
        help="Path to network checkpoint .pkl file",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=DEFAULT_OUTDIR,
        help=f"Output directory for generated images (default: {DEFAULT_OUTDIR})",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=DEFAULT_SEEDS,
        help=f"Number of images to generate, seeds 0..N-1 (default: {DEFAULT_SEEDS})",
    )
    parser.add_argument(
        "--trunc",
        type=float,
        default=DEFAULT_TRUNC,
        help=f"Truncation psi (default: {DEFAULT_TRUNC})",
    )
    parser.add_argument(
        "--offsets-file",
        type=Path,
        default=None,
        help="Path to meteorite_offsets.json. If not provided, no offset is applied.",
    )
    parser.add_argument(
        "--offset-mode",
        choices=["sequential", "random"],
        default="sequential",
        help="How to map offsets to generated images: sequential=1:1 mapping, random=random sample (default: sequential)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for offset-mode=random (default: 42)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print(f"Network: {args.network}")
    print(f"Output dir: {args.outdir}")
    print(f"Seeds: 0-{args.seeds - 1} ({args.seeds} images)")
    print(f"Truncation: {args.trunc}")
    print(f"Offset mode: {args.offset_mode}")

    generate_images(
        network=args.network,
        outdir=args.outdir,
        seeds=args.seeds,
        trunc=args.trunc,
    )

    if args.offsets_file is not None:
        offsets_file = Path(args.offsets_file)
        if not offsets_file.is_file():
            raise FileNotFoundError(f"Offsets file not found: {offsets_file}")

        offsets_list = load_offsets(offsets_file)
        print(
            f"\nApplying offsets from {offsets_file} ({len(offsets_list)} offsets, mode={args.offset_mode})"
        )
        apply_offsets_to_generated(
            outdir=args.outdir,
            offsets_list=offsets_list,
            mode=args.offset_mode,
            seed=args.seed,
        )
        print("Offsets applied.")
    else:
        print("\nNo offsets file specified, images remain centered.")

    print(f"\nAll images saved to: {args.outdir}")


if __name__ == "__main__":
    main()
