"""Build the neutral iris/sclera initialisation asset for the A2+ iris layer.

The iris layer is a small canonical eye texture per eye.  This script crops the
neutral eye boxes from ``data/sweep512`` (ground truth), resizes them to 64x64,
and derives a soft iris mask from the dark pixels.  The result is a 32 KB npz
that the training config can use as ``model.iris_init``.

    python scripts/build_iris_asset.py --out assets/iris_neutral.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SIDES = ("eye_l", "eye_r")


def _soft_disc(size: int, cx: float, cy: float, radius: float, feather: float) -> np.ndarray:
    ys, xs = np.mgrid[0:size, 0:size]
    r = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)
    return np.clip((radius + feather - r) / (2.0 * feather), 0.0, 1.0).astype(np.float32)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build neutral iris texture asset")
    parser.add_argument("--sweep", type=Path, default=ROOT / "data" / "sweep512")
    parser.add_argument("--out", type=Path, default=ROOT / "assets" / "iris_neutral.npz")
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--dark", type=float, default=0.35)
    args = parser.parse_args(argv)

    labels = json.loads((args.sweep / "labels.json").read_text(encoding="utf-8"))
    neutral = next(row["index"] for row in labels if row["dim"] == "neutral" and row["value"] == 0)
    frame = np.asarray(
        Image.open(args.sweep / "frames" / f"{neutral:06d}.png"), dtype=np.float32
    ) / 255.0
    regions = np.load(args.sweep / "regions.npz")
    height, width = frame.shape[:2]
    size = int(args.size)

    texture = np.zeros((2, 4, size, size), dtype=np.float32)
    mask = np.zeros((2, 1, size, size), dtype=np.float32)
    for eye, side in enumerate(SIDES):
        x0, y0, x1, y1 = regions[side][0]
        px0, px1 = int(round(x0 * width)), int(round(x1 * width))
        py0, py1 = int(round(y0 * height)), int(round(y1 * height))
        crop = frame[py0:py1, px0:px1]
        rgb = np.asarray(
            Image.fromarray((crop * 255).astype(np.uint8)).resize((size, size), Image.BICUBIC),
            dtype=np.float32,
        ) / 255.0
        luma = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
        # Ignore the outer 15% (skin/lashes) when locating the iris.
        margin = max(2, size // 7)
        inner = np.zeros_like(luma, dtype=bool)
        inner[margin : size - margin, margin : size - margin] = True
        dark = (luma < args.dark) & inner
        if dark.sum() < 8:
            cx = cy = (size - 1) * 0.5
        else:
            ys, xs = np.nonzero(dark)
            cx, cy = float(xs.mean()), float(ys.mean())
        iris = _soft_disc(size, cx, cy, radius=size * 0.45, feather=size * 0.08)
        texture[eye, :3] = np.moveaxis(rgb, -1, 0)
        texture[eye, 3] = 1.0
        mask[eye, 0] = iris
        print(f"{side}: crop {px0,py0,px1,py1} iris centre ({cx:.1f},{cy:.1f}) dark {dark.sum()}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, texture=texture, mask=mask)
    print(f"wrote {args.out} texture={texture.shape} mask={mask.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
