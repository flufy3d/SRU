#!/usr/bin/env python
"""M4.1：光照扫描与运动帧的联系表（控制 docs/images 总大小）。

  python scripts/m4_1_sheets.py --light --motion

输入是 `scripts/m4_1_shade_eval.py --no-panel` 写出的
`tmp/m41/<tag>_{viewer,shade,flat}.png`。每行左侧查看器、右侧新着色。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]


def load(path: Path, width: int) -> Image.Image:
    im = Image.open(path).convert("RGB")
    h = int(round(im.height * width / im.width))
    return im.resize((width, h), Image.LANCZOS)


def sheet(rows, cols, width, path, title, labels):
    pad = 20
    ims = [[load(p, width) for p in row] for row in rows]
    h = ims[0][0].height
    top = 24
    canvas = Image.new("RGB", (width * cols, top + (h + pad) * len(ims)),
                       (250, 250, 250))
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 5), title, fill=(20, 20, 20))
    for r, row in enumerate(ims):
        y = top + r * (h + pad)
        draw.text((4, y + 2), labels[r], fill=(20, 20, 20))
        for c, im in enumerate(row):
            canvas.paste(im, (c * width, y + pad))
    if cols == 2:
        draw.text((4, top + h + 4), "", fill=(20, 20, 20))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, optimize=True, compress_level=9)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="M4.1 联系表")
    ap.add_argument("--tmp", type=Path, default=REPO / "tmp" / "m41")
    ap.add_argument("--image-dir", type=Path, default=REPO / "docs" / "images")
    ap.add_argument("--light", action="store_true")
    ap.add_argument("--motion", action="store_true")
    ap.add_argument("--width", type=int, default=520)
    args = ap.parse_args(argv)
    if args.light:
        angles = ("000", "090", "180", "270")
        base = np.asarray(Image.open(args.tmp / "yaw000_shade.png")
                          .convert("RGB")).astype(np.int16)
        rows = []
        for a in angles:
            diff = np.abs(np.asarray(Image.open(args.tmp / f"yaw{a}_shade.png")
                                     .convert("RGB")).astype(np.int16) - base)
            diff = np.clip(diff * 4, 0, 255).astype(np.uint8)
            dp = args.tmp / f"yaw{a}_diff.png"
            Image.fromarray(diff).save(dp)
            rows.append([args.tmp / f"yaw{a}_viewer.png",
                         args.tmp / f"yaw{a}_shade.png", dp])
        p = args.image_dir / "m4_1_light_sweep.png"
        sheet(rows, 3, args.width, p,
              "key light yaw around world Y (upper camera): viewer | SRU shade | "
              "|shade(a) - shade(0)| x4",
              [f"yaw {a} deg" for a in angles])
        print("wrote", p, p.stat().st_size)
    if args.motion:
        frames = (8, 20, 32, 44)
        rows = [[args.tmp / f"body_twist_{f:04d}_viewer.png",
                 args.tmp / f"body_twist_{f:04d}_shade.png"] for f in frames]
        p = args.image_dir / "m4_1_motion_body_twist.png"
        sheet(rows, 2, args.width, p,
              "body_twist: viewer | SRU shade (spring on)",
              [f"frame {f}" for f in frames])
        print("wrote", p, p.stat().st_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
