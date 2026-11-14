"""命令行：用软件金模型渲染一个测试场景。

    python -m sru.render --scene torus --out tmp/torus.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .raster import Camera, look_at, render
from .scenes import SCENES


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="SRU 软件金模型渲染")
    ap.add_argument("--scene", choices=sorted(SCENES), default="torus")
    ap.add_argument("--asset", type=Path, default=None, help="从 .sru 资产渲染")
    ap.add_argument("--size", type=int, nargs=2, default=(800, 600), metavar=("W", "H"))
    ap.add_argument("--rate", type=float, default=1.0, help="每个方向每像素的采样数")
    ap.add_argument("--eye", type=float, nargs=3, default=(0.0, 2.2, 4.0))
    ap.add_argument("--out", type=Path, default=Path("tmp/sru_render.png"))
    ap.add_argument("--golden", action="store_true", help="走全定点 golden 通路")
    ap.add_argument("--view", choices=["depth", "normal", "shade"], default="shade",
                    help="输出视图")
    args = ap.parse_args(argv)

    cam = Camera(width=args.size[0], height=args.size[1], view=look_at(args.eye, (0, 0, 0)))
    if args.asset is not None:
        from . import quantize
        from . import golden
        from .asset.format import read_sru
        asset = read_sru(args.asset)
        codes = np.asarray(asset.patch_basis).reshape(-1)
        if codes.size and np.all(codes == 1):
            basis_str = "bezier"
        else:
            basis_str = "bspline"
        ctrl_q = np.asarray(asset.control_points, dtype=np.int64)
        index = np.asarray(asset.patch_indices, dtype=np.int64).reshape(-1, 4, 4)
        cam_q = quantize.quantize_camera(cam, rate=args.rate)
        frame = golden.render(ctrl_q, index, basis_str, cam_q)
        if args.view == "depth":
            ds = frame.depth.astype(np.int64)
            color = np.zeros((args.size[1], args.size[0], 3), dtype=np.uint8)
            cov = ds != -1
            if cov.any():
                nz = cov.ravel()
                vals = 255 - ((ds.ravel()[nz] - ds[cov].min()) * 255) // max(1, (ds[cov].max() - ds[cov].min()))
                color.reshape(-1, 3)[nz, :] = vals[:, None]
            color = color
        elif args.view == "normal":
            n = frame.normal.astype(np.int64)
            color = ((n + (1 << 14)) * 255 // (2 << 14)).clip(0, 255).astype(np.uint8)
            color[frame.depth == -1] = 0
        else:
            color = frame.color
        args.out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.asarray(color, dtype=np.uint8)).save(args.out)
        print(json.dumps({"out": str(args.out), **getattr(frame, "stats", {})}, ensure_ascii=False))
        return 0

    if args.scene not in SCENES:
        raise SystemExit(f"unknown scene {args.scene}")
    scene = SCENES[args.scene]()
    if args.golden:
        from . import quantize

        frame = quantize.render_scene(scene, cam, rate=args.rate)
        if args.view == "depth":
            ds = frame.depth.astype(np.int64)
            cov = ds != -1
            color = np.zeros((args.size[1], args.size[0], 3), dtype=np.uint8)
            if cov.any():
                nz = cov.ravel()
                vals = 255 - ((ds.ravel()[nz] - ds[cov].min()) * 255) // max(1, (ds[cov].max() - ds[cov].min()))
                color.reshape(-1, 3)[nz, :] = vals[:, None]
            color = color
        elif args.view == "normal":
            n = frame.normal.astype(np.int64)
            color = ((n + (1 << 14)) * 255 // (2 << 14)).clip(0, 255).astype(np.uint8)
            # empty pixels black
            color[frame.depth == -1] = 0
        else:
            color = frame.color
    else:
        frame = render(scene, cam, rate=args.rate)
        color = frame.color
    args.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(color, dtype=np.uint8)).save(args.out)
    print(json.dumps({"out": str(args.out), **getattr(frame, "stats", {})}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
