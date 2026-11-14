"""命令行：用软件金模型渲染一个测试场景。

    python -m sru.render --scene torus --out tmp/torus.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from .raster import Camera, look_at, render
from .scenes import SCENES


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="SRU 软件金模型渲染")
    ap.add_argument("--scene", choices=sorted(SCENES), default="torus")
    ap.add_argument("--size", type=int, nargs=2, default=(800, 600), metavar=("W", "H"))
    ap.add_argument("--rate", type=float, default=2.0, help="每个方向每像素的采样数")
    ap.add_argument("--eye", type=float, nargs=3, default=(0.0, 2.2, 4.0))
    ap.add_argument("--out", type=Path, default=Path("tmp/sru_render.png"))
    ap.add_argument("--golden", action="store_true", help="走全定点 golden 通路")
    args = ap.parse_args(argv)

    cam = Camera(width=args.size[0], height=args.size[1], view=look_at(args.eye, (0, 0, 0)))
    scene = SCENES[args.scene]()
    if args.golden:
        from . import golden, quantize

        ctrl_q, index, basis = quantize.quantize_scene(scene)
        cam_q = quantize.quantize_camera(cam, rate=args.rate)
        frame = golden.render(ctrl_q, index, basis, cam_q, rate=args.rate)
    else:
        frame = render(scene, cam, rate=args.rate)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame.color).save(args.out)
    print(json.dumps({"out": str(args.out), **frame.stats}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
