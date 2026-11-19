"""命令行：把测试场景打包成 .sru 资产。

    python -m sru.asset.pack --scene teapot --out tmp/teapot.sru
"""

from __future__ import annotations

import argparse
from pathlib import Path

from sru.scene.scenes import SCENES
from .format import write_sru, scene_to_asset


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="SRU 资产打包")
    ap.add_argument("--scene", choices=sorted(SCENES), default="torus")
    ap.add_argument("--out", type=Path, default=Path("tmp/out.sru"))
    args = ap.parse_args(argv)

    scene = SCENES[args.scene]()
    asset = scene_to_asset(scene, name=args.scene)
    write_sru(args.out, asset)
    print(f"wrote {args.out} ({args.out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
