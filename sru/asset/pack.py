"""命令行：把测试场景打包成 .sru 资产。

    python -m sru.asset.pack --scene teapot --out tmp/teapot.sru
    python -m sru.asset.pack --scene teapot --material teapot --out tmp/teapot.sru   # 带材质（M6.4）

`--material teapot` 给全部面片挂一个材质（`TEAPOT_MATERIAL`，含运行时定点参数），与上板茶壶
用例 `tools/rtl/cases_core.py` 用的是同一份，C 运行时库从这份 .sru 建出的面片表 / 材质表与该用例
相同（计划书已定事项第 65 条）。不带这个选项时与以前一样没有材质。
"""

from __future__ import annotations

import argparse
from pathlib import Path

from sru.scene.scenes import SCENES
from .format import write_sru, scene_to_asset

# 上板茶壶的材质（原在 tools/rtl/cases_core.py，2026-11-28 挪来做唯一来源）。
TEAPOT_MATERIAL = {
    "mtoon": {
        "base_color_factor": [1.0, 1.0, 1.0],
        "shade_color_factor": [0.5, 0.5, 0.5],
        "shading_toony": 0.9,
        "shading_shift": 0.0,
    },
    "shade_class": "other",
}

MATERIALS = {"teapot": TEAPOT_MATERIAL}


def with_material(asset, material: dict):
    """给资产的全部面片挂同一个材质（材质号 0），材质带运行时定点参数。"""
    import numpy as np

    from sru.shading.shade import runtime_params

    row = dict(material)
    row["runtime"] = runtime_params(row)
    asset.materials = [row]
    asset.patch_material = np.zeros(len(asset.patch_material), dtype=np.int32)
    return asset


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="SRU 资产打包")
    ap.add_argument("--scene", choices=sorted(SCENES), default="torus")
    ap.add_argument("--out", type=Path, default=Path("tmp/out.sru"))
    ap.add_argument("--material", choices=["none"] + sorted(MATERIALS), default="none",
                    help="给全部面片挂的材质（默认没有）")
    args = ap.parse_args(argv)

    scene = SCENES[args.scene]()
    asset = scene_to_asset(scene, name=args.scene)
    if args.material != "none":
        asset = with_material(asset, MATERIALS[args.material])
    write_sru(args.out, asset)
    print(f"wrote {args.out} ({args.out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
