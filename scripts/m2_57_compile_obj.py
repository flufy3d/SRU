#!/usr/bin/env python
"""M2.57 通用入口：带 UV 的三角网格 OBJ + 贴图 -> .sru 资产。

    # 自动建笼（弦收缩）
    python scripts/m2_57_compile_obj.py \
        --obj D:/Projects/models-public/spot/spot/spot_triangulated.obj \
        --texture D:/Projects/models-public/spot/spot/spot_texture.png \
        --patches 180 --out tmp/spot/spot_180.sru

    # 理想笼对照（控制笼 OBJ 直接当四边形笼）
    python scripts/m2_57_compile_obj.py --obj ... --texture ... \
        --ideal-cage .../spot_control_mesh.obj --out tmp/spot/spot_ideal180.sru

核心在 `sru/asset/generic.py`：不读 VRM / 不依赖骨骼 / 零件类别名 / tmp/cage_grid /
溟月镜头预设。位移默认 `shared`（公共边共用位移），贴图等级默认统一 32。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sru.asset import generic  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description="M2.57 通用 OBJ -> .sru")
    ap.add_argument("--obj", required=True, help="带 UV 的三角网格 OBJ（输入）")
    ap.add_argument("--texture", default=None, help="贴图（PNG/JPG）")
    ap.add_argument("--patches", type=int, default=180, help="目标面片数")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--extent", type=float, default=generic.DEFAULT_EXTENT_M,
                    help="归一化后最长轴的米数（默认 1.6）")
    ap.add_argument("--level", type=int, default=32, help="统一贴图等级（默认 32）")
    ap.add_argument("--level-rule", choices=("uniform", "intrinsic"), default="intrinsic",
                    help="intrinsic（默认，M2.58 起：该片自己的内容自适应）；"
                         "uniform 走统一 --level（M2.57 的旧行为）")
    ap.add_argument("--disp-edge", choices=("zero", "shared"), default="shared")
    ap.add_argument("--no-fit", action="store_true", help="跳过最小二乘拟合")
    ap.add_argument("--ideal-cage", default=None,
                    help="直接使用这个控制笼 OBJ（混合 n 边面转成纯四边笼）")
    ap.add_argument("--cap-max-mm", type=float, default=48.0,
                    help="位移射线搜索半径上限（mm）；粗笼需要比溟月的 16 mm 大")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)

    kw = dict(out=a.out, target_extent=a.extent, disp_edge=a.disp_edge,
              level=a.level, verbose=a.verbose)
    if a.ideal_cage:
        asset, obj, meta = generic.compile_ideal_cage(
            a.obj, a.ideal_cage, a.texture, **kw,
            cap_max_mm=a.cap_max_mm)
    else:
        asset, obj, meta = generic.compile_obj(
            a.obj, a.texture, patches=a.patches, fit=not a.no_fit,
            level_rule=a.level_rule, cap_max_mm=a.cap_max_mm, **kw)
    print(json.dumps(meta, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
