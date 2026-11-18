#!/usr/bin/env python
"""M2.53：并排表（旧规则旧模式 | 旧规则新模式 | 新规则旧模式 | 新规则新模式 |
M2.52 z2 | 本轮最终）+ 贴图字节拆分 + 等级直方图。

    python scripts/m2_53_table.py --tags m249_zero m249_shared m253_int_zero \
        m253_int_shared m252_z2 m253_final
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
EV = REPO / "tmp" / "m248_eval"
sys.path.insert(0, str(REPO))


def map_bytes(asset):
    """资产 BAKE 块里位移 / 颜色 / alpha 各占多少字节（按 format.write_sru 的存法）。"""
    P = int(asset.num_patches)
    lv = (1 << np.asarray(asset.bake_level_log2, np.int64)).reshape(P)
    flags = (np.asarray(asset.bake_flags, np.int64).reshape(P)
             if np.asarray(asset.bake_flags).size else np.zeros(P, np.int64))
    mode = int(getattr(asset, "bake_color_mode", 0))
    L2 = lv * lv
    disp = int(np.where(flags & 1, 1, L2).sum())
    color = int(np.where(flags & 2, 2, (L2 // 2 if mode else 2 * L2)).sum())
    alpha = int(np.where(flags & 4, 0, L2).sum())
    return {"disp": disp, "color": color, "alpha": alpha,
            "total": disp + color + alpha}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--assets", nargs="*", default=None,
                    help="与 --tags 对齐的资产路径（不给则用 tmp/<tag>.sru）")
    a = ap.parse_args(argv)
    rows = {}
    from sru.asset.format import read_sru
    for i, t in enumerate(a.tags):
        p = EV / f"{t}.json"
        if not p.exists():
            print("missing eval", p)
            rows[t] = None
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        apath = (Path(a.assets[i]) if a.assets and i < len(a.assets)
                 else REPO / "tmp" / f"{t}.sru")
        if apath.exists():
            d["map_bytes"] = map_bytes(read_sru(apath))
        rows[t] = d

    def g(t, path):
        cur = rows.get(t)
        if not cur:
            return None
        for k in path.split("."):
            cur = cur.get(k) if isinstance(cur, dict) else None
            if cur is None:
                return None
        return cur

    items = [
        ("面片", ("patches",), "%.0f"),
        ("控制点", ("control_points",), "%.0f"),
        ("文件字节", ("size_bytes",), "%.0f"),
        ("贴图 位移字节", ("map_bytes.disp",), "%.0f"),
        ("贴图 颜色字节", ("map_bytes.color",), "%.0f"),
        ("贴图 alpha 字节", ("map_bytes.alpha",), "%.0f"),
        ("胸像 IoU", ("shots.upper.iou",), "%.4f"),
        ("胸像 类别", ("shots.upper.category_agreement",), "%.4f"),
        ("胸像 深度中位/95", ("shots.upper.depth_median_mm", "shots.upper.depth_p95_mm"), "%.3f/%.2f"),
        ("胸像 颜色 1px/原", ("shots.upper.color_mae_1px", "shots.upper.color_mae"), "%.2f/%.2f"),
        ("脸部 IoU", ("shots.face.iou",), "%.4f"),
        ("脸部 类别", ("shots.face.category_agreement",), "%.4f"),
        ("脸部 深度中位/95", ("shots.face.depth_median_mm", "shots.face.depth_p95_mm"), "%.3f/%.2f"),
        ("脸部 颜色 1px/原", ("shots.face.color_mae_1px", "shots.face.color_mae"), "%.2f/%.2f"),
        ("全身 IoU", ("shots.full.iou",), "%.4f"),
        ("全身 类别", ("shots.full.category_agreement",), "%.4f"),
        ("全身 深度中位/95", ("shots.full.depth_median_mm", "shots.full.depth_p95_mm"), "%.3f/%.2f"),
        ("全身 颜色 1px/原", ("shots.full.color_mae_1px", "shots.full.color_mae"), "%.2f/%.2f"),
        ("脸部近景 颜色/色点", ("shots.face_closeup.color_mae_1px", "shots.face_closeup.color_dots"), "%.2f/%d"),
        ("嘴部近景 颜色/色点", ("shots.mouth_closeup.color_mae_1px", "shots.mouth_closeup.color_dots"), "%.2f/%d"),
        ("环绕 均 IoU/类别", ("orbit.iou_mean", "orbit.category_agreement_mean"), "%.4f/%.4f"),
        ("环绕 均 深度中位/95", ("orbit.depth_median_mm_mean", "orbit.depth_p95_mm_mean"), "%.3f/%.2f"),
        ("环绕 均 颜色 1px", ("orbit.color_mae_1px_mean",), "%.3f"),
        ("环绕 最差 IoU/类别", ("orbit.iou_worst", "orbit.category_agreement_worst"), "%.4f/%.4f"),
        ("环绕 最差 深度 95", ("orbit.depth_p95_mm_worst",), "%.2f"),
        ("环绕 最差 颜色 1px", ("orbit.color_mae_1px_worst",), "%.3f"),
        ("环绕 最差 色点", ("orbit.color_dots_worst",), "%.0f"),
        ("表情转移", ("extra.rig_passed",), "%d"),
        ("破洞率 %", ("extra.hole_rate",), "%.4f"),
    ]
    print("| 项 | " + " | ".join(a.tags) + " |")
    print("|---|" + "---:|" * len(a.tags))
    for label, keys, fmt in items:
        cells = []
        for t in a.tags:
            vals = [g(t, k) for k in keys]
            if any(v is None for v in vals):
                cells.append("—")
            else:
                vv = [float(v) * (100.0 if k == "extra.hole_rate" else 1.0)
                      for v, k in zip(vals, keys)]
                try:
                    cells.append(fmt % tuple(vv))
                except TypeError:
                    cells.append(fmt % vv[0])
        print(f"| {label} | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
