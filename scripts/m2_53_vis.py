#!/usr/bin/env python
"""M2.53：用**原模型三角网格**算「所有视角下都被挡住」的片，报告可见性降级能省多少。

等级规则本身没有用可见性（新规则只依赖该片自己的几何与贴图内容——这样减点配置
不会改变别的零件的等级）。本工具只回答：如果允许「原三角形在所有视角下都不可见
的片降到等级 1」，能省多少字节。

视角 = `scripts/m2_48_eval.py` 的 24 个环绕视角 + 三个验收镜头 + 两个近景；
遮挡 = 原三角网格自己（`m2_41_wireframe.rasterize_ref_tri` 的 id 缓冲），与控制笼
怎么减无关。一片对应的原三角形取它 4 个角 + 片心的最近原三角形；这些三角形在
所有视角都没出现过，才算这片被遮住。

    python scripts/m2_53_vis.py --asset tmp/m253_int_zero.sru --out tmp/m253_vis.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import m2_48_eval as E48  # noqa: E402
import m2_41_wireframe as W  # noqa: E402
from sru.asset.compile import load_fitted_units  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.stencil import build_stencils, patch_control_points  # noqa: E402


def patch_bytes2(level_color, level_disp, flag, color_mode=1):
    """M2.58：一个面片在 BAKE 块里实际占的字节（颜色/alpha 用颜色等级、位移用位移等级）。"""
    L2c = int(level_color) * int(level_color)
    L2d = int(level_disp) * int(level_disp)
    d = 1 if (flag & 1) else L2d
    if flag & 2:
        c = 2
    else:
        c = (L2c // 2 if int(color_mode) else 2 * L2c)   # M2.48 起颜色是 BC1
    a = 0 if (flag & 4) else L2c
    return d + c + a


def patch_bytes(level, flag, color_mode=1):
    """一个面片在 BAKE 块里实际占的字节（与 format.write_sru 的存法一致）。"""
    L2 = int(level) * int(level)
    d = 1 if (flag & 1) else L2
    if flag & 2:
        c = 2
    else:
        c = (L2 // 2 if int(color_mode) else 2 * L2)   # M2.48 起颜色是 BC1
    a = 0 if (flag & 4) else L2
    return d + c + a


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=REPO / "tmp" / "m253_vis.json")
    ap.add_argument("--model", type=Path, default=E48.DEFAULT_MODEL)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)

    t0 = time.time()
    h = E48.Harness(a.model, shots=("upper", "face", "full", "face_closeup", "mouth_closeup"),
                    orbit=True)
    units = h.units
    cats, _ = E48.E.category_table()
    tri_base = [0]
    for u in units:
        tri_base.append(tri_base[-1] + int(np.asarray(u.triangles).shape[0]))
    n_tri = tri_base[-1]
    seen = np.zeros(n_tri, dtype=bool)
    views = h.views
    for vi, (name, kind, cam, frame) in enumerate(views):
        tri_id, _cat, _rgb = W.rasterize_ref_tri(units, cam, cats, None)
        ids = tri_id[tri_id >= 0]
        seen[np.unique(ids)] = True
        if a.verbose:
            print(f"[vis] {vi + 1}/{len(views)} {name:16s} "
                  f"visible tris {len(np.unique(ids))}  {time.time() - t0:.0f}s", flush=True)

    # 面片 -> 该单元原网格里最近的原三角形（4 角 + 片心）
    fitted = load_fitted_units(5000)
    offs = np.cumsum([0] + [len(u.vertices) for u in fitted])
    V = np.concatenate([u.vertices for u in fitted])
    Q = np.concatenate([np.asarray(u.quads, np.int64) + offs[i]
                        for i, u in enumerate(fitted)])
    st = build_stencils(V, Q)
    C = patch_control_points(V, st)
    patch_unit = np.concatenate([np.full(len(u.quads), i, dtype=np.int64)
                                 for i, u in enumerate(fitted)])

    from scipy.spatial import cKDTree
    trees = []
    for u in units:
        pos = np.asarray(u.positions, dtype=np.float64)
        tris = np.asarray(u.triangles, dtype=np.int64).reshape(-1, 3)
        trees.append(cKDTree(pos[tris].mean(axis=1)) if tris.size
                     else cKDTree(np.zeros((1, 3))))
    hidden = np.zeros(len(C), dtype=bool)
    for p in range(len(C)):
        net = C[p]
        pts = np.stack([net[0, 0], net[0, -1], net[-1, -1], net[-1, 0],
                        net.reshape(-1, 3).mean(axis=0)], axis=0)
        ui = int(patch_unit[p])
        _d, j = trees[ui].query(pts, k=1)
        gid = np.unique(np.asarray(j, np.int64) + tri_base[ui])
        hidden[p] = not bool(seen[gid].any())

    asset = read_sru(a.asset)
    P = int(asset.num_patches)
    if P != len(hidden):
        raise SystemExit(f"面片数不一致：资产 {P} vs 笼 {len(hidden)}")
    # M2.58：颜色用颜色等级表、位移用位移等级表（旧资产两张相同）
    from sru.asset.render import patch_levels
    lv, lv_d = patch_levels(asset)
    lv = lv.reshape(P)
    lv_d = lv_d.reshape(P)
    flags = np.asarray(asset.bake_flags, np.int64).reshape(P)
    cmode = int(getattr(asset, "bake_color_mode", 0))
    b_now = np.array([patch_bytes2(int(lv[p]), int(lv_d[p]), int(flags[p]), cmode)
                      for p in range(P)], dtype=np.int64)
    b_min = np.array([patch_bytes(1, int(flags[p]), cmode) for p in range(P)],
                     dtype=np.int64)
    save = np.where(hidden, b_now - b_min, 0)
    by_cat = {}
    for p in range(P):
        if not hidden[p]:
            continue
        cat = units[int(patch_unit[p])].category
        e = by_cat.setdefault(cat, {"patches": 0, "bytes_now": 0, "bytes_saved": 0})
        e["patches"] += 1
        e["bytes_now"] += int(b_now[p])
        e["bytes_saved"] += int(save[p])
    out = {
        "asset": str(a.asset),
        "views": len(views),
        "visible_triangles": int(seen.sum()),
        "triangles": int(n_tri),
        "patches": P,
        "hidden_patches": int(hidden.sum()),
        "bytes_now": int(b_now.sum()),
        "bytes_if_hidden_level1": int(b_now.sum() - save.sum()),
        "bytes_saved": int(save.sum()),
        "bytes_saved_frac": float(save.sum()) / max(int(b_now.sum()), 1),
        "by_category": by_cat,
        "seconds": round(time.time() - t0, 1),
    }
    a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "by_category"},
                     ensure_ascii=False, indent=1))
    for cat, e in sorted(by_cat.items(), key=lambda kv: -kv[1]["bytes_saved"]):
        print(f"  {cat:14s} {e['patches']:5d} 片  {e['bytes_saved']:8d} B")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
