#!/usr/bin/env python
"""M2.56 D：皮肤薄片取色发黑的归因（只用几何量）。

对指定分量的现有笼：
  1. 每片 4×4 采样点 P（笼曲面，未位移）；
  2. P 到本分量原三角形的最近三角形 T1（距离 d1、颜色 c1）——正是烘焙 `nearest`
     取色会写的那个纹素；
  3. P 到「不与 T1 共顶点」的最近三角形 T2（距离 d2、颜色 c2）——另一折 / 另一层；
  4. 统计 d1、d2、d2−d1、c1 与 c2 的亮度差，以及与「渲染后表面（位移到原表面）
     的最近三角形」的颜色差。
阴影、法线都不参与（体检的颜色口径是 ambient=255 / diffuse=0）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sru.asset.bake import _closest_bary  # noqa: E402
from sru.asset.parts import build_unit_set, load_model  # noqa: E402

import m2_5_eval as E  # noqa: E402
import m2_42_rd as RD  # noqa: E402
import m2_52_comp as C  # noqa: E402

DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"
CAGE_DIR = REPO / "tmp" / "cage_grid" / "5000"


def _uv_color(uvtex, tri_verts, bary):
    """tri_verts 是三角形的三个**原顶点号**（uvtex 的 UV 按顶点存）。"""
    vuv, tex, _t = uvtex
    img, _alpha = tex
    uv = (bary[:, 0:1] * vuv[tri_verts[:, 0]] + bary[:, 1:2] * vuv[tri_verts[:, 1]]
          + bary[:, 2:3] * vuv[tri_verts[:, 2]])
    H, W = img.shape[:2]
    py = np.clip((uv[:, 1] * H).astype(int), 0, H - 1)
    px = np.clip((uv[:, 0] * W).astype(int), 0, W - 1)
    return np.asarray(img[py, px], np.float64)


def closest(points, tri):
    """points (N,3) -> 最近三角形的 (距离, 三角形号, 重心坐标)。"""
    from scipy.spatial import cKDTree
    tree = cKDTree(tri.mean(axis=1))
    k = int(min(16, len(tri)))
    d, idx = tree.query(points, k=k)
    if k == 1:
        idx = idx[:, None]
    tp = tri[idx]                                   # (N,K,3,3)
    bary = _closest_bary(points[:, None, :], tp[:, :, 0, :], tp[:, :, 1, :],
                         tp[:, :, 2, :])
    q = (bary[..., 0:1] * tp[:, :, 0, :] + bary[..., 1:2] * tp[:, :, 1, :]
         + bary[..., 2:3] * tp[:, :, 2, :])
    dist = np.linalg.norm(points[:, None, :] - q, axis=2)
    j = dist.argmin(1)
    ar = np.arange(len(points))
    return dist[ar, j], idx[ar, j], bary[ar, j]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit", required=True)
    ap.add_argument("--comp", nargs="+", type=int, required=True)
    ap.add_argument("--out", type=Path, default=REPO / "tmp" / "m256_skin_probe.json")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    a = ap.parse_args(argv)
    model = load_model(a.model)
    units = {u.safe_name: u for u in build_unit_set(model).units}
    u = units[a.unit]
    out = {"unit": u.safe_name, "components": {}}
    for ci in a.comp:
        c = next(x for x in u.components if int(x.index) == int(ci))
        v0, q0, _cc0, _ce0 = C.comp_existing_geometry(CAGE_DIR / f"{u.safe_name}.npz", ci)
        st = RD.build_stencils(v0, np.asarray(q0, np.int64), crease=None)
        M, S = RD.build_M(st, n_samples=4)
        P = np.asarray(M @ v0, np.float64)
        tri = np.asarray(c.positions, np.float64)[np.asarray(c.triangles, np.int64)]
        d1, t1, b1 = closest(P, tri)
        # 第二折：排除与 T1 共顶点的三角形
        used = np.asarray(c.triangles, np.int64)[t1]
        tri_id = np.arange(len(tri))
        uvtex = E._unit_uv_and_tex([C.UnitView(u, c)], model)
        tri_v = np.asarray(c.triangles, np.int64)
        c1 = _uv_color(uvtex[0], tri_v[t1], b1)
        # 另一折：把 T1 的三个顶点标成禁用，逐点重查（只查最近邻中心的一批）
        from scipy.spatial import cKDTree
        tree = cKDTree(tri.mean(axis=1))
        k = int(min(32, len(tri)))
        _dd, idx = tree.query(P, k=k)
        tp = tri[idx]
        bary = _closest_bary(P[:, None, :], tp[:, :, 0, :], tp[:, :, 1, :], tp[:, :, 2, :])
        q = (bary[..., 0:1] * tp[:, :, 0, :] + bary[..., 1:2] * tp[:, :, 1, :]
             + bary[..., 2:3] * tp[:, :, 2, :])
        dist = np.linalg.norm(P[:, None, :] - q, axis=2)
        tri_v_all = np.asarray(c.triangles, np.int64)[idx]       # (N,K,3)
        shared = (idx == t1[:, None]) | (
            tri_v_all[:, :, :, None] == used[:, None, None, :]).any(-1).any(-1)
        dist2 = np.where(shared, np.inf, dist)
        j2 = dist2.argmin(1)
        ar = np.arange(len(P))
        d2 = dist2[ar, j2]
        has2 = np.isfinite(d2)
        c2 = np.full_like(c1, np.nan)
        if has2.any():
            tj = idx[ar[has2], j2[has2]]
            c2[has2] = _uv_color(uvtex[0], tri_v[tj], bary[ar[has2], j2[has2]])
        lum1 = c1.mean(1)
        lum2 = c2.mean(1)
        dark1 = lum1 < 90
        both = has2 & np.isfinite(lum2)
        rec = {
            "orig_verts": int(len(c.positions)), "cage_points": int(len(v0)),
            "cage_quads": int(len(q0)),
            "base_dist_mm_p50_p95": [float(np.percentile(d1, 50) * 1000),
                                     float(np.percentile(d1, 95) * 1000)],
            "second_fold_dist_mm_p50_p95": [float(np.percentile(d2[both], 50) * 1000),
                                            float(np.percentile(d2[both], 95) * 1000)]
            if both.any() else None,
            "gap_mm_p50_p95": [float(np.percentile((d2 - d1)[both], 50) * 1000),
                               float(np.percentile((d2 - d1)[both], 95) * 1000)]
            if both.any() else None,
            "color1_lum_p50": float(np.median(lum1)),
            "color2_lum_p50": float(np.median(lum2[both])) if both.any() else None,
            "frac_dark_at_base": float(dark1.mean()),
            "frac_gap_lt_1mm_and_other_darker":
                float(np.mean(both & ((d2 - d1) < 0.001) & (lum2 < lum1 - 20)))
            if both.any() else 0.0,
            "samples": int(len(P)),
        }
        out["components"][str(int(ci))] = rec
        print(f"[skin] {u.safe_name}#{ci}: 笼面到原表面 {rec['base_dist_mm_p50_p95'][0]:.2f}/"
              f"{rec['base_dist_mm_p50_p95'][1]:.2f} mm；另一折 {rec['second_fold_dist_mm_p50_p95']} "
              f"mm；间距 {rec['gap_mm_p50_p95']} mm；亮度 最近的 "
              f"{rec['color1_lum_p50']:.0f} / 另一折 {rec['color2_lum_p50']}；"
              f"基面取色发黑 {100 * rec['frac_dark_at_base']:.1f}%，"
              f"「另一折更近且更暗」{100 * rec['frac_gap_lt_1mm_and_other_darker']:.1f}%")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[skin] 写 {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
