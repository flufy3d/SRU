#!/usr/bin/env python
"""M2.46：整套资产的边分类与「跨单元几何重合边」统计。

用法：
    .venv/Scripts/python.exe -X utf8 scripts/m2_46_edges.py --budget 5000 --out tmp/m246_edges.json

统计（全部来自控制笼拓扑 + 几何，不按单元/类别名）：

1. 每条笼边的钉 0 原因：ok（可共享）/ open（只被 1 片使用）/ degenerate /
   crease / angle（两侧极限法线夹角 > 45°）；
2. 每片每条边的钉 0 占比；
3. **跨单元几何重合**：两个不同单元（全局顶点编号不同、拓扑上不相邻）的边，
   两个端点的位置在 Q12（0.244 mm）量化后相同。这类边在拓扑上是两条边，
   M2.44 第 9.4 条担心它们各自算一列边样本、位移不同会裂开。
   这里按原因配对统计：如果两侧都是 open → 两侧位移都是 0 → 重合保持；
   如果至少一侧可共享 → 会有一侧被位移（最大 |边列| 给出潜在缝宽）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sru.asset.cage import load_units  # noqa: E402
from sru.asset.compile import load_fitted_units  # noqa: E402
from sru.asset.dispedge import (  # noqa: E402
    REASON_NAMES, REASON_OK, REASON_OPEN, build_edge_table, SIDE_CORNERS)
from sru.asset.stencil import build_stencils, patch_control_points  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=5000)
    ap.add_argument("--out", type=Path, default=REPO / "tmp" / "m246_edges.json")
    ap.add_argument("--asset", type=Path, default=None,
                    help="可选：从资产拿官方表做交叉核对")
    a = ap.parse_args(argv)

    units = load_fitted_units(a.budget)
    vs, qs, patch_unit, crease = [], [], [], []
    off = 0
    for i, u in enumerate(units):
        vs.append(u.vertices)
        qs.append(u.quads + off)
        patch_unit.append(np.full(u.quads.shape[0], i, dtype=np.int64))
        ce = getattr(u, "crease_edges", None)
        if ce is not None and len(ce):
            crease.append(np.asarray(ce, np.int64) + off)
        off += u.vertices.shape[0]
    V = np.concatenate(vs, axis=0)
    Q = np.concatenate(qs, axis=0)
    patch_unit = np.concatenate(patch_unit)
    off_i = np.cumsum([0] + [int(np.asarray(u.vertices).shape[0]) for u in units])
    CR = np.concatenate(crease, axis=0) if crease else None
    st = build_stencils(V, Q, crease=CR)
    C_all = patch_control_points(V, st)
    tab = build_edge_table(Q, C_all, crease_edges=CR, n_vertices=int(V.shape[0]))

    reason = np.asarray(tab["edge_reason"])
    sides = tab["edge_sides"]
    hist = {REASON_NAMES[int(r)]: int((reason == r).sum()) for r in np.unique(reason)}
    side_pinned = (reason[tab["patch_edge_id"]] != REASON_OK)
    out = {
        "budget": int(a.budget),
        "control_points": int(V.shape[0]),
        "patches": int(Q.shape[0]),
        "units": len(units),
        "edges": int(reason.size),
        "edge_reason": hist,
        "edge_reason_sides": {REASON_NAMES[int(r)]: int((reason[tab["patch_edge_id"]] == r).sum())
                              for r in np.unique(reason)},
        "patch_sides": int(side_pinned.size),
        "pinned_sides": int(side_pinned.sum()),
        "shared_sides": int((~side_pinned).sum()),
        "vertex_samples": int(np.asarray(tab["vert_ok"]).size),
        "vertex_samples_pinned": int((~np.asarray(tab["vert_ok"], dtype=bool)).sum()),
        "edge_angle_deg_ok": tab["stats"].get("edge_angle_deg", {}),
    }

    # ---- 跨单元几何重合（拓扑不相邻、位置相同）-----------------------------
    ea = np.asarray(tab["edge_a"], dtype=np.int64)      # (E,2)，规范方向
    q = np.rint(np.asarray(V, dtype=np.float64) * 4096.0).astype(np.int64)
    # 每条边属于哪个单元（两侧面片都在同一个单元内，这是拓扑的定义）
    side_p = np.zeros(reason.size, dtype=np.int64)
    side_u = np.zeros(reason.size, dtype=np.int64)
    for e, lst in enumerate(sides):
        ps = [p for (p, _s, _f) in lst]
        side_p[e] = min(ps) if ps else -1
        side_u[e] = patch_unit[min(ps)] if ps else -1
    key = np.stack([q[ea[:, 0]], q[ea[:, 1]]], axis=1)   # (E,2,3)，规范方向
    order = np.lexsort((key[:, 1, 2], key[:, 1, 1], key[:, 1, 0],
                        key[:, 0, 2], key[:, 0, 1], key[:, 0, 0]))
    ks = key[order]
    groups = []
    start = 0
    for i in range(1, ks.shape[0] + 1):
        if i == ks.shape[0] or not np.array_equal(ks[i], ks[start]):
            if i - start > 1:
                groups.append(order[start:i])
            start = i
    cross = []
    for g in groups:
        if len({int(side_u[e]) for e in g}) < 2:
            continue          # 同一个单元内部的重合（例如自贴合的薄片）不算跨单元
        cross.append(g)
    pair_hist = {}
    worst_gap_mm = 0.0
    one_shared = 0
    both_shared = 0
    both_pinned = 0
    for g in cross:
        rs = sorted(int(reason[e]) for e in g)
        nm = "+".join(REASON_NAMES[r] for r in rs)
        pair_hist[nm] = pair_hist.get(nm, 0) + 1
        n_shared = int(sum(1 for r in rs if r == REASON_OK))
        if n_shared == 0:
            both_pinned += 1
        elif n_shared == len(rs):
            both_shared += 1
        else:
            one_shared += 1
    out["cross_unit_groups"] = len(cross)
    out["cross_unit_pair_hist"] = pair_hist
    out["cross_unit_both_pinned"] = both_pinned
    out["cross_unit_both_shared"] = both_shared
    out["cross_unit_one_shared"] = one_shared
    out["cross_unit_note"] = (
        "拓扑上不同单元的边各自成组。两侧都 open 时位移都是 0（钉 0），重合保持；"
        "『one_shared』的组才可能出现一侧被位移、另一侧不动的缝。")

    # ---- 开放边界端点离「另一个单元的顶点」有多近 -------------------------
    # 精确重合是 0 组；这里给出「最近的跨单元点」距离分布，说明有没有贴到亚毫米
    # 量级的实例（有的话才需要担心一侧位移、另一侧不动）。
    from scipy.spatial import cKDTree
    vpos = np.asarray(V, dtype=np.float64)
    vert_unit = np.full(V.shape[0], -1, np.int64)
    for i, u in enumerate(units):
        sl = slice(off_i[i], off_i[i + 1])
        vert_unit[sl] = i
    open_sides = np.nonzero(reason == REASON_OPEN)[0]
    pts = []
    owner = []
    for e in open_sides:
        for vi in ea[e]:
            pts.append(vpos[vi])
            owner.append(vert_unit[vi])
    near = {}
    if pts:
        pts = np.asarray(pts, np.float64)
        owner = np.asarray(owner, np.int64)
        tree = cKDTree(vpos)
        dist, idx = tree.query(pts, k=16)
        best = np.full(pts.shape[0], np.inf)
        for k in range(idx.shape[1]):
            other = vert_unit[idx[:, k]] != owner
            best = np.where(other & np.isfinite(best) & (k > 0),
                            np.minimum(best, dist[:, k]), np.where(other & (best == np.inf),
                                                                   dist[:, k], best))
        best = best[np.isfinite(best)]
        if best.size:
            near = {
                "points": int(best.size),
                "min_mm": float(best.min() * 1000.0),
                "p1_mm": float(np.percentile(best, 1) * 1000.0),
                "p5_mm": float(np.percentile(best, 5) * 1000.0),
                "p50_mm": float(np.percentile(best, 50) * 1000.0),
                "under_0.25mm": int((best < 0.25e-3).sum()),
                "under_1mm": int((best < 1.0e-3).sum()),
            }
    out["open_boundary_to_other_unit"] = near

    if a.asset is not None:
        from sru.asset.format import read_sru
        aset = read_sru(a.asset)
        de = aset.disp_edge
        if de is None:
            out["asset_check"] = {"disp_edge": None}
        else:
            if de["edge_len"].size:
                # 每条可共享边的边列幅度（最大 |d| = 127*step）
                amp = np.where(reason == REASON_OK,
                               np.abs(np.asarray(de["edge_step_q16"], np.int64)) * 127.0 / 65536.0,
                               0.0)
                worst_gap_mm = float(amp.max() * 1000.0)
            out["asset_check"] = {
                "disp_edge": True,
                "edges_in_asset": int(np.asarray(de["edge_len"]).size),
                "pinned_sides": int(np.asarray(de["patch_edge_pinned"]).sum()),
                "max_edge_amplitude_mm": worst_gap_mm,
                "same_patch_edge_id": bool(np.array_equal(
                    np.asarray(de["patch_edge_id"]), np.asarray(tab["patch_edge_id"]))),
            }
    out["cross_unit_max_gap_mm"] = worst_gap_mm
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
