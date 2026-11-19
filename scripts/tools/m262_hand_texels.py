#!/usr/bin/env python
"""M2.62-B：手部逐纹素诊断（候选 vs 现正式资产）。

对手部（几何量选出的两个笼分量）的每一片，按渲染器的取样规则在 16×16 参数格点上取
位移，沿解析法线偏移，量「位移后点到原网格的有符号距离」（正 = 在原曲面外侧）。
分组：片内 / 边圈（外一圈）/ 角点；并按射线类别、钉 0 边、相邻片位移等级差、
边列长度 vs 本片等级分列。

    .venv/Scripts/python.exe -X utf8 tmp/m262_hand_texels.py --tag cand --asset tmp/m262_shoe.sru
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from sru import reference  # noqa: E402
from sru.asset.bake import PILOT_N, bake_asset  # noqa: E402
from sru.asset.compile import load_fitted_units  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.quadcheck import _closest_points_multi  # noqa: E402
from sru.asset.render import patch_levels  # noqa: E402
from sru.asset.stencil import build_stencils, patch_control_points  # noqa: E402
from sru.asset.parts import load_model  # noqa: E402
from sru.patch import eval_float  # noqa: E402
import m2_47_deform as D  # noqa: E402
import m262_hand as H  # noqa: E402

NN = 17   # 参数格点数（含边界）


def nearest(pts, otr, tree, k=12):
    N = pts.shape[0]
    d = np.zeros(N)
    cp = np.zeros((N, 3))
    tt = np.zeros(N, np.int64)
    for s in range(0, N, 20000):
        e = min(s + 20000, N)
        p = pts[s:e]
        _dd, ii = tree.query(p, k=min(k, otr.shape[0]))
        ii = np.atleast_2d(ii)
        best = np.full(p.shape[0], np.inf)
        bp = np.zeros((p.shape[0], 3))
        bt = np.zeros(p.shape[0], np.int64)
        for j in range(ii.shape[1]):
            c = ii[:, j]
            q, dj = _closest_points_multi(p, otr[c, 0], otr[c, 1], otr[c, 2])
            t = dj < best
            best[t] = dj[t]
            bp[t] = q[t]
            bt[t] = c[t]
        d[s:e] = best
        cp[s:e] = bp
        tt[s:e] = bt
    return d, cp, tt


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset", type=Path, default=REPO / "tmp" / "m262_shoe.sru")
    ap.add_argument("--tag", default="cand")
    ap.add_argument("--cage-dir", type=Path, default=REPO / "tmp" / "cage_mix" / "m262_shoe")
    ap.add_argument("--fit-dir", type=Path, default=REPO / "tmp" / "fit_mix" / "m262_shoe")
    ap.add_argument("--model", type=Path, default=H.DEFAULT_MODEL)
    ap.add_argument("--no-rebake", action="store_true")
    a = ap.parse_args(argv)
    t0 = time.time()
    units = load_fitted_units(5000, cage_dir=a.cage_dir, fit_dir=a.fit_dir)
    patch_unit, patch_comp = H.unit_tables(units)
    hands = H.hand_components(units)
    handp = np.zeros(patch_unit.size, bool)
    for h in hands:
        handp |= (patch_unit == h["unit"]) & (patch_comp == h["comp"])
    a_asset = read_sru(a.asset)
    P = int(a_asset.num_patches)
    assert P == patch_unit.size, (P, patch_unit.size)
    Lc, Ld = patch_levels(a_asset)
    step = np.asarray(a_asset.bake_disp_step_q16, np.float64) / 65536.0
    sampler = D.DispSampler(a_asset)
    de = a_asset.disp_edge
    peid = np.asarray(de["patch_edge_id"], np.int64)
    ppin = np.asarray(de["patch_edge_pinned"], bool)
    lens = np.asarray(de["edge_len"], np.int64)
    cols = np.asarray(de["edge_cols"], np.float64)
    estep = np.asarray(de["edge_step_q16"], np.float64) / 65536.0
    vdisp = np.asarray(de["vert_disp"], np.float64)
    vstep = np.asarray(de["vert_step_q16"], np.float64) / 65536.0
    e2p = {}
    for p in range(P):
        for s in range(4):
            eid = int(peid[p, s])
            if eid >= 0:
                e2p.setdefault(eid, []).append(int(p))

    # 控制点 + 原网格
    V = np.concatenate([np.asarray(u.vertices, np.float64) for u in units])
    qg = np.concatenate([np.asarray(u.quads, np.int64) + off
                         for off, u in zip(np.cumsum([0] + [len(u.vertices) for u in units]), units)])
    st = build_stencils(V, qg)
    C = patch_control_points(V, st)
    np.save(REPO / "tmp" / f"m262_C_{a.tag}.npy", C)

    uv = (np.arange(NN) + 0.5) / NN            # 纹素中心，避免正好落在边界上
    vals = np.append(uv, 1.0)
    UU, VV = np.meshgrid(vals, vals)
    grid_u = UU.ravel()
    grid_v = VV.ravel()
    is_bd = ((grid_u <= 1e-9) | (grid_u >= 1 - 1e-9) |
             (grid_v <= 1e-9) | (grid_v >= 1 - 1e-9))
    is_corner = (((grid_u <= 1e-9) | (grid_u >= 1 - 1e-9)) &
                 ((grid_v <= 1e-9) | (grid_v >= 1 - 1e-9)))

    # 射线类别（重烘 body skin，带 diag）
    ray_cls = None
    if not a.no_rebake:
        model = load_model(a.model)
        print("rebaking body skin with diag ...", flush=True)
        units_ray = {units[h["unit"]].safe_name for h in hands}
        res = bake_asset(units, C, patch_unit, model, levels=np.ones(P, np.int64),
                         budget=5000, verbose=False, only_units=units_ray,
                         shared_edges=True, cap_mode="patch", diag_rays=True)
        ray_cls = res.ray_cls
        np.savez(REPO / "tmp" / f"m262_raydiag_{a.tag}.npz", ray_cls=ray_cls,
                 cap=res.disp_cap_mm, probe=res.probe_cap_mm, nohit=res.nohit)

    rows = []
    for p in np.nonzero(handp)[0]:
        p = int(p)
        ui = int(patch_unit[p])
        u = units[ui]
        comp = int(patch_comp[p])
        oc = np.asarray(u.orig_comp, np.int64) == comp
        ov = np.asarray(u.orig_vertices, np.float64)
        ot = np.asarray(u.orig_tris, np.int64)
        ot = ot[oc[ot[:, 0]]]
        if ot.size == 0:
            continue
        otr = ov[ot]
        tree = cKDTree(otr.mean(axis=1))
        ctrl = C[p]
        S = eval_float(ctrl, UU[0:1, :], VV[:, 0:1], basis="bezier").reshape(-1, 3)
        # 与渲染器同向的法线
        nrm = reference.analytic_normal(ctrl, grid_u, grid_v, basis="bezier")
        d = sampler(p, grid_u, grid_v)
        Pd = S + d[:, None] * nrm
        dist, cp, tt = nearest(Pd, otr, tree)
        _dS, cpS, ttS = nearest(S, otr, tree)
        nf = np.cross(otr[tt, 1] - otr[tt, 0], otr[tt, 2] - otr[tt, 0])
        nf /= np.maximum(np.linalg.norm(nf, axis=1, keepdims=True), 1e-30)
        sgn = 1.0 if float(np.median(np.einsum("nc,nc->n", nf, nrm))) >= 0 else -1.0
        nf = nf * sgn
        # M2.47 的口径：ideal = 最近点在本片法线上的投影；actual = 位移本身（沿本片法线）。
        # err = actual - ideal > 0 = 推到原曲面外侧（过量）。
        ideal = np.einsum("nc,nc->n", cpS - S, nrm)
        err = d - ideal
        # 每侧信息
        sides = []
        for s in range(4):
            eid = int(peid[p, s])
            sides.append({"pinned": bool(ppin[p, s]), "edge": eid,
                          "len": int(lens[eid]) if eid >= 0 else 0})
        nb_lv = []
        for s in range(4):
            eid = int(peid[p, s])
            if eid < 0 or ppin[p, s]:
                continue
            for q in e2p.get(eid, []):
                if q != p:
                    nb_lv.append(int(Ld[q]))
        rows.append({"p": p, "Ld": int(Ld[p]), "Lc": int(Lc[p]),
                     "step_mm": float(step[p] * 1000),
                     "max_d_mm": float(np.abs(d).max() * 1000),
                     "max_d_ring_mm": float(np.abs(d[is_bd]).max() * 1000)
                     if is_bd.any() else 0.0,
                     "sides": sides, "nb_Ld": sorted(set(nb_lv)),
                     "edge_len_max": int(max([s["len"] for s in sides]) or 0),
                     "dist_p50_mm": float(np.median(dist) * 1000),
                     "sign_in_mm": float(np.percentile(err[~is_bd], 95) * 1000)
                     if (~is_bd).any() else 0.0,
                     "sign_bd_mm": float(np.percentile(err[is_bd], 95) * 1000)
                     if is_bd.any() else 0.0,
                     "over_bd_015": int((err[is_bd] > 0.15e-3).sum()),
                     "over_in_015": int((err[~is_bd] > 0.15e-3).sum()),
                     "n_bd": int(is_bd.sum()),
                     "ideal_bd_p95_mm": float(np.percentile(np.abs(ideal[is_bd]), 95) * 1000)
                     if is_bd.any() else 0.0,
                     "_signed": err, "_is_bd": is_bd, "_dist": dist, "_ideal": ideal,
                     "_cls": (ray_cls[p].ravel()[
                         np.clip(np.rint(grid_v * (PILOT_N - 1)).astype(int), 0, PILOT_N - 1)
                         * PILOT_N +
                         np.clip(np.rint(grid_u * (PILOT_N - 1)).astype(int), 0, PILOT_N - 1)]
                         if ray_cls is not None else None)})

    out = {"asset": str(a.asset), "tag": a.tag, "patches": len(rows),
           "level_hist": {int(k): int(v) for k, v in zip(*np.unique(Ld[handp], return_counts=True))}}

    def agg(sel, label):
        if not sel:
            return None
        sg = np.concatenate([r["_signed"][r["_is_bd"]] for r in sel])
        si = np.concatenate([r["_signed"][~r["_is_bd"]] for r in sel])
        dd = np.concatenate([r["_dist"] for r in sel])
        return {"group": label, "patches": len(sel),
                "ring_signed_p50_mm": float(np.percentile(sg, 50) * 1000),
                "ring_signed_p95_mm": float(np.percentile(sg, 95) * 1000),
                "ring_signed_max_mm": float(sg.max() * 1000),
                "ring_over_015_pct": float((sg > 0.15e-3).mean() * 100),
                "inner_signed_p95_mm": float(np.percentile(si, 95) * 1000),
                "inner_signed_max_mm": float(si.max() * 1000),
                "dist_p95_mm": float(np.percentile(dd, 95) * 1000)}

    tables = []
    tables.append(agg(rows, "all hand patches"))
    for lv in sorted({r["Ld"] for r in rows}):
        tables.append(agg([r for r in rows if r["Ld"] == lv], f"disp level {lv}"))
    tables.append(agg([r for r in rows if any(s["pinned"] for s in r["sides"])],
                      "has pinned side"))
    tables.append(agg([r for r in rows if not any(s["pinned"] for s in r["sides"])],
                      "all sides shared"))
    tables.append(agg([r for r in rows if r["nb_Ld"] and max(r["nb_Ld"]) > r["Ld"]],
                      "neighbor level higher"))
    tables.append(agg([r for r in rows if r["nb_Ld"] and max(r["nb_Ld"]) == r["Ld"]],
                      "neighbor level equal"))
    tables.append(agg([r for r in rows if r["edge_len_max"] > r["Ld"]],
                      "edge col longer than own L"))
    out["groups"] = [t for t in tables if t]
    top = sorted(rows, key=lambda r: -r["sign_bd_mm"])[:15]
    out["worst_ring"] = [{k: (round(v, 3) if isinstance(v, float) else v)
                          for k, v in r.items() if not k.startswith("_")} for r in top]
    (REPO / "tmp" / f"m262_handtex_{a.tag}.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    for t in out["groups"]:
        print(f"{t['group']:26s} n={t['patches']:4d} ring p50 {t['ring_signed_p50_mm']:+.3f} "
              f"p95 {t['ring_signed_p95_mm']:+.3f} max {t['ring_signed_max_mm']:+.3f} mm | "
              f">0.15mm {t['ring_over_015_pct']:.1f}% | inner p95 "
              f"{t['inner_signed_p95_mm']:+.3f} max {t['inner_signed_max_mm']:+.3f} | "
              f"dist p95 {t['dist_p95_mm']:.2f}")
    print("--- worst ring (top 15) ---")
    for r in top:
        print(f"p{r['p']:5d} Ld {r['Ld']:2d} step {r['step_mm']:.3f} max|d| {r['max_d_mm']:.3f} "
              f"ring {r['sign_bd_mm']:+.3f} inner {r['sign_in_mm']:+.3f} "
              f"over_bd {r['over_bd_015']}/{r['n_bd']} sides "
              + "".join(("P" if s["pinned"] else "S") + str(s["len"]) + " " for s in r["sides"])
              + f"nb {r['nb_Ld']}")
    print("seconds", round(time.time() - t0, 1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
