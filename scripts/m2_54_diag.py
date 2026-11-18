#!/usr/bin/env python
"""M2.54 A1：一个单元里若干分量的「路线 / 笼质量 / 取色」诊断。

对每个分量给出：

- 原网格顶点 / 三角形 / 面积 / 包围盒对角线；现有笼的点数 / 片数 / 路线（`_summary.json`）；
- **路线判定的稳定性**：`m2_4b_cage._is_ruffle` 的试收缩（12% 目标）实际停在哪里、
  停住的倍数是否越过 1.8 的阈值、原网格平均二面角；
- 笼质量：四边形法线与最近原三角形法线反向的比例、相邻四边形二面角 > 90° 的比例、
  四边形中心到原网格的距离 p50/p95/最大；
- 取色：正面视图里「资产颜色 − 原模型颜色」的平均绝对差、渲染面相对原曲面的
  有符号偏移（沿原法线，负 = 陷进原表面）、以及同一像素按原网格 UV 取到的「理想色」。

    python scripts/m2_54_diag.py --unit lower_body_Body_p1 --comp 1 2 \
        --asset tmp/m247_shared.sru --out tmp/m254_diag.json --backend cuda

工具里没有零件名 / 类别名 / 分量号：全部由命令行给。
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import types
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sru import golden, xp  # noqa: E402
from sru.asset import meshpatch, quadsimp, ribbon  # noqa: E402
from sru.asset.bake import _closest_bary  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.parts import build_unit_set, load_model  # noqa: E402

import m2_4b_cage as B  # noqa: E402
import m2_5_eval as E  # noqa: E402
import m2_42_rd as RD  # noqa: E402
import m2_52_comp as C  # noqa: E402
import m2_54_audit as A  # noqa: E402

DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"


def ruffle_trial(comp):
    """复现 m2_4b_cage 的荷叶边判定：12% 试收缩停在哪里。"""
    v = np.asarray(comp.positions, np.float64)
    t = np.asarray(comp.triangles, np.int64)
    out = {"mean_dihedral_deg": float(B._mean_dihedral(v, t)),
           "dihedral_rule": bool(B._mean_dihedral(v, t) > B.RUFFLE_DIHEDRAL),
           "threshold_dihedral_deg": float(B.RUFFLE_DIHEDRAL)}
    trials = []
    for pv, pt in meshpatch.split_all(v, t):
        q, tt, _ = ribbon.pair_quads(pv, pt)
        m = quadsimp.build_mesh(pv, pt, q, tt)
        n = len(m.v)
        tgt = max(4, int(n * B.RUFFLE_TRIAL_FRAC))
        tr = copy.deepcopy(m)
        quadsimp.simplify(tr, tgt)
        got = int(quadsimp.mesh_stats(tr)["vertices"])
        trials.append({"patch_verts": int(n), "trial_target": int(tgt),
                       "trial_stopped_at": got, "ratio_to_target": got / max(tgt, 1),
                       "ruffle_by_trial": bool(got > B.RUFFLE_STALL * tgt)})
    out["patches"] = trials
    out["ruffle"] = bool(out["dihedral_rule"] or any(x["ruffle_by_trial"] for x in trials))
    return out


def cage_stats(v, q, ov, ot):
    c = A.cage_quality(v, q, ov, ot)
    tri = np.asarray(ov, np.float64)[np.asarray(ot, np.int64)]
    from scipy.spatial import cKDTree
    tree = cKDTree(tri.mean(axis=1))
    p = np.asarray(v, np.float64)[np.asarray(q, np.int64)]
    d, _i = tree.query(p.mean(axis=1), k=1)
    c.update({"quad_center_dist_mm_p50": float(np.median(d) * 1000),
              "quad_center_dist_mm_p95": float(np.percentile(d, 95) * 1000),
              "quad_center_dist_mm_max": float(d.max() * 1000)})
    return c


def color_probe(asset, unit, comp, views, cats, model, half_ref, aux_json):
    """正面视图：颜色误差、有符号偏移、理想色（按原网格 UV 取色）。"""
    pu, pc, quads = A.cage_patch_table(asset, Path(
        (asset.metadata or {}).get("cage_dir") or (REPO / "tmp" / "cage_grid" / "5000")))
    pids = [i for i, (u, c) in enumerate(zip(pu, pc))
            if u == unit.safe_name and int(c) == int(comp.index)]
    if not pids:
        return {"error": "该资产没有这个分量的面片"}
    sub, qloc, _used = A.subset_asset(asset, pids, quads)
    dm, cm, am = E.dense_maps(sub)
    cam = RD.view_camera(views[0])
    fr = RD.render_subset(sub, cam, disp=True, maps=(dm, cm, am))
    rgb, keep = golden.deferred_color(fr, color_map=cm, ambient=255, diffuse=0)
    rgb = np.asarray(rgb, np.uint8)
    keep = np.asarray(keep, bool) & (np.asarray(fr.depth) != -1)
    vv = C.UnitView(unit, comp)
    uvtex = E._unit_uv_and_tex([vv], model)
    rm, _rd, rr = RD.ref_for_view(half_ref / RD.part_key(
        C.make_key(unit.safe_name, comp.index)), views[0], [vv], model, cats, uvtex, cam)
    both = keep & rm
    if not both.any():
        return {"error": "正面视图没有重叠像素"}
    col = float(np.abs(rgb[both].astype(np.float64) - rr[both].astype(np.float64)).mean())
    ov = np.asarray(comp.positions, np.float64)
    ot = np.asarray(comp.triangles, np.int64)
    tri = ov[ot]
    depth = np.asarray(fr.depth, np.float64) / 65536.0
    ys, xs = np.nonzero(both)
    d = depth[ys, xs]
    xv = (xs + 0.5 - cam.width / 2.0) * d / float(cam.focal)
    yv = -(ys + 0.5 - cam.height / 2.0) * d / float(cam.focal)
    vvv = np.stack([xv, yv, -d], 1)
    R = np.asarray(cam.view, np.float64)[:3, :3]
    t = np.asarray(cam.view, np.float64)[:3, 3]
    world = (vvv - t) @ R
    from scipy.spatial import cKDTree
    tree = cKDTree(tri.mean(axis=1))
    _dd, idx = tree.query(world, k=8)
    tp = tri[idx]
    bary = _closest_bary(world[:, None, :], tp[:, :, 0, :], tp[:, :, 1, :], tp[:, :, 2, :])
    cl = (bary[..., 0:1] * tp[:, :, 0, :] + bary[..., 1:2] * tp[:, :, 1, :]
          + bary[..., 2:3] * tp[:, :, 2, :])
    dist = np.linalg.norm(world[:, None, :] - cl, axis=2)
    k = dist.argmin(1)
    ar = np.arange(len(k))
    T = ot[idx[ar, k]]
    b = bary[ar, k]
    n = np.cross(tp[ar, k, 1] - tp[ar, k, 0], tp[ar, k, 2] - tp[ar, k, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    signed = np.sum((world - cl[ar, k]) * n, axis=1) * 1000.0
    vuv, tex, _tuv = uvtex[0]
    img, _alpha = tex
    uv = b[:, 0:1] * vuv[T[:, 0]] + b[:, 1:2] * vuv[T[:, 1]] + b[:, 2:3] * vuv[T[:, 2]]
    H, W = img.shape[:2]
    py = np.clip((uv[:, 1] * H).astype(int), 0, H - 1)
    px = np.clip((uv[:, 0] * W).astype(int), 0, W - 1)
    ideal = np.asarray(img[py, px], np.float64)
    res = {"pixels": int(both.sum()), "color_mae": col,
           "signed_offset_mm_p5": float(np.percentile(signed, 5)),
           "signed_offset_mm_p50": float(np.median(signed)),
           "signed_offset_mm_p95": float(np.percentile(signed, 95)),
           "measured_rgb": rgb[both].mean(0).round(1).tolist(),
           "ref_rgb": rr[both].mean(0).round(1).tolist(),
           "ideal_rgb_from_orig_uv": ideal.mean(0).round(1).tolist()}
    bad = both & (np.linalg.norm(rgb.astype(np.float64) - rr.astype(np.float64), axis=2) > 40)
    if bad.any():
        res["bad_pixels_color_gt40"] = int(bad.sum())
        res["bad_frac"] = float(bad.sum()) / max(int(both.sum()), 1)
        res["bad_measured_rgb"] = rgb[bad].mean(0).round(1).tolist()
        res["bad_ref_rgb"] = rr[bad].mean(0).round(1).tolist()
        res["bad_ideal_rgb_from_orig_uv"] = ideal[bad[ys, xs]].mean(0).round(1).tolist()
        res["bad_signed_offset_mm_p5_p50_p95"] = [
            float(np.percentile(signed[bad[ys, xs]], 5)),
            float(np.median(signed[bad[ys, xs]])),
            float(np.percentile(signed[bad[ys, xs]], 95))]
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="M2.54 分量路线 / 笼质量 / 取色诊断")
    ap.add_argument("--unit", required=True)
    ap.add_argument("--comp", nargs="+", type=int, required=True)
    ap.add_argument("--asset", type=Path, default=REPO / "tmp" / "m247_shared.sru")
    ap.add_argument("--out", type=Path, default=REPO / "tmp" / "m254_diag.json")
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--backend", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    a = ap.parse_args(argv)
    if a.backend == "cuda":
        xp.set_backend("cuda")
    model = load_model(a.model)
    units = {u.safe_name: u for u in build_unit_set(model).units}
    unit = units[a.unit]
    asset = read_sru(a.asset)
    cats, _ = E.category_table()
    sm = json.loads((REPO / "tmp" / "cage_grid" / "5000" / "_summary.json")
                    .read_text(encoding="utf-8"))
    rows = {}
    for r in sm["components"]:
        rows.setdefault((r["unit"], int(r["comp"])), []).append(r)
    half = REPO / "tmp" / "m254_audit" / "_ref" / f"s{int(a.size)}"
    out = {"unit": unit.safe_name, "asset": str(a.asset), "components": {}}
    for ci in a.comp:
        comp = next(c for c in unit.components if int(c.index) == int(ci))
        v, q, cc, ce = C.comp_existing_geometry(
            REPO / "tmp" / "cage_grid" / "5000" / f"{unit.safe_name}.npz", int(ci))
        rs = rows.get((unit.safe_name, int(ci)), [])
        views = A.comp_views(comp.positions, size=a.size)
        rec = {
            "orig_verts": int(len(comp.positions)), "orig_tris": int(len(comp.triangles)),
            "bbox_diag_mm": float(np.linalg.norm(np.asarray(comp.positions).max(0)
                                                 - np.asarray(comp.positions).min(0)) * 1000),
            "cage_points": int(len(v)), "cage_quads": int(len(q)),
            "routes": sorted({r.get("route", "?") for r in rs}),
            "residual_median_p95_max_mm": [
                max([float(r.get("residual_median_mm", 0)) for r in rs] or [0]),
                max([float(r.get("residual_p95_mm", 0)) for r in rs] or [0]),
                max([float(r.get("residual_max_mm", 0)) for r in rs] or [0])],
            "ruffle_trial": ruffle_trial(comp),
            "cage_quality": cage_stats(v, q, comp.positions, comp.triangles),
            "color": color_probe(asset, unit, comp, views, cats, model, half, None),
        }
        out["components"][str(int(ci))] = rec
        print(f"[diag] {unit.safe_name}#{ci}: 原 {rec['orig_verts']} 点 / "
              f"{rec['orig_tris']} 三角；笼 {rec['cage_points']} 点 / {rec['cage_quads']} 片 "
              f"路线 {rec['routes']}；试收缩 "
              f"{[x['trial_stopped_at'] for x in rec['ruffle_trial']['patches']]} "
              f"（目标 {[x['trial_target'] for x in rec['ruffle_trial']['patches']]}）",
              flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[diag] 写 {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
