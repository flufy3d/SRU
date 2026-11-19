#!/usr/bin/env python
"""建笼入口：单分量 probe + 按 official.json 重建整套正式笼。

`rebuild` 的顺序：
  1. `tools.cage.base.run_build` 从 VRM 建 90 个单元的基础笼（预算表 + 路线）；
  2. 按配置里的 `replacements` 用逐分量笼替换（正式笼 = 基础笼 + 下身换鞋版）；
  3. `sru.asset.fit.run_fit` 写拟合目录。

`probe` 对一个分量枚举各建笼路线 × 点数档，用同一把尺子量：
  - 距离项：笼曲面 4×4 采样到原网格的最近点距离，位移只能沿法线补回
    `cap = clip(0.25 × 该片控制点包围盒对角线, 0.5, 2.0) mm`，
    `dist95 = p95(max(0, d − cap))`；
  - 轮廓项：5 个方向（4 个水平 + 1 个俯视）的剪影不重合面积 / 参考周长，
    即轮廓带平均宽度 `sil_mm`；
  - 合成 `err = max(dist95, sil_mm)`（两项是同一缺陷的两个投影，不相加）。

    python -m tools.cage.build rebuild --config tools/cage/official.json --out tmp/cage_rebuild/official
    python -m tools.cage.build probe --unit lower_body_Body_p1 --comp 1 2
"""

from __future__ import annotations

import argparse
import json
import shutil
import os as _os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO,):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from PIL import Image, ImageDraw  # noqa: E402

from sru.asset import blobcage, gridcage as gc, quadsimp, ribbon  # noqa: E402
from sru.asset import fit as FIT  # noqa: E402
from sru.asset.cage import load_units  # noqa: E402
from sru.asset.parts import build_unit_set, load_model  # noqa: E402
from sru.asset.purequad import (  # noqa: E402
    _minimal_triangle, cc_linear_subdivide, closest_points_and_normals,
    cluster_decimate_components, orient_faces, project_and_relax,
)
from tools.cage import rd as RD  # noqa: E402
from tools.cage import components as C  # noqa: E402
from tools.cage import audit as A  # noqa: E402
from tools.cage import base as B  # noqa: E402
from tools.cage.base import (  # noqa: E402
    TIER, FACE_KEEP, KEEP_UNITS, QUADSIMP_CATEGORIES, QUADSIMP_DEFAULT,
    CREASE_ANGLE, CREASE_MIN_RATIO, CREASE_MAX_VERTS, BLOB_DIAG, BLOB_TINY_DIAG,
    BLOB_MIN_VERTS, BLOB_MAX_OPEN, DRUM_DIAG, DRUM_MAX_VERTS, DRUM_CONVEXITY,
    FACET_ANGLE, FACET_MAX_VERTS, FACET_RATIO, RUFFLE_DIV, RUFFLE_MAX,
    RUFFLE_MIN_VERTS, RUFFLE_TRIAL_FRAC, RUFFLE_STALL, RUFFLE_DIHEDRAL, RIM_DIV,
    SMALL_PART_DIAG, SMALL_PART_MAX, SMALL_PART_TARGET, QS_MAX_TAU,
    QS_KEEP_RUFFLE, QS_SOLO_TARGET, QS_NO_CREASE, VIS_WEIGHT,
    _FACE_QS,
    BOUNDARY_FIT_OTHER, BOUNDARY_FIT_KEEP, BOUNDARY_FIT_UNITS,
    LIP_UNDERLAP_MM, LIP_UNDERLAP_DEPTH_MM, LIP_UNDERLAP_TOL_MM,
    ruffle_route_allowed, quad_minimal, template_cage, allocate,
    _hair_spring_targets, _comp_min_points, _split_by_area, _category_weight,
)



BUDGET = 5000
CAGE_DIR = REPO / "tmp" / "cage_grid" / str(BUDGET)
DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"

# 点数档（相对现有点数）；quadsimp 用全梯，其余路线只取 4 档（建笼更贵，
# 而且这些路线的点数是目标点数的单调函数，4 档足够定位断崖）。
LADDER = (0.35, 0.5, 0.7, 0.9, 1.15, 1.5, 2.0)
LADDER_GRID = (0.5, 0.8, 1.2, 1.8)
ROUTES = ("quadsimp", "sheet(ruffle)", "rim(ruffle)", "blob", "faceted",
          "template", "quad")
FLIP_LIMIT = 0.02
DIRS = ((0.0, 0.0), (90.0, 0.0), (180.0, 0.0), (270.0, 0.0), (0.0, 60.0))


# --------------------------------------------------------------------------- #
# 误差：距离项
# --------------------------------------------------------------------------- #

def disp_cap(median_mm: float) -> float:
    return float(min(8.0, max(0.5, 3.0 * float(median_mm))))


def distance_error(vertices, quads, crease, orig_pos, orig_tris, n_samples=4,
                   cap_frac=0.25, cap_lo=0.5, cap_hi=2.0):
    """笼曲面 → 原网格的「位移补不回来」的偏离（mm），正向 p95。

    反向距离（原网格 → 采样点云）不再进入误差：开放边界处极限曲面收缩是
    系统量（M2.54 §4.1），而「笼丢掉一块几何」正好是轮廓项量得到的东西。
    反向值只作为诊断留在返回里。
    """
    v = np.asarray(vertices, np.float64)
    q = np.asarray(quads, np.int64).reshape(-1, 4)
    if len(q) == 0:
        return {"dist95": 0.0, "fwd95": 0.0, "rev95": 0.0, "dmax": 0.0, "n": 0,
                "cap_median_mm": cap_lo}
    p = v[q]
    diag = np.linalg.norm(p.max(axis=1) - p.min(axis=1), axis=1) * 1000.0
    cap_q = np.clip(cap_frac * diag, cap_lo, cap_hi)
    st = RD.build_stencils(v, q, crease=(None if crease is None or len(crease) == 0
                                         else np.asarray(crease, np.int64).reshape(-1, 2)))
    M, S = RD.build_M(st, n_samples=n_samples)
    pts = np.asarray(M @ v, np.float64)
    cap_s = np.repeat(cap_q, int(S))
    _cp, dist, _on, _keep = RD.nearest_targets(
        pts, np.asarray(orig_pos, np.float64), np.asarray(orig_tris, np.int64),
        normals=None)
    ok = np.isfinite(dist)
    d = dist[ok] * 1000.0
    ex = np.maximum(0.0, d - cap_s[ok])
    from scipy.spatial import cKDTree
    tree = cKDTree(pts)
    dr, _j = tree.query(np.asarray(orig_pos, np.float64), k=1)
    rev = np.maximum(0.0, dr * 1000.0 - float(np.median(cap_q)))
    f95 = float(np.percentile(ex, 95)) if ex.size else 0.0
    r95 = float(np.percentile(rev, 95)) if rev.size else 0.0
    return {"dist95": f95, "fwd95": f95, "rev95": r95,
            "dmax": float(d.max()) if d.size else 0.0, "n": int(d.size),
            "cap_median_mm": float(np.median(cap_q))}


# --------------------------------------------------------------------------- #
# 误差：轮廓项
# --------------------------------------------------------------------------- #

def _frame(az_deg, el_deg):
    """相机朝向 f（从物体指向相机）与屏幕基 (right, up)。"""
    a, e = np.radians(az_deg), np.radians(el_deg)
    f = np.array([np.cos(e) * np.cos(a), np.sin(e), np.cos(e) * np.sin(a)])
    up_w = np.array([0.0, 1.0, 0.0])
    right = np.cross(f, up_w)
    n = np.linalg.norm(right)
    right = np.array([1.0, 0.0, 0.0]) if n < 1e-6 else right / n
    up = np.cross(right, f)
    return f, right, up


def _project(p, right, up, origin, px_mm):
    a = (p - origin) @ right * 1000.0
    b = (p - origin) @ up * 1000.0
    return a / px_mm, b / px_mm


def _raster(v, faces, right, up, origin, px_mm, size):
    img = Image.new("L", size, 0)
    d = ImageDraw.Draw(img)
    xy = np.stack(_project(np.asarray(v, np.float64), right, up, origin, px_mm), 1)
    for f in np.asarray(faces, np.int64):
        if len(f) == 3:
            pts = [(xy[f[0], 0], xy[f[0], 1]), (xy[f[1], 0], xy[f[1], 1]),
                   (xy[f[2], 0], xy[f[2], 1])]
        else:
            pts = [(xy[f[0], 0], xy[f[0], 1]), (xy[f[1], 0], xy[f[1], 1]),
                   (xy[f[2], 0], xy[f[2], 1]), (xy[f[3], 0], xy[f[3], 1])]
        d.polygon(pts, fill=1)
    return np.asarray(img, bool)


def _perimeter(m):
    if not m.any():
        return 0
    up = np.zeros_like(m); up[1:] = m[:-1]
    dn = np.zeros_like(m); dn[:-1] = m[1:]
    lf = np.zeros_like(m); lf[:, 1:] = m[:, :-1]
    rt = np.zeros_like(m); rt[:, :-1] = m[:, 1:]
    edge = m & ~(up & dn & lf & rt)
    return int(edge.sum())


def silhouette_ref(orig_pos, orig_tris):
    """原网格在 5 个方向上的剪影参考（掩码 + 栅格参数 + 周长）。"""
    v = np.asarray(orig_pos, np.float64)
    t = np.asarray(orig_tris, np.int64)
    dims = (v.max(0) - v.min(0))
    thin_mm = float(max(1e-3, dims.min() * 1000.0))      # 最薄方向的厚度
    c = 0.5 * (v.max(0) + v.min(0))
    ref = []
    for az, el in DIRS:
        f, right, up = _frame(az, el)
        a, b = _project(v, right, up, c, 1.0)
        ext = float(max(a.max() - a.min(), b.max() - b.min(), 1e-3))
        px = max(min(thin_mm / 16.0, ext / 256.0), ext / 640.0)
        a0, b0 = float(a.min()), float(b.min())
        origin = c + (a0 * 1e-3) * right + (b0 * 1e-3) * up
        w = int(np.ceil((a.max() - a0) / px)) + 3
        h = int(np.ceil((b.max() - b0) / px)) + 3
        # 让栅格原点带半像素余量，避免贴边
        origin = origin - 1.0 * px * 1e-3 * right - 1.0 * px * 1e-3 * up
        m = _raster(v, t, right, up, origin, px, (w, h))
        ref.append({"dir": f"az{az:g}_el{el:g}", "mask": m, "right": right,
                    "up": up, "origin": origin, "px_mm": px, "size": (w, h),
                    "perim_mm": _perimeter(m) * px})
    return ref


def silhouette_error(vertices, quads, ref):
    """候选笼相对参考剪影的平均轮廓带宽度（mm），5 个方向取平均。"""
    v = np.asarray(vertices, np.float64)
    q = np.asarray(quads, np.int64).reshape(-1, 4)
    if len(q) == 0:
        return {"sil_mm": float("inf"), "sil_max": float("inf"), "dirs": []}
    per = []
    for r in ref:
        if not r["mask"].any() or r["perim_mm"] <= 0:
            continue
        m = _raster(v, q, r["right"], r["up"], r["origin"], r["px_mm"], r["size"])
        xor = float((m ^ r["mask"]).sum()) * r["px_mm"] ** 2
        per.append(xor / max(r["perim_mm"], r["px_mm"]))
    if not per:
        return {"sil_mm": 0.0, "sil_max": 0.0, "dirs": []}
    return {"sil_mm": float(np.mean(per)), "sil_max": float(np.max(per)),
            "dirs": [round(float(x), 3) for x in per]}


# --------------------------------------------------------------------------- #
# 各建笼路线（每个分量 + 绝对目标点数）
# --------------------------------------------------------------------------- #

def _welded(comp):
    v0 = np.asarray(comp.positions, np.float64)
    t0 = np.asarray(comp.triangles, np.int64)
    v, t = gc.weld(v0, t0)
    return v0, t0, v, t


def _classify(comp):
    v2, t2, topo, info = gc.classify_component(
        np.asarray(comp.positions, np.float64),
        np.asarray(comp.triangles, np.int64), hole_frac=0.02)
    return v2, t2, topo, info


def build_route(route, unit, comp, target, model):
    """建一条路线的一个候选；建不出来返回 (None, 原因)。"""
    target = int(max(4, target))
    v0, t0, v, t = _welded(comp)
    if len(t) == 0:
        return None, "no triangles"
    if route == "quadsimp":
        cur = int(C.comp_current(CAGE_DIR / f"{unit.safe_name}.npz")
                  .get(int(comp.index), {}).get("points", 0)) or target
        view = C.UnitView(unit, comp)
        built = RD.build_quadsimp_cage([view], target, model=model,
                                       ratio=target / float(cur), verbose=False)
        if built is None:
            return None, "build_quadsimp_cage -> None"
        bv, bq, _cc, _rows, bce, _uid, _floor = built
        bv = np.asarray(bv, np.float64)
        bq = np.asarray(bq, np.int64)
        ce = np.asarray(bce, np.int64).reshape(-1, 2)
        if len(bq) == 0:
            return None, "0 quads"
        return (bv, bq, ce), ""
    if route in ("sheet(ruffle)", "rim(ruffle)"):
        v2, t2, topo, _info = _classify(comp)
        if v2.shape[0] < 8 or t2.shape[0] < 6:
            return None, "too few verts for grid"
        try:
            g = (gc.rim_grid(v2, t2, target) if route == "rim(ruffle)"
                 else gc.sheet_grid(v2, t2, target, max_width=4, u_scale=1.06))
        except Exception as exc:                       # 建笼器自己拒绝
            return None, f"{type(exc).__name__}: {exc}"
        if g is None or np.asarray(g.quads).shape[0] == 0:
            return None, "grid -> None/0 quads"
        gv = np.asarray(g.vertices, np.float64)
        gq = np.asarray(g.quads, np.int64)
        if len(gv) < 4:
            return None, "grid -> <4 points"
        if route == "rim(ruffle)" and getattr(g, "note", "") == "rim":
            try:
                gv = gc.fit_open_boundary(gv, gq, v2, t2)
            except Exception as exc:
                return None, f"fit_open_boundary {type(exc).__name__}"
        # 与生产装配（m2_4b_cage 的 ruffles 分支）一致：逐面按原法线翻正，
        # 整批 orient_quads 对波浪形的褶带会把一半面留成反向（翻面率 10–50%）。
        gq = gc.orient_quads_each(gv, gq, v2, t2)
        ce = np.asarray(getattr(g, "crease", np.zeros((0, 2), np.int64)), np.int64)
        if ce.size == 0:
            ce = np.zeros((0, 2), np.int64)
        else:
            ce = ce.reshape(-1, 2)
        return (gv, gq, ce), ""
    if route == "blob":
        if len(v) < 4:
            return None, "too few verts"
        try:
            bv, bq = blobcage.blob_cage(v, t, int(target))
        except Exception as exc:
            return None, f"{type(exc).__name__}: {exc}"
        bv = np.asarray(bv, np.float64)
        bq = np.asarray(bq, np.int64)
        if len(bv) == 0 or len(bq) == 0:
            return None, "blob -> empty"
        bq = gc.orient_quads_each(bv, bq, v, t)
        return (bv, bq, np.zeros((0, 2), np.int64)), ""
    if route == "faceted":
        if len(v) > FACET_MAX_VERTS:
            return None, f"verts {len(v)} > FACET_MAX_VERTS"
        fac = quadsimp.detect_creases(v, t, angle_deg=FACET_ANGLE, min_chain=1)
        try:
            q, tt, _ = ribbon.pair_quads(v, t, forbid=fac if len(fac) else None)
            m = quadsimp.build_mesh(v, t, q, tt, crease=fac if len(fac) else None)
        except Exception as exc:
            return None, f"{type(exc).__name__}: {exc}"
        quadsimp._compact(m)
        tri = np.asarray(m.tris, np.int64).reshape(-1, 3)
        degq = (np.stack([tri[:, 0], tri[:, 1], tri[:, 2], tri[:, 2]], 1)
                if len(tri) else np.zeros((0, 4), np.int64))
        qq = np.concatenate([np.asarray(m.quads, np.int64), degq], axis=0)
        used = np.zeros(len(m.v), bool); used[qq.ravel()] = True
        remap = -np.ones(len(m.v), np.int64); remap[used] = np.arange(int(used.sum()))
        fv = m.v[used]; fq = remap[qq]
        fq = gc.orient_quads_each(fv, fq, m.orig_v, m.orig_t)
        ce = (remap[np.asarray(m.crease, np.int64)] if m.crease is not None
              and len(m.crease) else np.zeros((0, 2), np.int64))
        ce = ce[(ce >= 0).all(1)].reshape(-1, 2) if ce.size else np.zeros((0, 2), np.int64)
        if len(fq) == 0:
            return None, "0 quads"
        return (fv, fq, ce), ""
    if route == "template":
        try:
            tv, tq = template_cage(v, t, target, pin=True)
        except Exception as exc:
            return None, f"{type(exc).__name__}: {exc}"
        tv = np.asarray(tv, np.float64); tq = np.asarray(tq, np.int64)
        if len(tv) < 4 or len(tq) == 0:
            return None, "template -> empty"
        return (tv, tq, np.zeros((0, 2), np.int64)), ""
    if route == "quad":
        try:
            qv, qq = quad_minimal(v, t)
        except Exception as exc:
            return None, f"{type(exc).__name__}: {exc}"
        return (np.asarray(qv, np.float64), np.asarray(qq, np.int64).reshape(-1, 4),
                np.zeros((0, 2), np.int64)), ""
    return None, f"unknown route {route}"


# --------------------------------------------------------------------------- #
# 曲线：一个分量的全部候选
# --------------------------------------------------------------------------- #

def _summary_rows():
    sm = json.loads((CAGE_DIR / "_summary.json").read_text(encoding="utf-8"))
    out = {}
    for r in sm["components"]:
        out.setdefault((r["unit"], int(r["comp"])), []).append(r)
    return out


def _route(rows) -> str:
    rs = sorted({r.get("route", "?") for r in rows})
    return "+".join(rs)


def _measure(unit, comp, route, target, model, ref, cur_pts, med):
    t0 = time.time()
    cage, why = build_route(route, unit, comp, target, model)
    if cage is None:
        return None, why, 0.0
    v, q, ce = cage
    if len(v) > len(comp.positions) + 2:
        return None, f"points {len(v)} > orig verts {len(comp.positions)}", 0.0
    if route != "blob" and route != "quad" and len(v) >= cur_pts and target < cur_pts:
        return None, f"points did not drop ({len(v)} >= {cur_pts})", 0.0
    d = distance_error(v, q, ce, comp.positions, comp.triangles)
    s = silhouette_error(v, q, ref)
    cq = A.cage_quality(v, q, np.asarray(comp.positions), np.asarray(comp.triangles))
    rec = {"route": route, "target": int(target), "points": int(len(v)),
           "quads": int(len(q)), "crease_edges": int(len(ce)),
           "dist95": float(d["dist95"]), "dist_rev95": float(d["rev95"]),
           "sil_mm": float(s["sil_mm"]), "sil_max": float(s["sil_max"]),
           "sil_dirs": s["dirs"], "err95": float(max(d["dist95"], s["sil_mm"])),
           "flip_frac": float(cq["flip_frac"]), "fold_frac": float(cq["fold_frac"]),
           "cap_median_mm": float(d["cap_median_mm"]),
           "seconds": round(time.time() - t0, 2),
           "cage": (v, q, ce)}
    return rec, "", time.time() - t0


def curve_for(unit, comp, model, rows, verbose=True):
    npz = CAGE_DIR / f"{unit.safe_name}.npz"
    cur = C.comp_current(npz).get(int(comp.index), {})
    cur_pts = int(cur.get("points", 0))
    if cur_pts <= 0:
        return None
    base_rows = rows.get((unit.safe_name, int(comp.index)), [])
    med = (max(float(r.get("residual_median_mm", 0.0)) for r in base_rows)
           if base_rows else 0.0)
    orig_v = len(comp.positions)
    ref = silhouette_ref(comp.positions, comp.triangles)
    # 现有笼也是一个候选（与所有候选同一把尺子）
    v0, q0, cc0, ce0 = C.comp_existing_geometry(npz, int(comp.index))
    cands, notes, seen = [], [], set()

    def add(rec):
        key = (rec["route"], rec["points"])
        if key in seen:
            return
        seen.add(key)
        cands.append(rec)

    d0 = distance_error(v0, q0, ce0, comp.positions, comp.triangles)
    s0 = silhouette_error(v0, q0, ref)
    cq0 = A.cage_quality(v0, q0, np.asarray(comp.positions), np.asarray(comp.triangles))
    add({"route": "existing", "target": cur_pts, "points": int(len(v0)),
         "quads": int(len(q0)), "crease_edges": int(len(ce0)),
         "dist95": float(d0["dist95"]), "dist_rev95": float(d0["rev95"]),
         "sil_mm": float(s0["sil_mm"]), "sil_max": float(s0["sil_max"]),
         "sil_dirs": s0["dirs"],
         "err95": float(max(d0["dist95"], s0["sil_mm"])),
         "flip_frac": float(cq0["flip_frac"]), "fold_frac": float(cq0["fold_frac"]),
         "cap_median_mm": float(d0["cap_median_mm"]), "seconds": 0.0,
         "cage": (np.asarray(v0, np.float64), np.asarray(q0, np.int64),
                  np.asarray(ce0, np.int64).reshape(-1, 2))})

    targets = sorted({int(round(cur_pts * f)) for f in LADDER} | {cur_pts})
    targets = [t for t in targets if 4 <= t <= orig_v]
    existing_flip = float(cq0["flip_frac"])
    # 翻面上限按「这个分量现有笼自己有多少翻面」校准：薄双面片（褶带、发带）
    # 的法线方向本来就有歧义，现有生产笼自己就有 10–18% 的翻面在这套口径下。
    # 硬性 2% 会把正是要修的那批分量（荷叶边、胸前褶片）整条路排除掉。
    # 规则仍是通用的：候选不得比现有笼差超过 5 个百分点，且绝对不超过 25%。
    flip_gate = float(min(0.25, max(FLIP_LIMIT, existing_flip + 0.05)))
    for route in ROUTES:
        times = [t for t in targets if route in ("quadsimp", "quad", "faceted", "blob")
                 or any(abs(t - round(cur_pts * f)) <= max(1, 0.02 * cur_pts)
                        for f in LADDER_GRID)]
        levels = [2, 1, 4] if route == "blob" else [None]
        got = 0
        for lv in levels:
            for t in (times if lv is None else [cur_pts]):
                rec, why, secs = _measure(unit, comp, route, (lv or t), model, ref,
                                          cur_pts, med)
                if rec is None:
                    notes.append({"route": route, "target": int(lv or t), "why": why})
                    continue
                add(rec)
                got += 1
                if verbose:
                    print(f"    {unit.safe_name}#{comp.index} {route:14s} "
                          f"tgt {rec['target']:5d} -> {rec['points']:5d}点/"
                          f"{rec['quads']:5d}片  dist {rec['dist95']:6.2f}  "
                          f"sil {rec['sil_mm']:6.2f}  err {rec['err95']:6.2f}  "
                          f"flip {100 * rec['flip_frac']:4.1f}%  {secs:.2f}s", flush=True)
        if got == 0:
            notes.append({"route": route, "target": None, "why": "no candidate"})

    ok = [c for c in cands if c["quads"] > 0
          and (c["route"] == "existing" or c["flip_frac"] <= flip_gate)]
    for c in cands:
        if c not in ok:
            notes.append({"route": c["route"], "target": c["target"],
                          "why": f"rejected flip {100 * c['flip_frac']:.1f}%"})
    rec = {"unit": unit.safe_name, "comp": int(comp.index),
           "routes": _route(base_rows), "cap_mm": disp_cap(med),
           "base_median_mm": med, "orig_verts": orig_v,
           "bbox_diag_mm": float(np.linalg.norm(
               np.asarray(comp.positions).max(0) - np.asarray(comp.positions).min(0)) * 1000),
           "current_points": cur_pts, "current_quads": int(cur.get("quads", 0)),
           "flip_gate": float(flip_gate),
           "levels": [{k: v for k, v in c.items() if k != "cage"} for c in ok],
           "notes": notes}
    assert len(rec["levels"]) == len(ok)
    return rec, ok


# --------------------------------------------------------------------------- #
# 曲线命令
# --------------------------------------------------------------------------- #

# --------------------------------------------------------------------------- #
# 分配
# --------------------------------------------------------------------------- #

def pareto_levels(levels, min_points=4):
    """非支配点：点数严格增加且误差严格下降（跨路线一起比）。"""
    ls = sorted([x for x in levels if x["points"] >= min_points],
                key=lambda x: (x["points"], x["err95"]))
    keep = []
    for x in ls:
        if not keep or x["err95"] < keep[-1]["err95"] - 1e-9:
            keep.append(x)
    return keep


# --------------------------------------------------------------------------- #
# 单分量标定
# --------------------------------------------------------------------------- #

def cmd_probe(args):
    model = load_model(args.model)
    units = {u.safe_name: u for u in build_unit_set(model).units}
    rows = _summary_rows()
    u = units[args.unit]
    for ci in args.comp:
        c = next(x for x in u.components if int(x.index) == int(ci))
        t0 = time.time()
        res = curve_for(u, c, model, rows, verbose=False)
        rec, ok = res
        print(f"[probe] {args.unit}#{ci}  {rec['current_points']}点/ "
              f"{rec['current_quads']}片  原 {rec['orig_verts']}点  "
              f"对角线 {rec['bbox_diag_mm']:.1f}mm  {time.time() - t0:.1f}s")
        print("  route          tgt   pts  quads   dist95   sil   err  flip%")
        for x in sorted(rec["levels"], key=lambda y: (y["route"], y["points"])):
            print(f"  {x['route']:14s} {x['target']:5d} {x['points']:5d} "
                  f"{x['quads']:6d} {x['dist95']:8.2f} {x['sil_mm']:6.2f} "
                  f"{x['err95']:6.2f} {100*x['flip_frac']:5.1f}")
        for n in rec["notes"]:
            if n.get("why") not in ("no candidate",):
                print(f"  · {n['route']} tgt {n['target']}: {n['why']}")
        print(f"  pareto: " + ", ".join(
            f"{x['route']}@{x['points']}({x['err95']:.2f})"
            for x in pareto_levels(rec["levels"])))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="建笼：单分量 probe / 按 official.json 重建整套笼")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pb = sub.add_parser("probe")
    pb.add_argument("--unit", required=True)
    pb.add_argument("--comp", nargs="+", type=int, required=True)
    pb.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    rb = sub.add_parser("rebuild", help="按 official.json 从 VRM 重建整套笼 + 拟合目录")
    rb.add_argument("--config", type=Path, default=REPO / "tools" / "cage" / "official.json")
    rb.add_argument("--out", type=Path, required=True,
                    help="输出根目录（写 cage/、fit/、base/；不要指到现有 tmp 资产）")
    rb.add_argument("--base-dir", type=Path, default=None,
                    help="复用已建好的基础笼目录（跳过整套构建）")
    rb.add_argument("--model", type=Path, default=None)
    rb.add_argument("--old-cage-dir", type=Path, default=None)
    rb.add_argument("--no-fit", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "probe":
        return cmd_probe(args)
    return cmd_rebuild(args)



# --------------------------------------------------------------------------- #
# 重建正式笼：基础构建 + official.json 的逐分量替换 + 拟合
# --------------------------------------------------------------------------- #

def _resolve(path: str | Path, base: Path = REPO) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (base / p)


def _check_config(cfg, verbose=True):
    """配置里的阈值 / 权重必须和当前代码一致；不一致时拒绝重建。"""
    th = cfg.get("build", {}).get("thresholds", {})
    bad = []
    for k, v in th.items():
        cur = getattr(B, k, None)
        if cur is None:
            bad.append(f"{k}: 代码里没有")
        elif isinstance(cur, bool) or isinstance(v, bool):
            if bool(cur) != bool(v):
                bad.append(f"{k}: {cur} != {v}")
        elif abs(float(cur) - float(v)) > 1e-12:
            bad.append(f"{k}: {cur} != {v}")
    if bad:
        raise SystemExit("official.json 与当前建笼代码的阈值不一致：\n  "
                         + "\n  ".join(bad))
    if verbose:
        print(f"[rebuild] 配置阈值与代码一致（{len(th)} 项）", flush=True)


def _build_replacement_component(u, c, spec, model, cur_points):
    """按配置重建一个分量，返回 (vertices, quads, crease_edges, row)。"""
    route = spec["route"]
    target = int(spec["target"])
    if route == "quadsimp":
        cur = int(cur_points.get(int(c.index), 0)) or target
        out = RD.build_quadsimp_cage([C.UnitView(u, c)], target, model=model,
                                     ratio=target / float(cur), verbose=False)
        if out is None:
            raise SystemExit(f"{u.safe_name}#{c.index}: quadsimp 拒绝重建")
        v, q, _cc, rows, ce, _uid, _floor = out
        ce = np.asarray(ce, np.int64).reshape(-1, 2)
        row = dict(rows[0]) if rows else {"unit": u.safe_name, "comp": int(c.index),
                                          "route": "quadsimp", "target": target,
                                          "actual": int(len(v)),
                                          "quads": int(len(q)),
                                          "residual_median_mm": None,
                                          "residual_p95_mm": None}
        row["route"] = "quadsimp"
        return np.asarray(v, np.float64), np.asarray(q, np.int64), ce, row
    if route == "blob":
        pv = np.asarray(c.positions, np.float64)
        pt = np.asarray(c.triangles, np.int64)
        bv, bq = blobcage.blob_cage(pv, pt, int(spec.get("blob_level", 2)))
        bq = gc.orient_quads_each(bv, bq, pv, pt)
        row = {"unit": u.safe_name, "comp": int(c.index), "route": "blob",
               "target": target, "actual": int(len(bv)), "quads": int(len(bq))}
        return (np.asarray(bv, np.float64), np.asarray(bq, np.int64),
                np.zeros((0, 2), np.int64), row)
    raise SystemExit(f"official.json 里 {u.safe_name}#{c.index} 的路线 {route!r} 未实现")


def _replace_unit(cage_dir: Path, unit_name: str, rep, model, units_by_name):
    """用配置里的逐分量笼替换一个单元，保持配置给出的分量顺序。"""
    path = cage_dir / f"{unit_name}.npz"
    if not path.exists():
        raise SystemExit(f"基础笼里没有 {path}")
    d = np.load(path)
    fields = {k: np.asarray(d[k]) for k in d.files}
    u = units_by_name.get(unit_name)
    if u is None:
        raise SystemExit(f"模型里没有单元 {unit_name}")
    cc0 = (np.asarray(fields["cage_comp"], np.int64).reshape(-1)
           if "cage_comp" in fields else np.zeros(0, np.int64))
    cur = {int(k): int((cc0 == k).sum()) for k in np.unique(cc0)} if len(cc0) else {}
    order = rep.get("order") or [int(x["comp"]) for x in rep["components"]]
    specs = {int(x["comp"]): x for x in rep["components"]}
    # 质量体检 / 朝向对齐要用的「整个单元」原网格（与 m2_4b 后处理同一口径）
    op = cage_dir / "orig" / f"{unit_name}.npz"
    ov = ot = None
    if op.exists():
        o = np.load(op)
        ov = np.asarray(o["vertices"], np.float64)
        ot = np.asarray(o["triangles"], np.int64)
    vs, qs, ces, rows = [], [], [], []
    off = 0
    RD.CAGE_DIR = cage_dir          # build_quadsimp_cage 用这里的当前点数做比例
    for ci in order:
        c = next((x for x in u.components if int(x.index) == int(ci)), None)
        if c is None:
            raise SystemExit(f"{unit_name}: 模型里没有分量 {ci}")
        v, q, ce, row = _build_replacement_component(u, c, specs[int(ci)], model, cur)
        if specs[int(ci)]["route"] == "blob" and ov is not None:
            # 与 m2_4b 的 _stamp_orientation_and_double_sided 一致：用整个单元的原
            # 网格（不是该分量自己的片）再对齐一次；否则少数球面片的绕向会反过来。
            q = gc.orient_quads_each(v, q, ov, ot)
            row["quads"] = int(len(q))
        vs.append(v)
        qs.append(q + off)
        if len(ce):
            ces.append(ce + off)
        rows.append(row)
        off += len(v)
    v = np.concatenate(vs, axis=0)
    q = np.concatenate(qs, axis=0).astype(np.int32)
    ce = (np.concatenate(ces, axis=0).astype(np.int32) if ces
          else np.zeros((0, 2), np.int32))
    comp = np.concatenate([np.full(len(x), int(s["comp"]), np.int32)
                           for x, s in zip(vs, [specs[int(i)] for i in order])])
    out = dict(fields)
    out["vertices"] = v.astype(np.float64)
    out["quads"] = q
    out["cage_comp"] = comp
    out["crease_edges"] = ce
    out["no_fit"] = np.array(1, np.int8)
    out["pin_boundary"] = np.array(0, np.int8)
    np.savez(path, **out)
    print(f"[rebuild] {unit_name}: {len(v)} 点 / {len(q)} 片（{len(order)} 个分量）",
          flush=True)
    return rows


def cmd_rebuild(args):
    import shutil
    import time
    t_all = time.time()
    cfg_path = Path(args.config)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    _check_config(cfg, verbose=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cage_dir = out / "cage"
    fit_dir = out / "fit"
    protected = {p.resolve() for p in (REPO / "tmp" / "cage_grid", REPO / "tmp" / "fit",
                                       REPO / "tmp" / "cage_mix", REPO / "tmp" / "fit_mix")}
    if cage_dir.resolve() in protected or fit_dir.resolve() in protected:
        raise SystemExit(f"拒绝写入现有资产目录：{cage_dir} / {fit_dir}")
    base_dir = Path(args.base_dir) if args.base_dir else out / "base"
    budget = int(cfg.get("budget", 5000))
    model_path = Path(args.model) if args.model else _resolve(cfg["model"])
    old_cage = (Path(args.old_cage_dir) if args.old_cage_dir
                else _resolve(cfg.get("old_cage_dir", "tmp/cage_quad/5000")))

    if base_dir.exists() and (base_dir / "_manifest.json").exists():
        print(f"[rebuild] 复用基础笼 {base_dir}", flush=True)
    else:
        t0 = time.time()
        print(f"[rebuild] 基础笼：{model_path} -> {base_dir}（老笼 {old_cage}）", flush=True)
        B.run_build(budget=budget, model_path=model_path, out_dir=base_dir,
                    old_cage=old_cage)
        print(f"[rebuild] 基础笼完成 {time.time() - t0:.0f}s", flush=True)

    # 基础笼 -> 工作笼目录（不覆盖基础笼本身，便于逐单元对照）
    if cage_dir.exists():
        shutil.rmtree(cage_dir)
    shutil.copytree(base_dir, cage_dir)

    model = load_model(model_path)
    units = {u.safe_name: u for u in build_unit_set(model).units}
    for rep in cfg.get("replacements", []):
        _replace_unit(cage_dir, rep["unit"], rep, model, units)

    # 用基础 summary 覆盖被替换单元的逐分量行，写回（只用于报告/体检）
    base_sum_path = base_dir / "_summary.json"
    if base_sum_path.exists():
        summary = json.loads(base_sum_path.read_text(encoding="utf-8"))
        replaced = {r["unit"]: r for r in cfg.get("replacements", [])}
        for unit_name, rep in replaced.items():
            summary["components"] = [r for r in summary.get("components", [])
                                     if r.get("unit") != unit_name]
        # 重新读每个单元的实际点数，保证汇总与 npz 一致
        cp = qn = 0
        for f in sorted(cage_dir.glob("*.npz")):
            z = np.load(f)
            cp += int(z["vertices"].shape[0])
            qn += int(z["quads"].shape[0])
        summary["control_points"] = cp
        summary["quads"] = qn
        (cage_dir / "_summary.json").write_text(
            json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")

    # manifest：记下替换
    man_path = cage_dir / "_manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    by = {r["safe_name"]: r for r in man["units"]}
    for rep in cfg.get("replacements", []):
        row = by.get(rep["unit"])
        if row is not None:
            row["actual"] = int(rep.get("expected", {}).get("control_points", row["actual"]))
            row["target"] = int(row["actual"])
            row["mix_level"] = "official"
            row["mix_key"] = "component"
            row["method"] = "+".join(sorted({c["route"] for c in rep["components"]}))
    man_path.write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")

    cp = sum(int(np.load(f)["vertices"].shape[0]) for f in cage_dir.glob("*.npz"))
    qn = sum(int(np.load(f)["quads"].shape[0]) for f in cage_dir.glob("*.npz"))
    print(f"[rebuild] 笼就绪：{cp} 控制点 / {qn} 片 -> {cage_dir}", flush=True)
    if not args.no_fit:
        t0 = time.time()
        fus = load_units(budget, root=cage_dir)
        FIT.run_fit(budget, out_root=fit_dir, units=fus,
                    n_samples=int(cfg.get("fit", {}).get("n_samples", 8)),
                    iterations=int(cfg.get("fit", {}).get("iterations", 4)))
        print(f"[rebuild] 拟合完成 {time.time() - t0:.0f}s -> {fit_dir}", flush=True)
    (out / "_rebuild.json").write_text(json.dumps({
        "config": str(cfg_path), "model": str(model_path),
        "base_dir": str(base_dir), "cage_dir": str(cage_dir),
        "fit_dir": None if args.no_fit else str(fit_dir),
        "control_points": cp, "quads": qn,
        "seconds": round(time.time() - t_all, 1),
    }, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[rebuild] 总耗时 {time.time() - t_all:.0f}s", flush=True)
    return 0


def resolve_parts(units, levels: dict):
    """把配置里的键解析成 [(键, [单元...], 档位)]。

    键可以是类别名、单元 `safe_name`，或**分量** `"<单元 safe_name>#<分量号>"`；
    分量键在装配时单独处理，这里只做合法性检查后原样返回。
    """
    from tools.cage.components import parse_key
    out = []
    for key, ratio in levels.items():
        if "#" in str(key):
            unit_name, comp = parse_key(key)
            if not any(u.safe_name == unit_name for u in units):
                raise SystemExit(f"配置里的分量键 {key!r} 的单元名不存在")
            out.append((key, [], float(ratio)))
            continue
        sel = [u for u in units if u.category == key]
        if not sel:
            sel = [u for u in units if u.safe_name == key]
        if not sel:
            raise SystemExit(f"配置里的 {key!r} 既不是类别名也不是单元名")
        out.append((key, sel, float(ratio)))
    return out


if __name__ == "__main__":
    raise SystemExit(main())
