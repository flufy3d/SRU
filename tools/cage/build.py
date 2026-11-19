#!/usr/bin/env python
"""M2.56 A/B：路线与点数都由误差决定（通用规则）。

M2.54 的分配器只让「全部段都是 quadsimp」的分量参与，路线由
`m2_4b_cage._is_ruffle` 的一次试收缩决定，误差只量「曲面到原网格的距离」。
这一轮把三件事换掉，规则里仍然没有零件名 / 类别名 / 分量号：

1. **候选 = 各建笼路线 × 各点数档**（A）。对每个分量枚举
   `quadsimp / sheet(ruffle) / rim(ruffle) / blob / faceted / template / quad`
   以及「现有着色笼原样取出」（existing）在每个绝对目标点数下建一次笼。
   某条路线建不出来（抛错 / 返回空 / 点数超过原网格顶点数 / 翻面超限 /
   点数不降）就没有那个候选，原因写进曲线的 `notes`。路线启发式不参与决定。
2. **误差 = 距离项 + 轮廓项**（B），两项同口径、单位 mm：
   - 距离项：笼的四边面曲面每片 4×4 采样到原三角形最近点距离 d，位移只能
     沿法线补回 `cap = clamp(0.25 × 该片控制点包围盒对角线, 0.5, 2.0) mm`，
     记 `dist95 = p95(max(0, d − cap))`（与 M2.54 同一条规则）；
   - 轮廓项：对每个分量自动取 5 个方向（4 个水平 + 1 个俯视）把笼曲面与
     原网格分别栅格化成剪影，栅格边长按「该分量最薄方向的 1/16」定（薄片也
     至少有 16 像素厚），量「不重合面积 / 参考剪影周长」= 轮廓带的平均宽度
     `sil_mm`。这是几何量，不以像素为单位。
   - 合成：`err = max(dist95, sil_mm)`。取最大而不是相加，理由写在结果文档：
     两项是同一处几何缺陷的两个投影（距离 = 表面偏离，轮廓 = 剪影偏离），
     相加会把「一层皮同时被两项看到」的地方重复计一次；取最大让 ε 仍然是
     「毫米」且含义单一（这个候选最坏的那个方向有多差）。
3. **existing 也只是一个候选**，用同一把尺子量。因此不再有「相对现有笼的
   反向距离」这个减法，也不会因为生产笼与单独重建的笼口径不同而凭空多出
   误差（M2.54 §7.2 的躯干 +213 点）。
4. **没有全局点数下限**（`--floor-all` 删除）。薄片不再被距离口径判成零误差：
   轮廓项直接量「细了多少」。每分量下限只能由调用方用 `--min-ratio` 传入。

子命令：

    # 1) 枚举候选（每个分量 × 路线 × 点数档），缓存笼几何到 tmp/m256_cages/
    python -m tools.cage.build curve --out tmp/m256_curves --shard 0 2

    # 2) 求分配并装配笼目录
    python -m tools.cage.build alloc --curves tmp/m256_curves \
        --patches 15903 --name m256_equal --min-ratio face_skin_Head_p0=0.9

    # 3) 单分量标定：逐路线逐档打印距离 / 轮廓 / 合成误差
    python -m tools.cage.build probe --unit hair_main_Hair_p0 --comp 0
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
from sru.asset.parts import build_unit_set, load_model  # noqa: E402
from sru.asset.purequad import (  # noqa: E402
    _minimal_triangle, cc_linear_subdivide, closest_points_and_normals,
    cluster_decimate_components, orient_faces, project_and_relax,
)
from tools.cage import rd as RD  # noqa: E402
from tools.cage import components as C  # noqa: E402
from tools.cage import alloc as OLD  # noqa: E402
from tools.cage import audit as A  # noqa: E402

BUDGET = 5000
CAGE_DIR = REPO / "tmp" / "cage_grid" / str(BUDGET)
BASE_FIT = REPO / "tmp" / "fit" / str(BUDGET)
DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"
MIX_CAGE = REPO / "tmp" / "cage_mix"
MIX_FIT = REPO / "tmp" / "fit_mix"
CACHE = REPO / "tmp" / "cage" / "cages"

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


def _cache_name(unit, comp, route, points):
    tag = route.replace("(", "_").replace(")", "")
    return f"{unit.safe_name}__{int(comp.index)}__{tag}__{int(points)}.npz"


def _save_cache(unit, comp, route, out):
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / _cache_name(unit, comp, route, out["points"])
    np.savez_compressed(p, vertices=np.asarray(out["cage"][0], np.float64),
                        quads=np.asarray(out["cage"][1], np.int64),
                        crease_edges=np.asarray(out["cage"][2], np.int64).reshape(-1, 2))
    return str(p.name)


def load_cache(unit, comp, route, points):
    p = CACHE / _cache_name(unit, comp, route, points)
    d = np.load(p)
    return (np.asarray(d["vertices"], np.float64), np.asarray(d["quads"], np.int64),
            np.asarray(d["crease_edges"], np.int64).reshape(-1, 2))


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
    for c in ok:
        _save_cache(unit, comp, c["route"], c)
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

def manifest_units():
    man = json.loads((CAGE_DIR / "_manifest.json").read_text(encoding="utf-8"))
    return [u["safe_name"] for u in man["units"]]


def cmd_curve(args):
    model = load_model(args.model)
    units = {u.safe_name: u for u in build_unit_set(model).units}
    rows = _summary_rows()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    only = {C.parse_key(k) for k in (args.include or [])}
    done = 0
    t0 = time.time()
    for un in manifest_units():
        if args.shard:
            i, n = args.shard
            import zlib
            if (zlib.crc32(un.encode("utf-8")) % int(n)) != int(i):
                continue
        u = units.get(un)
        if u is None:
            continue
        npz = CAGE_DIR / f"{un}.npz"
        cur = C.comp_current(npz)
        for c in u.components:
            ci = int(c.index)
            if ci not in cur:
                continue
            if only and (un, ci) not in only:
                continue
            p = out / f"{un}__{ci}.json"
            if p.exists() and not args.force:
                done += 1
                continue
            print(f"[curve] {un}#{ci} {cur[ci]['points']}点/{cur[ci]['quads']}片 "
                  f"route {_route(rows.get((un, ci), []))}", flush=True)
            res = curve_for(u, c, model, rows)
            if res is None:
                continue
            rec, _ok = res
            p.write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
            done += 1
    print(f"[curve] {done} 条，{time.time() - t0:.0f}s -> {out}", flush=True)
    return 0


# --------------------------------------------------------------------------- #
# 分配
# --------------------------------------------------------------------------- #

def load_curves(d: Path, error_scale: str = "mm"):
    out = {}
    for p in sorted(Path(d).glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        d_mm = max(float(r.get("bbox_diag_mm") or 1.0), 1e-6)
        if error_scale == "rel":
            for x in r["levels"]:
                x["err_mm"] = float(x["err95"])
                x["err95"] = float(x["err95"]) / d_mm
        elif error_scale.startswith("small"):
            small = float(error_scale.split(":")[1]) if ":" in error_scale else 100.0
            for x in r["levels"]:
                x["err_mm"] = float(x["err95"])
                x["err95"] = float(x["err95"]) * (1.0 + small / d_mm)
        out[(r["unit"], int(r["comp"]))] = r
    return out


def pareto_levels(levels, min_points=4):
    """非支配点：点数严格增加且误差严格下降（跨路线一起比）。"""
    ls = sorted([x for x in levels if x["points"] >= min_points],
                key=lambda x: (x["points"], x["err95"]))
    keep = []
    for x in ls:
        if not keep or x["err95"] < keep[-1]["err95"] - 1e-9:
            keep.append(x)
    return keep


def solve(curves, fixed_quads, patch_budget, floors):
    pre = {}
    for k, r in curves.items():
        mp = max(4, int(round(floors.get(k, 0.0) * r["current_points"])))
        lv = pareto_levels(r["levels"], mp)
        if lv:
            pre[k] = lv
    lo = min(x["err95"] for lv in pre.values() for x in lv)
    hi = max(x["err95"] for lv in pre.values() for x in lv)
    if hi <= lo:
        hi = lo + 1e-6
    target = int(patch_budget) - int(fixed_quads)

    def total(eps):
        chosen = {k: OLD.pick(lv, eps) for k, lv in pre.items()}
        return sum(c["quads"] for c in chosen.values()), chosen

    for _ in range(80):
        mid = 0.5 * (lo + hi)
        tot, _ch = total(mid)
        if tot > target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-9:
            break
    tot_lo, ch_lo = total(lo)
    tot_hi, ch_hi = total(hi)
    # 总面片预算是硬上限：只能取「不超过预算」的一侧（tot_hi ≤ tot_lo，因为
    # 总面片数随 ε 单调不增）。若连 tot_hi 都超了（预算比最低配置还小），
    # 取更小的那一侧并如实记录。
    if tot_lo <= target:
        eps, chosen, tot = lo, ch_lo, tot_lo
    else:
        eps, chosen, tot = hi, ch_hi, tot_hi
    return {"eps": float(eps), "total_quads": int(tot), "target_quads": int(target),
            "chosen": chosen, "levels": pre}


def cmd_alloc(args):
    model = load_model(args.model)
    units = {u.safe_name: u for u in build_unit_set(model).units}
    curves = load_curves(Path(args.curves), getattr(args, "error_scale", "mm"))
    names = manifest_units()
    cur_all = {}
    for un in names:
        p = CAGE_DIR / f"{un}.npz"
        if p.exists():
            cur_all.update({(un, ci): v for ci, v in C.comp_current(p).items()})
    fixed = {k: v for k, v in cur_all.items() if k not in curves}
    fixed_quads = sum(int(v["quads"]) for v in fixed.values())
    by_name = {u.safe_name: u for u in units.values()}
    floors = {}
    for spec in (args.min_ratio or []):
        key, _, val = spec.rpartition("=")
        r = float(val)
        if key in by_name:
            sel = [key]
        else:
            sel = [u.safe_name for u in units.values() if u.category == key]
            if not sel:
                raise SystemExit(f"--min-ratio 的键 {key!r} 既不是单元也不是类别")
        for un in sel:
            for c in by_name[un].components:
                floors[(un, int(c.index))] = float(r)
    if args.patches is None:
        args.patches = sum(int(v["quads"]) for v in cur_all.values())
    res = solve(curves, fixed_quads, int(args.patches), floors)
    eps, chosen = res["eps"], res["chosen"]
    if args.no_refine:
        print("[alloc] 跳过离散微调", flush=True)
    else:
        chosen, tot_ref = OLD.refine(chosen, res["levels"],
                                     int(args.patches) - int(fixed_quads))
        print(f"[alloc] 微调后 {tot_ref} 片（+固定 {fixed_quads} = "
              f"{tot_ref + fixed_quads}）", flush=True)
    print(f"[alloc] ε = {eps:.4f} mm；固定 {fixed_quads} 片；合计 "
          f"{sum(c['quads'] for c in chosen.values()) + fixed_quads} 片", flush=True)
    diag = _model_diag(units)
    out = {"budget_patches": int(args.patches), "eps_mm": float(eps),
           "model_bbox_diag_mm": diag, "eps_rel_bbox": float(eps) / diag,
           "fixed_quads": int(fixed_quads),
           "total_quads": int(sum(c["quads"] for c in chosen.values()) + fixed_quads),
           "floors": {f"{k[0]}#{k[1]}": v for k, v in floors.items()},
           "fixed": [{"unit": k[0], "comp": k[1], "points": int(v["points"]),
                      "quads": int(v["quads"])}
                     for k, v in sorted(fixed.items(), key=lambda kv: -kv[1]["quads"])],
           "components": []}
    for k, x in sorted(chosen.items()):
        r = curves[k]
        base = min(r["levels"], key=lambda y: (y["route"] != "existing",
                                               abs(y["points"] - r["current_points"])))
        out["components"].append({
            "unit": k[0], "comp": k[1], "route_before": r["routes"],
            "route_after": x["route"], "points_before": int(r["current_points"]),
            "points_after": int(x["points"]), "quads_before": int(r["current_quads"]),
            "quads_after": int(x["quads"]), "target": int(x["target"]),
            "err95_before": float(base["err95"]),
            "dist95_before": float(base["dist95"]), "sil_before": float(base["sil_mm"]),
            "err95_after": float(x["err95"]), "dist95_after": float(x["dist95"]),
            "sil_after": float(x["sil_mm"]), "flip_frac": float(x["flip_frac"]),
            "floor_min_ratio": float(floors.get(k, 0.0))})
    out["components"].sort(key=lambda r: r["points_after"] - r["points_before"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False),
                              encoding="utf-8")
    print(f"[alloc] 写 {args.out}", flush=True)
    if args.name:
        build_mix(out, chosen, args.name, units, curves)
    return 0


def _model_diag(units):
    lo = np.array([np.inf, np.inf, np.inf]); hi = -lo
    for u in units.values():
        p = np.asarray(u.positions)
        if p.size:
            lo = np.minimum(lo, p.min(0)); hi = np.maximum(hi, p.max(0))
    return float(np.linalg.norm(hi - lo) * 1000.0)


def build_mix(out, chosen, name, units, curves):
    out_cage = MIX_CAGE / name
    out_fit = MIX_FIT / name
    for p in (out_cage, out_fit):
        if p.resolve() in (CAGE_DIR.resolve(), BASE_FIT.resolve()):
            raise SystemExit(f"拒绝写入基准目录 {p}")
    if out_cage.exists():
        shutil.rmtree(out_cage)
    if out_fit.exists():
        shutil.rmtree(out_fit)
    out_cage.mkdir(parents=True)
    out_fit.mkdir(parents=True)
    for p in CAGE_DIR.glob("*.npz"):
        shutil.copy2(p, out_cage / p.name)
    if (CAGE_DIR / "orig").is_dir():
        shutil.copytree(CAGE_DIR / "orig", out_cage / "orig")
    for p in BASE_FIT.glob("*.npz"):
        shutil.copy2(p, out_fit / p.name)
    for extra in ("_summary.json",):
        if (CAGE_DIR / extra).exists():
            shutil.copy2(CAGE_DIR / extra, out_cage / extra)
    man = json.loads((CAGE_DIR / "_manifest.json").read_text(encoding="utf-8"))
    rows = {r["safe_name"]: r for r in man["units"]}
    by_unit = {}
    for (un, ci), x in chosen.items():
        by_unit.setdefault(un, {})[int(ci)] = x
    detail = {}
    for un, comps in sorted(by_unit.items()):
        src = CAGE_DIR / f"{un}.npz"
        built = {}
        for ci, x in sorted(comps.items()):
            v, q, ce = load_cache(un_by(units, un), _comp_of(units, un, ci),
                                  x["route"], x["points"])
            built[int(ci)] = (v, q, np.full(len(v), int(ci), np.int64), ce)
        v, q, cc, ce, info = C.assemble_unit(src, built)
        d = np.load(src)
        fields = {k: np.asarray(d[k]) for k in d.files}
        fields["vertices"] = np.asarray(v, np.float64)
        fields["quads"] = np.asarray(q, np.int32)
        fields["cage_comp"] = np.asarray(cc, np.int32)
        fields["crease_edges"] = np.asarray(ce, np.int32).reshape(-1, 2)
        fields["no_fit"] = np.array(1, np.int8)
        fields["pin_boundary"] = np.array(0, np.int8)
        np.savez(out_cage / f"{un}.npz", **fields)
        np.savez(out_fit / f"{un}.npz", vertices=np.asarray(v, np.float64),
                 quads=np.asarray(q, np.int64), target=np.array(int(len(v)), np.int32))
        rows[un]["actual"] = int(len(v))
        rows[un]["mix_level"] = "alloc56"
        rows[un]["mix_key"] = "component"
        detail[un] = {"components": {str(ci): {
            "points_before": int(curves[(un, int(ci))]["current_points"]),
            "points_after": int(len(v)),
            "quads_before": int(curves[(un, int(ci))]["current_quads"]),
            "quads_after": int(len(q))}
            for ci, x in comps.items()},
                      "vertices_after": int(len(v)), "quads_after": int(len(q)),
                      "assemble": info}
    (out_cage / "_manifest.json").write_text(
        json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
    tot_v = sum(int(r["actual"]) for r in man["units"])
    tot_q = 0
    for r in man["units"]:
        d = np.load(out_cage / f"{r['safe_name']}.npz")
        tot_q += int(np.asarray(d["quads"]).shape[0])
    report = {"name": name, "budget": BUDGET, "control_points": int(tot_v),
              "patches": int(tot_q), "eps_mm": out.get("eps_mm"),
              "units": [{"safe_name": r["safe_name"]} for r in man["units"]],
              "components": detail}
    (out_cage / "_mix.json").write_text(json.dumps(report, indent=1, ensure_ascii=False),
                                        encoding="utf-8")
    print(f"[alloc] 装配 {name}: {tot_v} 控制点 / {tot_q} 片 -> {out_cage}", flush=True)


def un_by(units, name):
    return units[name] if name in units else next(u for u in units.values() if u.safe_name == name)


def _comp_of(units, name, ci):
    u = un_by(units, name)
    return next(c for c in u.components if int(c.index) == int(ci))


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
    ap = argparse.ArgumentParser(description="M2.56 路线与点数都由误差决定")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("curve")
    c.add_argument("--out", type=Path, default=REPO / "tmp" / "cage" / "curves")
    c.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    c.add_argument("--force", action="store_true")
    c.add_argument("--shard", nargs=2, type=int, default=None, metavar=("I", "N"))
    c.add_argument("--include", nargs="*", default=None)
    a = sub.add_parser("alloc")
    a.add_argument("--curves", type=Path, default=REPO / "tmp" / "cage" / "curves")
    a.add_argument("--patches", type=int, default=None)
    a.add_argument("--name", default=None)
    a.add_argument("--min-ratio", nargs="*", default=None)
    a.add_argument("--out", type=Path, default=REPO / "tmp" / "cage" / "allocation.json")
    a.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    a.add_argument("--no-refine", action="store_true")
    a.add_argument("--error-scale", default="mm",
                   help="误差口径：mm（绝对毫米，M2.54 规则）、rel（除以对角线）或 "
                        "small:<mm>（毫米 × (1 + <mm>/对角线)，小件加权）")
    pb = sub.add_parser("probe")
    pb.add_argument("--unit", required=True)
    pb.add_argument("--comp", nargs="+", type=int, required=True)
    pb.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = ap.parse_args(argv)
    if args.cmd == "curve":
        return cmd_curve(args)
    if args.cmd == "probe":
        return cmd_probe(args)
    return cmd_alloc(args)



# --------------------------------------------------------------------------- #
# 建笼配置（原 m2_4b_cage 的预算表 / QS_* 规则 / 模板与最小四边形路线）
# --------------------------------------------------------------------------- #

# --------------------------------------------------------------------------- #
# 预算表（单位：控制笼顶点）。依据见结果文档第 3 节。
# --------------------------------------------------------------------------- #

FACE_KEEP = {
    "face_skin_Head_p0": 1393,
    "face_nose_Head_p0": 7,
    "head_back_Head_p0": 51,
    "face_unknown_Head_p0": 14,
    # 头饰、配饰、身体、丝带、鲸尾、下裙：M2.4 的笼形状与误差都还可以，
    # 只是被头发/上衣挡住或跨层吸附。这里保留原笼，只钉边界。
    "face_forehead_Head_p0": 117,
    "face_ear_Head_p0_xpos": 32,
    "accessory_Body_p2": 24,
    "body_skin_Body_p3": 250,
    "tail_Spring_60_whale_tail_p0": 125,
    "ribbon_Spring_61_ribbon_left_loop_p0": 27,
    "ribbon_Spring_62_ribbon_right_loop_p0": 25,
    "ribbon_Spring_63_ribbon_left_tail_p0": 68,
    "ribbon_Spring_64_ribbon_right_tail_p0": 45,
    "lower_body_Body_p1": 107,
}

# 5000 档：脸部 + 头饰 + 头发 + 上身 + 裙子 + 其余
TIER = {
    5000: {
        "keep": dict(FACE_KEEP),
        "laces": {"lash_Head_p0_xneg": 30, "lash_Head_p0_xpos": 30},
        "eyes": {"eyewhite_Head_p0_xneg": 55, "eyewhite_Head_p0_xpos": 55,
                 "iris_Head_p0_xneg": 34, "iris_Head_p0_xpos": 34,
                 "eyehi_Head_p0_xneg": 4, "eyehi_Head_p0_xneg_2": 4,
                 "eyehi_Head_p0_xpos": 4, "eyehi_Head_p0_xpos_2": 4},
        "brows": {"brow_Head_p0_xneg": 45, "brow_Head_p0_xpos": 45},
        "mouth_parts": {"mouth_inner_Head_p1": 110, "mouth_teeth_Head_p2": 92,
                        "mouth_tongue_Head_p3": 35, "mouth_lip_Head_p4": 44},
        "hair_main": 330,
        "hair_springs": 1010,
        "upper": 480,
        "skirt": 235,
    },
    4000: {
        "keep": dict(FACE_KEEP),
        "laces": {"lash_Head_p0_xneg": 30, "lash_Head_p0_xpos": 30},
        "eyes": {"eyewhite_Head_p0_xneg": 50, "eyewhite_Head_p0_xpos": 50,
                 "iris_Head_p0_xneg": 30, "iris_Head_p0_xpos": 30,
                 "eyehi_Head_p0_xneg": 4, "eyehi_Head_p0_xneg_2": 4,
                 "eyehi_Head_p0_xpos": 4, "eyehi_Head_p0_xpos_2": 4},
        "brows": {"brow_Head_p0_xneg": 45, "brow_Head_p0_xpos": 45},
        "mouth_parts": {"mouth_inner_Head_p1": 100, "mouth_teeth_Head_p2": 80,
                        "mouth_tongue_Head_p3": 30, "mouth_lip_Head_p4": 26},
        "hair_main": 220,
        "hair_springs": 560,
        "upper": 350,
        "skirt": 195,
    },
    3000: {
        "keep": dict(FACE_KEEP),
        "laces": {"lash_Head_p0_xneg": 24, "lash_Head_p0_xpos": 24},
        "eyes": {"eyewhite_Head_p0_xneg": 40, "eyewhite_Head_p0_xpos": 40,
                 "iris_Head_p0_xneg": 24, "iris_Head_p0_xpos": 24,
                 "eyehi_Head_p0_xneg": 4, "eyehi_Head_p0_xneg_2": 4,
                 "eyehi_Head_p0_xpos": 4, "eyehi_Head_p0_xpos_2": 4},
        "brows": {"brow_Head_p0_xneg": 36, "brow_Head_p0_xpos": 36},
        "mouth_parts": {"mouth_inner_Head_p1": 66, "mouth_teeth_Head_p2": 56,
                        "mouth_tongue_Head_p3": 22, "mouth_lip_Head_p4": 18},
        "hair_main": 140,
        "hair_springs": 300,
        "upper": 260,
        "skirt": 150,
    },
}

# 8000 档（M2.4e 推荐配置）：头发 + 衣服/裙子/配饰走弦收缩共用一份预算，
# 上衣仍走 sheet，脸部保留件不动。数值依据见结果文档第 3 节。
_QA = {
    "laces": {"lash_Head_p0_xneg": 30, "lash_Head_p0_xpos": 30},
    "eyes": {"eyewhite_Head_p0_xneg": 55, "eyewhite_Head_p0_xpos": 55,
             "iris_Head_p0_xneg": 34, "iris_Head_p0_xpos": 34,
             "eyehi_Head_p0_xneg": 4, "eyehi_Head_p0_xneg_2": 4,
             "eyehi_Head_p0_xpos": 4, "eyehi_Head_p0_xpos_2": 4},
    "brows": {"brow_Head_p0_xneg": 45, "brow_Head_p0_xpos": 45},
    "mouth_parts": {"mouth_inner_Head_p1": 110, "mouth_teeth_Head_p2": 92,
                    "mouth_tongue_Head_p3": 35, "mouth_lip_Head_p4": 44},
}
_QA_KEEP = {k: v for k, v in FACE_KEEP.items()
            if k not in ("accessory_Body_p2", "tail_Spring_60_whale_tail_p0",
                         "ribbon_Spring_61_ribbon_left_loop_p0",
                         "ribbon_Spring_62_ribbon_right_loop_p0",
                         "ribbon_Spring_63_ribbon_left_tail_p0",
                         "ribbon_Spring_64_ribbon_right_tail_p0",
                         "lower_body_Body_p1", "head_back_Head_p0")}
# 档位名沿用 5000（tmp/cage_grid/5000 -> tmp/mingyue_5000.sru 被 fit/compile/eval
# 和 tests/test_asset_rig.py 引用）；它现在对应约 8000 个控制点。7000/6000 是同一套
# 配置的降档，用来报告点数与指标的关系。
_HAIR = ("头发-主发块", "头发-摇摆束")
# 「头部-后脑皮肤」这个单元实际是头饰的褶边发带（部件分类按材质归到了头部）
_REST = ("配饰-鲸尾", "配饰-丝带", "衣服-下身", "配饰", "头部-后脑皮肤")
_SKIRT = ("衣服-裙摆",)
_TOP = ("衣服-上身",)
# 走弦收缩、但按「脸部小件」对待的类别：不做荷叶边/球/鼓判定，也不做小零件降级
# （降级会把它们压成 12–24 点的平片）。口内四件都是几毫米到几厘米的开口薄壳，
# 内壁、牙、舌原来的 template/grid/tube 路线会把开口封死或把细条压扁（M2.36）。
# 睫毛、眉毛（M2.38）：45×11 mm / 50×10 mm 的薄片，sheet 路线在 30 / 45 点上只能
# 还原包络，外眼角的尖刺（原→我们最大 3.9 mm）和睫毛线厚度都被抹掉；它们同样小于
# 小零件阈值，必须靠这一组跳过降级才能留在弦收缩里。
# 脸皮（M2.38）：下眼睑向眼窝内卷的那道折被保留旧笼（1387 点）的光滑面片抹平，
# 原→我们在下眼睑一带 95 分位 3.5 mm、最大 4.8 mm，折里面偏红的贴图露出来。
_FACE_QS = ("口内-唇", "口内-内壁", "口内-牙", "口内-舌", "眼睛-眼白", "脸部-耳朵",
            "身体皮肤", "睫毛", "眉毛", "脸皮")
_QA_KEEP["face_skin_Head_p0"] = 1393
_QA_KEEP["body_skin_Body_p3"] = 250
TIER[5000] = {"keep": dict(_QA_KEEP), **_QA, "upper": 700,
              "qs_groups": [(_HAIR, 6000), (_REST, 1200), (_SKIRT, 1500), (_TOP, 1800),
                            (("口内-唇",), 160), (("口内-内壁",), 170),
                            (("口内-牙",), 110), (("口内-舌",), 60),
                            (("眼睛-眼白",), 110),
                            (("脸部-耳朵",), 250), (("身体皮肤",), 900),
                            # M2.38：睫毛 / 眉毛 / 脸皮改走弦收缩，各给单独预算
                            # （睫毛 30→75 点/侧、眉毛 45→57 点/侧、脸皮 1387→1796 点；
                            # 并在 1800 点就抽不动了，给再多也不会多花点数）。
                            (("睫毛",), 160), (("眉毛",), 120), (("脸皮",), 1800)]}
# 睫毛、眉毛不再走 sheet/template 的 laces / brows 目标表（那两条预算只在 4000/3000 档还有用）。
TIER[5000].pop("laces")
TIER[5000].pop("brows")
TIER[7000] = {"keep": dict(_QA_KEEP), **_QA, "qs_total": 3650, "upper": 700}
TIER[6000] = {"keep": dict(_QA_KEEP), **_QA, "qs_total": 2650, "upper": 600}
# 3000 档把脸皮压到 1000 点（M2.6 的 3000 档是 755 点 / 0.408 mm）
TIER[3000]["keep"]["face_skin_Head_p0"] = 700
TIER[3000]["keep"]["body_skin_Body_p3"] = 200
TIER[3000]["keep"]["tail_Spring_60_whale_tail_p0"] = 80

KEEP_UNITS = set(FACE_KEEP)


def _hair_spring_targets(units, budget):
    """摇摆发束按面积分配组预算；每束至少 12 点（2×5 格的量级）。"""
    hs = [u for u in units if u.category == "头发-摇摆束"]
    areas = np.array([max(u.stats.surface_area, 1e-9) for u in hs], dtype=np.float64)
    # 面积开方再乘长度，避免超大束吃掉全部预算
    score = np.sqrt(areas) * (1.0 + 0.35 * np.array(
        [min(u.stats.bbox_diag / 0.5, 1.6) for u in hs]))
    base = np.full(len(hs), 12, dtype=np.int64)
    remain = max(0, int(budget) - int(base.sum()))
    cont = score / score.sum() * remain
    add = np.floor(cont).astype(np.int64)
    left = remain - int(add.sum())
    for k in np.argsort(-(cont - add))[:max(0, left)]:
        add[k] += 1
    return {u.safe_name: int(base[i] + add[i]) for i, u in enumerate(hs)}


def _comp_min_points(c):
    """小于 2500 mm² 的碎片用一个四边面（4 点）就够，避免 84 个单元凑出假预算。"""
    return 4 if c.stats.surface_area * 1e6 < 2500.0 else 7


def _split_by_area(comps, total, min_points=7):
    """按面积把组预算分到分量。"""
    areas = np.array([max(c.stats.surface_area, 1e-12) for c in comps], dtype=np.float64)
    mins = np.array([_comp_min_points(c) for c in comps], dtype=np.int64)
    total = max(int(total), int(mins.sum()))
    remain = total - int(mins.sum())
    cont = areas / areas.sum() * remain
    add = np.floor(cont).astype(np.int64)
    left = remain - int(add.sum())
    for k in np.argsort(-(cont - add))[:max(0, left)]:
        add[k] += 1
    return {c.index: int(mins[i] + add[i]) for i, c in enumerate(comps)}


def allocate(units, budget: int):
    """返回 {unit_name: {comp_index: target}} 与路线表。"""
    t = TIER[budget]
    targets: dict[str, dict[int, int]] = {}
    routes: dict[str, str] = {}

    def one(name, total, route):
        u = next(x for x in units if x.safe_name == name)
        targets[name] = _split_by_area(u.components, total)
        routes[name] = route

    # 1) 保留旧笼的脸部单元
    for name, total in t["keep"].items():
        one(name, total, "keep")
    # 2) 睫毛 / 牙齿 / 唇（重新做，点数提上去）
    for name, total in t.get("laces", {}).items():
        one(name, total, "sheet")
    for name, total in t["eyes"].items():
        one(name, total, "auto")
    for name, total in t.get("brows", {}).items():
        one(name, total, "auto")
    for name, total in t["mouth_parts"].items():
        one(name, total, "ring" if "lip" in name else "auto")
    # 3) 头发
    if "hair_main" in t:
        one("hair_main_Hair_p0", t["hair_main"], "hair")
        springs = _hair_spring_targets(units, t["hair_springs"])
        for name, total in springs.items():
            u = next(x for x in units if x.safe_name == name)
            targets[name] = {c.index: int(max(12, total)) for c in u.components}
            routes[name] = "hair"
    # 4) 衣服
    if t.get("upper"):
        one("upper_body_Body_p0", t["upper"], "sheet!")
    if t.get("skirt"):
        one("skirt_Spring_59_skirt_p0", t["skirt"], "tube!")
    return targets, routes


# --------------------------------------------------------------------------- #
# 保结构减面路线（四边网格弦收缩）
# --------------------------------------------------------------------------- #

QUADSIMP_CATEGORIES = ("头发-主发块", "头发-摇摆束")

# 折痕检测角度，与 quadsimp.detect_creases 的默认一致；头发不做（发带侧棱不是硬边）
CREASE_ANGLE = 50.0
CREASE_MIN_RATIO = 0.30
CREASE_MAX_VERTS = 150
BLOB_DIAG = 0.045          # 米：小壳走方球网格的尺寸上限
BLOB_TINY_DIAG = 0.015
BLOB_MIN_VERTS = 20
BLOB_MAX_OPEN = 16         # 开放边不超过这么多才算接近封闭
DRUM_DIAG = 0.20           # 米：封闭凸零件走加密方球网格的尺寸上限
DRUM_MAX_VERTS = 300
DRUM_CONVEXITY = 0.75      # 体积不小于凸包体积的这个比例才算接近凸
FACET_ANGLE = 10.0
FACET_MAX_VERTS = 60
FACET_RATIO = 0.70
_NO_CREASE_CATEGORIES = ("头发-主发块", "头发-摇摆束")
import os as _os
RUFFLE_DIV = int(_os.environ.get('SRU_RUFFLE_DIV', 4))    # 荷叶边带状网格：原顶点数 / 这个数 = 目标点数
RUFFLE_MAX = int(_os.environ.get('SRU_RUFFLE_MAX', 700))
RUFFLE_MIN_VERTS = 400     # 只对大片做荷叶边判定
RUFFLE_TRIAL_FRAC = 0.12   # 试收缩的目标比例
RUFFLE_STALL = 1.8         # 试收缩结果超过目标这么多倍就当荷叶边处理
SMALL_PART_DIAG = 0.06     # 米
SMALL_PART_MAX = 24
SMALL_PART_TARGET = 12
RIM_DIV = 6                # 环形褶带（袖口花边、肩带花边）：原顶点数 / RIM_DIV 个控制点
QS_MAX_TAU = 5e-3          # 共用代价门槛的上限（米）：抽不动的分量不许拖着别的分量陪压

# 不走荷叶边路线的褶皱片。
#
# 上衣分量 6（领口那一圈立起来的百褶领，1723 顶点 / 168 mm）：它是「两层折回」的立褶，
# 斜率为 0 的褶峰与褶谷在同一个角度上叠在一起。实测这条分量走荷叶边路线时，带状网格把
# 褶子平均掉（原→我们中位 4.5 mm、p95 16.8 mm），环形网格只剩一条细边（7.8 mm），
# 管状网格（84 列 × 8 行）虽然中位 0.95 mm，但顶部空扇区被邻居顶点补齐，在领口上撑出
# 一块盖子。交给弦收缩后它在 832 点卡住（tau 顶到 1.0），反距离中位 0.31 mm、p95 1.83 mm，
# 褶子和领口开口都在（见 m2_37_collar.md）。
#
# 头饰分量 1（`head_back_Head_p0`，类别名是「头部-后脑皮肤」，几何上是头顶那一圈白色手风琴褶
# 花边）：1821 顶点 / 外接 299 mm 的折回褶片，二面角 > 90° 的内部边 273 条、总长 1040 mm、
# 15 条折线，最大 178.6°（外缘折回）。带状网格按 (弧长, 横向) 分箱平均，同样把折子抹成
# 一条鼓包带子（455 点 / 360 片，原→我们中位 2.49、p95 8.86、最大 14.90 mm）；
# 探针里弦收缩 734 点降到 0.25 / 1.52 / 3.38 mm（见 m2_39_headdress.md）。
#
# 这两片都跳过荷叶边判定、直接留在弦收缩组里，并单独收缩（不参与组预算，免得它们多吃掉
# 别处的点；其余分量的点数与修改前一致）。
QS_KEEP_RUFFLE = {("upper_body_Body_p0", 6), ("head_back_Head_p0", 1)}

# 单独收缩的片自己的一份点数上限（不设时为 0 = 抽到抽不动为止）。只有该分量的
# 「抽到抽不动」点数会撞上面片总预算时才需要，数值取自同一份探针的路线对比。
# 头饰褶边不设上限是 737 点 / 719 片；900 点档实测 864 点 / 833 片，原→我们 95 分位
# 1.63 → 1.28 mm、我们→原最大 8.24 → 3.78 mm。面片总预算（硬上限 16384，本轮余量 954）
# 允许它多花这 114 片，就用上限档。
QS_SOLO_TARGET = {("head_back_Head_p0", 1): 900}

# 不做折痕的片（原模型顶点法线标的硬边也不用）。头发是双面薄带，标折痕会把一条发带
# 拆成正反两层（见上面的拆片说明）；头饰褶边的手风琴折用光滑双三次面片自己就能跟住，
# 把 18 条折痕边钉住反而让四边配对不规整：实测同样抽到抽不动时，带折痕 757 点 / 746 片
# （我们→原最大 7.46 mm、原→我们最大 6.40 mm），不带折痕 737 点 / 719 片
# （8.24 / 3.48 mm）；抽到 900 点档是 885 点（6.63 / 3.35）对 864 点（3.78 / 3.35）。
QS_NO_CREASE = {("head_back_Head_p0", 1)}


RUFFLE_DIHEDRAL = 25.0     # 原网格内部边的平均二面角（度，按边长加权）高于它就是荷叶边
# 实测：袖口 32.5、领口褶边 31.4、围裙花边 29.5、胸前褶边 28.4、胸前蝴蝶结 27.0；
# 头发 10.6 ~ 19.3、裙摆 17 ~ 19、上衣主体 15.5、鲸尾 7.9。头饰褶边是平缓的大波浪（20.1），
# 靠试收缩判定。


def _mean_dihedral(v, t):
    t = np.asarray(t, np.int64)
    nrm = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-20)
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
    f = np.tile(np.arange(len(t)), 3)
    key = e[:, 0] * len(v) + e[:, 1]
    o = np.argsort(key, kind="stable")
    key, f, e = key[o], f[o], e[o]
    same = key[1:] == key[:-1]
    if not same.any():
        return 0.0
    a, b = f[:-1][same], f[1:][same]
    ee = e[:-1][same]
    L = np.linalg.norm(v[ee[:, 0]] - v[ee[:, 1]], axis=1)
    ang = np.degrees(np.arccos(np.clip((nrm[a] * nrm[b]).sum(1), -1.0, 1.0)))
    return float((L * ang).sum() / max(float(L.sum()), 1e-20))


def _two_rims(v, t):
    """有两条长度相近的大边界环（袖口这种一圈的褶边）→ 走管状网格；否则走带状。"""
    loops, _ = gc.boundary_loops(np.asarray(t, np.int64))
    per = sorted((float(np.linalg.norm(np.diff(np.vstack([v[l], v[l][:1]]), axis=0), axis=1).sum())
                  for l in loops), reverse=True)
    return len(per) >= 2 and per[1] > 0.6 * per[0]


def _is_ruffle(mesh):
    """试收缩判定：把一份拷贝收缩到原顶点数的 12%，卡在目标的 2.5 倍以上就是荷叶边。

    荷叶边（头饰褶边、围裙花边）的褶子又深又密，三角配对出来的四边网格很不规整，
    弦又长又自交，收缩到三四成就再也抽不动；光滑的衣片和发带不会这样。
    """
    import copy
    n = len(mesh.v)
    if n < RUFFLE_MIN_VERTS:
        return False
    if _mean_dihedral(mesh.orig_v, mesh.orig_t) > RUFFLE_DIHEDRAL:
        return True
    trial = copy.deepcopy(mesh)
    target = max(4, int(n * RUFFLE_TRIAL_FRAC))
    quadsimp.simplify(trial, target)
    return quadsimp.mesh_stats(trial)["vertices"] > RUFFLE_STALL * target

# 走弦收缩的类别（推荐配置）：摸底表（见结果文档「弦收缩推广到其余部件」第 1 节）
# 里 25% 档残差中位 < 1.5 mm 且不提前卡死的类别。脸部保留件与上衣不走这条路线。
QUADSIMP_DEFAULT = ("头发-主发块", "头发-摇摆束", "衣服-裙摆", "配饰-鲸尾",
                    "配饰-丝带", "衣服-下身", "配饰")

# 每个类别的控制点重要性权重（乘在收缩代价上，越小越先被抽掉）。
# 数值来自原网格在三个验收镜头里的可见像素数（tmp/m2_4e_visibility.json）：
# 胸像 166,166 px，其中上衣 37.8%、摇摆束 32.8%、主发块 9.2%、脸皮 4.8%、裙摆 3.2%、
# 丝带 3.1%、鲸尾 2.5%、后脑 3.2%、身体皮肤 1.7%。腿脚与头饰在胸像里 0 像素，
# 口内三件在中性表情下被唇盖住 —— 这些取 0.35。
VIS_WEIGHT = {
    "头发-主发块": 3.2, "头发-摇摆束": 1.0,
    "衣服-上身": 1.0, "衣服-裙摆": 0.5, "衣服-下身": 0.35,
    "配饰": 1.0, "配饰-丝带": 1.0, "配饰-鲸尾": 0.6,
    "身体皮肤": 1.0, "头部-后脑皮肤": 1.0,
    "口内-内壁": 0.35, "口内-牙": 0.35, "口内-舌": 0.35, "口内-唇": 1.0,
}


BOUNDARY_FIT_OTHER = True
BOUNDARY_FIT_KEEP = True
BOUNDARY_FIT_UNITS = ("",)   # 这些单元的开放边界做极限曲线贴回原边界

# 嘴唇外圈压到脸皮下面，盖住两个单元各自拟合后露出的细缝（单位：毫米）。
# 外圈沿曲面内、垂直于边界的方向往外扩 LIP_UNDERLAP_MM，再沿曲面法线朝里压
# LIP_UNDERLAP_DEPTH_MM；只处理离脸皮原网格边界 LIP_UNDERLAP_TOL_MM 以内的嘴唇
# 边界顶点（上下唇之间的嘴缝离得远，不动）。设 0 表示不做。
# tol 取 2.0 而不是 0.5：实测嘴唇笼外圈的控制顶点离脸皮原边界 0.14–1.91 mm
# （控制笼在极限曲线内侧，极限曲线本身才贴合），0.5 mm 只选中 40 个外圈顶点里的
# 13 个，剩下的缝盖不住；2.0 mm 选中整圈。嘴缝那一圈最近也有 7.5 mm，不受影响。
LIP_UNDERLAP_MM = float(_os.environ.get("SRU_LIP_UNDERLAP_MM", "1.0"))
LIP_UNDERLAP_DEPTH_MM = float(_os.environ.get("SRU_LIP_UNDERLAP_DEPTH_MM", "0.3"))
LIP_UNDERLAP_TOL_MM = float(_os.environ.get("SRU_LIP_UNDERLAP_TOL_MM", "2.0"))


def _category_weight(category):
    return float(VIS_WEIGHT.get(category, 1.0))


def ruffle_route_allowed(unit_name, comp_index, category):
    """这一片能否走荷叶边路线（带状/环形网格）。

    类别限制：头发、脸部小件（_FACE_QS）不做；另外 QS_KEEP_RUFFLE 里显式列出的片
    不走（立褶领那种「两层折回、褶子幅度大」的片，带状/环形网格会抹平褶子，
    只能交给弦收缩）。``_is_ruffle`` 另外还会看面片本身的褶皱程度。
    """
    if category.startswith("头发") or category in _FACE_QS:
        return False
    return (unit_name, int(comp_index)) not in QS_KEEP_RUFFLE


def quad_minimal(v, t):
    """碎片用一个四边面：取 PCA 平面里最外的 4 个点，按角度排成凸四边形。"""
    v = np.asarray(v, dtype=np.float64)
    c = v.mean(axis=0)
    x = v - c
    w, vec = np.linalg.eigh(x.T @ x / max(len(x), 1))
    e0, e1 = vec[:, -1], vec[:, -2]
    a = x @ e0
    b = x @ e1
    cand = [int(np.argmax(a + b)), int(np.argmax(a - b)),
            int(np.argmin(a + b)), int(np.argmin(a - b))]
    cand = list(dict.fromkeys(cand))
    if len(cand) < 4:
        # 退化：取距离最远的 4 个点
        order = np.argsort(-np.linalg.norm(x, axis=1))
        cand = list(dict.fromkeys([int(i) for i in order[:4]]))
    if len(cand) < 4:
        cand = (cand + cand)[:4]
    pts = v[cand]
    ctr = pts.mean(axis=0)
    rel = pts - ctr
    ang = np.arctan2(rel @ e1, rel @ e0)
    order = np.argsort(ang)
    quad = np.asarray(cand, dtype=np.int64)[order]
    vv = v[quad]
    q = np.array([[0, 1, 2, 3]], dtype=np.int64)
    q = orient_faces(vv, q, v, t)
    vv, _ = closest_points_and_normals(vv, v, t)
    return vv, q


def template_cage(v, t, target, pin=True):
    """纯四边减面 + 投影 + 边界钉住。"""
    v = np.asarray(v, dtype=np.float64)
    t = np.asarray(t, dtype=np.int64)
    if t.shape[0] == 0 or v.shape[0] == 0:
        return np.zeros((0, 3)), np.zeros((0, 4), dtype=np.int64)
    target = max(7, int(target))
    cv, cq = cluster_decimate_components(v, np.zeros((0, 4), dtype=np.int64), t,
                                         target, v, t)
    for _ in range(3):
        if cq.shape[0] == 0 or cv.shape[0] <= 1.25 * target:
            break
        cv, cq = cluster_decimate_components(
            v, np.zeros((0, 4), dtype=np.int64), t,
            max(7, int(cv.shape[0] * target / max(cv.shape[0], 1) * 0.72)), v, t)
    if cq.shape[0] == 0:
        rp, rf = _minimal_triangle(v, t)
        cv, cq = cc_linear_subdivide(rp, np.zeros((0, 4), dtype=np.int64), rf)
    # 投影 + 切向松弛（边界固定由 pin 负责）
    cv, _, _ = project_and_relax(cv, cq, v, t, iterations=4)
    cq = orient_faces(cv, cq, v, t)
    if pin:
        cv, _ = gc.pin_boundary_to_original(cv, cq, v, t)
    return cv, cq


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
