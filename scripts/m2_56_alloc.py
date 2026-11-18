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
    python scripts/m2_56_alloc.py curve --out tmp/m256_curves --shard 0 2

    # 2) 求分配并装配笼目录
    python scripts/m2_56_alloc.py alloc --curves tmp/m256_curves \
        --patches 15903 --name m256_equal --min-ratio face_skin_Head_p0=0.9

    # 3) 单分量标定：逐路线逐档打印距离 / 轮廓 / 合成误差
    python scripts/m2_56_alloc.py probe --unit hair_main_Hair_p0 --comp 0
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from PIL import Image, ImageDraw  # noqa: E402

from sru.asset import blobcage, gridcage as gc, quadsimp, ribbon  # noqa: E402
from sru.asset.parts import build_unit_set, load_model  # noqa: E402

import m2_4b_cage as B  # noqa: E402
import m2_42_rd as RD  # noqa: E402
import m2_52_comp as C  # noqa: E402
import m2_54_alloc as OLD  # noqa: E402
import m2_54_audit as A  # noqa: E402

BUDGET = 5000
CAGE_DIR = REPO / "tmp" / "cage_grid" / str(BUDGET)
BASE_FIT = REPO / "tmp" / "fit" / str(BUDGET)
DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"
MIX_CAGE = REPO / "tmp" / "cage_mix"
MIX_FIT = REPO / "tmp" / "fit_mix"
CACHE = REPO / "tmp" / "m256_cages"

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
        if len(v) > B.FACET_MAX_VERTS:
            return None, f"verts {len(v)} > FACET_MAX_VERTS"
        fac = quadsimp.detect_creases(v, t, angle_deg=B.FACET_ANGLE, min_chain=1)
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
            tv, tq = B.template_cage(v, t, target, pin=True)
        except Exception as exc:
            return None, f"{type(exc).__name__}: {exc}"
        tv = np.asarray(tv, np.float64); tq = np.asarray(tq, np.int64)
        if len(tv) < 4 or len(tq) == 0:
            return None, "template -> empty"
        return (tv, tq, np.zeros((0, 2), np.int64)), ""
    if route == "quad":
        try:
            qv, qq = B.quad_minimal(v, t)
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
    c.add_argument("--out", type=Path, default=REPO / "tmp" / "m256_curves")
    c.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    c.add_argument("--force", action="store_true")
    c.add_argument("--shard", nargs=2, type=int, default=None, metavar=("I", "N"))
    c.add_argument("--include", nargs="*", default=None)
    a = sub.add_parser("alloc")
    a.add_argument("--curves", type=Path, default=REPO / "tmp" / "m256_curves")
    a.add_argument("--patches", type=int, default=None)
    a.add_argument("--name", default=None)
    a.add_argument("--min-ratio", nargs="*", default=None)
    a.add_argument("--out", type=Path, default=REPO / "tmp" / "m256_alloc.json")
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


if __name__ == "__main__":
    raise SystemExit(main())
