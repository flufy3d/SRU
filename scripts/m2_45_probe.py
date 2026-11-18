#!/usr/bin/env python
"""M2.45 第一部分：端到端三维残差探针（金模型渲染 -> 反投影 -> 到原网格的最近点距离）。

两种互相核对的口径：

  A. 逐像素：金模型渲染出的帧（depth / patch_id / u / v / normal）按像素中心
     (px+0.5, py+0.5) 与深度反投影回三维，量到**同一零件、同一连通分量**原三角形的
     最近点距离（法向绝对值 + 有符号）。
  B. 逐顶点：`fill.prepare` 输出的位移后顶点（Q4 像素 + Q16 深度的视图空间整数）
     反变换回世界，量同一个量。B 还能精确拆出「位移前」「理想法向位移后」
     「实际位移后」三个残差，以及位移方向与烘焙解析法线的夹角。

用法：
  python scripts/m2_45_probe.py --parts 脸皮 身体皮肤 头发-主发块 \
      --ratios 1.0 0.5 --modes zero shared_patch shared_unit nodisp --out tmp/rd45/probe
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from sru import fill, golden, normal, quantize  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.quadcheck import _closest_points_multi  # noqa: E402

import m2_5_eval as E  # noqa: E402
import m2_42_rd as RD  # noqa: E402
import m2_43_disp as M43  # noqa: E402

ROOT_ZERO = REPO / "tmp" / "rd"
ROOT_SHARED_PATCH = REPO / "tmp" / "rd44"
ROOT_FIX = REPO / "tmp" / "rd45probe"
ROOT_FINAL = REPO / "tmp" / "rd45"

_MODEL = None
_PART = {}
_PATCHCOMP = {}


def model():
    global _MODEL
    if _MODEL is None:
        _MODEL = RD.load_model(RD.DEFAULT_MODEL)
    return _MODEL


def part(spec):
    if spec not in _PART:
        M43._MODEL = _MODEL
        _PART[spec] = M43.Part(spec)
    return _PART[spec]


def part_key(spec):
    return RD.part_key(spec)


def asset_dir(spec, ratio, mode):
    key = part_key(spec)
    if mode in ("zero", "nodisp"):
        return ROOT_ZERO / key / ratio
    if mode == "shared_patch":
        return ROOT_SHARED_PATCH / key / ratio
    if mode == "final":
        return ROOT_FINAL / key / ratio
    # 修后/重烘的变体：tmp/rd45probe/<variant>/<part>/<ratio>
    return ROOT_FIX / mode / key / ratio


def load_asset(spec, ratio, mode):
    d = asset_dir(spec, ratio, mode)
    p = d / "asset.sru"
    if not p.exists():
        return None, None, None
    a = read_sru(p)
    q = d / "edge_disp.npz"
    if q.exists():
        z = np.load(q)
        a._disp_edge = {k: np.asarray(z[k]) for k in z.files}
    dg = d / "diag.npz"
    diag = dict(np.load(dg)) if dg.exists() else None
    return a, getattr(a, "_disp_edge", None), diag


def front_cam(spec):
    views = json.loads((ROOT_ZERO / part_key(spec) / "views.json").read_text(encoding="utf-8"))
    return RD.view_camera(views[0])


def patch_comp(spec, asset):
    key = spec
    if key not in _PATCHCOMP:
        _PATCHCOMP[key] = {}
    P = int(asset.num_patches)
    if P not in _PATCHCOMP[key]:
        _, comp = M43.patch_comp(part(spec), asset)
        _PATCHCOMP[key][P] = comp
    return _PATCHCOMP[key][P]


# ------------------------------------------------------------------ 最近点

def nearest_comp(pt_part, comp, pts, k=16, chunk=40000):
    """到该分量的原三角形的最近点（返回 距离 (N,)、最近点 (N,3)、三角形号 (N,)）。"""
    key = ("cp", int(comp))
    cache = pt_part._trees
    if key not in cache:
        tri_idx = pt_part.comp_tris[int(comp)]
        tris = pt_part.ov[pt_part.ot[tri_idx]]
        cache[key] = (cKDTree(tris.mean(axis=1)), tris, tri_idx)
    tree, tris, tri_idx = cache[key]
    N = pts.shape[0]
    d_out = np.zeros(N)
    p_out = np.zeros((N, 3))
    t_out = np.zeros(N, dtype=np.int64)
    kk = int(min(k, tris.shape[0]))
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        p = np.asarray(pts[s:e], dtype=np.float64)
        dd, ii = tree.query(p, k=kk)
        if ii.ndim == 1:
            ii = ii[:, None]
        best = np.full(p.shape[0], np.inf)
        bestp = np.zeros((p.shape[0], 3))
        bestt = np.zeros(p.shape[0], dtype=np.int64)
        for j in range(ii.shape[1]):
            col = ii[:, j]
            cp, dj = _closest_points_multi(p, tris[col, 0], tris[col, 1], tris[col, 2])
            take = dj < best
            best[take] = dj[take]
            bestp[take] = cp[take]
            bestt[take] = tri_idx[col[take]]
        d_out[s:e] = best
        p_out[s:e] = bestp
        t_out[s:e] = bestt
    return d_out, p_out, t_out


def tri_normal(pt_part, tri_idx):
    t = pt_part.ov[pt_part.ot[np.asarray(tri_idx, np.int64)]]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)


# ------------------------------------------------------------------ 解析法线

def bern(u):
    v = 1.0 - u
    return np.stack([v ** 3, 3 * u * v * v, 3 * u * u * v, u ** 3], axis=-1)


def bern_d(u):
    v = 1.0 - u
    return np.stack([-3 * v * v, 3 * v * v - 6 * u * v, 6 * u * v - 3 * u * u, 3 * u * u],
                    axis=-1)


def golden_SN(C, u, v):
    """金模型的 (u,v) 约定：u 沿控制点第一个下标（dice 的 dim0），v 沿第二个。

    返回曲面点 S 与 `normal.normal_from_tangents(du,dv)` 同序的解析法线
    （du 沿 dim0、dv 沿 dim1）；注意这与 `bake.patch_grid` 的 C[dim0=v] 约定相反，
    所以烘焙的解析法线是这里的相反数（诊断里两边都报）。
    """
    Bu, Bdu = bern(u), bern_d(u)
    Bv, Bdv = bern(v), bern_d(v)
    S = np.einsum("ni,ijc,nj->nc", Bu, C, Bv)
    du = np.einsum("ni,ijc,nj->nc", Bdu, C, Bv)
    dv = np.einsum("ni,ijc,nj->nc", Bu, C, Bdv)
    n = np.cross(du, dv)
    return S, n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)


def analytic_normal(C, u, v):
    """烘焙用的解析法线（bake.patch_grid 约定 C[dim0=v, dim1=u]，n = cross(du,dv)）。"""
    Bu, Bdu = bern(u), bern_d(u)
    Bv, Bdv = bern(v), bern_d(v)
    du = np.einsum("ni,ijc,nj->nc", Bv, C, Bdu)
    dv = np.einsum("ni,ijc,nj->nc", Bdv, C, Bu)
    n = np.cross(du, dv)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)


# ------------------------------------------------------------------ 渲染 + 反投影

def render(asset, cam, disp=True, use_edge=None):
    dm, cm, am = E.dense_maps(asset)
    de = getattr(asset, "_disp_edge", None) if (use_edge is None or use_edge) else None
    fr = golden.render_stencil(
        np.asarray(asset.control_points, dtype=np.int64),
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights, quantize.quantize_camera(cam, rate=1.0),
        stencil_frac_bits=int(asset.stencil_frac_bits),
        double_sided=np.asarray(asset.patch_double_sided),
        flip=np.asarray(asset.patch_flip), visibility="microquad",
        disp_map=(dm if disp else None),
        disp_step_q16=(np.asarray(asset.bake_disp_step_q16, np.int64) if disp else None),
        alpha_map=am, alpha_threshold=128, normal_after_disp="keep",
        disp_edge=(de if disp else None))
    return fr


def unproject(px, py, depth_q16, cam):
    """像素中心 (px+0.5, py+0.5) + Q16 深度 -> 世界坐标 (N,3)。"""
    W, H = float(cam.width), float(cam.height)
    d = np.asarray(depth_q16, np.float64) / 65536.0
    xv = (px.astype(np.float64) + 0.5 - W / 2.0) * d / float(cam.focal)
    yv = -(py.astype(np.float64) + 0.5 - H / 2.0) * d / float(cam.focal)
    zv = -d
    view = np.asarray(cam.view, np.float64)
    R = view[:3, :3]
    t = view[:3, 3]
    return (np.stack([xv, yv, zv], axis=1) - t) @ R


def view_rot(cam):
    return np.asarray(cam.view, np.float64)[:3, :3]


# ------------------------------------------------------------------ 统计

def stats_mm(x):
    x = np.asarray(x, np.float64)
    if x.size == 0:
        return {}
    return {"n": int(x.size), "p50": float(np.percentile(x, 50)),
            "p95": float(np.percentile(x, 95)), "p99": float(np.percentile(x, 99)),
            "max": float(np.max(x)), "mean": float(np.mean(x))}


def group_stats(values, residual, before=None, groups=None, max_groups=None):
    """按分组属性给 点数 / 残差中位 / 95 分位 / 「比位移前更差」的比例。"""
    out = {}
    values = np.asarray(values)
    residual = np.asarray(residual, np.float64)
    for g in np.unique(values):
        m = values == g
        r = residual[m]
        rec = {"n": int(m.sum()), "p50": float(np.percentile(r, 50)) if r.size else 0.0,
               "p95": float(np.percentile(r, 95)) if r.size else 0.0}
        if before is not None:
            b = np.asarray(before, np.float64)[m]
            rec["worse_frac"] = float(np.mean(residual[m] > b + 1e-6)) if r.size else 0.0
        out[str(int(g))] = rec
    return out


# ------------------------------------------------------------------ 主分析

def probe(spec, ratio, mode, want_pixels=True):
    a, de, diag = load_asset(spec, ratio, mode)
    if a is None:
        return {"error": "no asset"}
    cam = front_cam(spec)
    pt = part(spec)
    P = int(a.num_patches)
    comp_of_patch = patch_comp(spec, a)
    # M2.58：按位移等级分组（这个探针只讲位移残差；旧资产两张表相同）
    from sru.asset.render import patch_levels
    levels = patch_levels(a)[1].reshape(-1)
    flip = np.asarray(a.patch_flip, np.int64).reshape(-1)
    ds = np.asarray(a.patch_double_sided, np.int64).reshape(-1)
    step_mm = np.asarray(a.bake_disp_step_q16, np.float64).reshape(-1) / 65536.0 * 1000.0
    out = {"part": spec, "ratio": ratio, "mode": mode, "patches": P,
           "camera": {"w": int(cam.width), "h": int(cam.height),
                      "fov": float(cam.fov_y_deg)}}

    # ---------------- A. 逐像素 ----------------
    fr = render(a, cam, disp=(mode != "nodisp"))
    depth = np.asarray(fr.depth, np.int64)
    mask = depth != -1
    py, px = np.nonzero(mask)
    pid = np.asarray(fr.patch_id, np.int64)[py, px]
    good = (pid >= 0) & (pid < P)
    py, px, pid = py[good], px[good], pid[good]
    dep = depth[py, px]
    pts = unproject(px, py, dep, cam)
    comps = comp_of_patch[pid]
    res_after = np.zeros(pts.shape[0])
    signed = np.zeros(pts.shape[0])
    for c in np.unique(comps):
        m = comps == c
        d, cp, tt = nearest_comp(pt, c, pts[m])
        n = tri_normal(pt, tt)
        res_after[m] = d
        signed[m] = np.einsum("nc,nc->n", pts[m] - cp, n)
    res_after *= 1000.0
    signed *= 1000.0
    uv = np.stack([np.asarray(fr.u, np.int64)[py, px],
                   np.asarray(fr.v, np.int64)[py, px]], axis=1)
    # 金模型法线（视图空间，Q1.14）与解析法线的夹角
    nq = np.stack([np.asarray(fr.normal, np.int64)[py, px, k] for k in range(3)], 1)
    nqf = nq.astype(np.float64) / 16384.0
    nqf /= np.maximum(np.linalg.norm(nqf, axis=1, keepdims=True), 1e-12)
    out["pixels"] = {"covered": int(mask.sum()), "probed": int(pts.shape[0]),
                     "res_abs_mm": stats_mm(res_after),
                     "res_signed_mm": {"p50": float(np.percentile(signed, 50)),
                                       "p5": float(np.percentile(signed, 5)),
                                       "p95": float(np.percentile(signed, 95)),
                                       "frac_negative": float(np.mean(signed < 0))}}
    uu = uv[:, 0] / 65536.0
    vv = uv[:, 1] / 65536.0
    onb = ((uv[:, 0] <= 0) | (uv[:, 0] >= 65535) | (uv[:, 1] <= 0) | (uv[:, 1] >= 65535))
    corner = (((uv[:, 0] <= 0) | (uv[:, 0] >= 65535)) &
              ((uv[:, 1] <= 0) | (uv[:, 1] >= 65535)))
    pos_type = np.where(corner, 2, np.where(onb, 1, 0))
    C = M43.patch_C(a)
    an = np.zeros_like(nqf)
    for p in np.unique(pid):
        m = pid == p
        nw = analytic_normal(C[p], uu[m], vv[m])
        an[m] = nw @ view_rot(cam).T
    cosang = np.clip(np.einsum("nc,nc->n", nqf, an), -1.0, 1.0)
    ang = np.degrees(np.arccos(cosang))
    out["normal_opposite_frac"] = float(np.mean(cosang < 0))
    ang = np.where(cosang < 0, 180.0 - ang, ang)   # 只取方向偏差的大小
    out["normal_angle_deg"] = stats_mm(ang)
    # 按属性分组
    out["by_level"] = group_stats(levels[pid], res_after)
    out["by_flip"] = group_stats(flip[pid], res_after)
    out["by_double_sided"] = group_stats(ds[pid], res_after)
    out["by_pos_type"] = group_stats(pos_type, res_after)
    bins = [0.0, 0.5, 1.0, 2.0, 5.0, 90.0]
    lab = np.digitize(ang, bins) - 1
    out["by_normal_angle_deg"] = {
        f"{bins[i]:g}-{bins[i + 1]:g}": {"n": int((lab == i).sum()),
                                       "p50": float(np.percentile(res_after[lab == i], 50))
                                       if (lab == i).any() else 0.0,
                                       "p95": float(np.percentile(res_after[lab == i], 95))
                                       if (lab == i).any() else 0.0}
        for i in range(len(bins) - 1)}
    out["angle_x_disp_mm"] = stats_mm(np.abs(np.sin(np.radians(ang))))
    np.savez(REPO / "tmp" / "rd45probe" / f"pix_{part_key(spec)}_{ratio}_{mode}.npz",
             res_mm=res_after.astype(np.float32), signed=signed.astype(np.float32),
             pid=pid.astype(np.int32), ang=ang.astype(np.float32),
             u=uv[:, 0].astype(np.int32), v=uv[:, 1].astype(np.int32),
             depth=dep.astype(np.int64), px=px.astype(np.int32), py=py.astype(np.int32))

    # ---------------- B. 逐顶点 ----------------
    Cq = M43.patch_C(a)
    ti, tw, _ = golden.build_stencil_terms(
        a.patch_neighbors, a.patch_row_template, a.patch_row_local, a.stencil_weights)
    Cb = golden.apply_stencils(np.asarray(a.control_points, dtype=np.int64), ti, tw,
                               frac_bits=int(a.stencil_frac_bits))
    camq = quantize.quantize_camera(cam, rate=1.0)
    prep = fill.prepare(
        Cb.reshape(-1, 3), np.arange(P * 16, dtype=np.int64).reshape(P, 4, 4), "bezier",
        camq, fill.density_from_g(4 * 16, 0),
        disp_map=(E.dense_maps(a)[0] if mode != "nodisp" else None),
        disp_step_q16=(np.asarray(a.bake_disp_step_q16, np.int64) if mode != "nodisp"
                      else None),
        disp_edge=(de if mode != "nodisp" else None))
    vx = prep.vx.astype(np.float64) / 16.0     # Q4 像素
    vy = prep.vy.astype(np.float64) / 16.0
    vd = prep.vd.astype(np.float64) / 65536.0
    vpatch = prep.vpatch
    okv = prep.vvalid & (vpatch >= 0) & (vpatch < P)
    sel = np.nonzero(okv)[0]
    xv = (vx[sel] - cam.width / 2.0) * vd[sel] / float(cam.focal)
    yv = -(vy[sel] - cam.height / 2.0) * vd[sel] / float(cam.focal)
    zv = -vd[sel]
    R = view_rot(cam)
    tvec = np.asarray(cam.view, np.float64)[:3, 3]
    Pw = (np.stack([xv, yv, zv], 1) - tvec) @ R
    nq = np.stack([prep.vnx[sel], prep.vny[sel], prep.vnz[sel]], 1).astype(np.float64) / 16384.0
    nq /= np.maximum(np.linalg.norm(nq, axis=1, keepdims=True), 1e-12)
    pv = vpatch[sel]
    uu = prep.vu[sel] / 65536.0
    vv2 = prep.vv[sel] / 65536.0
    # 位移前的解析曲面点（世界）与解析法线（世界）——不依赖位移标量，避免复刻取样
    an_w = np.zeros_like(Pw)          # 金模型约定下的解析法线（世界）
    an_bake = np.zeros_like(Pw)       # 烘焙约定下的解析法线（世界，= -an_w）
    S_all = np.zeros_like(Pw)
    for p in np.unique(pv):
        m = pv == p
        S, n = golden_SN(Cq[p], uu[m], vv2[m])
        S_all[m] = S
        an_w[m] = n
    P0 = S_all
    an_bake = -an_w
    # 位移前 / 理想法向位移后 / 实际位移后
    comps_v = comp_of_patch[pv]
    r_after = np.zeros(sel.size)
    r_before = np.zeros(sel.size)
    r_ideal = np.zeros(sel.size)
    r_ideal_bake = np.zeros(sel.size)
    t_proj = np.zeros(sel.size)
    for c in np.unique(comps_v):
        m = comps_v == c
        d1, q1, _t1 = nearest_comp(pt, c, Pw[m])
        d0, q0, _t0 = nearest_comp(pt, c, P0[m])
        tproj = np.einsum("nc,nc->n", q0 - P0[m], an_w[m])
        q1i = P0[m] + tproj[:, None] * an_w[m]
        d2, _q2, _t2 = nearest_comp(pt, c, q1i)
        q1b = P0[m] - tproj[:, None] * an_w[m]
        d3, _q3, _t3 = nearest_comp(pt, c, q1b)
        r_after[m] = d1
        r_before[m] = d0
        r_ideal[m] = d2
        r_ideal_bake[m] = d3
        t_proj[m] = tproj
    r_after *= 1000.0; r_before *= 1000.0; r_ideal *= 1000.0; r_ideal_bake *= 1000.0
    # 实际位移标量 = 渲染顶点相对解析曲面点在*金模型法线*上的投影
    d_mm = np.einsum("nc,nc->n", Pw - P0, nq @ R) * 1000.0
    onb = ((prep.vu[sel] <= 0) | (prep.vu[sel] >= 65535) |
           (prep.vv[sel] <= 0) | (prep.vv[sel] >= 65535))
    corner = (((prep.vu[sel] <= 0) | (prep.vu[sel] >= 65535)) &
              ((prep.vv[sel] <= 0) | (prep.vv[sel] >= 65535)))
    pos_type = np.where(corner, 2, np.where(onb, 1, 0))
    cosang = np.clip(np.einsum("nc,nc->n", nq, an_w @ R.T), -1.0, 1.0)
    ang = np.degrees(np.arccos(cosang))
    ang = np.where(cosang < 0, 180.0 - ang, ang)
    out["vertices"] = {
        "n": int(sel.size),
        "normal_opposite_frac": float(np.mean(cosang < 0)),
        "res_after_mm": stats_mm(r_after),
        "res_before_mm": stats_mm(r_before),
        "res_ideal_mm": stats_mm(r_ideal),
        "res_ideal_opposite_mm": stats_mm(r_ideal_bake),
        "abs_d_mm": stats_mm(np.abs(d_mm)),
        "worse_frac": float(np.mean(r_after > r_before + 1e-6)),
        "better_frac": float(np.mean(r_after < r_before - 1e-6)),
        "normal_angle_deg": stats_mm(ang),
        "dir_err_mm": stats_mm(np.abs(d_mm) * np.sin(np.radians(ang))),
        "t_proj_mm": stats_mm(np.abs(t_proj * 1000.0 - d_mm)),
        "by_level": group_stats(levels[pv], r_after, r_before),
        "by_level_before": group_stats(levels[pv], r_before),
        "by_flip": group_stats(flip[pv], r_after, r_before),
        "by_double_sided": group_stats(ds[pv], r_after, r_before),
        "by_pos_type": group_stats(pos_type, r_after, r_before),
        "by_pos_type_before": group_stats(pos_type, r_before),
        "step_mm": stats_mm(step_mm[pv]),
    }
    dm, _cm2, _am2 = E.dense_maps(a)
    if mode != "nodisp":
        code = fill._sample_attr_q16(dm, pv, prep.vu[sel], prep.vv[sel])
        step = np.asarray(a.bake_disp_step_q16, np.int64).reshape(-1)[pv]
        dmap = (code - 128).astype(np.float64) * step / 65536.0 * 1000.0
        inner = (pos_type == 0) & (np.abs(dmap) > 0.05) & (np.abs(d_mm) > 0.05)
        out["vertices"]["map_available"] = True
        out["vertices"]["sign_opposite_frac"] = float(np.mean(d_mm[inner] * dmap[inner] < 0))             if bool(inner.any()) else 0.0
        out["vertices"]["dmap_vs_render_mm"] = stats_mm(np.abs(dmap[inner] - d_mm[inner]))             if bool(inner.any()) else {}
    if diag is not None and "ray_cls" in diag:
        rc = np.asarray(diag["ray_cls"], np.int64)
        d16 = np.asarray(diag["ray_d16"], np.float64)
        cap = np.asarray(diag["patch_cap_mm"], np.float64).reshape(-1) \
            if "patch_cap_mm" in diag else None
        iu16 = np.clip(np.rint(uu * 15.0).astype(np.int64), 0, 15)
        iv16 = np.clip(np.rint(vv2 * 15.0).astype(np.int64), 0, 15)
        cls_v = rc[pv, iv16, iu16]
        out["vertices"]["by_ray_class"] = group_stats(cls_v, r_after, r_before)
        out["vertices"]["ray_class_frac"] = {
            str(c): float(np.mean(cls_v == c)) for c in (0, 1, 2, 3)}
        # 命中点与最近点是否一致：|d16| vs |t_proj|
        d16v = (d16[pv, iv16, iu16] - 128) * 0 + 0  # 占位（d16 本身就是米）
        d16v = np.abs(d16[pv, iv16, iu16]) * 1000.0
        far = d16v > (np.abs(t_proj) * 1000.0) * 1.5 + 0.5
        out["vertices"]["hit_far_frac"] = float(np.mean(far))
        out["vertices"]["hit_far_res_mm"] = stats_mm(r_after[far])
        out["vertices"]["hit_near_res_mm"] = stats_mm(r_after[~far])
        if cap is not None:
            at_cap = d16v >= 0.98 * cap[pv]
            out["vertices"]["at_cap_frac"] = float(np.mean(at_cap))
            out["vertices"]["at_cap_res_mm"] = stats_mm(r_after[at_cap])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="M2.45 三维残差探针")
    ap.add_argument("--parts", nargs="+", required=True)
    ap.add_argument("--ratios", nargs="+", default=["1.0", "0.5"])
    ap.add_argument("--modes", nargs="+",
                    default=["zero", "shared_patch", "nodisp"])
    ap.add_argument("--out", type=Path, default=REPO / "tmp" / "rd45" / "probe")
    ap.add_argument("--tag", default="probe")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    (REPO / "tmp" / "rd45probe").mkdir(parents=True, exist_ok=True)
    res = {}
    for spec in a.parts:
        for ratio in a.ratios:
            for mode in a.modes:
                key = f"{spec}/{ratio}/{mode}"
                try:
                    r = probe(spec, ratio, mode)
                except Exception as exc:  # noqa: BLE001
                    import traceback
                    traceback.print_exc()
                    r = {"error": f"{type(exc).__name__}: {exc}"}
                res[key] = r
                if "error" not in r:
                    va = r["vertices"]
                    pa = r["pixels"]
                    print(f"{key}: 像素 {pa['covered']} 残差 p50/p95 "
                          f"{pa['res_abs_mm']['p50']:.3f}/{pa['res_abs_mm']['p95']:.2f} mm；"
                          f"顶点 前 {va['res_before_mm']['p50']:.3f}/"
                          f"{va['res_before_mm']['p95']:.2f} → 后 "
                          f"{va['res_after_mm']['p50']:.3f}/{va['res_after_mm']['p95']:.2f}"
                          f"（理想 {va['res_ideal_mm']['p50']:.3f}/"
                          f"{va['res_ideal_mm']['p95']:.2f}），|d| "
                          f"{va['abs_d_mm']['p50']:.3f}/{va['abs_d_mm']['p95']:.2f}，"
                          f"更差 {va['worse_frac'] * 100:.1f}%，夹角 "
                          f"{va['normal_angle_deg']['p50']:.2f}/{va['normal_angle_deg']['p95']:.2f}°，"
                          f"方向误差 {va['dir_err_mm']['p95']:.2f} mm", flush=True)
                else:
                    print(f"{key}: {r['error']}", flush=True)
    (a.out / f"{a.tag}.json").write_text(
        json.dumps(RD.jsonable(res), indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
