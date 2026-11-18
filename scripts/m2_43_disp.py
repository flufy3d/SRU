#!/usr/bin/env python
"""M2.43 位移贴图诊断 / 离线对照 / 上限与新烘焙规则实验。

三件事：
  1. `diag`   在面片曲面上密采样，量无上限法向距离与最近点距离，按「到面片边界
              的距离」分箱；并模拟 ①无位移 ②现状 ③理想片内(边界 0) ④理想(边界不 0)
              ⑤④加上限 各方案的残差。
  2. `render` 把 ①②③④ 的位移烘进一份 16×16 的细网格，用离线精确覆盖光栅画
              7 个视角，与 M2.42 的参考图比 IoU / 深度；同时用同一份数据走金模型
              （asset.sru + dense_maps）做交叉校验。
  3. `ablate` 逐项只放开一个烘焙因子（上限 / nohit / 等级 / 8 位量化）重烘，
              把 ②→③ 的差距拆到具体因子上。

所有几何量都是浮点离线工具；渲染通路仍用 `sru.golden`，本文件不改金模型。
输出一律在 tmp/rd43/ 下，不覆盖 tmp/rd/。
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

from scipy.spatial import cKDTree  # noqa: E402

from sru import golden, quantize, xp  # noqa: E402
from sru.asset import bake as bk  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.parts import build_unit_set, load_model  # noqa: E402
from sru.asset.purequad import closest_points_and_normals  # noqa: E402
from sru.asset.stencil import WEIGHT_FRAC_BITS  # noqa: E402

import m2_5_eval as E  # noqa: E402
import m2_42_rd as R  # noqa: E402

DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"
RD = REPO / "tmp" / "rd"
OUT = REPO / "tmp" / "rd43"
CAP_PROBE_MM = 40.0      # 诊断用的「无上限」射线搜索半径（够到 40 mm 的误差）
N_GRID = 16              # 诊断采样：每片 16×16
N_RENDER = 48            # 离线渲染的细网格（位移场按 16 格双线性放大到该密度）

PARTS = ["身体皮肤", "头发-主发块", "脸皮", "衣服-上身"]
RATIOS = [1.0, 0.5, 0.35]

_MODEL = None
_UNITS = None


def model():
    global _MODEL
    if _MODEL is None:
        _MODEL = load_model(DEFAULT_MODEL)
    return _MODEL


def all_units():
    global _UNITS
    if _UNITS is None:
        _UNITS = list(build_unit_set(model()).units)
    return _UNITS


def jsonable(o):
    return R.jsonable(o)


def part_dir(spec, ratio):
    return RD / R.part_key(spec) / R.ratio_label(ratio)


def load_asset(spec, ratio):
    p = part_dir(spec, ratio) / "asset.sru"
    if not p.exists():
        # 脸皮 0.35 档在 M2.42 里已经抽到地板，笼与 0.5 逐位相同（目录没有单独写）
        for alt in (0.5, 0.7):
            q = part_dir(spec, alt) / "asset.sru"
            if q.exists():
                print(f"    !! {spec} {ratio:g} 没有单独资产，用 {alt:g} 档（笼同）")
                return read_sru(q)
        return None
    return read_sru(p)


# ------------------------------------------------------------------ 面片控制点


def patch_C(asset):
    """asset 的 control_points（笼顶点）+ 模板 -> 每片 16 个 Bézier 控制点 (P,4,4,3)。"""
    P = int(asset.num_patches)
    V = np.asarray(asset.control_points, np.float64) / float(1 << int(asset.ctrl_frac_bits))
    one = float(1 << WEIGHT_FRAC_BITS)
    K = 1
    loc = asset.patch_row_local
    for rows in loc:
        for a in rows:
            K = max(K, len(a))
    idx = np.zeros((P, 16, K), np.int64)
    w = np.zeros((P, 16, K), np.float64)
    for p in range(P):
        neigh = np.asarray(asset.patch_neighbors[p], np.int64)
        for k in range(16):
            l = np.asarray(loc[p][k], np.int64)
            ww = np.asarray(asset.stencil_weights[int(asset.patch_row_template[p, k])],
                            np.float64) / one
            n = min(len(l), len(ww))
            idx[p, k, :n] = neigh[l[:n]]
            w[p, k, :n] = ww[:n]
    C = (V[idx] * w[..., None]).sum(axis=2)
    return C.reshape(P, 4, 4, 3)


def patch_corners(C):
    """每片四个角（参数域 (0,0),(0,1),(1,0),(1,1) 的曲面点）。"""
    return np.stack([C[:, 0, 0], C[:, 0, 3], C[:, 3, 0], C[:, 3, 3]], axis=1)


def patch_field(C, n=N_GRID):
    """(S, nrm)：每片 n×n 个曲面点与单位法线，形状 (P,n,n,3)。"""
    P = C.shape[0]
    S = np.zeros((P, n, n, 3))
    nrm = np.zeros((P, n, n, 3))
    for p in range(P):
        s, du, dv = bk.patch_grid(C[p], n)
        S[p] = s
        nrm[p] = bk._unit_normals(du, dv)
    return S, nrm


# ------------------------------------------------------------------ 零件几何


class Part:
    """一个零件的原网格（顶点 / 三角形 / 分量）与它的每个分量的 KD 树。"""

    def __init__(self, spec):
        self.spec = spec
        us = [u for u in all_units() if u.category == spec]
        if not us:
            raise SystemExit(f"没有类别 {spec!r}")
        self.units = us
        self.ov, self.ot, self.vc, self.tc = R.concat_unit_orig(us)
        self.comp_tris = {}
        for c in np.unique(self.tc):
            tri = np.nonzero(self.tc == c)[0]
            self.comp_tris[int(c)] = tri
        self._trees = {}
        # 原顶点 KD 树：笼顶点 -> 最近原顶点 -> 分量
        self._vtree = cKDTree(self.ov)

    def tree(self, comp):
        if comp not in self._trees:
            tri = self.comp_tris[comp]
            self._trees[comp] = cKDTree(self.ov[self.ot[tri]].mean(axis=1))
        return self._trees[comp]

    def tris(self, comp):
        return self.ov[self.ot[self.comp_tris[comp]]]

    def vertex_comp(self, points):
        _d, j = self._vtree.query(np.asarray(points, np.float64), k=1)
        return self.vc[j]

    def uvtex(self, units=None):
        units = self.units if units is None else units
        return E._unit_uv_and_tex(units, model())


def patch_comp(part, asset):
    """每片的分量：该片邻域笼顶点最近原顶点分量的众数。"""
    C = patch_C(asset)
    corners = patch_corners(C).reshape(-1, 3)
    cc = part.vertex_comp(corners).reshape(-1, 4)
    out = np.zeros(asset.num_patches, np.int64)
    for p in range(cc.shape[0]):
        vals, cnt = np.unique(cc[p], return_counts=True)
        out[p] = int(vals[np.argmax(cnt)])
    return C, out


# ------------------------------------------------------------------ 射线距离


def _ray_disp(pts, dirs, tris, tree, cap_mm):
    """沿 ±dirs 找最近的原始面（|cos|>0.5），半径 cap_mm。返回 (t (m, 0=nohit), hit)。"""
    cap = float(cap_mm) * 1e-3
    K = pts.shape[0]
    t_out = np.zeros(K)
    hit_out = np.zeros(K, bool)
    if tris.shape[0] == 0:
        return t_out, hit_out
    cmin = pts.min(axis=0)
    cmax = pts.max(axis=0)
    center = 0.5 * (cmin + cmax)
    radius = float(np.linalg.norm(cmax - cmin)) * 0.5 + cap
    idx = np.asarray(tree.query_ball_point(center, radius), np.int64)
    if idx.size == 0:
        idx = np.arange(tris.shape[0], np.int64)
    sub = tris[idx]
    fn = np.cross(sub[:, 1] - sub[:, 0], sub[:, 2] - sub[:, 0])
    fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-30)
    best = np.full(K, np.inf)
    best_t = np.zeros(K)
    chunk = max(1, int(1_500_000 // max(sub.shape[0], 1)))
    for s in range(0, K, chunk):
        e = min(s + chunk, K)
        o = pts[s:e]
        d = dirs[s:e]
        t1, _b1, h1 = bk.ray_triangles(o, d, sub)
        t2, _b2, h2 = bk.ray_triangles(o, -d, sub)
        align = np.abs(np.einsum("rc,tc->rt", d, fn))
        t1 = np.where(h1 & (t1 >= -1e-6) & (t1 <= cap) & (align > 0.5), t1, np.inf)
        t2 = np.where(h2 & (t2 >= -1e-6) & (t2 <= cap) & (align > 0.5), -t2, np.inf)
        both = np.concatenate([t1, t2], axis=1)
        pick = np.argmin(np.abs(both), axis=1)
        tt = both[np.arange(both.shape[0]), pick]
        best[s:e] = np.abs(tt)
        best_t[s:e] = np.where(np.isfinite(tt), tt, 0.0)
    hit = np.isfinite(best)
    return np.where(hit, best_t, 0.0), hit


def _closest_cached(part, comp, pts, k=16, chunk=60000):
    """点到该分量原三角形的最近点距离，KD 树按分量缓存（每个零件只建一次）。"""
    from sru.asset.quadcheck import _closest_points_multi
    key = ("near", comp)
    if key not in part._trees:
        tri = part.ov[part.ot[part.comp_tris[comp]]]
        part._trees[key] = (cKDTree(tri.mean(axis=1)), tri[:, 0], tri[:, 1], tri[:, 2])
    tree, a, b, c = part._trees[key]
    out = np.zeros(pts.shape[0])
    for s0 in range(0, pts.shape[0], chunk):
        e0 = min(s0 + chunk, pts.shape[0])
        p = np.asarray(pts[s0:e0], np.float64)
        dd, ii = tree.query(p, k=min(k, a.shape[0]))
        if ii.ndim == 1:
            ii = ii[:, None]
        best = np.full(p.shape[0], np.inf)
        for j in range(ii.shape[1]):
            col = ii[:, j]
            cp, dj = _closest_points_multi(p, a[col], b[col], c[col])
            take = dj < best
            best[take] = dj[take]
            _ = cp
        out[s0:e0] = best
    return out


def nearest_residual(part, comp, pts, k=16):
    return _closest_cached(part, comp, pts, k=k)


# ------------------------------------------------------------------ ② 现状：读贴图


def disp_from_maps(asset, grids, ratio):
    """按金模型的双线性取样 + 8 位量化还原每片的位移场（米）。

    grids 是 (P,n,n,2) 的参数 (u,v)；返回 { 'vu': (P,n,n), 'uv': (P,n,n) } 两种下标
    解释，用它们与原始位移场的相关度判定哪一种才是金模型的约定。
    """
    dm, _cm, _am = E.dense_maps(asset)
    S = dm.shape[1]
    P = dm.shape[0]
    step = np.asarray(asset.bake_disp_step_q16, np.int64).reshape(-1)
    out = {}
    for order in ("vu", "uv"):
        d = np.zeros(grids.shape[:3])
        for p in range(P):
            g = grids[p]
            u = np.rint(g[..., 0] * 65536.0).astype(np.int64)
            v = np.rint(g[..., 1] * 65536.0).astype(np.int64)
            u = np.clip(u, 0, 65535)
            v = np.clip(v, 0, 65535)
            pu = u * (S - 1)
            pv = v * (S - 1)
            iu0 = np.minimum(pu >> 16, S - 1)
            iv0 = np.minimum(pv >> 16, S - 1)
            fu = pu & 65535
            fv = pv & 65535
            iu1 = np.minimum(iu0 + 1, S - 1)
            iv1 = np.minimum(iv0 + 1, S - 1)
            m = dm[p]
            if order == "vu":
                a00 = m[iv0, iu0]; a10 = m[iv0, iu1]
                a01 = m[iv1, iu0]; a11 = m[iv1, iu1]
            else:
                a00 = m[iu0, iv0]; a10 = m[iu0, iv1]
                a01 = m[iu1, iv0]; a11 = m[iu1, iv1]
            a = ((a00 * (65536 - fu) + a10 * fu) >> 16)
            b = ((a01 * (65536 - fu) + a11 * fu) >> 16)
            q = ((a * (65536 - fv) + b * fv) >> 16)
            edge = (u <= 0) | (u >= 65535) | (v <= 0) | (v >= 65535)
            q = np.where(edge, 128, q)
            d[p] = (q - 128).astype(np.float64) * float(step[p]) / 65536.0
        out[order] = d
    return out


# ------------------------------------------------------------------ Coons


def coons_zero(d):
    return bk._coons_subtract(np.asarray(d, np.float64))[0]


def apply_scheme(S, nrm, d):
    return S + d[..., None] * nrm


def stats_mm(x, q=(50, 95)):
    x = np.asarray(x, np.float64)
    if x.size == 0:
        return {}
    return {"p50": float(np.percentile(x, q[0]) * 1000.0),
            "p95": float(np.percentile(x, q[1]) * 1000.0),
            "max": float(np.max(x) * 1000.0),
            "n": int(x.size)}


def boundary_bin(uv, n):
    """按到四条边的距离分箱：0=边上, 1=<=1/8, 2=<=1/4, 3=片内。"""
    u = uv[..., 0]
    v = uv[..., 1]
    t = np.minimum(np.minimum(u, 1.0 - u), np.minimum(v, 1.0 - v))
    out = np.full(t.shape, 3, np.int64)
    out[t <= 1e-9] = 0
    out[(t > 1e-9) & (t <= 0.125 + 1e-9)] = 1
    out[(t > 0.125 + 1e-9) & (t <= 0.25 + 1e-9)] = 2
    return out


def grid_uv(n):
    t = np.linspace(0.0, 1.0, n)
    U, V = np.meshgrid(t, t)
    uv = np.stack([U, V], axis=-1)     # (n,n,2)：U 沿最后一维
    return uv


# ------------------------------------------------------------------ 主分析


def _cache_path(spec, ratio, n):
    return OUT / "diag" / R.part_key(spec) / f"{R.ratio_label(ratio)}_n{int(n)}.npz"


def _save_cache(spec, ratio, n, out, info):
    p = _cache_path(spec, ratio, n)
    p.parent.mkdir(parents=True, exist_ok=True)
    keep = np.asarray(info["keep"], np.int64)
    np.savez_compressed(p, S=info["S"], nrm=info["nrm"], keep=keep,
                        uv=info["uv"], pcomp=info["pcomp"],
                        t_raw=info["t_raw"], hit=info["hit"], r0=info["r0"],
                        torso=np.array([-1 if info["torso"] is None else info["torso"]]),
                        **{f"d_{k}": v for k, v in info["d"].items()})


def _load_cache(spec, ratio, n, asset, part):
    p = _cache_path(spec, ratio, n)
    if not p.exists():
        return None
    z = np.load(p)
    C, pcomp = patch_comp(part, asset)
    torso = int(z["torso"][0])
    keep = np.asarray(z["keep"], np.int64)
    d = {k[2:]: np.asarray(z[k]) for k in z.files if k.startswith("d_")}
    info = dict(asset=asset, C=C, pcomp=pcomp, keep=keep, S=z["S"], nrm=z["nrm"],
                uv=z["uv"], d=d, t_raw=z["t_raw"], hit=z["hit"], r0=z["r0"],
                part=part, torso=(None if torso < 0 else torso), maps=None)
    return info


def analyze(spec, ratio, n=N_GRID, render=False):
    t0 = time.time()
    asset = load_asset(spec, ratio)
    if asset is None:
        return {"error": f"缺 {part_dir(spec, ratio)}"}
    part = Part(spec)
    jp = OUT / "diag" / f"{R.part_key(spec)}_{R.ratio_label(ratio)}_n{int(n)}.json"
    if _cache_path(spec, ratio, n).exists() and jp.exists():
        info = _load_cache(spec, ratio, n, asset, part)
        if info is not None:
            if info["torso"] is not None:
                info["part"].comp_tris = {info["torso"]: info["part"].comp_tris[info["torso"]]}
                info["part"]._trees = {}
            return json.loads(jp.read_text(encoding="utf-8")), info
    C, pcomp = patch_comp(part, asset)
    torso = None
    if spec == "衣服-上身":
        vals, cnt = np.unique(pcomp, return_counts=True)
        torso = int(vals[np.argmax(cnt)])
        sel = pcomp == torso
        # 只保留躯干分量的面片与原三角形
        keep_patch = np.nonzero(sel)[0]
        part.comp_tris = {torso: part.comp_tris[torso]}
        part._trees = {}
        part.ov = part.ov
        part.tc = part.tc
    else:
        keep_patch = np.arange(C.shape[0])
    S, nrm = patch_field(C, n)
    uv = grid_uv(n)

    cap = np.full(C.shape[0], CAP_PROBE_MM)
    t_raw = np.zeros(S.shape[:3])
    hit = np.zeros(S.shape[:3], bool)
    for p in keep_patch:
        c = int(pcomp[p])
        t_p, h_p = _ray_disp(S[p].reshape(-1, 3), nrm[p].reshape(-1, 3),
                             part.tris(c), part.tree(c), cap[p])
        t_raw[p] = t_p.reshape(n, n)
        hit[p] = h_p.reshape(n, n)

    # 最近点残差（每片只在自己的分量里找）
    r0 = np.zeros(S.shape[:3])
    q0 = np.zeros_like(S)
    for p in keep_patch:
        c = int(pcomp[p])
        r0[p] = nearest_residual(part, c, S[p].reshape(-1, 3)).reshape(n, n)

    # nohit 回退（理想方案用）：最近点位移在法线上的投影，只对没打到的采样点算
    proj = np.zeros(S.shape[:3])
    for p in keep_patch:
        miss = ~hit[p].reshape(-1)
        if not miss.any():
            continue
        c = int(pcomp[p])
        pmiss = S[p].reshape(-1, 3)[miss]
        tri_idx = part.comp_tris[c]
        cp, _n = closest_points_and_normals(pmiss, part.ov, part.ot[tri_idx], k=16)
        proj[p].reshape(-1)[miss] = np.einsum("kc,kc->k", cp - pmiss,
                                              nrm[p].reshape(-1, 3)[miss])
    d_ideal = np.where(hit, t_raw, proj)
    d_bc = np.zeros_like(d_ideal)
    for p in keep_patch:
        d_bc[p] = coons_zero(d_ideal[p])
    d_raw = d_ideal

    maps = disp_from_maps(asset, np.concatenate([uv[None].repeat(C.shape[0], 0)], 0),
                          ratio)
    # 判断下标约定：与 d_ideal 的相关系数
    corr = {}
    for k, d in maps.items():
        a = d[keep_patch].ravel()
        b = d_ideal[keep_patch].ravel()
        den = max(float(np.std(a) * np.std(b)), 1e-30)
        corr[k] = float(np.mean((a - a.mean()) * (b - b.mean())) / den)
    order = max(corr, key=lambda k: abs(corr[k]))
    d_now = maps[order]

    schemes = {"none": np.zeros_like(d_ideal), "now": d_now,
               "ideal_edge0": d_bc, "ideal_free": d_raw}
    for c in (2.0, 4.0, 8.0, 16.0):
        schemes[f"free_cap{c:g}"] = np.clip(d_raw, -c * 1e-3, c * 1e-3)

    res = {}
    for name, d in schemes.items():
        pts = apply_scheme(S, nrm, d)
        r = np.zeros(S.shape[:3])
        for p in keep_patch:
            c = int(pcomp[p])
            r[p] = nearest_residual(part, c, pts[p].reshape(-1, 3)).reshape(n, n)
        res[name] = r

    b = boundary_bin(uv, n)                      # (n,n)

    def by_bin(a):
        out = {}
        for k, lab in enumerate(("edge", "le1/8", "le1/4", "center")):
            v = a[keep_patch][:, b == k]
            out[lab] = stats_mm(v)
        return out

    # ④ 的公共边不连续量：同一位置两侧的位移差
    seam = seam_gap(C, d_raw, keep_patch)

    out = {
        "part": spec, "ratio": ratio, "patches": int(keep_patch.size),
        "torso_comp": torso, "grid": int(n),
        "nohit_frac": float(1.0 - hit[keep_patch].mean()),
        "normal_dist_mm": stats_mm(np.abs(t_raw[keep_patch])),
        "nearest_dist_mm": stats_mm(r0[keep_patch]),
        "bins_abs_normal": by_bin(np.abs(t_raw)),
        "bins_nearest": by_bin(r0),
        "coons": {
            "raw_abs": stats_mm(np.abs(d_raw[keep_patch])),
            "edge0_abs": stats_mm(np.abs(d_bc[keep_patch])),
            "removed_abs": stats_mm(np.abs((d_raw - d_bc)[keep_patch])),
        },
        "map_order_corr": corr, "map_order_used": order,
        "schemes": {k: stats_mm(v[keep_patch]) for k, v in res.items()},
        "schemes_bins": {k: by_bin(v) for k, v in res.items()},
        "seam_gap_mm": seam,
        "seconds": round(time.time() - t0, 1),
    }
    info = dict(asset=asset, C=C, pcomp=pcomp, keep=keep_patch, S=S, nrm=nrm,
                uv=uv, d=schemes, res=res, t_raw=t_raw, hit=hit, r0=r0,
                part=part, torso=torso, maps=maps)
    _save_cache(spec, ratio, n, out, info)
    jp.parent.mkdir(parents=True, exist_ok=True)
    jp.write_text(json.dumps(jsonable(out), indent=1, ensure_ascii=False), encoding="utf-8")
    return out, info


def _edge_pairs_of_patch(asset):
    return None


def seam_gap(C, d, keep_patch):
    """相邻面片公共边上同一几何位置的位移差（mm）——④ 不裂所需的一致性。

    公共边按控制点角点的位置配对（角点重合）。
    """
    corners = patch_corners(C)
    key = {}
    for p in keep_patch:
        for a in range(4):
            k = np.round(corners[p, a] * 1e4).astype(np.int64).tolist()
            key.setdefault(tuple(k), []).append((p, a))
    gaps = []
    for k, lst in key.items():
        if len(lst) < 2:
            continue
        vals = [float(d[p][0 if a in (0, 1) else -1, 0 if a in (0, 2) else -1])
                for p, a in lst]
        gaps.append(max(vals) - min(vals))
    if not gaps:
        return {}
    g = np.abs(np.asarray(gaps))
    return {"pairs": int(g.size), "p50": float(np.percentile(g, 50) * 1000),
            "p95": float(np.percentile(g, 95) * 1000),
            "max": float(g.max() * 1000)}


# ------------------------------------------------------------------ 离线光栅

def project_pts(cam, pts):
    h, w = int(cam.height), int(cam.width)
    vh = np.concatenate([pts, np.ones((pts.shape[0], 1))], axis=1)
    vv = (vh @ np.asarray(cam.view, np.float64).T)[:, :3]
    depth = -vv[:, 2]
    focal = float(cam.focal)
    safe = np.where(depth > cam.near, depth, 1.0)
    x = w / 2.0 + focal * vv[:, 0] / safe
    y = h / 2.0 - focal * vv[:, 1] / safe
    return x, y, depth


def _erode(mask, it=2):
    m = np.asarray(mask, bool).copy()
    for _ in range(int(it)):
        p = np.pad(m, 1, constant_values=False)
        m = (p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1]
             & p[1:-1, :-2] & p[1:-1, 2:])
    return m


def raster_grid(xg, yg, dg, w, h):
    """细网格 (P,n,n) 的屏幕坐标 -> z-buffer（min 深度）与覆盖 mask。

    每个格点写到最近的像素（floor）。网格密度足够时每个像素都会被写到；
    轮廓处有半个像素量级的系统偏差，用 ② 的离线/金模型对比量化它。
    """
    xi = np.floor(xg.ravel()).astype(np.int64)
    yi = np.floor(yg.ravel()).astype(np.int64)
    dep = dg.ravel()
    ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h) & (dep > 1e-6)
    lin = (yi[ok] * w + xi[ok])
    z = np.full(w * h, np.inf)
    np.minimum.at(z, lin, dep[ok])
    mask = np.isfinite(z).reshape(h, w)
    depth = np.where(mask, z.reshape(h, w), 0.0)
    # 稀疏点画的针孔（内部漏采样）用 8 邻域里最近的已覆盖深度补上：轮廓不动，
    # 只补「周围 6 个以上邻居都被覆盖」的空像素。这一步只影响离线对照通路。
    for _ in range(2):
        cnt = np.zeros((h, w), np.int64)
        best = np.full((h, w), np.inf)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                ys = slice(max(0, dy), h + min(0, dy))
                xs = slice(max(0, dx), w + min(0, dx))
                yd = slice(max(0, -dy), h + min(0, -dy))
                xd = slice(max(0, -dx), w + min(0, -dx))
                m = mask[yd, xd]
                cnt[ys, xs] += m
                best[ys, xs] = np.where(m, np.minimum(best[ys, xs], depth[yd, xd]),
                                        best[ys, xs])
        fill = (~mask) & (cnt >= 6) & np.isfinite(best)
        if not fill.any():
            break
        depth = np.where(fill, best, depth)
        mask = mask | fill
    return mask, depth


def render_part(spec, ratio, views, schemes=("none", "now", "ideal_edge0", "ideal_free"),
                n=N_RENDER, force=False):
    out_json = OUT / "render" / R.part_key(spec) / f"{R.ratio_label(ratio)}.json"
    if out_json.exists() and not force:
        return json.loads(out_json.read_text(encoding="utf-8"))
    a = analyze(spec, ratio, n=N_GRID)
    if isinstance(a, dict):
        return a
    info = a[1]
    out = a[0]
    part = info["part"]
    asset = info["asset"]
    keep = info["keep"]
    d16 = info["d"]
    pcomp = info["pcomp"]
    C = info["C"]
    # 几何按 n×n 细网格求值，位移场按 16 格双线性放大：格点密度够高才不会有洞
    S, nrm = patch_field(C, n)
    d = {k: np.stack([sample_field(v[p], n, N_GRID) for p in range(v.shape[0])])
         for k, v in d16.items()}

    # 参考图：整套零件的单位（衣服-上身只取躯干分量）
    units = part.units if info["torso"] is None else [torso_unit(part, info["torso"])]
    uvtex = part.uvtex() if info["torso"] is None else None
    ref_dir = OUT / "_cache" / "ref" / R.part_key(spec)
    ref_dir.mkdir(parents=True, exist_ok=True)
    rows = {k: [] for k in schemes}
    for v in views:
        cam = R.view_camera(v)
        rp = ref_dir / f"{v['name']}.npz"
        if rp.exists() and not force:
            z = np.load(rp)
            rmask, rdepth = np.asarray(z["mask"], bool), np.asarray(z["depth"], np.float64)
        else:
            rmask, _rc, rdepth, _rgb = E.rasterize_ref(units, cam, E.category_table()[0], uvtex)
            np.savez(rp, mask=rmask, depth=rdepth)
        for name in schemes:
            pts = apply_scheme(S, nrm, d[name])
            # 只画保留下来的面片
            m = np.zeros(len(keep), bool)
            m[:] = True
            xg, yg, dg = project_pts_multi(cam, pts[keep])
            gmask, gdepth = raster_grid(xg, yg, dg, int(cam.width), int(cam.height))
            both = gmask & rmask
            dd = np.abs(gdepth[both] - rdepth[both]) * 1000.0
            inner = _erode(both, 2)
            di = np.abs(gdepth[inner] - rdepth[inner]) * 1000.0
            rows[name].append({
                "view": v["name"],
                "iou": float(both.sum() / max((gmask | rmask).sum(), 1)),
                "depth_p50": float(np.median(dd)) if dd.size else 0.0,
                "depth_p95": float(np.percentile(dd, 95)) if dd.size else 0.0,
                "depth_p50_in": float(np.median(di)) if di.size else 0.0,
                "depth_p95_in": float(np.percentile(di, 95)) if di.size else 0.0,
                "interior_px": int(inner.sum()),
            })
    agg = {}
    for name, rs in rows.items():
        agg[name] = {
            "iou_mean": float(np.mean([r["iou"] for r in rs])),
            "iou_worst": float(np.min([r["iou"] for r in rs])),
            "depth_p50_mean": float(np.mean([r["depth_p50"] for r in rs])),
            "depth_p95_mean": float(np.mean([r["depth_p95"] for r in rs])),
            "depth_p95_worst": float(np.max([r["depth_p95"] for r in rs])),
            "depth_p50_in_mean": float(np.mean([r["depth_p50_in"] for r in rs])),
            "depth_p95_in_mean": float(np.mean([r["depth_p95_in"] for r in rs])),
        }
    out["render"] = agg
    out["render_views"] = rows
    # 躯干分量只渲染了一部分面片，金模型渲染的是整个单元：两者覆盖面不同，不做对照
    out["gold"] = (gold_numbers(asset, views, part, info)
                   if info["torso"] is None else {"skipped": "torso-only reference"})
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(jsonable(out), indent=1, ensure_ascii=False),
                        encoding="utf-8")
    return out


def project_pts_multi(cam, pts):
    sh = pts.shape
    x, y, d = project_pts(cam, pts.reshape(-1, 3))
    return x.reshape(sh[:-1]), y.reshape(sh[:-1]), d.reshape(sh[:-1])


class _FakeUnit:
    def __init__(self, category, positions, triangles):
        self.category = category
        self.positions = positions
        self.triangles = triangles


def torso_unit(part, comp):
    tri = part.comp_tris[comp]
    return _FakeUnit(part.units[0].category, part.ov, part.ot[tri])


def gold_numbers(asset, views, part, info):
    """金模型（asset.sru + dense_maps）在同一批视角上的数（仅带位移/不带位移）。"""
    dm, cm, am = E.dense_maps(asset)
    rows = {"with": [], "without": []}
    for v in views:
        cam = R.view_camera(v)
        ref_dir = OUT / "_cache" / "ref" / R.part_key(part.spec)
        z = np.load(ref_dir / f"{v['name']}.npz")
        rmask, rdepth = np.asarray(z["mask"], bool), np.asarray(z["depth"], np.float64)
        for tag, use in (("with", True), ("without", False)):
            fr = R.render_subset(asset, cam, disp=use, maps=(dm, cm, am))
            gmask = np.asarray(fr.depth) != -1
            gdepth = np.asarray(fr.depth, np.float64) / 65536.0
            both = gmask & rmask
            dd = np.abs(gdepth[both] - rdepth[both]) * 1000.0
            inner = _erode(both, 2)
            di = np.abs(gdepth[inner] - rdepth[inner]) * 1000.0
            rows[tag].append({"view": v["name"],
                              "iou": float(both.sum() / max((gmask | rmask).sum(), 1)),
                              "depth_p50": float(np.median(dd)) if dd.size else 0.0,
                              "depth_p95": float(np.percentile(dd, 95)) if dd.size else 0.0,
                              "depth_p50_in": float(np.median(di)) if di.size else 0.0,
                              "depth_p95_in": float(np.percentile(di, 95)) if di.size else 0.0})
    out = {}
    for tag, rs in rows.items():
        out[tag] = {"iou_mean": float(np.mean([r["iou"] for r in rs])),
                    "iou_worst": float(np.min([r["iou"] for r in rs])),
                    "depth_p50_mean": float(np.mean([r["depth_p50"] for r in rs])),
                    "depth_p95_mean": float(np.mean([r["depth_p95"] for r in rs])),
                    "depth_p50_in_mean": float(np.mean([r["depth_p50_in"] for r in rs])),
                    "depth_p95_in_mean": float(np.mean([r["depth_p95_in"] for r in rs]))}
    return out


# ------------------------------------------------------------------ 逐项放开烘焙因子


class BakeCtx:
    """重烘一片所需的原网格/贴图上下文（只做位移，颜色跳过）。"""

    def __init__(self, part, asset, pcomp):
        self.part = part
        self.asset = asset
        self.pcomp = pcomp
        # M2.58：这里只做位移，等级取位移表（0.5.0 两张表；旧资产两张相同）。
        from sru.asset.render import patch_levels
        self.levels = patch_levels(asset)[1].reshape(-1)
        self.no_tris = np.zeros((0, 3, 3))
        self.no_uv = np.zeros((0, 3, 2))
        self.tex = (None, None)
        self._trees = {}

    def tris(self, comp):
        return self.part.tris(comp)

    def tree(self, comp):
        if comp not in self._trees:
            self._trees[comp] = cKDTree(self.part.tris(comp).mean(axis=1))
        return self._trees[comp]

    def comps_of(self, p):
        return [int(self.pcomp[p])]


def _quantize_field(d_m, bits=8):
    """按 8 位量化（每片一个 step，step = max|d|/127），返回 (q_field, step_q16)。"""
    mx = float(np.max(np.abs(d_m)))
    step_q = max(1, int(np.ceil(mx * 65536.0 / 127.0)))
    if mx <= 0:
        return np.zeros_like(d_m), step_q
    q = np.clip(np.rint(d_m * 65536.0 / step_q).astype(np.int64) + 128, 0, 255)
    q[0, :] = 128; q[-1, :] = 128; q[:, 0] = 128; q[:, -1] = 128
    return (q - 128).astype(np.float64) * step_q / 65536.0, step_q


def rebake_field(ctx, C, pcomp, keep, *, unit_cap_mm=None, probe=False,
                 nohit=False, pilot=16, coons=True, quant=True):
    """按给定开关重烘位移场，返回 (P, L, L) 浮点（米）。只算位移，不算颜色。

    unit_cap_mm：旧规则的每单元上限（None 表示不用）；probe=True 时按面片尺寸探测；
    nohit=True 时射线打不到用最近点投影；pilot：试点分辨率；coons：边界归零；
    quant：8 位量化（False 时保留浮点，相当于放开量化）。
    """
    P = C.shape[0]
    fields = {}
    for p in keep:
        c = int(pcomp[p])
        corners = patch_corners(C[p:p + 1])[0]
        tri = ctx.tris(c)
        tree = ctx.tree(c)
        if probe:
            probe_mm = bk.patch_probe_cap_mm(corners)
            cap0 = min(bk.DISP_CAP_INITIAL_MM, probe_mm)
        else:
            probe_mm = None
            cap0 = float(unit_cap_mm if unit_cap_mm is not None else bk.DISP_CAP_MM)
        d, _r, _a, hit = bk.bake_patch(C[p], pilot, corners, tri,
                                       np.zeros((tri.shape[0], 3, 2)),
                                       ctx.tex, comps=[c], cap_mm=cap0,
                                       tree=tree, cap_probe_mm=probe_mm,
                                       nohit_fallback=nohit)
        d = np.where(hit | nohit, d, 0.0)
        if not (hit.any() or nohit):
            d = np.zeros_like(d)
        if probe:
            cap_p = float(np.clip(np.percentile(np.abs(d), bk.DISP_CAP_QUANTILE) * 1000.0,
                                  bk.DISP_CAP_MIN_MM, probe_mm))
            d = np.clip(d, -cap_p * 1e-3, cap_p * 1e-3)
        L = int(ctx.levels[p])
        f = bk._upsample(d, L) if L != pilot else d.copy()
        if coons:
            f = bk._coons_subtract(f)[0]
        if quant:
            f, _step = _quantize_field(f)
        fields[p] = f
    return fields


def sample_field(f, n, L):
    """把 (L,L) 的位移场（内部格点顺序）在参数 (i/(n-1), j/(n-1)) 上双线性取样。

    内部格点的下标是 [v, u]（见 bake.patch_grid），返回 (n,n) 同序。
    """
    t = np.linspace(0.0, 1.0, n) * (L - 1)
    i0 = np.floor(t).astype(np.int64)
    i1 = np.minimum(i0 + 1, L - 1)
    fr = (t - i0)[:, None]
    tmp = f[i0] * (1.0 - fr) + f[i1] * fr
    fc = (t - i0)[..., None]
    out = tmp[:, i0] * (1.0 - fc[:, 0]) + tmp[:, i1] * fc[:, 0]
    return out


def ablate(spec, ratio, n=N_GRID):
    asset = load_asset(spec, ratio)
    if asset is None:
        return {"error": "no asset"}
    part = Part(spec)
    C, pcomp = patch_comp(part, asset)
    keep = np.arange(C.shape[0])
    torso = None
    if spec == "衣服-上身":
        vals, cnt = np.unique(pcomp, return_counts=True)
        torso = int(vals[np.argmax(cnt)])
        keep = np.nonzero(pcomp == torso)[0]
        part.comp_tris = {torso: part.comp_tris[torso]}
        part._trees = {}
    ctx = BakeCtx(part, asset, pcomp)
    S, nrm = patch_field(C, n)
    uv = grid_uv(n)

    caps = bk._fit_caps(budget=5000)
    unit_cap = float(caps.get(part.units[0].safe_name, bk.DISP_CAP_MM))

    variants = {
        # ② 现状（旧上限 + 无回退 + Coons + 8 位）
        "old": dict(unit_cap_mm=unit_cap, probe=False, nohit=False),
        # 逐项只放开一项
        "cap": dict(probe=True, nohit=False),
        "nohit": dict(unit_cap_mm=unit_cap, probe=False, nohit=True),
        "quant_off": dict(unit_cap_mm=unit_cap, probe=False, nohit=False, quant=False),
        "level32": dict(unit_cap_mm=unit_cap, probe=False, nohit=False, pilot=32),
        # ③ 理想片内位移、边界为零（无上限、无量化、有回退）
        "all_edge0": dict(probe=True, nohit=True, pilot=32, coons=True, quant=False),
        # 边界规则也放开 -> ④
        "all_free": dict(probe=True, nohit=True, pilot=32, coons=False, quant=False),
    }
    out = {"part": spec, "ratio": ratio, "grid": int(n), "unit_cap_mm": unit_cap,
           "variants": {}}
    for name, kw in variants.items():
        t0 = time.time()
        fields = rebake_field(ctx, C, pcomp, keep, **kw)
        res = np.zeros(S.shape[:3])
        dabs = []
        for p in keep:
            L = int(ctx.levels[p])
            dv = sample_field(fields[p], n, L)
            pts = S[p] + dv[..., None] * nrm[p]
            res[p] = nearest_residual(part, int(pcomp[p]), pts.reshape(-1, 3)).reshape(n, n)
            dabs.append(np.abs(dv).ravel())
        da = np.concatenate(dabs) if dabs else np.zeros(1)
        out["variants"][name] = {
            "residual": stats_mm(res[keep]),
            "abs_disp": stats_mm(da),
            "seconds": round(time.time() - t0, 1),
            "switches": {k: (float(v) if isinstance(v, (int, float, np.floating))
                             else v) for k, v in kw.items()},
        }
        print(f"  {name:10s} 残差 p50 {out['variants'][name]['residual'].get('p50',0):6.2f} "
              f"p95 {out['variants'][name]['residual'].get('p95',0):7.2f}  "
              f"|d| p50/p95 {out['variants'][name]['abs_disp'].get('p50',0):5.2f}/"
              f"{out['variants'][name]['abs_disp'].get('p95',0):5.2f} mm "
              f"({out['variants'][name]['seconds']}s)")
    return out


def cmd_ablate(args):
    res = {}
    for spec in args.parts:
        for ratio in args.ratios:
            print(f"{spec} {ratio:g}")
            r = ablate(spec, ratio, n=args.n)
            res[f"{R.part_key(spec)}/{R.ratio_label(ratio)}"] = r
    (OUT / "ablate").mkdir(parents=True, exist_ok=True)
    (OUT / "ablate" / "summary.json").write_text(
        json.dumps(jsonable(res), indent=1, ensure_ascii=False), encoding="utf-8")


# ------------------------------------------------------------------ 命令行

def cmd_diag(args):
    res = {}
    for spec in args.parts:
        for ratio in args.ratios:
            a = analyze(spec, ratio, n=args.n)
            if isinstance(a, dict):
                print(spec, ratio, "!!", a.get("error"))
                continue
            out = a[0]
            res[f"{R.part_key(spec)}/{R.ratio_label(ratio)}"] = out
            print(f"{spec} {ratio:g}: 片 {out['patches']}  nohit {out['nohit_frac']*100:.1f}%  "
                  f"法向 |d| p50/p95 {out['normal_dist_mm'].get('p50',0):.2f}/"
                  f"{out['normal_dist_mm'].get('p95',0):.2f} mm  "
                  f"最近点 p50/p95 {out['nearest_dist_mm'].get('p50',0):.2f}/"
                  f"{out['nearest_dist_mm'].get('p95',0):.2f} mm  "
                  f"({out['seconds']}s)")
            for k in ("none", "now", "ideal_edge0", "ideal_free", "free_cap8"):
                s = out["schemes"].get(k, {})
                print(f"    {k:12s} 残差 p50 {s.get('p50',0):6.2f}  p95 {s.get('p95',0):7.2f}  "
                      f"max {s.get('max',0):8.2f} mm")
    (OUT / "diag").mkdir(parents=True, exist_ok=True)
    (OUT / "diag" / "summary.json").write_text(
        json.dumps(jsonable(res), indent=1, ensure_ascii=False), encoding="utf-8")


def cmd_render(args):
    views_all = {}
    for spec in args.parts:
        p = RD / R.part_key(spec) / "views.json"
        views_all[spec] = json.loads(p.read_text(encoding="utf-8"))
    for spec in args.parts:
        for ratio in args.ratios:
            out = render_part(spec, ratio, views_all[spec], force=args.force)
            if "render" not in out:
                print(spec, ratio, "!!", out.get("error"))
                continue
            print(f"{spec} {ratio:g}")
            for k, v in out["render"].items():
                print(f"    {k:12s} IoU {v['iou_mean']:.4f}/{v['iou_worst']:.4f}  "
                      f"深度 p50 {v['depth_p50_mean']:.2f}  p95 {v['depth_p95_mean']:.2f}")
            for k, v in out.get("gold", {}).items():
                print(f"    金模型 {k:6s} IoU {v['iou_mean']:.4f}/{v['iou_worst']:.4f}  "
                      f"深度 p50 {v['depth_p50_mean']:.2f}  p95 {v['depth_p95_mean']:.2f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="M2.43 位移诊断")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("diag")
    d.add_argument("--parts", nargs="+", default=PARTS)
    d.add_argument("--ratios", nargs="+", type=float, default=RATIOS)
    d.add_argument("-n", type=int, default=N_GRID)
    d.set_defaults(func=cmd_diag)
    r = sub.add_parser("render")
    r.add_argument("--parts", nargs="+", default=PARTS)
    r.add_argument("--ratios", nargs="+", type=float, default=RATIOS)
    r.add_argument("--force", action="store_true")
    r.set_defaults(func=cmd_render)
    ab = sub.add_parser("ablate")
    ab.add_argument("--parts", nargs="+", default=PARTS)
    ab.add_argument("--ratios", nargs="+", type=float, default=[0.5, 0.35])
    ab.add_argument("-n", type=int, default=N_GRID)
    ab.set_defaults(func=cmd_ablate)
    a = ap.parse_args(argv)
    try:
        xp.set_backend("cuda")
    except Exception:
        xp.set_backend("cpu")
    a.func(a)


if __name__ == "__main__":
    main()
