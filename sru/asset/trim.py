"""M2.4e 裁剪距离场（离线烘焙，允许浮点）。

# 定义

对每片面片 p，在参数域上取 N×N 个格点 (u_i, v_j)（含 u=0/1、v=0/1，N 取 8/16/32），
用面片控制点求曲面点 S(u,v)（Bézier，与拟合/金模型同一组 16 控制点）。对该点求它到
**本分量原网格**（不是整个单元，避免吸到相邻发束/衣片）的有符号覆盖量：

    d      = S 到原网格三角形的最近距离
    b      = S 到本分量所有开边界折线的最近距离
    on_bed = |d - b| < 0.2 mm       （最近点落在网格边界上 -> 已经越过部件边界）

    trim = tau - d                     (内部点，tau 为容差，默认 1.5 mm)
    trim = tau - d - b                 (最近点在边界上：再减沿曲面的越界距离)

trim > 0 表示「这里有东西」，trim < 0 表示缺口/超出部件边界。渲染时只写 trim >= 0
的采样点，零等值线就是裁剪线。内部点留 tau 的余量是为了不让拟合误差把有效面裁掉；
边界外按 2 倍距离收边，零线落在原边界外 tau/2 处。

量化：q = round((trim + R) / (2R) * 255)，R=4 mm，8 位，q=128 对应 trim=0。
每片若 N×N 全为正（min trim > 0），标记为「全保留」，不存距离场。

# 离线参考渲染

`render_clipped()` 把每片面片按 M×M（默认 40×40）采样，在 (u,v) 处双线性读 trim，
只把 trim >= 0 的点投影进 z-buffer。这是点采样参考（不是硬件通路，也不经过金模型），
用于回答「裁剪能带来多少」。点中心符号取舍就是裁剪的零线离散化，采样密度足以覆盖
800×600 下的面片。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from . import gridcage as gc
from .purequad import closest_points_and_normals
from .stencil import apply_stencils_float, build_stencils

TRIM_N_DEFAULT = 16
TRIM_TAU_MM = 1.5
TRIM_RANGE_MM = 4.0
Q_ZERO = 128


@dataclass
class TrimBake:
    N: int
    range_mm: float
    tau_mm: float
    data: np.ndarray          # (P,N,N) uint8，仅需要裁剪的片有意义
    all_keep: np.ndarray      # (P,) uint8，1 = 整片全保留、不存数据
    cropped_fraction: float   # 被裁掉的采样格点比例
    stats: dict


def _boundary_tree(orig_v: np.ndarray, orig_t: np.ndarray):
    """只保留「外轮廓」边界点的 KD 树。

    多张发片叠在一起时，每张片的自由边都是拓扑边界，但它们是内部接缝，
    不能用来裁。对每条边界边，沿该边相邻三角形的外侧法向探 2 mm：
    如果那里还有本分量的三角形（<1.5 mm），判为内部接缝；否则是外轮廓。
    """
    from scipy.spatial import cKDTree

    from .quadcheck import _closest_points_multi

    ot = np.asarray(orig_t, dtype=np.int64)
    ov = np.asarray(orig_v, dtype=np.float64)
    bedges, ends, _ = gc.boundary_edges(ot)
    if not bedges:
        return None
    edge_tri: Dict[Tuple[int, int], int] = {}
    for ti, tri in enumerate(ot):
        for u, w in ((int(tri[0]), int(tri[1])), (int(tri[1]), int(tri[2])),
                     (int(tri[2]), int(tri[0]))):
            k = (u, w) if u < w else (w, u)
            if k in bedges:
                edge_tri[k] = ti
    a_all = ov[ot[:, 0]]
    b_all = ov[ot[:, 1]]
    c_all = ov[ot[:, 2]]
    cen = (a_all + b_all + c_all) / 3.0
    tree = cKDTree(cen)
    pts = []
    kk = min(8, ot.shape[0])
    for k in bedges:
        u, w = ends[k]
        p0, p1 = ov[u], ov[w]
        ti = edge_tri.get(k)
        if ti is None:
            continue
        tri = ot[ti]
        third = [int(x) for x in tri if int(x) not in (u, w)]
        if not third:
            continue
        mid = 0.5 * (p0 + p1)
        e = p1 - p0
        le = float(np.linalg.norm(e))
        if le < 1e-9:
            continue
        e = e / le
        v = ov[third[0]] - mid
        v = v - float(np.dot(v, e)) * e
        lv = float(np.linalg.norm(v))
        if lv < 1e-9:
            continue
        outward = -v / lv
        # 边界边的存储方向不一定与相邻三角形绕向一致：两个垂直方向都探，
        # 只有「一侧没有网格」才是外轮廓；两侧都有网格就是两层片贴在一起。
        probe = mid + outward * 2.0e-3
        kk = min(8, ot.shape[0])
        clear = []
        for sgn in (1.0, -1.0):
            pp = mid + sgn * outward * 2.0e-3
            _, ii = tree.query(pp[None, :], k=kk)
            ii = np.asarray(ii).reshape(-1)
            _, dd = _closest_points_multi(np.repeat(pp[None, :], kk, axis=0),
                                          a_all[ii], b_all[ii], c_all[ii])
            clear.append(float(dd.min()) >= 1.5e-3)
        if not any(clear):
            continue                      # 内部接缝：两侧都有片
        n = max(2, int(le / 0.0005))
        t = np.linspace(0.0, 1.0, n)
        pts.append(p0[None, :] + t[:, None] * (p1 - p0)[None, :])
    if not pts:
        return None
    return cKDTree(np.concatenate(pts, axis=0))


def _nearest_mesh(points: np.ndarray, ov: np.ndarray, ot: np.ndarray, k: int = 12):
    """点到三角网格的最近距离（KD 树筛三角形 + 精确点-三角形）。"""
    from scipy.spatial import cKDTree

    from .quadcheck import _closest_points_multi

    if ot.shape[0] == 0:
        return np.full(points.shape[0], np.inf)
    a = ov[ot[:, 0]]
    b = ov[ot[:, 1]]
    c = ov[ot[:, 2]]
    cen = (a + b + c) / 3.0
    tree = cKDTree(cen)
    kk = min(int(k), ot.shape[0])
    _, idx = tree.query(points, k=kk)
    if kk == 1:
        idx = idx[:, None]
    best = np.full(points.shape[0], np.inf)
    for j in range(kk):
        col = idx[:, j]
        _, d = _closest_points_multi(points, a[col], b[col], c[col])
        best = np.minimum(best, d)
    return best


def _make_component_index(ov: np.ndarray, ot: np.ndarray):
    from scipy.spatial import cKDTree

    a = ov[ot[:, 0]]
    b = ov[ot[:, 1]]
    c = ov[ot[:, 2]]
    cen = (a + b + c) / 3.0
    return {"a": a, "b": b, "c": c, "tree": cKDTree(cen),
            "btree": _boundary_tree(ov, ot), "tris": ot.shape[0]}


def _nearest_indexed(points: np.ndarray, idx, k: int = 12, interior_margin: float = 0.03):
    """返回 (最近距离, 最近「面内投影」距离)。面内 = 重心坐标都 > margin。

    内部接缝（同一分量里多张发片叠在一起）的边界不应触发裁剪：只要邻片在
    附近有面内投影，就算覆盖。只有所有近邻三角形都只给出边界投影时，才认为
    点越过了部件外轮廓。
    """
    from .quadcheck import _closest_points_multi

    a, b, c = idx["a"], idx["b"], idx["c"]
    kk = min(int(k), idx["tris"])
    _, ii = idx["tree"].query(points, k=kk)
    if kk == 1:
        ii = ii[:, None]
    best = np.full(points.shape[0], np.inf)
    best_int = np.full(points.shape[0], np.inf)
    for j in range(kk):
        col = ii[:, j]
        cp, d = _closest_points_multi(points, a[col], b[col], c[col])
        best = np.minimum(best, d)
        # 重心坐标（退化三角形给 0，自然不算面内）
        v0 = b[col] - a[col]
        v1 = c[col] - a[col]
        v2 = cp - a[col]
        d00 = np.sum(v0 * v0, axis=1)
        d01 = np.sum(v0 * v1, axis=1)
        d11 = np.sum(v1 * v1, axis=1)
        d20 = np.sum(v2 * v0, axis=1)
        d21 = np.sum(v2 * v1, axis=1)
        den = d00 * d11 - d01 * d01
        den = np.where(np.abs(den) < 1e-30, 1.0, den)
        vv = (d11 * d20 - d01 * d21) / den
        ww = (d00 * d21 - d01 * d20) / den
        uu = 1.0 - vv - ww
        inside = (uu > interior_margin) & (vv > interior_margin) & (ww > interior_margin)
        best_int = np.where(inside, np.minimum(best_int, d), best_int)
    return best, best_int


def _bake_component(ctrl: np.ndarray, idx, N: int, tau: float, rng_mm: float):
    us = np.linspace(0.0, 1.0, int(N))
    U, V = np.meshgrid(us, us, indexing="xy")
    S = np.einsum("...a,...b,...abc->...c",
                  _bezier_basis(U.ravel()), _bezier_basis(V.ravel()), ctrl)
    pts = S.reshape(-1, 3)
    d, d_int = _nearest_indexed(pts, idx)
    if idx["btree"] is None:
        bed = np.full(pts.shape[0], np.inf)
    else:
        bed, _ = idx["btree"].query(pts, k=1)
    # 最近点落在外轮廓上（而不是内部接缝）才裁剪；内部接缝已在建树时剔除。
    # 落在面内或远离外轮廓的采样点保留（拟合的法向偏差不算越界）。
    trim = np.full(pts.shape[0], tau, dtype=np.float64)
    on_outer = np.abs(d - bed) < 6.0e-4
    trim[on_outer] = tau - bed[on_outer]
    q = np.round((trim + rng_mm * 1e-3) / (2.0 * rng_mm * 1e-3) * 255.0)
    q = np.clip(q, 0, 255).astype(np.uint8).reshape(int(N), int(N))
    return q, float((trim < 0.0).mean())


def _bezier_basis(t: np.ndarray) -> np.ndarray:
    s = 1.0 - np.asarray(t, dtype=np.float64)
    return np.stack([s ** 3, 3 * t * s ** 2, 3 * t * t * s, t ** 3], axis=-1)


def bake_unit(vertices: np.ndarray, quads: np.ndarray,
              orig_v: np.ndarray, orig_t: np.ndarray,
              orig_comp: Optional[np.ndarray], cage_comp: Optional[np.ndarray],
              N: int = TRIM_N_DEFAULT, tau_mm: float = TRIM_TAU_MM,
              range_mm: float = TRIM_RANGE_MM) -> TrimBake:
    """烘焙一个单元的全部面片。返回 TrimBake（data 未压缩，P×N×N）。"""
    q = np.asarray(quads, dtype=np.int64).reshape(-1, 4)
    P = q.shape[0]
    data = np.zeros((P, N, N), dtype=np.uint8)
    keep = np.ones(P, dtype=np.uint8)
    if P == 0:
        return TrimBake(N, range_mm, tau_mm, data, keep, 0.0, {})
    st = build_stencils(vertices, q)
    ctrl = apply_stencils_float(vertices, st)          # (P,4,4,3)
    ov = np.asarray(orig_v, dtype=np.float64)
    ot = np.asarray(orig_t, dtype=np.int64)
    # 按原分量切三角形；笼顶点到原分量用 cage_comp（没有时全用）
    parts: Dict[int, dict] = {}
    if orig_comp is not None and ot.shape[0]:
        oc = np.asarray(orig_comp, dtype=np.int64)
        tri_c = oc[ot[:, 0]]
        for c in np.unique(tri_c):
            parts[int(c)] = _make_component_index(ov, ot[tri_c == c])
    else:
        parts[-1] = _make_component_index(ov, ot)
    if cage_comp is not None:
        vc = np.asarray(cage_comp, dtype=np.int64)
    else:
        vc = np.full(vertices.shape[0], -1, dtype=np.int64)
    tau = float(tau_mm) * 1e-3
    cropped = 0.0
    used = 0
    for pi in range(P):
        comp = int(vc[q[pi, 0]])
        if comp not in parts:
            # 分量标记对不上：退回整个单元
            comp = next(iter(parts))
        idx = parts[comp]
        qq, frac = _bake_component(ctrl[pi], idx, N, tau, range_mm)
        if qq.min() > Q_ZERO:
            keep[pi] = 1
            continue
        keep[pi] = 0
        data[pi] = qq
        cropped += frac
        used += 1
    return TrimBake(int(N), float(range_mm), float(tau_mm), data, keep,
                    float(cropped / max(P, 1)),
                    {"patches": int(P), "trim_patches": int(used),
                     "all_keep_patches": int(P - used),
                     "cropped_fraction": float(cropped / max(P, 1))})


def decode(q: np.ndarray, range_mm: float = TRIM_RANGE_MM) -> np.ndarray:
    return np.asarray(q, dtype=np.float64) / 255.0 * (2.0 * range_mm) - range_mm


def sample_trim(field: np.ndarray, u: np.ndarray, v: np.ndarray,
                range_mm: float = TRIM_RANGE_MM) -> np.ndarray:
    """双线性读取 N×N 裁剪场（格点覆盖 [0,1]），返回 mm。"""
    f = decode(field, range_mm)
    n = f.shape[0]
    x = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0) * (n - 1)
    y = np.clip(np.asarray(v, dtype=np.float64), 0.0, 1.0) * (n - 1)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = np.minimum(x0 + 1, n - 1)
    y1 = np.minimum(y0 + 1, n - 1)
    fx = x - x0
    fy = y - y0
    return (f[y0, x0] * (1 - fx) * (1 - fy) + f[y0, x1] * fx * (1 - fy)
            + f[y1, x0] * (1 - fx) * fy + f[y1, x1] * fx * fy)


def render_clipped(view_ctrl: np.ndarray, cam, trim: np.ndarray,
                   all_keep: np.ndarray, range_mm: float,
                   steps: int = 40) -> dict:
    """离线参考：把带裁剪的面片曲面点采样进 z-buffer。

    返回 depth (H,W, inf 未覆盖)、patch (H,W, -1 未覆盖)。不经过 sru.core.golden。
    """
    from ..core import patch as patch_mod

    h, w = int(cam.height), int(cam.width)
    depth = np.full((h, w), np.inf, dtype=np.float64)
    pid = np.full((h, w), -1, dtype=np.int64)
    focal = float(cam.focal)
    near = float(cam.near)
    us = np.linspace(0.0, 1.0, int(steps))
    U, V = np.meshgrid(us, us, indexing="xy")
    flat_depth = depth.reshape(-1)
    flat_pid = pid.reshape(-1)
    us0 = np.linspace(0.0, 1.0, 7)
    U0, V0 = np.meshgrid(us0, us0, indexing="xy")
    for p in range(view_ctrl.shape[0]):
        ctrl_p = view_ctrl[p]
        # 自适应采样密度：先粗采样估屏幕跨度，再按每像素 ~1.5 个点细采样，
        # 避免大面片（脸部镜头下跨 100+ px）出现点采样空洞。
        p0 = patch_mod.eval_float(ctrl_p, U0, V0, basis="bezier")
        z0 = -p0[..., 2]
        okz = z0 > near
        if not okz.any():
            continue
        sx0 = w * 0.5 + focal * p0[..., 0][okz] / z0[okz]
        sy0 = h * 0.5 - focal * p0[..., 1][okz] / z0[okz]
        span = max(float(sx0.max() - sx0.min()), float(sy0.max() - sy0.min()))
        n = int(np.clip(1.6 * span, 8, 96))
        if n != steps:
            uu = np.linspace(0.0, 1.0, n)
            Ug, Vg = np.meshgrid(uu, uu, indexing="xy")
        else:
            Ug, Vg = U, V
        pts = patch_mod.eval_float(ctrl_p, Ug, Vg, basis="bezier")
        ok = np.ones(Ug.shape, dtype=bool)
        if not int(all_keep[p]):
            tv = sample_trim(trim[p], Ug, Vg, range_mm)
            ok = tv >= 0.0
            if not ok.any():
                continue
        xs = pts[..., 0][ok]
        ys = pts[..., 1][ok]
        zs = pts[..., 2][ok]
        dep = -zs
        valid = dep > near
        if not valid.any():
            continue
        safe = np.where(valid, dep, 1.0)
        px = np.floor(w * 0.5 + focal * xs / safe).astype(np.int64)
        py = np.floor(h * 0.5 - focal * ys / safe).astype(np.int64)
        valid = valid & (px >= 0) & (px < w) & (py >= 0) & (py < h)
        if not valid.any():
            continue
        idx = py[valid] * w + px[valid]
        dv = dep[valid]
        order = np.lexsort((dv, idx))
        idx_s = idx[order]
        dv_s = dv[order]
        first = np.concatenate(([True], idx_s[1:] != idx_s[:-1]))
        idx_u = idx_s[first]
        dv_u = dv_s[first]
        better = dv_u < flat_depth[idx_u]
        if better.any():
            sel = idx_u[better]
            flat_depth[sel] = dv_u[better]
            flat_pid[sel] = p
    return {"depth": depth, "patch": pid, "coverage": np.isfinite(depth)}


def control_points_from_units(units) -> np.ndarray:
    """拟合后的单元 -> 世界坐标 (P,4,4,3) 面片控制点（离线参考用）。"""
    out = []
    for u in units:
        if u.quads.shape[0] == 0:
            continue
        st = build_stencils(np.asarray(u.vertices, dtype=np.float64),
                            np.asarray(u.quads, dtype=np.int64))
        out.append(apply_stencils_float(np.asarray(u.vertices, dtype=np.float64), st))
    if not out:
        return np.zeros((0, 4, 4, 3), dtype=np.float64)
    return np.concatenate(out, axis=0)


def to_view(ctrl_world: np.ndarray, cam) -> np.ndarray:
    """世界控制点 -> 视图空间（与 eval/golden 的相机约定一致）。"""
    c = np.asarray(ctrl_world, dtype=np.float64)
    flat = c.reshape(-1, 3)
    h = np.concatenate([flat, np.ones((flat.shape[0], 1))], axis=1)
    v = (h @ np.asarray(cam.view, dtype=np.float64).T)[:, :3]
    return v.reshape(c.shape)
