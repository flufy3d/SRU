"""M2.4 面片拟合：最小二乘只优化控制笼顶点（离线工具，允许浮点）。

  S(u,v) = Bézier(A · P)，A 是 Loop–Schaefer 模板（sru.asset.stencil）。
  未知数 P 是控制笼顶点；每片取 8×8 采样，对应点是原网格上的最近点，
  用法线一致性过滤掉落到背面/邻近层的错误对应。解稀疏正规方程
  (M^T M + λI) P = M^T T + λP0，重复若干次更新对应。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np

from .cage import CageUnit, load_units
from .purequad import closest_points_and_normals
from .stencil import StencilMesh, WEIGHT_ONE, build_stencils

try:
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    from scipy.spatial import cKDTree
except Exception:  # pragma: no cover
    coo_matrix = None
    spsolve = None
    cKDTree = None


def bezier_basis(t: np.ndarray) -> np.ndarray:
    t = np.asarray(t, dtype=np.float64)
    s = 1.0 - t
    return np.stack([s ** 3, 3 * t * s ** 2, 3 * t * t * s, t ** 3], axis=-1)


def bezier_samples(n: int = 8):
    t = np.linspace(0.0, 1.0, int(n))
    Bu = bezier_basis(t)
    Bv = bezier_basis(t)
    # 顺序：v 行优先，u 内层；与 C[v,u] 的 reshape(16) 对齐
    B = np.einsum("vi,uj->vuij", Bv, Bu).reshape(-1, 16)
    U, V = np.meshgrid(t, t)  # shape (n,n): U[x?]
    return B, U, V


def patch_A(st: StencilMesh, p: int) -> Tuple[np.ndarray, np.ndarray]:
    """返回该片的 A (16,K) 浮点权重和邻域全局顶点索引。"""
    K = len(st.patch_neighbors[p])
    A = np.zeros((16, K), dtype=np.float64)
    for k in range(16):
        rid = int(st.patch_row_template[p, k])
        idx = st.patch_row_local[p][k]
        w = st.row_template_weights[rid]
        A[k, idx] += w.astype(np.float64) / float(WEIGHT_ONE)
    return A, st.patch_neighbors[p]


def compute_C(P: np.ndarray, st: StencilMesh) -> np.ndarray:
    """笼顶点 -> 每片 16 个 Bézier 控制点 (P,4,4,3)。"""
    out = np.zeros((st.num_patches, 16, 3), dtype=np.float64)
    for p in range(st.num_patches):
        A, neigh = patch_A(st, p)
        out[p] = A @ P[neigh]
    return out.reshape(st.num_patches, 4, 4, 3)


def build_M(st: StencilMesh, n_samples: int = 8):
    """构建采样矩阵 M (patches*S, V)，每行是 16 个 Bézier 基 × 模板的组合。"""
    B, U, V = bezier_samples(n_samples)
    S = B.shape[0]
    P = st.num_patches
    rows = []
    cols = []
    vals = []
    for p in range(P):
        A, neigh = patch_A(st, p)
        W = B @ A  # (S, K)
        # 去掉数值上为 0 的项（角点/边点模板可能稀疏）
        nz = np.abs(W) > 1e-15
        rs = np.repeat(p * S + np.arange(S), nz.sum(axis=1))
        cs = neigh[np.nonzero(nz)[1]]
        vs = W[nz]
        rows.append(rs)
        cols.append(cs)
        vals.append(vs)
    M = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(P * S, st.num_vertices)).tocsr()
    return M, S


def nearest_targets(points: np.ndarray, ov: np.ndarray, ot: np.ndarray,
                    normals: np.ndarray | None = None, k: int = 16):
    """原网格最近点、距离、法线；points (N,3)。"""
    cp, on = closest_points_and_normals(points, ov, ot, k=k)
    dist = np.linalg.norm(points - cp, axis=1)
    keep = np.ones(points.shape[0], dtype=bool)
    if normals is not None and on.size:
        dot = np.sum(normals * on, axis=1)
        keep &= dot > 0.15
    return cp, dist, on, keep


class LayerMatcher:
    """按分量分层的最近点查询：只在自己的原分量三角形里找对应点。

    M2.4 的拟合把整个单元的三角形混在一起查最近点，上衣的躯干会吸到袖口、
    发束会吸到另一层头发上，这是「上衣鼓包、头发成板」的主要原因之一。
    """

    def __init__(self, ov: np.ndarray, ot: np.ndarray, orig_comp: np.ndarray | None,
                 k: int = 16):
        from scipy.spatial import cKDTree

        self.ov = np.asarray(ov, dtype=np.float64)
        self.ot = np.asarray(ot, dtype=np.int64)
        self.k = int(k)
        self.layers: dict[int, dict] = {}
        if orig_comp is None or self.ot.shape[0] == 0:
            layers = {-1: np.arange(self.ot.shape[0])}
        else:
            oc = np.asarray(orig_comp, dtype=np.int64)
            tri_comp = oc[self.ot[:, 0]]
            layers = {}
            for c in np.unique(tri_comp):
                layers[int(c)] = np.nonzero(tri_comp == c)[0]
        for c, idx in layers.items():
            tri = self.ot[idx]
            a = self.ov[tri[:, 0]]
            b = self.ov[tri[:, 1]]
            cc = self.ov[tri[:, 2]]
            cen = (a + b + cc) / 3.0
            self.layers[c] = {"a": a, "b": b, "c": cc, "tree": cKDTree(cen),
                              "n": int(tri.shape[0])}

    def query(self, points: np.ndarray, comp: np.ndarray):
        """points (N,3) 与每个点的分量编号 comp (N,)；返回 (cp, dist, normal, ok)。"""
        from .quadcheck import _closest_points_multi

        pts = np.asarray(points, dtype=np.float64)
        comp = np.asarray(comp, dtype=np.int64)
        cp = np.zeros_like(pts)
        on = np.zeros_like(pts)
        dist = np.full(pts.shape[0], np.inf)
        ok = np.zeros(pts.shape[0], dtype=bool)
        for c in np.unique(comp):
            sel = comp == c
            layer = self.layers.get(int(c))
            if layer is None:
                layer = self.layers.get(-1)
            if layer is None:
                continue
            p = pts[sel]
            kk = min(self.k, layer["n"])
            dd, ii = layer["tree"].query(p, k=kk)
            if kk == 1:
                ii = ii[:, None]
            best = np.full(p.shape[0], np.inf)
            bp = np.zeros_like(p)
            bn = np.zeros_like(p)
            for j in range(kk):
                col = ii[:, j]
                cpt, dj = _closest_points_multi(p, layer["a"][col], layer["b"][col],
                                                layer["c"][col])
                take = dj < best
                best[take] = dj[take]
                bp[take] = cpt[take]
                tn = np.cross(layer["b"][col] - layer["a"][col],
                              layer["c"][col] - layer["a"][col])
                ln = np.linalg.norm(tn, axis=1)
                ln[ln < 1e-30] = 1.0
                bn[take] = (tn / ln[:, None])[take]
            cp[sel] = bp
            on[sel] = bn
            dist[sel] = best
            ok[sel] = True
        return cp, dist, on, ok


def sample_normals(C: np.ndarray, n_samples: int = 8) -> np.ndarray:
    """从 Bézier 控制点差分得到采样点法线（浮点，仅拟合过滤用）。"""
    P = C.shape[0]
    t = np.linspace(0.0, 1.0, n_samples)
    Bu = bezier_basis(t)
    Bv = bezier_basis(t)
    # 导数基（三次 -> 二次）
    s = 1.0 - t
    DB = np.stack([-3 * s ** 2, 3 * s ** 2 - 6 * t * s, 6 * t * s - 3 * t ** 2, 3 * t ** 2], axis=-1)
    out = np.zeros((P, n_samples, n_samples, 3), dtype=np.float64)
    for p in range(P):
        c = C[p]  # (4v,4u,3)
        du = np.einsum("vi,uj,ijc->vuc", Bv, DB, c)
        dv = np.einsum("vi,uj,ijc->vuc", DB, Bu, c)
        n = np.cross(du, dv)
        ln = np.linalg.norm(n, axis=-1, keepdims=True)
        ln[ln < 1e-15] = 1.0
        out[p] = n / ln
    return out.reshape(P * n_samples * n_samples, 3)


def fit_unit(u: CageUnit, n_samples: int = 8, iterations: int = 4,
             lam_rel: float = 0.5, boundary_lam_rel: float = 5.0,
             pin_boundary: bool | None = None, layer_constrained: bool = True,
             verbose: bool = False):
    """对一个单元拟合，返回 (fitted_vertices, stats)。

    - layer_constrained：每个采样点只在自己所属的原分量三角形里找对应点；
    - pin_boundary：边界顶点完全不参与求解（笼边界已按原边界弧长重采样）。
    """
    if u.orig_tris.shape[0] == 0:
        return u.vertices.copy(), {"skipped": True}
    if pin_boundary is None:
        pin_boundary = bool(getattr(u, "pin_boundary", False))
    st = build_stencils(u.vertices, u.quads)
    M, S = build_M(st, n_samples=n_samples)
    P0 = u.vertices.copy()
    P = P0.copy()
    V = P.shape[0]
    MtM = (M.T @ M).tocsr()
    diag = MtM.diagonal()
    base = float(np.mean(diag[diag > 0])) if np.any(diag > 0) else 1.0
    reg = max(1e-9, lam_rel * base)
    # 边界顶点（只被一个面使用的边）
    from collections import Counter
    cnt = Counter()
    for f in u.quads:
        for i in range(4):
            a, b = int(f[i]), int(f[(i + 1) % 4])
            cnt[(a, b) if a < b else (b, a)] += 1
    bmask = np.zeros(V, dtype=bool)
    for (a, b), c in cnt.items():
        if c == 1:
            bmask[a] = True
            bmask[b] = True
    reg_vec = np.full(V, reg)
    reg_vec[bmask] = max(reg, boundary_lam_rel * base)

    # 分层面板：每个面片属于哪个原分量（邻域顶点分量投票）
    patch_comp = None
    matcher = None
    if layer_constrained and u.cage_comp is not None:
        cage_comp = np.asarray(u.cage_comp, dtype=np.int64)
        patch_comp = np.zeros(st.num_patches, dtype=np.int64)
        for p, neigh in enumerate(st.patch_neighbors):
            vals, counts = np.unique(cage_comp[neigh], return_counts=True)
            patch_comp[p] = int(vals[int(np.argmax(counts))])
        matcher = LayerMatcher(u.orig_vertices, u.orig_tris,
                               getattr(u, "orig_comp", None), k=16)
    row_comp = None
    if patch_comp is not None:
        row_comp = np.repeat(patch_comp, S)

    def targets(pts, nrm):
        if matcher is not None:
            cp, dist, on, ok = matcher.query(pts, row_comp)
            keep = ok.copy()
            if nrm is not None and on.size:
                keep &= np.sum(nrm * on, axis=1) > 0.15
            return cp, dist, on, keep
        return nearest_targets(pts, u.orig_vertices, u.orig_tris, normals=nrm)

    # 固定集（边界钉住）
    fixed = bmask if pin_boundary else np.zeros(V, dtype=bool)
    free = ~fixed
    free_idx = np.nonzero(free)[0]
    if free_idx.size == 0:
        return P0, {"skipped": True, "pinned": int(fixed.sum())}
    MtM_ff = MtM[free][:, free].tocsc()
    MtM_fb = MtM[free][:, fixed]
    reg_free = reg_vec[free_idx]
    A = (MtM_ff + coo_matrix((reg_free, (np.arange(free_idx.size), np.arange(free_idx.size))),
                             shape=(free_idx.size, free_idx.size))).tocsc()
    fixed_rhs = np.asarray(MtM_fb @ P0[fixed]) if fixed.any() else np.zeros((free_idx.size, 3))
    if fixed_rhs.ndim == 1:
        fixed_rhs = np.zeros((free_idx.size, 3))

    B, U, Vg = bezier_samples(n_samples)
    last_keep = None
    med_before = None
    for it in range(iterations):
        C = compute_C(P, st)
        pts = np.asarray(M @ P)
        nrm = sample_normals(C, n_samples=n_samples)
        cp, dist, on, keep = targets(pts, nrm)
        if np.any(keep):
            lim = max(1e-4, float(np.percentile(dist[keep], 99.0)) * 2.0)
            keep &= dist < lim
        if not np.any(np.isfinite(dist)):
            return P0, {"skipped": True, "reason": "no layer match"}
        if keep.sum() < 32:
            keep = np.ones_like(keep)
        med_before = float(np.median(dist[keep]))
        P_prev = P.copy()
        Mk = M[keep]
        T = cp[keep]
        MtT = Mk.T @ T
        for c in range(3):
            rhs = np.asarray(MtT[:, c]).reshape(-1)[free_idx] + reg_free * P0[free_idx, c] \
                - fixed_rhs[:, c]
            sol = spsolve(A, rhs)
            P[free_idx, c] = np.asarray(sol, dtype=np.float64)
        # 信任域：每个顶点每轮最多移动约一个笼边；防止薄片翻折/飞点。
        edge_len = []
        for f in u.quads:
            for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[3]), (f[3], f[0])):
                edge_len.append(float(np.linalg.norm(P_prev[int(a)] - P_prev[int(b)])))
        med_edge = float(np.median(edge_len)) if edge_len else 1e-3
        lim = max(5e-4, 1.0 * med_edge)
        step = P - P_prev
        n = np.linalg.norm(step, axis=1)
        scale = np.minimum(1.0, lim / np.maximum(n, 1e-12))
        P_sol = P_prev + step * scale[:, None]
        alpha = 1.0
        accepted = False
        for _ in range(5):
            P_try = P_prev + alpha * (P_sol - P_prev)
            pts_try = np.asarray(M @ P_try)
            C_try = compute_C(P_try, st)
            nrm_try = sample_normals(C_try, n_samples=n_samples)
            _, dist_try, _, keep_try = targets(pts_try, nrm_try)
            if keep_try.sum() >= 32:
                med_try = float(np.median(dist_try[keep_try]))
            else:
                med_try = float("inf")
            if med_try <= med_before * 1.005:
                P = P_try
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            P = P_prev
            if verbose:
                print(f"    iter {it}: line search rejected, stop")
            break
        if verbose:
            print(f"    iter {it}: keep {int(keep.sum())}/{keep.size} "
                  f"median {med_try*1000:.3f} mm (before {med_before*1000:.3f})")
    # 最终误差
    C = compute_C(P, st)
    pts = np.asarray(M @ P)
    nrm = sample_normals(C, n_samples=n_samples)
    cp, dist, on, keep = targets(pts, nrm)
    stats = {
        "forward_median_mm": float(np.median(dist[keep]) * 1000.0),
        "forward_p95_mm": float(np.percentile(dist[keep], 95) * 1000.0),
        "forward_max_mm": float(np.max(dist[keep]) * 1000.0),
        "samples": int(keep.sum()),
        "kept_ratio": float(keep.mean()),
        "pinned_boundary": int(fixed.sum()),
        "layer_constrained": bool(matcher is not None),
    }
    return P, stats


def evaluate_unit(u: CageUnit, P: np.ndarray, n_samples: int = 12,
                  reverse_samples: int = 3000, seed: int = 0):
    """双向误差：面片->原网格、原网格->面片（点云最近点）。"""
    if u.orig_tris.shape[0] == 0:
        return {"forward_median_mm": 0.0, "forward_p95_mm": 0.0, "forward_max_mm": 0.0,
                "reverse_median_mm": 0.0, "reverse_p95_mm": 0.0, "reverse_max_mm": 0.0,
                "patches": int(u.quads.shape[0]), "control_points": int(P.shape[0]),
                "skipped": True}
    st = build_stencils(P, u.quads)
    B, U, V = bezier_samples(n_samples)
    # 正向
    fwd = []
    cloud = []
    for p in range(st.num_patches):
        A, neigh = patch_A(st, p)
        C = A @ P[neigh]
        pts = (B @ C).reshape(-1, 3)
        fwd.append(pts)
        cloud.append(pts)
    fwd_pts = np.concatenate(fwd, axis=0)
    _, dfwd, _, keep = nearest_targets(fwd_pts, u.orig_vertices, u.orig_tris,
                                       normals=None)
    # 反向：原网格面积加权采样 -> 面片点云 KD 树
    ov, ot = u.orig_vertices, u.orig_tris
    a = ov[ot[:, 0]]; b = ov[ot[:, 1]]; c = ov[ot[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    rng = np.random.default_rng(seed)
    prob = area / max(float(area.sum()), 1e-30)
    prob = prob / max(float(prob.sum()), 1e-30)
    idx = rng.choice(len(ot), size=min(reverse_samples, len(ot)), p=prob)
    r1 = np.sqrt(rng.random(len(idx)))
    r2 = rng.random(len(idx))
    q = ((1 - r1)[:, None] * ov[ot[idx, 0]] +
         (r1 * (1 - r2))[:, None] * ov[ot[idx, 1]] +
         (r1 * r2)[:, None] * ov[ot[idx, 2]])
    cloud_pts = np.concatenate(cloud, axis=0)
    tree = cKDTree(cloud_pts)
    drev, _ = tree.query(q, k=1)
    return {
        "forward_median_mm": float(np.median(dfwd) * 1000.0),
        "forward_p95_mm": float(np.percentile(dfwd, 95) * 1000.0),
        "forward_max_mm": float(np.max(dfwd) * 1000.0),
        "reverse_median_mm": float(np.median(drev) * 1000.0),
        "reverse_p95_mm": float(np.percentile(drev, 95) * 1000.0),
        "reverse_max_mm": float(np.max(drev) * 1000.0),
        "patches": int(st.num_patches),
        "control_points": int(st.num_vertices),
    }


def run_fit(budget: int, out_root: Path | None = None, units: List[CageUnit] | None = None,
            n_samples: int = 8, iterations: int = 4, verbose: bool = True):
    root = Path(__file__).resolve().parents[2]
    out_root = Path(out_root) if out_root is not None else root / "tmp" / "fit" / str(budget)
    out_root.mkdir(parents=True, exist_ok=True)
    if units is None:
        units = load_units(budget)
    summary = {"budget": budget, "units": []}
    for i, u in enumerate(units):
        if verbose:
            print(f"[{i+1}/{len(units)}] {u.safe_name} V={u.vertices.shape[0]} Q={u.quads.shape[0]}", flush=True)
        if getattr(u, "no_fit", False):
            # M2.4g：条带笼已按 (s,t) 参数在模板曲面上最小二乘拟合，禁止最近点拟合
            P = np.asarray(u.vertices, dtype=np.float64).copy()
            stats = {"skipped": True, "reason": "ribbon pre-fit"}
        else:
            P, stats = fit_unit(u, n_samples=n_samples, iterations=iterations, verbose=verbose)
        # 口内小件的前后关系保护：控制点的 +z（朝向镜头）不得越过初始笼
        # 顶点 0.3 mm 以上。笼顶点在原始口内表面上，这条上限保证面片曲面
        # 不会鼓到嘴唇/脸皮前面（M2.4 脸部图里「嘴像张开」的根因之一）。
        if getattr(u, "group", "") == "mouth" and "lip" not in u.safe_name:
            P = np.asarray(P, dtype=np.float64).copy()
            P[:, 2] = np.minimum(P[:, 2], np.asarray(u.vertices)[:, 2] + 3e-4)
            stats["z_clamped"] = True
        ev = evaluate_unit(u, P)
        np.savez(out_root / f"{u.safe_name}.npz", vertices=P, quads=u.quads,
                 target=np.int32(u.target))
        row = {"safe_name": u.safe_name, "category": u.category, "group": u.group,
               "control_points": int(P.shape[0]), "patches": int(u.quads.shape[0]),
               **stats, **ev}
        summary["units"].append(row)
        if verbose:
            print(f"    -> fwd med {ev['forward_median_mm']:.3f} mm, "
                  f"rev med {ev['reverse_median_mm']:.3f} mm", flush=True)
    (out_root / "_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                            encoding="utf-8")
    return summary


def surface_error(vertices: np.ndarray, quads: np.ndarray, ov: np.ndarray,
                  ot: np.ndarray, n_samples: int = 4) -> dict:
    """不拟合，直接量「笼顶点导出的面片曲面」到原网格的距离（中位/95%，mm）。

    用于在几种笼路线之间做选择（规则网格 vs 模板路线）。
    """
    if np.asarray(quads).shape[0] == 0 or np.asarray(ot).shape[0] == 0:
        return {"median_mm": float("inf"), "p95_mm": float("inf")}
    st = build_stencils(vertices, quads)
    M, S = build_M(st, n_samples=n_samples)
    pts = np.asarray(M @ np.asarray(vertices, dtype=np.float64))
    cp, dist, _, keep = nearest_targets(pts, ov, ot, normals=None)
    if not np.any(np.isfinite(dist)):
        return {"median_mm": float("inf"), "p95_mm": float("inf")}
    d = dist[np.isfinite(dist)]
    return {"median_mm": float(np.median(d) * 1000.0),
            "p95_mm": float(np.percentile(d, 95) * 1000.0)}
