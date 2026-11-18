#!/usr/bin/env python
"""M2.61 误差驱动的局部细分（全四边形 3-refinement 过渡模板）。

起点是 QuadriFlow 出的**粗**均匀四边形网格（80 / 120 / 160 片），然后循环：

1. 当前四边形笼 → 极限曲面（Catmull–Clark，与编译器同一套模板）；
2. 误差：`原网格顶点 → 笼极限曲面采样点` 的**反向距离**（被抹掉的角/耳/蹄在这里很大）
   与 `笼曲面采样点 → 原网格` 的**正向距离**（位移贴图能补回一部分，按系数折掉）取大，
   反向距离按最近采样点归属到面片；
3. 选误差最大的若干面片，把它们的**顶点**标为「要细分」（3-refinement 以顶点为标记单位），
   标记比例用「预测新片数 ≤ 目标」反解，保证不超目标；
4. **3-refinement 过渡模板**：被标记顶点相连的边一律在 1/3、2/3 处插点；每个面按
   「有几条边被切、切在哪」得到 8–12 个边界点的**凸多边形**（参数域里是带三分点的正方形），
   用弦把它剖成 1/3/4/5 个四边形（0/1/2邻/2对/3/4 个标记角）。全是四边形、无悬点、
   不加内部顶点，价格数只由模板引入（3 价与 5 价成对出现）。
5. 新顶点先放在父边的线性位置，再整体拟合（极限位置贴回原曲面）+ 切向松弛；
6. 直到片数达到目标（180 / 244 / 300 / 400）。

为什么是 3-refinement 而不是 2-refinement：中分（1/2）方案里「一个面只有一条边被切」
在四边形下不可解（边界段数 5 是奇数，4F = B + 2E 无解），2-refinement 要靠成对处理；
3-refinement 每条被切的边插 **两个** 点，任何标记组合都自动协调（Schneiders 1996）。

规范（`docs/spec/primitive-fd-bicubic-v0.md`）对拓扑的限制：只接受四边面（含退化四边面
`[a,b,c,c]`）、价数由模板推导（`n(n+5)` 分母，任意 n 均可，实测只需 3/4/5）、
折痕/边界是纯编译期信息。本模块**不产生退化四边面**，也不产生价数 2 或 ≥6 的点。

如果这套做法被采纳，落点：
- 细分模板 → `sru/asset/purequad.py`（或新建 `sru/asset/refine.py`）
- 误差驱动的标记 → 建笼入口（`generic.build_cage` 的「按误差分配」分支）
"""

from __future__ import annotations

import numpy as np

THIRD = 1.0 / 3.0
TWO_THIRD = 2.0 / 3.0
FLIP_DOT = 0.2


# --------------------------------------------------------------------------- #
# 拓扑小工具
# --------------------------------------------------------------------------- #

def edge_faces(q):
    """{(a,b): [face, ...]}；退化边（a==b）不建。"""
    out = {}
    for f, row in enumerate(np.asarray(q, np.int64).reshape(-1, 4).tolist()):
        for k in range(4):
            a, b = row[k], row[(k + 1) & 3]
            if a == b:
                continue
            key = (a, b) if a < b else (b, a)
            out.setdefault(key, []).append(f)
    return out


def vertex_edges(q, n):
    out = [[] for _ in range(n)]
    for (a, b) in edge_faces(q):
        out[a].append(b)
        out[b].append(a)
    return [np.asarray(x, np.int64) for x in out]


def _area2(poly_uv):
    s = 0.0
    m = len(poly_uv)
    for i in range(m):
        x0, y0 = poly_uv[i]
        x1, y1 = poly_uv[(i + 1) % m]
        s += x0 * y1 - x1 * y0
    return 0.5 * s


# --------------------------------------------------------------------------- #
# 3-refinement：一个面的参数多边形 + 弦剖分
# --------------------------------------------------------------------------- #

_CORNER_UV = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))


def face_polygon(corners, marked):
    """面（4 个角点 id）在参数域的多边形：[(u, v, 顶点 id), ...]，逆时针。

    一条边被切 ⇔ 它的任一端点被标记。被切的边在参数 1/3、2/3 处插点（顶点 id 由
    调用方给出，`corner_uv` 只是为了形状）。返回 [(uv, id)]，id 为 None 表示新点。
    """
    poly = []
    for k in range(4):
        a, b = k, (k + 1) % 4
        ua, va = _CORNER_UV[a]
        ub, vb = _CORNER_UV[b]
        poly.append(((ua, va), int(corners[a])))
        if marked[corners[a]] or marked[corners[b]]:
            for t in (THIRD, TWO_THIRD):
                poly.append(((ua + t * (ub - ua), va + t * (vb - va)), None))
    return poly


def _quad_quality(pos, ids):
    """四边形的「方度」：面积 / 最长边²（参数域里是 1/4 左右；退化会趋近 0）。"""
    p = pos[np.asarray(ids, np.int64)]
    a = 0.5 * float(np.linalg.norm(np.cross(p[2] - p[0], p[3] - p[1])))
    el = np.linalg.norm(np.stack([p[1] - p[0], p[2] - p[1],
                                  p[3] - p[2], p[0] - p[3]]), axis=1)
    return a / max(float(el.max()) ** 2, 1e-18)


def _tile(poly, pos, memo):
    """把多边形用弦剖成四边形，**按三维形状**挑最好的一组（不是按参数域）。

    只看参数域的凸多边形不够：原网格上一条直边的三个相邻顶点（例如立方体接缝上）
    在三维里共线，参数域的「角四边形」在三维里面积是 0。所以候选剖分按
    「所有四边形的最小方度」排序，取最大者。

    返回 (tiles, quality)；tiles 是 [[id,...], ...]。
    """
    n = len(poly)
    ids = tuple(p[1] for p in poly)
    if ids in memo:
        return memo[ids]
    if n == 4:
        q = _quad_quality(pos, ids)
        memo[ids] = ([list(ids)], q)
        return memo[ids]
    best = None
    for i in range(n):
        for j in range(i + 1, n):
            if (j - i) % 2 == 0:
                continue
            A = list(range(i, j + 1))
            B = [k % n for k in range(j, j + (n - (j - i)) + 1)]
            if len(A) < 4 or len(B) < 4:
                continue
            sub_a = [poly[k] for k in A]
            sub_b = [poly[k] for k in B]
            ta, qa = _tile(sub_a, pos, memo)
            tb, qb = _tile(sub_b, pos, memo)
            q = min(qa, qb)
            if best is None or q > best[1] + 1e-15:
                best = (ta + tb, q)
    if best is None:
        raise RuntimeError("3-refinement: 多边形无法用弦剖成四边形")
    memo[ids] = best
    return best


def template_counts():
    """16 种标记组合各产出几个四边形（只与「哪几个角被标记」有关）。"""
    out = {}
    # 片数只由「几条边被切」决定（n 边形用弦剖成 n/2-1 个四边形），与具体弦的选择无关
    for m in range(16):
        mark = [bool(m >> k & 1) for k in range(4)]
        poly = face_polygon((0, 1, 2, 3), [True if x else False for x in mark])
        out[m] = len(poly) // 2 - 1
    return out


_COUNTS = None


def face_mark_key(corners, marked):
    return sum((1 << k) for k in range(4) if marked[int(corners[k])])


def predict_faces(q, marked):
    """按当前标记预测细分后的片数（精确，与 refine 的模板一致）。"""
    global _COUNTS
    if _COUNTS is None:
        _COUNTS = template_counts()
    q = np.asarray(q, np.int64).reshape(-1, 4)
    return int(sum(_COUNTS[face_mark_key(row, marked)] for row in q))


def refine(v, q, marked):
    """3-refinement。返回 (v2, q2, new_vertices, stats)。

    被切的边每一条插 2 个顶点（1/3、2/3），位置取父边的线性插值（之后整体拟合）。
    """
    v = np.asarray(v, np.float64)
    q = np.asarray(q, np.int64).reshape(-1, 4)
    marked = np.asarray(marked, bool)
    global _COUNTS
    if _COUNTS is None:
        _COUNTS = template_counts()
    # 每条被切的边 -> 两个新顶点 id（按小号端点起算）
    ept = {}
    new_pos = []
    for f, row in enumerate(q.tolist()):
        for k in range(4):
            a, b = row[k], row[(k + 1) & 3]
            if a == b or not (marked[a] or marked[b]):
                continue
            key = (a, b) if a < b else (b, a)
            if key in ept:
                continue
            pa, pb = v[key[0]], v[key[1]]
            i1 = len(v) + len(new_pos)
            new_pos.append(pa + THIRD * (pb - pa))
            new_pos.append(pa + TWO_THIRD * (pb - pa))
            ept[key] = (i1, i1 + 1)
    v2 = np.concatenate([v, np.asarray(new_pos, np.float64).reshape(-1, 3)], 0) \
        if new_pos else v.copy()
    has_new = np.zeros(len(v2), bool)
    has_new[len(v):] = True
    q2 = []
    pat = {}
    for f, row in enumerate(q.tolist()):
        corners = [int(x) for x in row]
        poly = []
        for k in range(4):
            a, b = corners[k], corners[(k + 1) % 4]
            ua, va = _CORNER_UV[k]
            ub, vb = _CORNER_UV[(k + 1) % 4]
            poly.append(((ua, va), a))
            if marked[a] or marked[b]:
                if a < b:
                    p1, p2 = ept[(a, b)]
                else:
                    p2, p1 = ept[(b, a)]
                poly.append(((ua + THIRD * (ub - ua), va + THIRD * (vb - va)), p1))
                poly.append(((ua + TWO_THIRD * (ub - ua), va + TWO_THIRD * (vb - va)), p2))
        key = face_mark_key(corners, marked)
        pat[key] = pat.get(key, 0) + 1
        tiles, _q = _tile(poly, v2, {})
        for ids in tiles:
            ids = [int(x) for x in ids]
            if len(ids) != 4 or len(set(ids)) != 4:
                raise RuntimeError("3-refinement: 模板产出了非四边形")
            q2.append(ids)
    q2 = np.asarray(q2, np.int64)
    stats = {"split_edges": len(ept), "new_vertices": len(new_pos),
             "faces_before": int(len(q)), "faces_after": int(len(q2)),
             "pattern_hist": {int(k): int(c) for k, c in sorted(pat.items())},
             "marked_vertices": int(marked.sum())}
    return v2, q2, has_new, stats


# --------------------------------------------------------------------------- #
# 极限曲面采样 / 误差
# --------------------------------------------------------------------------- #

def limit_samples(V, Q, n=8):
    """每片 n×n 个极限曲面点（Catmull–Clark，与编译器同一套模板）。返回 (P, n*n, 3)。"""
    from sru.asset.bake import patch_grid_color_points
    from sru.asset.stencil import build_stencils, patch_control_points
    V = np.asarray(V, np.float64)
    Q = np.asarray(Q, np.int64).reshape(-1, 4)
    st = build_stencils(V, Q)
    C = patch_control_points(V, st)
    G = np.stack([patch_grid_color_points(C[p], int(n)) for p in range(len(Q))], 0)
    return G.reshape(len(Q), int(n) * int(n), 3)


def face_errors(V, Q, orig_v, orig_t, n=8, w_fwd=0.5, cap_mm=48.0):
    """逐面误差（毫米）。

    返回 dict：
      `err`     —— max(反向, w_fwd × min(正向, 位移上限))，用于排序
      `rev`     —— 反向：原网格顶点到笼极限曲面采样点的距离（按最近采样点归属到面）
      `rev_p99` —— 归属到该面的原顶点的 99 分位（避免单个顶点主导）
      `fwd`     —— 正向：笼曲面采样点到原网格的距离（p95）
      `lost`    —— 该面上「反向距离 > 位移上限」的原顶点数（位移补不回来的部分）
      `far`     —— 反向距离 > 位移上限的原顶点（id）
    正向距离是位移贴图能补的程度（≤ 上限），反向距离才是「被抹掉的突出物」。
    """
    import m2_57_eval as E57
    from scipy.spatial import cKDTree
    V = np.asarray(V, np.float64)
    Q = np.asarray(Q, np.int64).reshape(-1, 4)
    ov = np.asarray(orig_v, np.float64)
    ot = np.asarray(orig_t, np.int64).reshape(-1, 3)
    G = limit_samples(V, Q, n=n)                       # (P, m, 3)
    m = G.shape[1]
    tri = ov[ot]
    tree = cKDTree(tri.mean(axis=1))
    fwd_all = E57._dist_to_tris(G.reshape(-1, 3), tri, tree, k=8)
    fwd = np.percentile(fwd_all.reshape(len(Q), m), 95, axis=1)
    # 反向：每个原顶点最近的采样点
    pts = G.reshape(-1, 3)
    t2 = cKDTree(pts)
    d, idx = t2.query(ov, k=1)
    face = (np.asarray(idx, np.int64) // m)
    dm = d * 1000.0
    rev = np.zeros(len(Q), np.float64)
    rev_p99 = np.zeros(len(Q), np.float64)
    lost = np.zeros(len(Q), np.int64)
    far = []
    order = np.argsort(face, kind="stable")
    fs = face[order]
    bounds = np.searchsorted(fs, np.arange(len(Q) + 1))
    for f in range(len(Q)):
        sel = order[bounds[f]:bounds[f + 1]]
        if sel.size == 0:
            continue
        dd = dm[sel]
        rev[f] = float(dd.max())
        rev_p99[f] = float(np.percentile(dd, 99))
        lost[f] = int((dd > cap_mm).sum())
        if lost[f]:
            far.append(sel[dd > cap_mm])
    err = np.maximum(rev, w_fwd * np.minimum(fwd, cap_mm))
    return {"err": err, "rev": rev, "rev_p99": rev_p99, "fwd": fwd,
            "lost": lost, "far": far, "rev_vertex_mm": dm, "rev_vertex_face": face}


# --------------------------------------------------------------------------- #
# 拟合 + 切向松弛
# --------------------------------------------------------------------------- #

def _reps(v, orig_v, k=8):
    from scipy.spatial import cKDTree
    tree = cKDTree(np.asarray(orig_v, np.float64))
    kk = int(min(k, len(orig_v)))
    _d, idx = tree.query(np.asarray(v, np.float64), k=kk)
    idx = np.asarray(idx, np.int64).reshape(len(v), kk)
    return [np.unique(row) for row in idx]


def project_to_surface(v, orig_v, orig_t, reps=None):
    """把每个顶点投到原网格上（只在它代表的原顶点的相邻三角形里找）。"""
    import m2_60_quadops as QO
    ov = np.asarray(orig_v, np.float64)
    ot = np.asarray(orig_t, np.int64).reshape(-1, 3)
    if reps is None:
        reps = _reps(v, ov)
    vt = QO._vertex_triangles(ot, len(ov))
    out = np.asarray(v, np.float64).copy()
    for i in range(len(out)):
        ids = np.unique(np.concatenate([vt[x] for x in reps[i]])) if len(reps[i]) else None
        if ids is None or ids.size == 0:
            continue
        out[i] = QO._closest_on_triangles(out[i], ov[ot[ids]])
    return out


def face_normals(v, q):
    p = np.asarray(v, np.float64)[np.asarray(q, np.int64)]
    nrm = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
    return nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-30)


def relax_tangential(v, q, orig_v, orig_t, reps=None, iters=2, damping=0.5):
    """沿切向的 Laplacian 松弛（法向分量去掉，再投回原曲面），减少歪斜的四边形。"""
    v = np.asarray(v, np.float64).copy()
    q = np.asarray(q, np.int64).reshape(-1, 4)
    n = len(v)
    ve = vertex_edges(q, n)
    fn = face_normals(v, q)
    vn = np.zeros((n, 3))
    np.add.at(vn, q[:, 0], fn)
    np.add.at(vn, q[:, 1], fn)
    np.add.at(vn, q[:, 2], fn)
    np.add.at(vn, q[:, 3], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-30)
    if reps is None:
        reps = _reps(v, orig_v)
    for _ in range(int(iters)):
        s = np.zeros((n, 3))
        c = np.zeros(n)
        for i in range(n):
            nb = ve[i]
            if len(nb):
                s[i] = v[nb].mean(0)
                c[i] = 1
        lap = np.where(c[:, None] > 0, s - v, 0.0)
        lap -= (lap * vn).sum(1, keepdims=True) * vn
        v_old = v
        fn0 = face_normals(v_old, q)
        for t in (1.0, 0.5):
            cand = project_to_surface(v_old + damping * t * lap, orig_v, orig_t, reps)
            fn = face_normals(cand, q)
            if float(np.min((fn * fn0).sum(1))) >= FLIP_DOT:
                v = cand
                break
    return v


def fit(v, q, orig_v, orig_t, iterations=10, reps=None):
    import m2_60_quadops as QO
    ov = np.asarray(orig_v, np.float64)
    ot = np.asarray(orig_t, np.int64).reshape(-1, 3)
    if reps is None:
        reps = _reps(v, ov)
    return QO.fit_limit_to_surface(v, q, reps, ov, ot, iterations=int(iterations))


def fit_guarded(v, q, orig_v, orig_t, iterations=10, reps=None, tries=(1.0, 0.5, 0.25, 0.0)):
    """带翻面保护的拟合：整步会让任何一个面翻过去，就把整步按 1/2、1/4 缩。

    `fit_limit_to_surface` 只保证极限位置贴到原曲面，没有翻面约束；粗网格跨过凹陷
    （腿缝、突出物的根部）时整步会把四边形拉翻。返回 (顶点, 采用的比例)。
    """
    v = np.asarray(v, np.float64)
    q = np.asarray(q, np.int64).reshape(-1, 4)
    fn0 = face_normals(v, q)
    vf = fit(v, q, orig_v, orig_t, iterations=iterations, reps=reps)
    for t in tries:
        cand = v if t == 0.0 else v + t * (vf - v)
        fn = face_normals(cand, q)
        if float(np.min((fn * fn0).sum(1))) >= FLIP_DOT:
            return cand, float(t)
    return v.copy(), 0.0


def face_areas(v, q):
    p = np.asarray(v, np.float64)[np.asarray(q, np.int64)]
    return 0.5 * np.linalg.norm(np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]), axis=1)


def face_edges(v, q):
    p = np.asarray(v, np.float64)[np.asarray(q, np.int64)]
    return np.linalg.norm(np.stack([p[:, 1] - p[:, 0], p[:, 2] - p[:, 1],
                                    p[:, 3] - p[:, 2], p[:, 0] - p[:, 3]], 1), axis=2)


def face_convex(v, q):
    """面在自己平均平面上的投影是不是凸的（排除蝴蝶结/凹四边形）。

    判据：形心必须落在每条边的同一侧（三连积 (p_{i+1}-p_i) × (c-p_i) · n > 0）。
    只用面法线翻不翻不够——蝴蝶结的法线仍可能与原法线同向，但实际覆盖面积是 0。
    三角形（参数域里的角）也要正：退化成一个点的面会被判成非凸。
    """
    p = np.asarray(v, np.float64)[np.asarray(q, np.int64)]
    n = face_normals(v, q)
    c = p.mean(1)
    ok = np.ones(len(p), bool)
    for k in range(4):
        a = p[:, k]
        b = p[:, (k + 1) & 3]
        s = np.einsum("ij,ij->i", np.cross(b - a, c - a), n)
        ok &= s > 0.0
    return ok


def polish(v, q, orig_v, orig_t, fit_iters=8, relax_iters=2):
    """拟合 + 切向松弛，带两道保护（翻面、面片塌陷）；不行就退到更保守的一档。

    返回 (顶点, 采用的档位)。档位从「拟合+松弛+再拟合」逐级退到「不动」。
    """
    v = np.asarray(v, np.float64)
    q = np.asarray(q, np.int64).reshape(-1, 4)
    fn0 = face_normals(v, q)
    a0 = np.maximum(face_areas(v, q), 1e-18)
    e0 = face_edges(v, q).min(1)
    plans = [(fit_iters, relax_iters), (fit_iters, 0),
             (max(2, fit_iters // 2), 0), (0, 0)]
    for fi, ri in plans:
        c = v
        if fi:
            c, _t = fit_guarded(c, q, orig_v, orig_t, iterations=fi)
        if ri:
            c = relax_tangential(c, q, orig_v, orig_t, iters=ri)
            if fi:
                c, _t = fit_guarded(c, q, orig_v, orig_t,
                                    iterations=max(2, fi // 2))
        if fi == 0:
            return v.copy(), "none"
        fn = face_normals(c, q)
        ar = face_areas(c, q) / a0
        er = face_edges(c, q).min(1) / e0
        if (float(np.min((fn * fn0).sum(1))) >= FLIP_DOT
                and float(ar.min()) > 0.25 and float(er.min()) > 0.3
                and bool(face_convex(c, q).all())):
            return c, f"fit{fi}+relax{ri}"
    return v.copy(), "none"


def quad_quality(v, q):
    """四边形质量：长宽比 p50/p95、相邻二面角 >90° 比例、翻面数、价数直方图。"""
    v = np.asarray(v, np.float64)
    q = np.asarray(q, np.int64).reshape(-1, 4)
    p = v[q]
    el = np.linalg.norm(np.stack([p[:, 1] - p[:, 0], p[:, 2] - p[:, 1],
                                  p[:, 3] - p[:, 2], p[:, 0] - p[:, 3]], 1), axis=2)
    asp = el.max(1) / np.maximum(el.min(1), 1e-12)
    a2 = np.linalg.norm(np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]), axis=1)
    bad = a2 < 1e-12
    convex = face_convex(v, q)
    fn = face_normals(v, q)
    ef = edge_faces(q)
    dots = []
    for key, fl in ef.items():
        if len(fl) == 2:
            dots.append(float(fn[fl[0]] @ fn[fl[1]]))
    dots = np.asarray(dots) if dots else np.ones(1)
    deg = np.bincount(np.unique(np.sort(np.concatenate(
        [q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]]), 1), axis=0).ravel(),
        minlength=len(v))
    used = np.bincount(q.ravel(), minlength=len(v)) > 0
    hist = {int(k): int(c) for k, c in zip(*np.unique(deg[used], return_counts=True))}
    return {"aspect_p50": float(np.percentile(asp, 50)),
            "aspect_p95": float(np.percentile(asp, 95)),
            "aspect_max": float(asp.max()),
            "dihedral_p50_deg": float(np.degrees(np.arccos(np.clip(np.median(dots), -1, 1)))),
            "dihedral_gt90": float((dots < 0).mean()),
            "degenerate_faces": int(bad.sum()),
            "nonconvex_faces": int((~convex).sum()),
            "valence_hist": hist,
            "irregular": int(sum(c for k, c in hist.items() if k != 4)),
            "vertices": int(used.sum())}
