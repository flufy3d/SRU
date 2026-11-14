"""M2.3 补充：纯四边控制笼（离线工具，允许浮点）。

流程：
  1. Blender 端把原单元减面 + 三角配对，得到一个较粗的混合网格（四边为主）。
  2. 这里做一次纯拓扑的 Catmull-Clark 式细分：每个四边面 -> 4 个四边面，
     三角形 -> 3 个四边面；新顶点取线性位置（原点、边中点、面重心），不做平滑。
     结果一定纯四边，且一个四边面对应 M2.4 的一个面片。
  3. 所有顶点投影回原网格表面（精确点到三角形最近点）。
  4. 少量切向松弛：只移动内部顶点，沿切平面平均一环邻居，再重新投影；
     边界顶点固定，保住轮廓。

坐标与 M2.3 相同：VRM 静止姿态，y 轴朝上，米，世界坐标。
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

try:  # scipy 在 requirements.txt 中
    from scipy.spatial import cKDTree
except Exception:  # pragma: no cover
    cKDTree = None

from .quadcheck import _closest_points_multi


def cc_linear_subdivide(vertices: np.ndarray, quads: np.ndarray, tris: np.ndarray):
    """一次纯拓扑 Catmull-Clark 细分（线性位置），返回纯四边网格。

    新顶点数 = V + E + F；新面数 = 4*Q + 3*T。插入顺序固定：
    原顶点、边点（按面遍历首次出现顺序）、面点（四边面在前，三角形在后）。
    """
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    q = np.asarray(quads, dtype=np.int64).reshape(-1, 4)
    t = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    faces = [list(map(int, row)) for row in q] + [list(map(int, row)) for row in t]
    if not faces:
        return v.copy(), np.zeros((0, 4), dtype=np.int32)

    edge_index: dict[Tuple[int, int], int] = {}
    edge_ends: list[Tuple[int, int]] = []
    for f in faces:
        m = len(f)
        for i in range(m):
            a, b = f[i], f[(i + 1) % m]
            key = (a, b) if a < b else (b, a)
            if key not in edge_index:
                edge_index[key] = len(edge_ends)
                edge_ends.append(key)

    face_points = np.array([v[f].mean(axis=0) for f in faces], dtype=np.float64)
    edge_points = np.array([(v[a] + v[b]) * 0.5 for a, b in edge_ends], dtype=np.float64)
    out_v = np.concatenate([v, edge_points, face_points], axis=0)

    ep_off = v.shape[0]
    fp_off = v.shape[0] + len(edge_ends)
    out_q = np.empty((4 * q.shape[0] + 3 * t.shape[0], 4), dtype=np.int32)
    k = 0
    for fi, f in enumerate(faces):
        m = len(f)
        for i in range(m):
            a = f[i]
            b = f[(i + 1) % m]
            c = f[(i - 1) % m]
            e_next = ep_off + edge_index[(a, b) if a < b else (b, a)]
            e_prev = ep_off + edge_index[(a, c) if a < c else (c, a)]
            out_q[k] = (a, e_next, fp_off + fi, e_prev)
            k += 1
    return out_v, out_q


def closest_points_and_normals(points: np.ndarray, vertices: np.ndarray, tris: np.ndarray,
                               k: int = 32):
    """精确点到三角形最近点 + 该三角形法线（单位向量）。"""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    t = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    if p.shape[0] == 0 or t.shape[0] == 0:
        return p.copy(), np.zeros_like(p)
    a = v[t[:, 0]]
    b = v[t[:, 1]]
    c = v[t[:, 2]]
    cen = (a + b + c) / 3.0
    if cKDTree is None:  # pragma: no cover
        # 暴力兜底（只在没有 scipy 时走）
        best = np.full(p.shape[0], np.inf)
        bp = np.zeros_like(p)
        bt = np.zeros(p.shape[0], dtype=np.int64)
        for j in range(t.shape[0]):
            cp, dj = _closest_points_multi(p, np.broadcast_to(a[j], p.shape),
                                           np.broadcast_to(b[j], p.shape),
                                           np.broadcast_to(c[j], p.shape))
            take = dj < best
            best[take] = dj[take]
            bp[take] = cp[take]
            bt[take] = j
    else:
        tree = cKDTree(cen)
        kk = min(max(1, int(k)), t.shape[0])
        dd, ii = tree.query(p, k=kk)
        if kk == 1:
            ii = ii[:, None]
        best = np.full(p.shape[0], np.inf)
        bp = np.zeros_like(p)
        bt = np.zeros(p.shape[0], dtype=np.int64)
        for j in range(kk):
            col = ii[:, j]
            cp, dj = _closest_points_multi(p, a[col], b[col], c[col])
            take = dj < best
            best[take] = dj[take]
            bp[take] = cp[take]
            bt[take] = col[take]
    n = np.cross(b[bt] - a[bt], c[bt] - a[bt])
    ln = np.linalg.norm(n, axis=1)
    ln[ln < 1e-30] = 1.0
    n = n / ln[:, None]
    return bp, n


def boundary_vertex_mask(n_vertices: int, quads: np.ndarray) -> np.ndarray:
    """边界顶点 = 只被一个四边面使用的边上的顶点。"""
    from collections import Counter

    cnt: Counter = Counter()
    q = np.asarray(quads, dtype=np.int64).reshape(-1, 4)
    for row in q:
        for i in range(4):
            a, b = int(row[i]), int(row[(i + 1) % 4])
            cnt[(a, b) if a < b else (b, a)] += 1
    mask = np.zeros(int(n_vertices), dtype=bool)
    for (a, b), c in cnt.items():
        if c == 1:
            mask[a] = True
            mask[b] = True
    return mask


def one_ring_adjacency(n_vertices: int, quads: np.ndarray) -> list[list[int]]:
    adj: list[list[int]] = [[] for _ in range(int(n_vertices))]
    for row in np.asarray(quads, dtype=np.int64).reshape(-1, 4):
        for i in range(4):
            a, b = int(row[i]), int(row[(i + 1) % 4])
            if b not in adj[a]:
                adj[a].append(b)
                adj[b].append(a)
    return adj


def project_and_relax(vertices: np.ndarray, quads: np.ndarray,
                      orig_vertices: np.ndarray, orig_tris: np.ndarray,
                      iterations: int = 6, omega: float = 0.5):
    """投影到原表面 + 切向松弛；边界顶点固定。返回 (新顶点, 法线, 边界掩码)。"""
    ref_n = vertex_normals(vertices, quads)
    p, _ = closest_points_consistent(vertices, ref_n, orig_vertices, orig_tris)
    bmask = boundary_vertex_mask(p.shape[0], quads)
    adj = one_ring_adjacency(p.shape[0], quads)

    # 预计算每个顶点的一环平均矩阵的索引（顶点数很小，直接循环即可）
    for _ in range(max(0, int(iterations))):
        avg = np.empty_like(p)
        for i in range(p.shape[0]):
            nb = adj[i]
            avg[i] = p[nb].mean(axis=0) if nb else p[i]
        ref_n = vertex_normals(p, quads)
        d = avg - p
        d -= ref_n * np.sum(ref_n * d, axis=1, keepdims=True)
        p = p + float(omega) * d
        free = ~bmask
        if free.any():
            p[free], _ = closest_points_consistent(p[free], ref_n[free],
                                                   orig_vertices, orig_tris)
    p, n = closest_points_and_normals(p, orig_vertices, orig_tris)
    return p, n, bmask


def cage_stats(vertices: np.ndarray, quads: np.ndarray) -> dict:
    """纯四边笼的快速统计。"""
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    q = np.asarray(quads, dtype=np.int64).reshape(-1, 4)
    if q.size == 0:
        return {"vertices": int(v.shape[0]), "quads": 0, "boundary_vertices": 0,
                "valence": {}}
    bm = boundary_vertex_mask(v.shape[0], q)
    val = np.zeros(v.shape[0], dtype=np.int64)
    seen = set()
    for row in q:
        for i in range(4):
            a, b = int(row[i]), int(row[(i + 1) % 4])
            key = (a, b) if a < b else (b, a)
            if key in seen:
                continue
            seen.add(key)
            val[a] += 1
            val[b] += 1
    hist = {int(k): int(c) for k, c in zip(*np.unique(val[val > 0], return_counts=True))}
    return {
        "vertices": int(v.shape[0]),
        "quads": int(q.shape[0]),
        "boundary_vertices": int(bm.sum()),
        "valence": hist,
    }


def merge_cages(cages: list[Tuple[np.ndarray, np.ndarray]]):
    """把多个纯四边笼（顶点, 四边面）拼成一个，顶点索引整体偏移。"""
    vs = []
    qs = []
    off = 0
    for v, q in cages:
        v = np.asarray(v, dtype=np.float64).reshape(-1, 3)
        q = np.asarray(q, dtype=np.int64).reshape(-1, 4)
        vs.append(v)
        qs.append(q + off)
        off += v.shape[0]
    if not vs:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 4), dtype=np.int32)
    return np.concatenate(vs, axis=0), np.concatenate(qs, axis=0).astype(np.int32)


def _triangulate_faces(quads: np.ndarray, tris: np.ndarray) -> np.ndarray:
    q = np.asarray(quads, dtype=np.int64).reshape(-1, 4)
    t = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    out = [t]
    if q.size:
        out.append(q[:, [0, 1, 2]])
        out.append(q[:, [0, 2, 3]])
    return np.concatenate(out, axis=0) if out else np.zeros((0, 3), dtype=np.int64)


def cluster_decimate(vertices: np.ndarray, quads: np.ndarray, tris: np.ndarray,
                     target_vertices: int, orig_vertices: np.ndarray | None = None,
                     orig_tris: np.ndarray | None = None):
    """顶点聚类减面：把顶点吸附到网格单元，合并碎片分量。

    用于减面下限被「很多小连通分量」顶死的单元（上身、裙子等）。
    返回粗网格 (vertices, triangles)；可选择把代表点投影回原表面。
    这是离线资产工具，允许浮点。
    """
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    f = _triangulate_faces(quads, tris)
    if f.shape[0] == 0 or v.shape[0] == 0:
        return v.copy(), f.copy()
    target_vertices = max(3, int(target_vertices))
    lo = v.min(axis=0)
    hi = v.max(axis=0)
    span = float(np.max(hi - lo))
    area = 0.0
    if orig_vertices is not None and orig_tris is not None and len(orig_tris):
        ov = np.asarray(orig_vertices, dtype=np.float64)
        ot = np.asarray(orig_tris, dtype=np.int64)
        area = float(np.sum(np.linalg.norm(np.cross(ov[ot[:, 1]] - ov[ot[:, 0]],
                                                ov[ot[:, 2]] - ov[ot[:, 0]]), axis=1)) * 0.5)

    def build(h: float):
        keys = np.floor((v - lo) / max(h, 1e-9)).astype(np.int64)
        uniq, inv = np.unique(keys, axis=0, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        cnt = np.bincount(inv, minlength=uniq.shape[0])
        rep = np.zeros((uniq.shape[0], 3), dtype=np.float64)
        for k in range(3):
            rep[:, k] = np.bincount(inv, weights=v[:, k], minlength=uniq.shape[0]) / cnt
        fc = inv[f]
        good = (fc[:, 0] != fc[:, 1]) & (fc[:, 1] != fc[:, 2]) & (fc[:, 0] != fc[:, 2])
        fc = fc[good]
        # 去掉重复面（同一组三个单元）
        if fc.shape[0]:
            s = np.sort(fc, axis=1)
            _, keep = np.unique(s, axis=0, return_index=True)
            fc = fc[np.sort(keep)]
        # 只保留被面使用的单元
        used = np.unique(fc.reshape(-1)) if fc.size else np.zeros(0, dtype=np.int64)
        if used.size == 0:
            return rep, fc
        remap = -np.ones(rep.shape[0], dtype=np.int64)
        remap[used] = np.arange(used.size)
        return rep[used], remap[fc]

    # 面积给出的初值 + 二分调整
    if area > 0:
        h0 = np.sqrt(area / max(target_vertices, 1)) * 1.6
    else:
        h0 = span / max(np.cbrt(target_vertices), 1.0) * 0.8
    lo_h = max(span * 1e-4, 1e-9)
    hi_h = max(span, 1e-3)
    best = None
    for _ in range(24):
        h = 0.5 * (lo_h + hi_h)
        rp, rf = build(h)
        if best is None or abs(rp.shape[0] - target_vertices) < abs(best[0].shape[0] - target_vertices):
            best = (rp, rf)
        if rp.shape[0] > target_vertices:
            lo_h = h
        else:
            hi_h = h
    rp, rf = best
    if orig_vertices is not None and orig_tris is not None and rf.size:
        rp, _ = closest_points_and_normals(rp, orig_vertices, orig_tris)
    return rp, rf.astype(np.int32)


def split_components(vertices: np.ndarray, tris: np.ndarray):
    """按三角形共享顶点拆连通分量，返回 [(子顶点, 局部三角形)]。"""
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    t = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    if t.shape[0] == 0:
        return [(v, t)]
    n = v.shape[0]
    parent = np.arange(n, dtype=np.int64)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[ra] = rb

    for row in t:
        union(row[0], row[1])
        union(row[1], row[2])
    roots = np.array([find(i) for i in range(n)], dtype=np.int64)
    tri_root = roots[t[:, 0]]
    out = []
    for r in np.unique(tri_root):
        sel = t[tri_root == r]
        used = np.unique(sel.reshape(-1))
        remap = -np.ones(n, dtype=np.int64)
        remap[used] = np.arange(used.size)
        out.append((v[used], remap[sel]))
    return out


def _minimal_triangle(v: np.ndarray, faces: np.ndarray):
    """分量太小、聚类后不足一个面时，取三个最远点组成一个三角形。"""
    if v.shape[0] <= 3:
        p = v
        if p.shape[0] < 3:
            p = np.vstack([p, np.repeat(p[-1:], 3 - p.shape[0], axis=0)])
        return p, np.array([[0, 1, 2]], dtype=np.int64)
    # 取离质心最远的点、离它最远的点、离前两点连线最远的点
    c = v.mean(axis=0)
    i0 = int(np.argmax(((v - c) ** 2).sum(axis=1)))
    i1 = int(np.argmax(((v - v[i0]) ** 2).sum(axis=1)))
    d = v[i1] - v[i0]
    dn = np.cross(d, v - v[i0])
    i2 = int(np.argmax((dn ** 2).sum(axis=1)))
    if i2 in (i0, i1):
        i2 = int(np.argmax(((v - c) ** 2).sum(axis=1)))
    return v[[i0, i1, i2]], np.array([[0, 1, 2]], dtype=np.int64)


def cluster_decimate_components(vertices: np.ndarray, quads: np.ndarray, tris: np.ndarray,
                                target_final: int, orig_vertices: np.ndarray | None = None,
                                orig_tris: np.ndarray | None = None):
    """按连通分量分别做顶点聚类，保证每个分量至少 3 个顶点；返回纯四边笼。

    先按目标最终控制点数估计需要的聚类顶点数（CC 后约 5.5 倍），
    再迭代 3 次校正。所有代表点投影回原表面。
    """
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    f = _triangulate_faces(quads, tris)
    comps = split_components(v, f)
    ncomp = len(comps)
    target_final = max(7 * ncomp, int(target_final))
    cells = max(3 * ncomp, int(round(target_final / 5.5)))
    best = None
    for _ in range(8):
        # 按分量面积分配顶点数
        areas = []
        for cv, cf in comps:
            if cf.size:
                a = 0.5 * np.linalg.norm(np.cross(cv[cf[:, 1]] - cv[cf[:, 0]],
                                                  cv[cf[:, 2]] - cv[cf[:, 0]]), axis=1).sum()
            else:
                a = 0.0
            areas.append(max(float(a), 1e-12))
        areas = np.asarray(areas, dtype=np.float64)
        alloc = np.full(ncomp, 3, dtype=np.int64)
        rem = max(0, cells - 3 * ncomp)
        cont = areas / areas.sum() * rem
        alloc += np.floor(cont).astype(np.int64)
        left = cells - int(alloc.sum())
        for k in np.argsort(-(cont - np.floor(cont)))[:max(0, left)]:
            alloc[k] += 1

        rv = []
        rf = []
        off = 0
        for (cv, cf), nc in zip(comps, alloc):
            if cf.shape[0] == 0 or cv.shape[0] == 0:
                continue
            rp, rfc = cluster_decimate(cv, np.zeros((0, 4), dtype=np.int64), cf,
                                       int(nc), orig_vertices, orig_tris)
            if rfc.shape[0] == 0 or rp.shape[0] < 3:
                rp, rfc = _minimal_triangle(cv, cf)
                if orig_vertices is not None and orig_tris is not None:
                    rp, _ = closest_points_and_normals(rp, orig_vertices, orig_tris)
            rv.append(rp)
            rf.append(rfc.astype(np.int64) + off)
            off += rp.shape[0]
        cv = np.concatenate(rv, axis=0) if rv else np.zeros((0, 3))
        cf = np.concatenate(rf, axis=0) if rf else np.zeros((0, 3), dtype=np.int64)
        fv, fq = cc_linear_subdivide(cv, np.zeros((0, 4), dtype=np.int64), cf)
        got = fv.shape[0]
        best = (fv, fq)
        if abs(got - target_final) <= max(3, 0.02 * target_final):
            break
        cells = max(3 * ncomp, int(round(cells * target_final / max(got, 1))))
    return best


def orient_faces(v: np.ndarray, quads: np.ndarray, orig_v: np.ndarray, orig_t: np.ndarray):
    """统一每个连通分量的绕向，并让多数面朝向最近原三角面的法线。"""
    v = np.asarray(v, dtype=np.float64).reshape(-1, 3)
    q = np.asarray(quads, dtype=np.int64).reshape(-1, 4).copy()
    if q.shape[0] == 0:
        return q
    # 面法线
    p = v[q]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    ln = np.linalg.norm(n, axis=1)
    ln[ln < 1e-30] = 1.0
    n = n / ln[:, None]
    # 边 -> 面列表
    em = {}
    for fi, f in enumerate(q):
        for i in range(4):
            a, b = int(f[i]), int(f[(i + 1) % 4])
            k = (a, b) if a < b else (b, a)
            em.setdefault(k, []).append((fi, a, b))
    # 按共享边做 BFS，把相邻面绕向调成一致
    seen = np.zeros(q.shape[0], dtype=bool)
    for s in range(q.shape[0]):
        if seen[s]:
            continue
        comp = [s]
        seen[s] = True
        stack = [s]
        while stack:
            fi = stack.pop()
            f = q[fi]
            for i in range(4):
                a, b = int(f[i]), int(f[(i + 1) % 4])
                k = (a, b) if a < b else (b, a)
                for fj, u, w in em[k]:
                    if fj == fi or seen[fj]:
                        continue
                    # 若邻面沿同方向使用这条边，则绕向相反，需翻转
                    if (u, w) == (a, b):
                        q[fj] = q[fj][::-1]
                    seen[fj] = True
                    stack.append(fj)
        sel = np.array(comp, dtype=np.int64)
        # 与最近原三角面的法线比较；这里用面心最近三角形近似
        if orig_v is not None and orig_t is not None and len(orig_t):
            centers = v[q[sel]].mean(axis=1)
            ot = np.asarray(orig_t, dtype=np.int64)
            ov = np.asarray(orig_v, dtype=np.float64)
            oc = ov[ot].mean(axis=1)
            on = np.cross(ov[ot[:, 1]] - ov[ot[:, 0]], ov[ot[:, 2]] - ov[ot[:, 0]])
            lo = np.linalg.norm(on, axis=1)
            lo[lo < 1e-30] = 1.0
            on = on / lo[:, None]
            # 分块找最近三角形
            dots = np.zeros(len(sel), dtype=np.float64)
            for a0 in range(0, len(sel), 256):
                e0 = min(a0 + 256, len(sel))
                d2 = ((centers[a0:e0, None, :] - oc[None, :, :]) ** 2).sum(axis=2)
                j = np.argmin(d2, axis=1)
                npn = np.cross(v[q[sel[a0:e0], 1]] - v[q[sel[a0:e0], 0]],
                               v[q[sel[a0:e0], 2]] - v[q[sel[a0:e0], 0]])
                l2 = np.linalg.norm(npn, axis=1)
                l2[l2 < 1e-30] = 1.0
                npn = npn / l2[:, None]
                dots[a0:e0] = (npn * on[j]).sum(axis=1)
            if float(dots.mean()) < 0:
                q[sel] = q[sel][:, ::-1]
    return q.astype(np.int32)


def vertex_normals(vertices: np.ndarray, quads: np.ndarray) -> np.ndarray:
    """四边面面积加权顶点法线。"""
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    q = np.asarray(quads, dtype=np.int64).reshape(-1, 4)
    n = np.zeros_like(v)
    if q.size == 0:
        return n
    p = v[q]
    fn = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
    for i in range(4):
        np.add.at(n, q[:, i], fn)
    ln = np.linalg.norm(n, axis=1)
    ln[ln < 1e-30] = 1.0
    return n / ln[:, None]


def closest_points_consistent(points: np.ndarray, ref_normals: np.ndarray,
                              vertices: np.ndarray, tris: np.ndarray, k: int = 32):
    """带法线一致性的最近点：在候选三角形里选与参考法线同向的最近点。"""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    rn = np.asarray(ref_normals, dtype=np.float64).reshape(-1, 3)
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    t = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    if p.shape[0] == 0 or t.shape[0] == 0:
        return p.copy(), np.zeros_like(p)
    a = v[t[:, 0]]; b = v[t[:, 1]]; c = v[t[:, 2]]
    cen = (a + b + c) / 3.0
    tree = cKDTree(cen)
    kk = min(max(1, int(k)), t.shape[0])
    dd, ii = tree.query(p, k=kk)
    if kk == 1:
        ii = ii[:, None]
    # 先收集所有候选的最近点、距离、法线
    best = np.full(p.shape[0], np.inf)
    bp = np.zeros_like(p)
    bn = np.zeros_like(p)
    best_any = np.full(p.shape[0], np.inf)
    bp_any = np.zeros_like(p)
    for j in range(kk):
        col = ii[:, j]
        cp, dj = _closest_points_multi(p, a[col], b[col], c[col])
        take_any = dj < best_any
        best_any[take_any] = dj[take_any]
        bp_any[take_any] = cp[take_any]
        tn = np.cross(b[col] - a[col], c[col] - a[col])
        ln = np.linalg.norm(tn, axis=1)
        ln[ln < 1e-30] = 1.0
        tn = tn / ln[:, None]
        good = np.sum(tn * rn, axis=1) > 0.15
        take = good & (dj < best)
        best[take] = dj[take]
        bp[take] = cp[take]
        bn[take] = tn[take]
    miss = ~np.isfinite(best)
    bp[miss] = bp_any[miss]
    return bp, bn


def ribbon_cage_unit(orig_vertices: np.ndarray, orig_tris: np.ndarray,
                     target_points: int):
    """把每个发丝连通分量做成一列 2×k 的四边面带（再 CC 成纯四边）。

    返回 (纯四边 vertices, quads)。k 由目标控制点数决定：
    2×(k+1) 个笼顶点、2k 个四边面，CC 后约 7k+3 个控制点。
    """
    v = np.asarray(orig_vertices, dtype=np.float64).reshape(-1, 3)
    t = np.asarray(orig_tris, dtype=np.int64).reshape(-1, 3)
    comps = split_components(v, t)
    ncomp = max(1, len(comps))
    per = max(10, int(target_points) // ncomp)
    all_v = []
    all_q = []
    off = 0
    for cv, cf in comps:
        if cv.shape[0] < 4 or cf.shape[0] == 0:
            rp, rf = _minimal_triangle(cv, cf)
            fv, fq = cc_linear_subdivide(rp, np.zeros((0, 4), dtype=np.int64), rf)
            all_v.append(fv); all_q.append(fq + off); off += fv.shape[0]
            continue
        c = cv.mean(axis=0)
        x = cv - c
        cov = x.T @ x / max(len(x), 1)
        w, vec = np.linalg.eigh(cov)
        e0 = vec[:, int(np.argmax(w))]
        e1 = vec[:, int(np.argsort(w)[-2])]
        proj = x @ e0
        k = max(1, int(round((per - 3) / 7.0)))
        k = max(1, min(k, 24))
        pmin, pmax = float(proj.min()), float(proj.max())
        span = max(pmax - pmin, 1e-9)
        station = np.clip(np.rint((proj - pmin) / span * k).astype(np.int64), 0, k)
        rings = []
        for i in range(k + 1):
            sel = station == i
            if not np.any(sel):
                sel = np.abs(proj - (pmin + span * i / max(k, 1))) <= span / (2.0 * max(k, 1))
            if not np.any(sel):
                sel = np.ones_like(proj, dtype=bool)
            pts = cv[sel]
            cen = pts.mean(axis=0)
            side = (pts - cen) @ e1
            wdt = float(np.percentile(side, 95) - np.percentile(side, 5))
            wdt = max(wdt, 1e-4)
            rings.append((cen - e1 * (wdt * 0.5), cen + e1 * (wdt * 0.5)))
        vs = []
        for a, b in rings:
            vs.append(a); vs.append(b)
        qs = []
        for i in range(k):
            a0, b0 = 2 * i, 2 * i + 1
            a1, b1 = 2 * (i + 1), 2 * (i + 1) + 1
            qs.append([a0, b0, b1, a1])
        rv = np.asarray(vs)
        rq = np.asarray(qs, dtype=np.int64)
        # 朝向：用最近原三角面的符号整体翻转
        p = rv[rq]
        fn = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
        cen2 = p.mean(axis=1)
        _, on = closest_points_and_normals(cen2, v, t, k=8)
        if np.sum(np.sum(fn * on, axis=1)) < 0:
            rq = rq[:, ::-1]
        refn = vertex_normals(rv, rq)
        rv, _ = closest_points_consistent(rv, refn, v, t)
        fv, fq = cc_linear_subdivide(rv, rq, np.zeros((0, 3), dtype=np.int64))
        all_v.append(fv); all_q.append(fq + off); off += fv.shape[0]
    if not all_v:
        return cc_linear_subdivide(v, np.zeros((0, 4), dtype=np.int64), t)
    return np.concatenate(all_v), np.concatenate(all_q).astype(np.int32)
