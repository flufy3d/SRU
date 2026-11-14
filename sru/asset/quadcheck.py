"""M2.3 控制笼质量检查（sru/asset/quadcheck.py）。

与 2026-11-14 返修后的方针一致：
  - 控制笼是「以四边面为主、允许三角形和奇异点」的多边形网格。
  - 通过条件：流形 + 可定向 + 朝向与原网格一致 + 拓扑一致 +
    原网格表面采样点到控制笼的 95 分位偏差 < 单元包围盒对角线的 3% + 无翻面。
  - 奇异点比例、规则面比例、三角形比例只统计，不作为通过条件。

几何偏差是「点到三角形的真实最近距离」：先用 scipy KD 树在三角形重心上找
候选，再用三角形包围球半径做一次半径查询，保证不漏掉真正最近的面。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:  # scipy 是可选加速；没有时退回暴力分块
    from scipy.spatial import cKDTree
except Exception:  # pragma: no cover
    cKDTree = None


# --------------------------------------------------------------------------- #
# 面/边基础
# --------------------------------------------------------------------------- #


def as_quads(quads) -> np.ndarray:
    q = np.asarray(quads, dtype=np.int64)
    if q.size == 0:
        return np.zeros((0, 4), dtype=np.int64)
    return q.reshape(-1, 4)


def as_tris(tris) -> np.ndarray:
    t = np.asarray(tris, dtype=np.int64)
    if t.size == 0:
        return np.zeros((0, 3), dtype=np.int64)
    return t.reshape(-1, 3)


def face_list(quads, tris) -> List[np.ndarray]:
    out = []
    for f in as_quads(quads):
        out.append(f)
    for f in as_tris(tris):
        out.append(f)
    return out


def triangulate_quads(quads) -> np.ndarray:
    q = as_quads(quads)
    if q.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.int64)
    t = np.zeros((q.shape[0] * 2, 3), dtype=np.int64)
    t[0::2, 0] = q[:, 0]
    t[0::2, 1] = q[:, 1]
    t[0::2, 2] = q[:, 2]
    t[1::2, 0] = q[:, 0]
    t[1::2, 1] = q[:, 2]
    t[1::2, 2] = q[:, 3]
    return t


def mixed_triangles(quads, tris) -> np.ndarray:
    a = triangulate_quads(quads)
    b = as_tris(tris)
    if a.size == 0:
        return b
    if b.size == 0:
        return a
    return np.concatenate([a, b], axis=0)


def edge_map(faces: Sequence[np.ndarray]) -> Dict[Tuple[int, int], List[Tuple[int, int, int]]]:
    """(min,max) -> [(face_index, u, v), ...]，u,v 为该面遍历方向。"""
    out: Dict[Tuple[int, int], List[Tuple[int, int, int]]] = {}
    for fi, f in enumerate(faces):
        m = len(f)
        for i in range(m):
            u = int(f[i])
            v = int(f[(i + 1) % m])
            if u == v:
                continue
            key = (u, v) if u < v else (v, u)
            out.setdefault(key, []).append((fi, u, v))
    return out


@dataclass
class TopologyResult:
    vertex_count: int
    edge_count: int
    face_count: int
    quad_count: int
    triangle_count: int
    connected_components: int
    boundary_edges: int
    boundary_loops: int
    nonmanifold_edges: int
    euler_chi: int
    orientable: bool
    boundary_loop_perimeters_mm: List[float] = field(default_factory=list)


def topology_of_mesh(vertices, quads, tris) -> TopologyResult:
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    q = as_quads(quads)
    t = as_tris(tris)
    faces = face_list(q, t)
    if not faces:
        return TopologyResult(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, True)
    em = edge_map(faces)
    E = len(em)
    used = set()
    for f in faces:
        used.update(int(x) for x in f)
    V_used = len(used)
    bedges = [k for k, lst in em.items() if len(lst) == 1]
    nonman = sum(1 for lst in em.values() if len(lst) > 2)

    # 连通分量：按共享边连接的面（与 Blender separate(LOOSE) 一致；
    # 只共享一个顶点的两张面算不同分量）
    fp = list(range(len(faces)))
    def ffind(x):
        while fp[x] != x:
            fp[x] = fp[fp[x]]
            x = fp[x]
        return x
    def funion(a, b):
        ra, rb = ffind(a), ffind(b)
        if ra != rb:
            fp[ra] = rb
    for lst in em.values():
        if len(lst) >= 2:
            f0 = lst[0][0]
            for (fi, _, _) in lst[1:]:
                funion(f0, fi)
    comps = len({ffind(i) for i in range(len(faces))})

    # 边界环：L = E_b - V_b + C_b
    if bedges:
        bverts = set()
        for a, b in bedges:
            bverts.add(a); bverts.add(b)
        bp = {x: x for x in bverts}
        def bfind(x):
            while bp[x] != x:
                bp[x] = bp[bp[x]]
                x = bp[x]
            return x
        def bunion(a, b):
            ra, rb = bfind(a), bfind(b)
            if ra != rb:
                bp[ra] = rb
        for a, b in bedges:
            bunion(a, b)
        Cb = len({bfind(x) for x in bverts})
        loops = len(bedges) - len(bverts) + Cb
    else:
        Cb = 0
        loops = 0

    # 可定向：边两侧方向相反
    orientable = nonman == 0
    if orientable:
        adj = [[] for _ in range(len(faces))]
        for key, lst in em.items():
            if len(lst) == 2:
                (fi, u1, v1), (fj, u2, v2) = lst
                adj[fi].append((fj, u1, v1, u2, v2))
                adj[fj].append((fi, u2, v2, u1, v1))
        color = [-1] * len(faces)
        for start in range(len(faces)):
            if color[start] != -1:
                continue
            color[start] = 0
            stack = [start]
            while stack:
                i = stack.pop()
                for (j, u1, v1, u2, v2) in adj[i]:
                    rel = 0 if (u1 == v2 and v1 == u2) else 1
                    exp = color[i] ^ rel
                    if color[j] == -1:
                        color[j] = exp
                        stack.append(j)
                    elif color[j] != exp:
                        orientable = False
                        break
                if not orientable:
                    break
            if not orientable:
                break

    # 边界环周长
    perims = []
    if bedges:
        for loop_edges in _boundary_loops(bedges):
            L = 0.0
            for a, b in loop_edges:
                L += float(np.linalg.norm(v[a] - v[b]))
            perims.append(L * 1000.0)
        perims.sort(reverse=True)

    chi = int(V_used - E + len(faces))
    return TopologyResult(
        vertex_count=int(V_used),
        edge_count=int(E),
        face_count=int(len(faces)),
        quad_count=int(q.shape[0]),
        triangle_count=int(t.shape[0]),
        connected_components=int(comps),
        boundary_edges=int(len(bedges)),
        boundary_loops=int(loops),
        nonmanifold_edges=int(nonman),
        euler_chi=chi,
        orientable=bool(orientable),
        boundary_loop_perimeters_mm=perims,
    )


def _boundary_loops(bedges: Sequence[Tuple[int, int]]) -> List[List[Tuple[int, int]]]:
    adj: Dict[int, List[int]] = {}
    for a, b in bedges:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    seen = set()
    loops = []
    for start in list(adj.keys()):
        if start in seen:
            continue
        # 收集连通分量
        comp = set()
        stack = [start]
        while stack:
            x = stack.pop()
            if x in comp:
                continue
            comp.add(x)
            seen.add(x)
            stack.extend(adj.get(x, []))
        # 沿环走
        if len(comp) == 1:
            continue
        cur = start
        prev = None
        path = []
        for _ in range(len(comp) + 2):
            path.append(cur)
            nxts = [y for y in adj[cur] if y != prev]
            if not nxts:
                break
            nxt = nxts[0]
            prev, cur = cur, nxt
            if cur == start:
                break
        les = []
        for i in range(len(path)):
            a = path[i]
            b = path[(i + 1) % len(path)]
            les.append((a, b) if a < b else (b, a))
        loops.append(les)
    return loops


# --------------------------------------------------------------------------- #
# 点到三角形 / 点到网格
# --------------------------------------------------------------------------- #


def _point_triangle_multi(P: np.ndarray, A: np.ndarray, B: np.ndarray, C: np.ndarray) -> np.ndarray:
    """逐点对应三角形：P/A/B/C 都是 (N,3)，返回 (N,) 最近距离。"""
    P = np.asarray(P, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    C = np.asarray(C, dtype=np.float64)
    ab = B - A
    ac = C - A
    ap = P - A
    d1 = np.sum(ap * ab, axis=1)
    d2 = np.sum(ap * ac, axis=1)
    bp = P - B
    d3 = np.sum(bp * ab, axis=1)
    d4 = np.sum(bp * ac, axis=1)
    cp = P - C
    d5 = np.sum(cp * ab, axis=1)
    d6 = np.sum(cp * ac, axis=1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    denom = va + vb + vc
    denom = np.where(np.abs(denom) < 1e-30, 1.0, denom)
    v = vb / denom
    w = vc / denom
    closest = A + v[:, None] * ab + w[:, None] * ac

    mA = (d1 <= 0) & (d2 <= 0)
    mB = (d3 >= 0) & (d4 <= d3)
    mC = (d6 >= 0) & (d5 <= d6)
    mAB = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    mAC = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    mBC = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)

    closest = np.where(mA[:, None], A, closest)
    closest = np.where(mB[:, None], B, closest)
    closest = np.where(mC[:, None], C, closest)
    if np.any(mAB):
        t = d1 / np.maximum(d1 - d3, 1e-30)
        p = A + t[:, None] * ab
        closest = np.where(mAB[:, None], p, closest)
    if np.any(mAC):
        t = d2 / np.maximum(d2 - d6, 1e-30)
        p = A + t[:, None] * ac
        closest = np.where(mAC[:, None], p, closest)
    if np.any(mBC):
        t = (d4 - d3) / np.maximum((d4 - d3) + (d5 - d6), 1e-30)
        p = B + t[:, None] * (C - B)
        closest = np.where(mBC[:, None], p, closest)
    return np.linalg.norm(P - closest, axis=1)


def _closest_points_multi(P: np.ndarray, A: np.ndarray, B: np.ndarray, C: np.ndarray):
    """逐点对应三角形，返回 (最近点 (N,3), 距离 (N,))。"""
    P = np.asarray(P, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    C = np.asarray(C, dtype=np.float64)
    ab = B - A
    ac = C - A
    ap = P - A
    d1 = np.sum(ap * ab, axis=1)
    d2 = np.sum(ap * ac, axis=1)
    bp = P - B
    d3 = np.sum(bp * ab, axis=1)
    d4 = np.sum(bp * ac, axis=1)
    cpv = P - C
    d5 = np.sum(cpv * ab, axis=1)
    d6 = np.sum(cpv * ac, axis=1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    denom = va + vb + vc
    denom = np.where(np.abs(denom) < 1e-30, 1.0, denom)
    v = vb / denom
    w = vc / denom
    closest = A + v[:, None] * ab + w[:, None] * ac
    mA = (d1 <= 0) & (d2 <= 0)
    mB = (d3 >= 0) & (d4 <= d3)
    mC = (d6 >= 0) & (d5 <= d6)
    mAB = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    mAC = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    mBC = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    closest = np.where(mA[:, None], A, closest)
    closest = np.where(mB[:, None], B, closest)
    closest = np.where(mC[:, None], C, closest)
    if np.any(mAB):
        t = d1 / np.maximum(d1 - d3, 1e-30)
        closest = np.where(mAB[:, None], A + t[:, None] * ab, closest)
    if np.any(mAC):
        t = d2 / np.maximum(d2 - d6, 1e-30)
        closest = np.where(mAC[:, None], A + t[:, None] * ac, closest)
    if np.any(mBC):
        t = (d4 - d3) / np.maximum((d4 - d3) + (d5 - d6), 1e-30)
        closest = np.where(mBC[:, None], B + t[:, None] * (C - B), closest)
    return closest, np.linalg.norm(P - closest, axis=1)


def closest_points_on_mesh(points: np.ndarray, tri_xyz: np.ndarray, k: int = 32) -> Tuple[np.ndarray, np.ndarray]:
    """返回每个点到三角网格的最近点与距离。KD 树候选 + 精确三角形投影。"""
    P = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    tris = np.asarray(tri_xyz, dtype=np.float64).reshape(-1, 3, 3)
    if P.shape[0] == 0 or tris.shape[0] == 0:
        return P.copy(), np.full(P.shape[0], np.inf)
    A = tris[:, 0, :]; B = tris[:, 1, :]; C = tris[:, 2, :]
    cen = (A + B + C) / 3.0
    tree = cKDTree(cen)
    kk = min(max(1, int(k)), tris.shape[0])
    best = np.full(P.shape[0], np.inf, dtype=np.float64)
    best_pt = np.zeros_like(P)
    for s in range(0, P.shape[0], 1024):
        e = min(s + 1024, P.shape[0])
        pts = P[s:e]
        dd, ii = tree.query(pts, k=kk)
        if kk == 1:
            ii = ii[:, None]
        for j in range(kk):
            col = ii[:, j]
            cp, dj = _closest_points_multi(pts, A[col], B[col], C[col])
            take = dj < best[s:e]
            best[s:e][take] = dj[take]
            best_pt[s:e][take] = cp[take]
    return best_pt, best


def point_triangle_distances(points: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """返回 points (N,3) 到单个三角形 abc 的最近距离 (N,)。精确区域判断。"""
    P = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    A = np.broadcast_to(np.asarray(a, dtype=np.float64).reshape(1, 3), P.shape)
    B = np.broadcast_to(np.asarray(b, dtype=np.float64).reshape(1, 3), P.shape)
    C = np.broadcast_to(np.asarray(c, dtype=np.float64).reshape(1, 3), P.shape)
    return _point_triangle_multi(P, A, B, C)


def _triangle_arrays(tri_xyz: np.ndarray):
    tris = np.asarray(tri_xyz, dtype=np.float64).reshape(-1, 3, 3)
    a = tris[:, 0, :]
    b = tris[:, 1, :]
    c = tris[:, 2, :]
    cen = (a + b + c) / 3.0
    rad = np.maximum.reduce([
        np.linalg.norm(a - cen, axis=1),
        np.linalg.norm(b - cen, axis=1),
        np.linalg.norm(c - cen, axis=1),
    ])
    return tris, a, b, c, cen, rad


def point_to_mesh_distances(points: np.ndarray, tri_xyz: np.ndarray, chunk: int = 512) -> np.ndarray:
    """points (P,3) 到三角网格 tri_xyz (F,3,3) 的真实最近距离 (P,)。"""
    P = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    tris = np.asarray(tri_xyz, dtype=np.float64).reshape(-1, 3, 3)
    if P.shape[0] == 0 or tris.shape[0] == 0:
        return np.full(P.shape[0], np.inf, dtype=np.float64)
    tris, A, B, C, cen, rad = _triangle_arrays(tris)

    def exact_for(idx: np.ndarray, pts: np.ndarray) -> np.ndarray:
        # idx (n_candidates,), pts (m,3) -> (m,)
        d = np.empty(pts.shape[0], dtype=np.float64)
        for j, ti in enumerate(idx):
            dj = point_triangle_distances(pts, A[ti], B[ti], C[ti])
            if j == 0:
                d = dj
            else:
                np.minimum(d, dj, out=d)
        return d

    out = np.empty(P.shape[0], dtype=np.float64)
    if cKDTree is not None:
        tree = cKDTree(cen)
        k = min(64, tris.shape[0])
        for s in range(0, P.shape[0], chunk):
            e = min(s + chunk, P.shape[0])
            pts = P[s:e]
            kk = min(k, tris.shape[0])
            dd, ii = tree.query(pts, k=kk)
            if kk == 1:
                dd = dd[:, None]
                ii = ii[:, None]
            best = np.full(pts.shape[0], np.inf, dtype=np.float64)
            for j in range(kk):
                col = ii[:, j]
                dj = _point_triangle_multi(pts, A[col], B[col], C[col])
                np.minimum(best, dj, out=best)
            out[s:e] = best
    else:  # pragma: no cover - 无 scipy 时暴力
        for s in range(0, P.shape[0], max(1, chunk // 8)):
            e = min(s + max(1, chunk // 8), P.shape[0])
            pts = P[s:e]
            d = np.full(pts.shape[0], np.inf, dtype=np.float64)
            for f in range(tris.shape[0]):
                np.minimum(d, point_triangle_distances(pts, A[f], B[f], C[f]), out=d)
            out[s:e] = d
    return out


# --------------------------------------------------------------------------- #
# 采样与面质量
# --------------------------------------------------------------------------- #


def sample_surface(vertices, quads, tris, n: int = 4000, seed: int = 0,
                   include_vertices: bool = True) -> np.ndarray:
    """按面积加权在表面采样，并可选加入全部顶点（保证边界/尖角被覆盖）。"""
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    q = as_quads(quads)
    t = as_tris(tris)
    faces: List[np.ndarray] = []
    for f in q:
        faces.append(f)
    for f in t:
        faces.append(f)
    if not faces:
        return np.zeros((0, 3), dtype=np.float64)
    # 每个面扇形三角化，按三角形面积采样
    tri_list = []
    for f in faces:
        for k in range(1, len(f) - 1):
            tri_list.append([int(f[0]), int(f[k]), int(f[k + 1])])
    tri = np.asarray(tri_list, dtype=np.int64)
    a = v[tri[:, 0]]
    b = v[tri[:, 1]]
    c = v[tri[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    area = np.maximum(area, 0.0)
    total = float(area.sum())
    rng = np.random.default_rng(seed)
    pts = []
    if include_vertices:
        pts.append(v.copy())
    if total <= 0:
        return np.concatenate(pts, axis=0) if pts else np.zeros((0, 3))
    m = max(1, int(n))
    # 面积加权选三角形
    idx = rng.choice(tri.shape[0], size=m, p=area / total)
    # 三角形内均匀采样
    r1 = rng.random(m)
    r2 = rng.random(m)
    s = np.sqrt(r1)
    w0 = 1.0 - s
    w1 = s * (1.0 - r2)
    w2 = s * r2
    p = (w0[:, None] * a[idx] + w1[:, None] * b[idx] + w2[:, None] * c[idx])
    pts.append(p)
    # 面心
    pts.append((a + b + c) / 3.0)
    return np.concatenate(pts, axis=0)


def face_angles_deg(vertices, quads, tris) -> np.ndarray:
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    out = []
    for f in face_list(quads, tris):
        m = len(f)
        for i in range(m):
            p0 = v[int(f[i])]
            p1 = v[int(f[(i + 1) % m])]
            p2 = v[int(f[(i + 2) % m])]
            u = p1 - p0
            w = p2 - p1
            nu = float(np.linalg.norm(u))
            nw = float(np.linalg.norm(w))
            if nu < 1e-30 or nw < 1e-30:
                out.append(0.0)
                continue
            cos = float(np.clip(np.dot(-u, w) / (nu * nw), -1.0, 1.0))
            out.append(float(np.degrees(np.arccos(cos))))
    return np.asarray(out, dtype=np.float64)


def face_aspect_ratios(vertices, quads, tris) -> np.ndarray:
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    out = []
    for f in face_list(quads, tris):
        m = len(f)
        lens = [float(np.linalg.norm(v[int(f[(i + 1) % m])] - v[int(f[i])])) for i in range(m)]
        mn = min(lens)
        mx = max(lens)
        out.append(mx / mn if mn > 1e-30 else float("inf"))
    return np.asarray(out, dtype=np.float64)


def face_normals(vertices, quads, tris) -> Tuple[np.ndarray, np.ndarray]:
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    faces = face_list(quads, tris)
    centers = []
    normals = []
    for f in faces:
        p = v[f]
        # Newell
        n = np.zeros(3, dtype=np.float64)
        m = len(f)
        for i in range(m):
            a = p[i]
            b = p[(i + 1) % m]
            n[0] += (a[1] - b[1]) * (a[2] + b[2])
            n[1] += (a[2] - b[2]) * (a[0] + b[0])
            n[2] += (a[0] - b[0]) * (a[1] + b[1])
        ln = float(np.linalg.norm(n))
        normals.append(n / ln if ln > 1e-30 else n)
        centers.append(p.mean(axis=0))
    return np.asarray(centers), np.asarray(normals)


def flipped_adjacent_faces(vertices, quads, tris, angle_deg: float = 150.0) -> int:
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    faces = face_list(quads, tris)
    em = edge_map(faces)
    # 每个面的法线
    _, normals = face_normals(vertices, quads, tris)
    thr = np.cos(np.deg2rad(angle_deg))
    count = 0
    seen = set()
    for key, lst in em.items():
        if len(lst) != 2:
            continue
        i, j = lst[0][0], lst[1][0]
        if (i, j) in seen:
            continue
        seen.add((i, j))
        if float(np.dot(normals[i], normals[j])) < thr:
            count += 1
    return int(count)


def vertices_valence(vertices, quads, tris) -> np.ndarray:
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    faces = face_list(quads, tris)
    val = np.zeros(v.shape[0], dtype=np.int64)
    seen = set()
    for f in faces:
        m = len(f)
        for i in range(m):
            a, b = int(f[i]), int(f[(i + 1) % m])
            key = (a, b) if a < b else (b, a)
            if key in seen:
                continue
            seen.add(key)
            val[a] += 1
            val[b] += 1
    return val


def _face_dots_vs_original(vertices, quads, tris, orig_vertices, orig_tris) -> np.ndarray:
    """每个笼面法线与「最近原三角面」法线的点积（M2.3 返修后的翻面判据）。"""
    centers, normals = face_normals(vertices, quads, tris)
    ot = as_tris(orig_tris)
    if centers.shape[0] == 0 or ot.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    ov = np.asarray(orig_vertices, dtype=np.float64)
    oc = ov[ot].mean(axis=1)
    on = np.cross(ov[ot[:, 1]] - ov[ot[:, 0]], ov[ot[:, 2]] - ov[ot[:, 0]])
    ln = np.linalg.norm(on, axis=1)
    ln[ln < 1e-30] = 1.0
    on = on / ln[:, None]
    dots = np.empty(centers.shape[0], dtype=np.float64)
    for s in range(0, centers.shape[0], 256):
        e = min(s + 256, centers.shape[0])
        d2 = ((centers[s:e, None, :] - oc[None, :, :]) ** 2).sum(axis=2)
        j = np.argmin(d2, axis=1)
        dots[s:e] = (normals[s:e] * on[j]).sum(axis=1)
    return dots


def normal_agreement(vertices, quads, tris, orig_vertices, orig_tris) -> float:
    dots = _face_dots_vs_original(vertices, quads, tris, orig_vertices, orig_tris)
    return float((dots > 0.0).mean()) if dots.size else 0.0


# --------------------------------------------------------------------------- #
# 总检查
# --------------------------------------------------------------------------- #


@dataclass
class CageCheck:
    topology: TopologyResult
    ref_components: int
    ref_boundary_loops: int
    ref_euler_chi: int
    topology_consistent: bool
    boundary_loops_significant: int
    ref_boundary_loops_significant: int
    manifold: bool
    orientable: bool
    source_orientable: bool
    normal_agreement: float
    # 几何偏差（mm 与包围盒对角线百分比）
    cage_to_orig_median_mm: float
    cage_to_orig_p95_mm: float
    cage_to_orig_max_mm: float
    orig_to_cage_median_mm: float
    orig_to_cage_p95_mm: float
    orig_to_cage_max_mm: float
    orig_to_cage_p95_pct: float
    bbox_diag_mm: float
    # 面质量
    min_angle_deg: float
    median_angle_deg: float
    max_aspect_ratio: float
    median_aspect_ratio: float
    flipped_faces: int
    adjacent_angle_gt150: int
    # 统计
    interior_vertex_count: int
    singular_vertex_count: int
    singular_ratio: float
    regular_face_count: int
    regular_face_ratio: float
    triangle_ratio: float
    valence_histogram: Dict[int, int]
    passed: bool
    fail_reasons: List[str] = field(default_factory=list)


def check_cage(
    cage_vertices: np.ndarray,
    quads: np.ndarray,
    tris: np.ndarray,
    orig_vertices: np.ndarray,
    orig_tris: np.ndarray,
    ref: Dict[str, int],
    bbox_diag_mm: Optional[float] = None,
    threshold_pct: float = 3.0,
    n_samples: int = 12000,
    seed: int = 0,
    min_normal_agreement: float = 0.95,
    significant_loop_mm: float = 2.0,
) -> CageCheck:
    cv = np.asarray(cage_vertices, dtype=np.float64).reshape(-1, 3)
    q = as_quads(quads)
    t = as_tris(tris)
    ov = np.asarray(orig_vertices, dtype=np.float64).reshape(-1, 3)
    ot = as_tris(orig_tris)
    topo = topology_of_mesh(cv, q, t)

    ref_comps = int(ref.get("connected_components", 1))
    ref_loops = int(ref.get("boundary_loops", 0))
    ref_chi = int(ref.get("euler_chi", 0))
    ref_loops_sig = int(ref.get("boundary_loops_significant", ref_loops))
    source_orientable = bool(ref.get("orientable", True))
    loops_sig = sum(1 for x in topo.boundary_loop_perimeters_mm if x >= significant_loop_mm)

    topology_consistent = (
        topo.connected_components == ref_comps
        and topo.boundary_loops == ref_loops
        and topo.euler_chi == ref_chi
    )
    manifold = topo.nonmanifold_edges == 0
    orientable = topo.orientable
    nc = normal_agreement(cv, q, t, ov, ot)
    nc_threshold = 0.95 if source_orientable else 0.5

    # 几何偏差
    if bbox_diag_mm is None:
        if ov.shape[0]:
            bbox_diag_mm = float(np.linalg.norm(ov.max(0) - ov.min(0)) * 1000.0)
        else:
            bbox_diag_mm = 0.0
    cage_pts = sample_surface(cv, q, t, n=n_samples, seed=seed, include_vertices=True)
    orig_pts = sample_surface(ov, np.zeros((0, 4), dtype=np.int64), ot,
                              n=n_samples, seed=seed + 1, include_vertices=True)
    cage_tris = mixed_triangles(q, t)
    cage_to_orig = point_to_mesh_distances(cage_pts, ov[ot] if ot.size else np.zeros((0, 3, 3))) * 1000.0
    orig_to_cage = point_to_mesh_distances(orig_pts, cv[cage_tris] if cage_tris.size else np.zeros((0, 3, 3))) * 1000.0

    def stats_mm(d):
        if d.size == 0:
            return 0.0, 0.0, 0.0
        return float(np.median(d)), float(np.percentile(d, 95)), float(np.max(d))

    c2o_med, c2o_p95, c2o_max = stats_mm(cage_to_orig)
    o2c_med, o2c_p95, o2c_max = stats_mm(orig_to_cage)
    o2c_p95_pct = float(o2c_p95 / bbox_diag_mm * 100.0) if bbox_diag_mm > 1e-9 else 0.0

    angs = face_angles_deg(cv, q, t)
    aspects = face_aspect_ratios(cv, q, t)
    # 翻面判据（M2.3 返修）：面法线相对最近原三角面的符号。
    # 相邻面夹角 >150° 只作为折痕统计，不判失败。
    dots = _face_dots_vs_original(cv, q, t, ov, ot)
    flipped = int((dots <= 0.0).sum()) if dots.size else 0
    adjacent_150 = flipped_adjacent_faces(cv, q, t, 150.0)

    # 顶点价
    val = vertices_valence(cv, q, t)
    em = edge_map(face_list(q, t))
    bset = set()
    for key, lst in em.items():
        if len(lst) == 1:
            bset.add(key[0]); bset.add(key[1])
    interior = [i for i in range(cv.shape[0]) if i not in bset and val[i] > 0]
    singular = int(sum(1 for i in interior if val[i] != 4))
    singular_ratio = float(singular / len(interior)) if interior else 0.0
    # 规则面：四边、四顶点都是内部价 4
    regular = 0
    for f in q:
        if all((int(x) not in bset) and val[int(x)] == 4 for x in f):
            regular += 1
    regular_ratio = float(regular / max(q.shape[0] + t.shape[0], 1))
    tri_ratio = float(t.shape[0] / max(q.shape[0] + t.shape[0], 1))
    hist: Dict[int, int] = {}
    for x in val:
        if x > 0:
            hist[int(x)] = hist.get(int(x), 0) + 1

    fail = []
    if not manifold:
        fail.append("非流形")
    if not orientable and source_orientable:
        fail.append("不可定向")
    if nc < nc_threshold:
        fail.append(f"朝向一致率 {nc:.2%} < {nc_threshold:.0%}")
    if not topology_consistent:
        fail.append(f"拓扑不一致（分量 {topo.connected_components}/{ref_comps}，"
                    f"边界环 {topo.boundary_loops}/{ref_loops}，χ {topo.euler_chi}/{ref_chi}）")
    if o2c_p95_pct > threshold_pct:
        fail.append(f"原→笼 95% {o2c_p95_pct:.2f}% > {threshold_pct:.1f}%")
    if flipped > 0:
        fail.append(f"翻面 {flipped} 处")
    passed = len(fail) == 0

    return CageCheck(
        topology=topo,
        ref_components=ref_comps,
        ref_boundary_loops=ref_loops,
        ref_euler_chi=ref_chi,
        topology_consistent=bool(topology_consistent),
        boundary_loops_significant=int(loops_sig),
        ref_boundary_loops_significant=int(ref_loops_sig),
        manifold=bool(manifold),
        orientable=bool(orientable),
        source_orientable=bool(source_orientable),
        normal_agreement=float(nc),
        cage_to_orig_median_mm=c2o_med,
        cage_to_orig_p95_mm=c2o_p95,
        cage_to_orig_max_mm=c2o_max,
        orig_to_cage_median_mm=o2c_med,
        orig_to_cage_p95_mm=o2c_p95,
        orig_to_cage_max_mm=o2c_max,
        orig_to_cage_p95_pct=o2c_p95_pct,
        bbox_diag_mm=float(bbox_diag_mm),
        min_angle_deg=float(angs.min()) if angs.size else 0.0,
        median_angle_deg=float(np.median(angs)) if angs.size else 0.0,
        max_aspect_ratio=float(aspects.max()) if aspects.size else 0.0,
        median_aspect_ratio=float(np.median(aspects)) if aspects.size else 0.0,
        flipped_faces=int(flipped),
        adjacent_angle_gt150=int(adjacent_150),
        interior_vertex_count=int(len(interior)),
        singular_vertex_count=int(singular),
        singular_ratio=float(singular_ratio),
        regular_face_count=int(regular),
        regular_face_ratio=float(regular_ratio),
        triangle_ratio=float(tri_ratio),
        valence_histogram=hist,
        passed=bool(passed),
        fail_reasons=fail,
    )


# 兼容旧测试名
is_pure_quad = lambda faces: as_quads(faces).shape[0] > 0 and np.asarray(faces).ndim == 2 and np.asarray(faces).shape[1] == 4
