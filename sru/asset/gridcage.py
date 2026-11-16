"""M2.4b 规则网格控制笼（离线工具，允许浮点与 scipy）。

对每个单元的每个连通分量：

  1. 焊接 + 清理（去退化/重复三角形、去未用顶点），补掉很小的孔洞（流形化）。
  2. 按边界环数与欧拉示性数分类：圆盘 1 环 χ=1、圆筒 2 环 χ=0、球面 0 环 χ=2、
     其它（脸皮等带多个孔的壳）走模板路线。
  3. 圆盘/圆筒/球面用「调和标量场 + 等值线扫掠」得到规则网格：
     - 圆盘：两条长边界边上给 t=0/1，内部解调和场，等值线是横跨宽度的开曲线；
     - 圆筒：两条边界环给 t=0/1，等值线是闭合环，按弧长周期重采样；
     - 球面：两端去掉一个小帽变成圆筒，尖端小孔在镜头上不可见（记录孔径）。
     每条等值线按弧长重采样成 n（或 n+1）个点，m+1 条线组成 (n+1)×(m+1)（圆筒为 n×(m+1)）
     的规则网格；网格顶点落在原三角面上（等值线段上的插值点）。
  4. 「其它」分量仍用减面 + 纯四边 + 投影，但每条边界环按弧长重采样后钉住，
     减面/投影都不动边界。

坐标：VRM 静止姿态，y 轴朝上，米，世界坐标。输出与 M2.3 的纯四边笼格式相同
（顶点 + 纯四边面索引），另加每个顶点来自哪个原分量的标记。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_DEBUG_PIN = False

try:
    from scipy.sparse import coo_matrix, csr_matrix, diags, identity
    from scipy.sparse.linalg import factorized
    from scipy.spatial import cKDTree
except Exception:  # pragma: no cover
    coo_matrix = None
    cKDTree = None

from .quadcheck import _closest_points_multi


# --------------------------------------------------------------------------- #
# 网格清理
# --------------------------------------------------------------------------- #


def weld(v: np.ndarray, t: np.ndarray, tol: float = 1e-6):
    v = np.asarray(v, dtype=np.float64).reshape(-1, 3)
    t = np.asarray(t, dtype=np.int64).reshape(-1, 3)
    if v.shape[0] == 0:
        return v, t
    if tol and tol > 0:
        keys = np.round(v / float(tol)).astype(np.int64)
        uniq, first, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        v2 = v[np.asarray(first, dtype=np.int64)]
        t2 = inv[t]
    else:
        v2, t2 = v, t
    keep = (t2[:, 0] != t2[:, 1]) & (t2[:, 1] != t2[:, 2]) & (t2[:, 0] != t2[:, 2])
    t2 = t2[keep]
    # 去掉重复三角形（同一组三个顶点，任意朝向）
    if t2.shape[0]:
        s = np.sort(t2, axis=1)
        _, idx = np.unique(s, axis=0, return_index=True)
        t2 = t2[np.sort(idx)]
    used = np.unique(t2.reshape(-1)) if t2.size else np.zeros(0, dtype=np.int64)
    if used.size and (used[-1] != v2.shape[0] - 1 or used.size != v2.shape[0]):
        remap = -np.ones(v2.shape[0], dtype=np.int64)
        remap[used] = np.arange(used.size)
        v2 = v2[used]
        t2 = remap[t2]
    return v2, t2.astype(np.int64)


def boundary_edges(t: np.ndarray):
    """返回 (boundary_edge_keys set, edge_ends dict, edge_count dict)。"""
    t = np.asarray(t, dtype=np.int64).reshape(-1, 3)
    cnt: Dict[Tuple[int, int], int] = {}
    ends: Dict[Tuple[int, int], Tuple[int, int]] = {}
    for tri in t:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for u, w in ((a, b), (b, c), (c, a)):
            k = (u, w) if u < w else (w, u)
            cnt[k] = cnt.get(k, 0) + 1
            ends[k] = (u, w)
    bedges = {k for k, c in cnt.items() if c == 1}
    return bedges, ends, cnt


def boundary_loops(t: np.ndarray):
    """把边界边连成有序环；返回 (loops, closed_flags)。

    loops 是顶点索引数组，方向与三角面绕向一致（边界边按三角形里的 a->b 走）。
    在非流形「捏点」（一个边界顶点有 4 条边界边）处，按最接近直线延续的方向走。
    """
    t = np.asarray(t, dtype=np.int64).reshape(-1, 3)
    cnt: Dict[Tuple[int, int], int] = {}
    ends: Dict[Tuple[int, int], Tuple[int, int]] = {}
    for tri in t:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for u, w in ((a, b), (b, c), (c, a)):
            k = (u, w) if u < w else (w, u)
            cnt[k] = cnt.get(k, 0) + 1
            ends[k] = (u, w)
    bedges = [k for k, c in cnt.items() if c == 1]
    if not bedges:
        return [], []
    # 起点 -> [边 key]
    out: Dict[int, List[Tuple[int, int]]] = {}
    for k in bedges:
        u, w = ends[k]
        out.setdefault(u, []).append(k)
        out.setdefault(w, []).append(k)
    # 顶点坐标（用于选方向）
    nv = int(max(max(a, b) for a, b in ends.values())) + 1
    used: set = set()
    loops: List[np.ndarray] = []
    closed_flags: List[bool] = []
    for k0 in bedges:
        if k0 in used:
            continue
        u0, w0 = ends[k0]
        seq = [u0]
        used.add(k0)
        prev, cur = u0, w0
        if cur != u0:
            seq.append(cur)
        is_closed = False
        guard = 0
        while guard < len(bedges) + 4:
            guard += 1
            cand = [k for k in out.get(cur, []) if k not in used]
            if not cand:
                is_closed = (cur == u0)
                break
            if len(cand) == 1:
                k = cand[0]
            else:
                a, b = ends[cand[0]]
                k = cand[0]
                # 选最接近直行的（用端点距离近似）
                best = None
                for kk in cand:
                    a2, b2 = ends[kk]
                    other = b2 if a2 == cur else a2
                    cost = 0.0
                    best = best if best is not None else (1e30, kk, other)
                    # 优先「出边」（方向与上一条一致），其次不回头
                    forward = 0 if a2 == cur else 1
                    d = 0.0
                    if best[0] > 1e29:
                        best = (forward, kk, other)
                    elif forward < best[0]:
                        best = (forward, kk, other)
                k = best[1]
            used.add(k)
            a, b = ends[k]
            other = b if a == cur else a
            if other == u0:
                is_closed = True
                break
            prev, cur = cur, other
            seq.append(cur)
        loops.append(np.asarray(seq, dtype=np.int64))
        closed_flags.append(bool(is_closed))
    return loops, closed_flags


def euler_characteristic(v: np.ndarray, t: np.ndarray) -> int:
    t = np.asarray(t, dtype=np.int64).reshape(-1, 3)
    if t.shape[0] == 0:
        return 0
    keys, _ = _edge_keys(t)
    e = int(np.unique(keys).size)
    used = np.unique(t.reshape(-1))
    return int(used.size - e + t.shape[0])


def _edge_keys(t: np.ndarray):
    t = np.asarray(t, dtype=np.int64).reshape(-1, 3)
    a = np.concatenate([t[:, 0], t[:, 1], t[:, 2]])
    b = np.concatenate([t[:, 1], t[:, 2], t[:, 0]])
    lo = np.minimum(a, b).astype(np.int64)
    hi = np.maximum(a, b).astype(np.int64)
    return lo * (int(max(hi.max() if hi.size else 0, 1)) + 1) + hi, (a, b)


def face_areas(v: np.ndarray, t: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    t = np.asarray(t, dtype=np.int64)
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


def manifoldize(v: np.ndarray, t: np.ndarray, hole_frac: float = 0.10,
                max_holes: int = 64):
    """焊接、清理、补小孔。返回 (v, t, info)。

    只补周长小于「包围盒对角线 × hole_frac」的孔；大孔（领口、袖口、眼窝、嘴）
    保留。补孔用扇形三角化，绕向与边界一致，因此不改变表面朝向。
    """
    v, t = weld(v, t)
    info = {"welded_vertices": int(v.shape[0]), "welded_tris": int(t.shape[0]),
            "holes_filled": 0, "hole_perimeters_mm": []}
    if t.shape[0] == 0:
        return v, t, info
    diag = float(np.linalg.norm(v.max(axis=0) - v.min(axis=0)))
    limit = max(hole_frac * diag, 1e-4)
    loops, closed = boundary_loops(t)
    add_v: List[np.ndarray] = []
    add_t: List[np.ndarray] = []
    n_extra = 0
    filled = 0
    for loop, is_closed in zip(loops, closed):
        if not is_closed or loop.size < 3 or filled >= max_holes:
            continue
        p = v[loop]
        per = float(np.linalg.norm(np.diff(np.vstack([p, p[:1]]), axis=0), axis=1).sum())
        if per > limit:
            continue
        cen = p.mean(axis=0)
        add_v.append(cen[None, :])
        ci = v.shape[0] + n_extra
        n_extra += 1
        m = loop.size
        fan = np.empty((m, 3), dtype=np.int64)
        for i in range(m):
            fan[i] = (loop[i], loop[(i + 1) % m], ci)
        add_t.append(fan)
        filled += 1
        info["hole_perimeters_mm"].append(per * 1000.0)
    if add_v:
        v2 = np.vstack([v] + add_v)
        t2 = np.vstack([t] + add_t)
        v2, t2 = weld(v2, t2)
        info["holes_filled"] = int(filled)
        return v2, t2, info
    return v, t, info


# --------------------------------------------------------------------------- #
# 笼拓扑清理：非流形捏点拆分 + 退化四边面删除
# --------------------------------------------------------------------------- #


def _quad_edges(q: np.ndarray):
    q = np.asarray(q, dtype=np.int64).reshape(-1, 4)
    return np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]], axis=0)


def clean_cage_topology(vertices: np.ndarray, quads: np.ndarray,
                        area_eps: float = 1e-9,
                        edge_eps: float = 1e-9):
    """把笼变成「每个顶点一个流形扇」的纯四边网格，并删掉退化四边面。

    - 非流形捏点：一个顶点上的四边面按「共享一条以该顶点为端点的边」分成若干
      连通扇区。扇区多于一个时，为第二及以后的扇区复制一个新顶点（位置相同），
      各扇区独立成流形。这样每个顶点的面数不超过价数，极限位置权重和为 1。
    - 退化四边面：顶点重复、最短边 < edge_eps、面积 < area_eps（默认 1e-9 m²
      = 0.001 mm²）的面直接删除。被删面留下的边界在本工具里可接受：它们在
      渲染时不可见，且比保留一个权重和 > 1 的捏点安全。
    - 最后去掉没有被任何四边面使用的顶点。

    返回 (vertices, quads, stats)。
    """
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3).copy()
    q = np.asarray(quads, dtype=np.int64).reshape(-1, 4).copy()
    stats = {"verts_in": int(v.shape[0]), "quads_in": int(q.shape[0]),
             "pinch_vertices_split": 0, "verts_added": 0,
             "degenerate_quads_removed": 0, "duplicate_quads_removed": 0,
             "pinch_sectors": 0, "nonmanifold_edges_split": 0,
             "nonmanifold_edges_remaining": 0}
    if q.shape[0] == 0:
        return v, q, stats
    # 1) 删退化面
    rep = (q[:, 0] == q[:, 1]) | (q[:, 1] == q[:, 2]) | (q[:, 2] == q[:, 3]) | (q[:, 3] == q[:, 0])
    p = v[q]
    e = np.stack([np.linalg.norm(p[:, 1] - p[:, 0], axis=1),
                  np.linalg.norm(p[:, 2] - p[:, 1], axis=1),
                  np.linalg.norm(p[:, 3] - p[:, 2], axis=1),
                  np.linalg.norm(p[:, 0] - p[:, 3], axis=1)], axis=1)
    area = 0.5 * np.linalg.norm(np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]), axis=1)
    # 有意的退化四边面（三角形切面 [a,b,c,c]）：重复的是塌陷边，只要三角形本身有面积就保留
    deg_ok = rep & (area >= 100.0 * float(area_eps))
    bad = (rep & ~deg_ok) | (~rep & ((e.min(axis=1) < float(edge_eps))
                                    | (area < float(area_eps))))
    # 2) 重复面（同一组四个顶点，任意绕向）只留第一个
    if q.shape[0]:
        key = np.sort(q, axis=1)
        _, first = np.unique(key, axis=0, return_index=True)
        dup = np.ones(q.shape[0], dtype=bool)
        dup[first] = False
        bad |= dup
    stats["degenerate_quads_removed"] = int((bad & ~dup).sum()) if q.shape[0] else 0
    stats["duplicate_quads_removed"] = int(dup.sum())
    q = q[~bad]
    if q.shape[0] == 0:
        return np.zeros((0, 3)), q, stats

    # 3) 超价边（被 3 个以上四边面共用）：按面配对拆成多条流形边
    #    双面薄壳（头发、舌头、丝带）的两层常沿一条边相触；复制边就得到两片
    #    独立的流形面，几何位置不变。
    new_v = v.copy()
    next_v = new_v.shape[0]
    for _ in range(500):
        edge_faces: Dict[Tuple[int, int], List[int]] = {}
        for fi, row in enumerate(q):
            for k in range(4):
                a, b = int(row[k]), int(row[(k + 1) % 4])
                edge_faces.setdefault((a, b) if a < b else (b, a), []).append(fi)
        bad = [k for k, fl in edge_faces.items() if len(fl) > 2]
        if not bad:
            break
        key = sorted(bad)[0]
        fl = edge_faces[key]
        for gi in range(2, len(fl), 2):
            grp = fl[gi:gi + 2]
            na, nb = next_v, next_v + 1
            next_v += 2
            new_v = np.vstack([new_v, new_v[key[0]][None, :], new_v[key[1]][None, :]])
            for fi in grp:
                row = q[fi]
                row[row == key[0]] = na
                row[row == key[1]] = nb
        stats["nonmanifold_edges_split"] += 1
    stats["nonmanifold_edges_remaining"] = int(
        sum(1 for fl in edge_faces.values() if len(fl) > 2))

    # 4) 顶点 -> 面 的关联；按共享「以该顶点为端点的边」做扇区连通分量
    nv = int(next_v)
    inc: List[List[int]] = [[] for _ in range(nv)]
    for fi, row in enumerate(q):
        for k in range(4):
            inc[int(row[k])].append(fi)
    for vi in range(nv):
        faces = inc[vi]
        if len(faces) < 2:
            continue
        # 该顶点的环向邻居（每个面两个）
        ring = {}
        for fi in faces:
            row = [int(x) for x in q[fi]]
            k = row.index(vi)
            ring[fi] = (row[(k + 3) % 4], row[(k + 1) % 4])
        parent = {fi: fi for fi in faces}

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        by_ring: Dict[int, int] = {}
        for fi in faces:
            a, b = ring[fi]
            for nb in (a, b):
                other = by_ring.get(nb)
                if other is None:
                    by_ring[nb] = fi
                else:
                    ra, rb = find(other), find(fi)
                    if ra != rb:
                        parent[rb] = ra
        groups: Dict[int, List[int]] = {}
        for fi in faces:
            groups.setdefault(find(fi), []).append(fi)
        if len(groups) <= 1:
            continue
        stats["pinch_vertices_split"] += 1
        stats["pinch_sectors"] += len(groups)
        for gi, fl in enumerate(sorted(groups.values(), key=len, reverse=True)):
            if gi == 0:
                continue
            nid = next_v
            next_v += 1
            new_v = np.vstack([new_v, new_v[vi][None, :]])
            for fi in fl:
                row = q[fi]
                row[row == vi] = nid
        # 新顶点也要登记，供后续顶点使用（它们只属于该扇区）
    stats["verts_added"] = int(next_v - v.shape[0])
    # 4) 去未用顶点
    used = np.unique(q.reshape(-1))
    if used.size != new_v.shape[0]:
        remap = -np.ones(new_v.shape[0], dtype=np.int64)
        remap[used] = np.arange(used.size)
        new_v = new_v[used]
        q = remap[q]
    stats["verts_out"] = int(new_v.shape[0])
    stats["quads_out"] = int(q.shape[0])
    return new_v, q.astype(np.int64), stats


# --------------------------------------------------------------------------- #
# 路线候选的打分：双向曲面距离 + 两个正交方向的剪影 IoU
# --------------------------------------------------------------------------- #


def surface_sample_points(vertices: np.ndarray, quads: np.ndarray, n: int = 4):
    """笼 -> Bézier 面片曲面上的采样点（每片 n×n）。用于反向距离与剪影。"""
    from .fit import build_M
    from .stencil import build_stencils

    q = np.asarray(quads, dtype=np.int64).reshape(-1, 4)
    if q.shape[0] == 0:
        return np.zeros((0, 3))
    st = build_stencils(vertices, q)
    M, _ = build_M(st, n_samples=int(n))
    return np.asarray(M @ np.asarray(vertices, dtype=np.float64), dtype=np.float64)


def surface_quads(vertices: np.ndarray, quads: np.ndarray, n: int = 4):
    """笼 -> 采样点组成的 (P, n-1, n-1, 4) 小四边面（索引指向 sample_points）。"""
    q = np.asarray(quads, dtype=np.int64).reshape(-1, 4)
    if q.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.int64)
    idx = np.arange(q.shape[0] * n * n, dtype=np.int64).reshape(q.shape[0], n, n)
    out = []
    for j in range(n - 1):
        for i in range(n - 1):
            out.append(np.stack([idx[:, j, i], idx[:, j, i + 1],
                                 idx[:, j + 1, i + 1], idx[:, j + 1, i]], axis=1))
    return np.stack(out, axis=1).reshape(-1, 4)


def _mask_from_tris(tris2d: np.ndarray, res: int, lo: np.ndarray, hi: np.ndarray):
    from PIL import Image, ImageDraw

    span = np.maximum(hi - lo, 1e-9)
    scale = (res - 2) / float(np.max(span))
    img = Image.new("L", (res, res), 0)
    draw = ImageDraw.Draw(img)
    p = (tris2d - lo[None, None, :]) * scale + 1.0
    for tri in p:
        draw.polygon([(float(tri[0, 0]), float(tri[0, 1])),
                      (float(tri[1, 0]), float(tri[1, 1])),
                      (float(tri[2, 0]), float(tri[2, 1]))], fill=255)
    return np.asarray(img) > 0


def silhouette_iou(orig_v: np.ndarray, orig_t: np.ndarray,
                   cage_v: np.ndarray, cage_q: np.ndarray,
                   n: int = 4, res: int = 128):
    """原分量与笼曲面的剪影 IoU，正交方向：front (x,y)、side (z,y)。"""
    ov = np.asarray(orig_v, dtype=np.float64)
    ot = np.asarray(orig_t, dtype=np.int64).reshape(-1, 3)
    if ot.shape[0] == 0 or np.asarray(cage_q).shape[0] == 0:
        return {"front": 0.0, "side": 0.0, "mean": 0.0}
    sp = surface_sample_points(cage_v, cage_q, n=n)
    sq = surface_quads(cage_v, cage_q, n=n)
    if sp.shape[0] == 0 or sq.shape[0] == 0:
        return {"front": 0.0, "side": 0.0, "mean": 0.0}
    allp = np.concatenate([ov, sp], axis=0)
    out = {}
    # front: 看 -z 方向 (x,y)；side: 看 -x 方向 (z,y)
    for name, pick in (("front", (0, 1)), ("side", (2, 1))):
        a = ov[:, pick]
        b = sp[:, pick]
        lo = allp[:, pick].min(axis=0)
        hi = allp[:, pick].max(axis=0)
        mo = _mask_from_tris(a[ot], res=res, lo=lo, hi=hi)
        mc = _mask_from_tris(b[sq], res=res, lo=lo, hi=hi)
        u = int((mo | mc).sum())
        out[name] = float((mo & mc).sum() / u) if u else 0.0
    out["mean"] = 0.5 * (out["front"] + out["side"])
    return out


def distance_both_ways(cage_v: np.ndarray, cage_q: np.ndarray,
                       orig_v: np.ndarray, orig_t: np.ndarray, n: int = 4):
    """双向曲面距离：笼曲面点 -> 原网格；原网格顶点 -> 笼曲面点。单位 mm。"""
    from scipy.spatial import cKDTree

    from .fit import nearest_targets

    q = np.asarray(cage_q, dtype=np.int64).reshape(-1, 4)
    if q.shape[0] == 0 or np.asarray(orig_t).shape[0] == 0:
        return {"fwd_median_mm": float("inf"), "fwd_p95_mm": float("inf"),
                "rev_median_mm": float("inf"), "rev_p95_mm": float("inf")}
    sp = surface_sample_points(cage_v, q, n=n)
    _, dist, _, _ = nearest_targets(sp, np.asarray(orig_v, dtype=np.float64),
                                    np.asarray(orig_t, dtype=np.int64), normals=None)
    d = dist[np.isfinite(dist)]
    tree = cKDTree(sp)
    dr, _ = tree.query(np.asarray(orig_v, dtype=np.float64), k=1)
    return {"fwd_median_mm": float(np.median(d) * 1000.0) if d.size else float("inf"),
            "fwd_p95_mm": float(np.percentile(d, 95) * 1000.0) if d.size else float("inf"),
            "rev_median_mm": float(np.median(dr) * 1000.0),
            "rev_p95_mm": float(np.percentile(dr, 95) * 1000.0)}


# --------------------------------------------------------------------------- #
# 拓扑分类
# --------------------------------------------------------------------------- #


@dataclass
class Topo:
    kind: str            # disc / cylinder / sphere / torus / other
    loops: int
    chi: int
    genus: int
    verts: int
    tris: int
    nonmanifold_edges: int = 0

    def as_row(self) -> dict:
        return {"kind": self.kind, "loops": int(self.loops), "chi": int(self.chi),
                "genus": int(self.genus), "verts": int(self.verts), "tris": int(self.tris),
                "nonmanifold_edges": int(self.nonmanifold_edges)}


def _nonmanifold_edge_count(t: np.ndarray) -> int:
    t = np.asarray(t, dtype=np.int64).reshape(-1, 3)
    cnt: Dict[Tuple[int, int], int] = {}
    for tri in t:
        for u, w in ((int(tri[0]), int(tri[1])), (int(tri[1]), int(tri[2])),
                     (int(tri[2]), int(tri[0]))):
            k = (u, w) if u < w else (w, u)
            cnt[k] = cnt.get(k, 0) + 1
    return int(sum(1 for c in cnt.values() if c > 2))


def classify(v: np.ndarray, t: np.ndarray) -> Topo:
    """按边界环数与 χ 分类（调用前先 weld + manifoldize）。"""
    t = np.asarray(t, dtype=np.int64).reshape(-1, 3)
    loops, closed = boundary_loops(t)
    nl = len(loops)
    chi = euler_characteristic(v, t)
    nm = _nonmanifold_edge_count(t)
    genus = 0
    if nl == 0:
        genus = max(0, int(round((2 - chi) / 2.0)))
        if chi == 2:
            kind = "sphere"
        elif chi == 0:
            kind = "torus"
        else:
            kind = "other"
    elif nl == 1 and chi == 1 and nm == 0:
        kind = "disc"
    elif nl == 2 and chi == 0 and nm == 0:
        kind = "cylinder"
    else:
        kind = "other"
    if nm > 0 and kind in ("disc", "cylinder", "sphere"):
        kind = "other"
    return Topo(kind, nl, int(chi), int(genus), int(np.asarray(v).shape[0]), int(t.shape[0]), nm)


def classify_component(v: np.ndarray, t: np.ndarray, hole_frac: float = 0.10):
    """weld -> 补小孔 -> 分类。返回 (v, t, topo, info)。"""
    v2, t2, info = manifoldize(v, t, hole_frac=hole_frac)
    topo = classify(v2, t2)
    return v2, t2, topo, info


# --------------------------------------------------------------------------- #
# 调和标量场
# --------------------------------------------------------------------------- #


def cotan_weights(v: np.ndarray, t: np.ndarray):
    """余切权拉普拉斯（每个无向边一条），返回 (rows, cols, vals) 对称。"""
    v = np.asarray(v, dtype=np.float64)
    t = np.asarray(t, dtype=np.int64)
    rows, cols, vals = [], [], []
    for tri in t:
        i, j, k = int(tri[0]), int(tri[1]), int(tri[2])
        for a, b, c in ((i, j, k), (j, k, i), (k, i, j)):
            # 边 (a,b) 对面的角在 c：cot = dot(ca, cb) / |cross|
            ca = v[c] - v[a]
            cb = v[c] - v[b]
            cross = np.linalg.norm(np.cross(ca, cb))
            if cross < 1e-18:
                continue
            w = float(np.dot(ca, cb) / cross)
            rows.append(a); cols.append(b); vals.append(w)
            rows.append(b); cols.append(a); vals.append(w)
    if not vals:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    return np.asarray(rows), np.asarray(cols), np.asarray(vals)


def harmonic_field(v: np.ndarray, t: np.ndarray, fixed_idx: np.ndarray,
                   fixed_val: np.ndarray, weights: str = "cotan") -> np.ndarray:
    """解 Δf = 0，Dirichlet 固定 fixed_idx 的值。返回每个顶点的 f。"""
    n = int(v.shape[0])
    f = np.zeros(n, dtype=np.float64)
    fixed_idx = np.asarray(fixed_idx, dtype=np.int64)
    fixed_val = np.asarray(fixed_val, dtype=np.float64)
    f[fixed_idx] = fixed_val
    free = np.ones(n, dtype=bool)
    free[fixed_idx] = False
    if not free.any():
        return f
    if weights == "cotan":
        r, c, w = cotan_weights(v, t)
    else:
        t2 = np.asarray(t, dtype=np.int64)
        r = np.concatenate([t2[:, 0], t2[:, 1], t2[:, 2], t2[:, 1], t2[:, 2], t2[:, 0]])
        c = np.concatenate([t2[:, 1], t2[:, 2], t2[:, 0], t2[:, 0], t2[:, 1], t2[:, 2]])
        w = np.ones(r.size, dtype=np.float64)
    if r.size == 0:
        return f
    A = coo_matrix((w, (r, c)), shape=(n, n)).tocsr()
    # 行和 = 0 的拉普拉斯（对称负定/正定按符号都行），这里建 L = D - A
    L = diags(np.asarray(A.sum(axis=1)).reshape(-1), 0, shape=(n, n)) - A
    L = L.tocsr()
    Lff = L[free][:, free].tocsc()
    Lfb = L[free][:, fixed_idx]
    rhs = -(Lfb @ fixed_val)
    try:
        solve = factorized(Lff)
        f[free] = solve(rhs)
    except Exception:
        from scipy.sparse.linalg import spsolve
        f[free] = spsolve(Lff, rhs)
    return f


# --------------------------------------------------------------------------- #
# 等值线
# --------------------------------------------------------------------------- #


def _march_segments(v: np.ndarray, t: np.ndarray, f: np.ndarray, level: float):
    """单层等值线：返回线段端点数组 (S,2,3)。向量化实现。"""
    v = np.asarray(v, dtype=np.float64)
    tt = np.asarray(t, dtype=np.int64)
    fv = f[tt]                      # (T,3)
    above = fv >= level
    n_above = above.sum(axis=1)
    sel = (n_above == 1) | (n_above == 2)
    if not np.any(sel):
        return np.zeros((0, 2, 3))
    tt = tt[sel]
    fv = fv[sel]
    above = above[sel]
    # 三条边，每条边一个交点（若跨层）
    cross = np.stack([above[:, 0] != above[:, 1],
                      above[:, 1] != above[:, 2],
                      above[:, 2] != above[:, 0]], axis=1)   # (T,3)
    pts = np.zeros((tt.shape[0], 3, 3), dtype=np.float64)
    valid = np.zeros((tt.shape[0], 3), dtype=bool)
    for k in range(3):
        k2 = (k + 1) % 3
        m = cross[:, k]
        if not np.any(m):
            continue
        i = tt[m, k]
        j = tt[m, k2]
        fi = f[i]
        fj = f[j]
        den = fj - fi
        den = np.where(np.abs(den) < 1e-18, 1e-18, den)
        lam = np.clip((level - fi) / den, 0.0, 1.0)
        pts[m, k] = v[i] + lam[:, None] * (v[j] - v[i])
        valid[m, k] = True
    out = np.zeros((tt.shape[0], 2, 3), dtype=np.float64)
    si = np.argsort((~valid).astype(np.int64), axis=1, kind="stable")[:, :2]
    rows = np.arange(tt.shape[0])[:, None]
    out[:, 0, :] = pts[rows[:, 0], si[:, 0]]
    out[:, 1, :] = pts[rows[:, 0], si[:, 1]]
    return out


def iso_polylines(v: np.ndarray, t: np.ndarray, f: np.ndarray, level: float,
                  tol: float = 1e-6):
    """等值线折线（3D 点序列）。开放/闭合由首尾是否重合判断。"""
    segs = _march_segments(v, t, f, level)
    if segs.shape[0] == 0:
        return []
    # 用真实坐标做端点去重
    pts = segs.reshape(-1, 3)
    keys = np.round(pts / tol).astype(np.int64)
    uniq_keys, first, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    uq = pts[np.asarray(first, dtype=np.int64)]
    e0, e1 = inv[0::2], inv[1::2]
    adj: Dict[int, List[Tuple[int, int]]] = {}
    for s, (a, b) in enumerate(zip(e0, e1)):
        adj.setdefault(int(a), []).append((s, int(b)))
        adj.setdefault(int(b), []).append((s, int(a)))
    used = np.zeros(segs.shape[0], dtype=bool)
    polylines = []

    def walk(start_key: int):
        seq = [start_key]
        cur = start_key
        prev_seg = -1
        while True:
            nxt = None
            for s, other in adj.get(cur, []):
                if s == prev_seg or used[s]:
                    continue
                nxt = (s, other)
                break
            if nxt is None:
                break
            s, other = nxt
            used[s] = True
            prev_seg = s
            cur = other
            if cur == start_key:
                seq.append(cur)
                break
            seq.append(cur)
        return seq

    starts = [k for k, lst in adj.items() if len(lst) == 1]
    for st in starts:
        if all(used[s] for s, _ in adj.get(st, [])):
            continue
        seq = walk(st)
        if len(seq) >= 2:
            polylines.append(uq[np.asarray(seq, dtype=np.int64)])
    for k in list(adj.keys()):
        if all(used[s] for s, _ in adj.get(k, [])):
            continue
        seq = walk(k)
        if len(seq) >= 2:
            polylines.append(uq[np.asarray(seq, dtype=np.int64)])
    return polylines


def resample_polyline(poly: np.ndarray, count: int, closed: bool) -> np.ndarray:
    """按弧长把折线重采样成 count 个点。closed 时不重复首点。"""
    p = np.asarray(poly, dtype=np.float64).reshape(-1, 3)
    if p.shape[0] < 2:
        return np.repeat(p[:1], count, axis=0)
    if closed and np.linalg.norm(p[0] - p[-1]) < 1e-9:
        p = p[:-1]
        if p.shape[0] < 3:
            return np.repeat(p[:1], count, axis=0)
        p = np.vstack([p, p[:1]])
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    if total < 1e-12:
        return np.repeat(p[:1], count, axis=0)
    if closed:
        targets = np.linspace(0.0, total, count, endpoint=False)
    else:
        targets = np.linspace(0.0, total, count)
    out = np.empty((count, 3), dtype=np.float64)
    j = 0
    for i, x in enumerate(targets):
        while j < len(seg) - 1 and cum[j + 1] < x:
            j += 1
        span = max(cum[j + 1] - cum[j], 1e-18)
        lam = (x - cum[j]) / span
        out[i] = p[j] + np.clip(lam, 0.0, 1.0) * (p[j + 1] - p[j])
    return out


# --------------------------------------------------------------------------- #
# 网格
# --------------------------------------------------------------------------- #


def orient_quads(v: np.ndarray, q: np.ndarray, ref_v: np.ndarray, ref_t: np.ndarray,
                 ref_normals: Optional[np.ndarray] = None) -> np.ndarray:
    """让四边面绕向与原网格多数法线一致。"""
    q = np.asarray(q, dtype=np.int64).reshape(-1, 4).copy()
    if q.shape[0] == 0:
        return q
    v = np.asarray(v, dtype=np.float64)
    p = v[q]
    fn = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
    ln = np.linalg.norm(fn, axis=1)
    ln[ln < 1e-30] = 1.0
    fn = fn / ln[:, None]
    cen = p.mean(axis=1)
    if ref_normals is not None:
        rn = np.asarray(ref_normals, dtype=np.float64)
    else:
        _, rn = closest_points_and_normals(cen, ref_v, ref_t, k=8)
    if float(np.sum(np.sum(fn * rn, axis=1))) < 0:
        q = q[:, ::-1]
    return q


def orient_quads_each(v: np.ndarray, q: np.ndarray, ref_v: np.ndarray, ref_t: np.ndarray) -> np.ndarray:
    """逐面翻转绕向，使每个四边面的法线与原网格最近点法线同向（不是整批翻转）。

    `orient_quads` 只按「全部面法线的和」决定整批翻不翻，适用于同一次重网格化出来的
    规则网格；弦收缩的四边面绕向逐片随机（pair_quads 只保证环绕顺序），必须逐面判。
    """
    q = np.asarray(q, dtype=np.int64).reshape(-1, 4).copy()
    if q.shape[0] == 0 or len(ref_t) == 0:
        return q
    v = np.asarray(v, dtype=np.float64)
    p = v[q]
    fn = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
    ln = np.linalg.norm(fn, axis=1)
    ln[ln < 1e-30] = 1.0
    fn = fn / ln[:, None]
    _, rn = closest_points_and_normals(p.mean(axis=1), ref_v, ref_t, k=8)
    flip = np.einsum("ij,ij->i", fn, np.asarray(rn, np.float64)) < 0
    q[flip] = q[flip][:, ::-1]
    return q


def closest_points_and_normals(points, vertices, tris, k: int = 16):
    from .purequad import closest_points_and_normals as f
    return f(points, vertices, tris, k=k)



def _area_dims(target: int, area: float, extent_u: float, extent_v: float,
               min_u: int = 1, max_u: int = 64) -> tuple[int, int]:
    """按「目标点数 + 表面积」定格子边长，再按两个方向的物理长度定 n、m。

    h = sqrt(area / target)；n 由横向长度决定，m 由预算反推。
    """
    target = max(4, int(target))
    h = max(np.sqrt(max(float(area), 1e-12) / target), 1e-4)
    n = max(min_u, int(round(max(extent_u, 1e-6) / h)))
    m = max(1, int(round(max(extent_v, 1e-6) / h)))
    n = int(np.clip(n, min_u, max_u))
    # 同步缩放，保持长宽比、命中预算
    scale = float(np.sqrt(max(target, 1) / max(n * m, 1)))
    n = int(np.clip(round(n * scale), min_u, max_u))
    m = max(1, int(round(m * scale)))
    return n, m


def _sheet_dims(target: int, area: float, width: float, length: float,
                max_width: int = 4) -> tuple[int, int]:
    """片状网格：(n+1)(m+1) ≈ target。"""
    target = max(6, int(target))
    h = max(np.sqrt(max(float(area), 1e-12) / target), 1e-4)
    n = int(np.clip(round(max(width, 1e-6) / h), 1, max_width))
    m = max(1, int(round(target / (n + 1))) - 1)
    return n, m

def _choose_dims(target: int, ratio: float, min_side: int = 1, max_side: int = 64):
    """在 (n+1)(m+1) ≈ target、n/m ≈ ratio 下取整数尺寸。"""
    target = max(4, int(target))
    ratio = float(np.clip(ratio, 1.0 / 64.0, 64.0))
    best = None
    for n in range(min_side, max_side + 1):
        for m in range(min_side, max_side + 1):
            got = (n + 1) * (m + 1)
            if got > target * 1.6 + 8:
                continue
            cost = abs(got - target) / max(target, 1) + 0.35 * abs(np.log((n / m) / ratio))
            if best is None or cost < best[0]:
                best = (cost, n, m)
    if best is None:
        return 1, max(1, target // 2 - 1)
    return best[1], best[2]


def _boundary_uv_for_loops(v, t, loop, corners):
    """把一条边界环按 4 个角点分成 4 段，映射到单位矩形边界。"""
    p = v[loop]
    seg = np.linalg.norm(np.diff(np.vstack([p, p[:1]]), axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    pos = {int(x): float(cum[i]) / max(total, 1e-18) for i, x in enumerate(loop)}
    # 角点在环里的位置
    cidx = [int(np.nonzero(loop == c)[0][0]) for c in corners]
    cpos = [pos[int(c)] for c in corners]
    order = np.argsort(cpos)
    cidx = [cidx[k] for k in order]
    cpos = [cpos[k] for k in order]
    # 旋转到 c0 开头，并把首角点补到末尾（表示一圈）
    k0 = int(np.argmin(cpos))
    cidx = cidx[k0:] + [x + len(loop) for x in cidx[:k0]]
    cpos = cpos[k0:] + [x + 1.0 for x in cpos[:k0]]
    cidx.append(cidx[0] + len(loop))
    cpos.append(cpos[0] + 1.0)
    uv = np.zeros((len(loop), 2), dtype=np.float64)
    rect = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    for side in range(4):
        i0, i1 = cidx[side], cidx[side + 1]
        p0, p1 = cpos[side], cpos[side + 1]
        nstep = (i1 - i0) % len(loop)
        for k in range(nstep + 1):
            ii = (i0 + k) % len(loop)
            f = (pos[int(loop[ii])] - p0) / max(p1 - p0, 1e-18)
            if f < -1e-9:
                f += 1.0
            f = float(np.clip(f, 0.0, 1.0))
            uv[ii] = rect[side] + f * (rect[(side + 1) % 4] - rect[side])
    return uv


def _pick_corners(v: np.ndarray, loop: np.ndarray):
    """沿主轴的 4 个对角极值选角点；退化时按弧长四等分。

    用 (±e0 ± e1) 四个对角方向而不是单轴方向：矩形/带状片的单轴极值点落在
    边的中点，会把角点选错，导致参数化扭曲。
    """
    p = v[loop]
    c = p.mean(axis=0)
    x = p - c
    cov = x.T @ x / max(len(x), 1)
    w, vec = np.linalg.eigh(cov)
    e0 = vec[:, -1]
    e1 = vec[:, -2]
    cand = []
    for d in (e0 + e1, e0 - e1, -e0 + e1, -e0 - e1):
        cand.append(int(loop[int(np.argmax(x @ d))]))
    cand = list(dict.fromkeys(cand))
    if len(cand) < 4:
        # 弧长四等分
        seg = np.linalg.norm(np.diff(np.vstack([p, p[:1]]), axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        total = cum[-1]
        cand = []
        for f in (0.0, 0.25, 0.5, 0.75):
            k = int(np.argmin(np.abs(cum[:-1] - f * total)))
            cand.append(int(loop[k]))
        cand = list(dict.fromkeys(cand))
        if len(cand) < 4:
            return None
    # 按环上顺序排好（以最近起点开始）
    order = [int(np.nonzero(loop == c)[0][0]) for c in cand]
    order_sorted = sorted(order)
    cand = [cand[order.index(i)] for i in order_sorted]
    return cand[:4] if len(cand) >= 4 else None


@dataclass
class GridResult:
    vertices: np.ndarray
    quads: np.ndarray
    kind: str
    n: int = 0
    m: int = 0
    periodic: bool = False
    contour_levels: int = 0
    note: str = ""
    degenerate: int = 0


def _grid_from_levels(levels: List[np.ndarray], periodic: bool, closed_flag: bool):
    """把 m+1 条重采样等值线连成规则网格。"""
    if len(levels) < 2:
        return None
    # 最后一道方向校正：相邻行的切向点积为负就翻转该行（防止蝴蝶结面）
    if not periodic:
        for j in range(1, len(levels)):
            a, b = levels[j - 1], levels[j]
            if a.shape != b.shape or a.shape[0] < 3:
                continue
            ta = a[1:] - a[:-1]
            tb = b[1:] - b[:-1]
            if float(np.sum(ta * tb)) < 0.0:
                levels[j] = b[::-1]
    w = levels[0].shape[0]
    if any(x.shape[0] != w for x in levels):
        w = min(x.shape[0] for x in levels)
        levels = [x[:w] for x in levels]
    if w < 2:
        return None
    vs = np.concatenate(levels, axis=0)
    rows = len(levels)
    quads = []
    if periodic:
        n = w
        m = rows - 1
        for j in range(m):
            for i in range(n):
                i2 = (i + 1) % n
                quads.append([j * n + i, j * n + i2, (j + 1) * n + i2, (j + 1) * n + i])
        return vs, np.asarray(quads, dtype=np.int64), n, m
    n = w - 1
    m = rows - 1
    for j in range(m):
        for i in range(n):
            a = j * w + i
            quads.append([a, a + 1, a + w + 1, a + w])
    return vs, np.asarray(quads, dtype=np.int64), n, m


def _levels_along(v, t, f, count, closed: bool, align_start: bool = True):
    """按 f 的等分位取等值线，重采样成 count 点。返回 (levels, ok)。"""
    levels = []
    prev_start = None
    prev_end = None
    for k in range(1, count):
        lv = k / float(count)
        polys = iso_polylines(v, t, f, lv)
        if not polys:
            continue
        # 取最长的那条（复杂分量可能被切成几段）
        poly = max(polys, key=lambda x: float(np.linalg.norm(np.diff(x, axis=0), axis=1).sum()))
        pts = resample_polyline(poly, count, closed=closed)
        if closed:
            if align_start and prev_start is not None:
                d = np.linalg.norm(pts - prev_start[None, :], axis=1)
                r = int(np.argmin(d))
                pts = np.roll(pts, -r, axis=0)
            prev_start = pts[0]
        else:
            # 定向：两端的对应关系都看，避免只有一端接近时误判（会做出蝴蝶结面）
            if prev_start is not None and prev_end is not None:
                d0 = np.linalg.norm(pts[0] - prev_start) + np.linalg.norm(pts[-1] - prev_end)
                d1 = np.linalg.norm(pts[-1] - prev_start) + np.linalg.norm(pts[0] - prev_end)
                if d1 < d0:
                    pts = pts[::-1]
            elif prev_start is not None:
                if np.linalg.norm(pts[0] - prev_start) > np.linalg.norm(pts[-1] - prev_start):
                    pts = pts[::-1]
            prev_start = pts[0]
            prev_end = pts[-1]
        levels.append(pts)
    return levels


def grid_disc(v: np.ndarray, t: np.ndarray, target: int,
              max_width: int | None = None) -> Optional[GridResult]:
    """圆盘（开片）：两条长边界边为 t=0/1，等值线横跨宽度。"""
    loops, closed = boundary_loops(t)
    loops = [l for l, c in zip(loops, closed) if c]
    if not loops:
        return None
    loop = max(loops, key=len)
    corners = _pick_corners(v, loop)
    if corners is None:
        return None
    buv = _boundary_uv_for_loops(v, t, loop, corners)
    f = harmonic_field(v, t, loop, buv[:, 1])
    p = np.asarray(v, dtype=np.float64)[loop]
    seg = np.linalg.norm(np.diff(np.vstack([p, p[:1]]), axis=0), axis=1)
    total = float(seg.sum())
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    pos = {int(x): float(cum[i]) / max(total, 1e-18) for i, x in enumerate(loop)}
    cpos = [pos[int(c)] for c in corners]
    widths, lengths = [], []
    for side in range(4):
        i0, i1 = cpos[side], cpos[(side + 1) % 4]
        if i1 <= i0:
            i1 += 1.0
        arc = (i1 - i0) * total
        (widths if side in (0, 2) else lengths).append(arc)
    width = float(np.mean(widths)) if widths else float(np.mean(lengths))
    length = float(np.mean(lengths)) if lengths else 1.0
    ratio = width / max(length, 1e-9)
    n_cells, m_cells = _choose_dims(target, ratio)
    if max_width is not None:
        n_cells = int(np.clip(n_cells, 1, max_width))
        m_cells = max(1, int(round(target / (n_cells + 1))) - 1)
    # 两条长边（v=0 / v=1）直接用原始边界折线重采样
    seg0 = [int(loop[i]) for i in range(len(loop)) if abs(buv[i, 1]) < 1e-9]
    seg1 = [int(loop[i]) for i in range(len(loop)) if abs(buv[i, 1] - 1.0) < 1e-9]
    if len(seg0) < 2 or len(seg1) < 2:
        return None
    line0 = _resample_path(np.asarray(v)[seg0], n_cells + 1)
    line1 = _resample_path(np.asarray(v)[seg1], n_cells + 1)
    inner = _levels_along(v, t, f, m_cells, closed=False)
    inner = inner[: max(0, m_cells - 1)]
    if not inner:
        return None
    ref = inner[0][0]
    if np.linalg.norm(line0[0] - ref) > np.linalg.norm(line0[-1] - ref):
        line0 = line0[::-1]
    if np.linalg.norm(line1[0] - ref) > np.linalg.norm(line1[-1] - ref):
        line1 = line1[::-1]
    out = []
    prev = line0
    for pts in inner:
        if np.linalg.norm(pts[0] - prev[-1]) > np.linalg.norm(pts[-1] - prev[-1]):
            pts = pts[::-1]
        out.append(pts)
        prev = pts
    inner = out
    levels = [line0] + inner + [line1]
    res = _grid_from_levels(levels, periodic=False, closed_flag=False)
    if res is None:
        return None
    vs, qs, n, m = res
    return GridResult(vs, qs, "disc", n, m, False, len(levels), "")


def _resample_path(points: np.ndarray, count: int) -> np.ndarray:
    p = np.asarray(points, dtype=np.float64)
    if p.shape[0] < 2:
        return np.repeat(p[:1], count, axis=0)
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    if total < 1e-12:
        return np.repeat(p[:1], count, axis=0)
    targets = np.linspace(0.0, total, count)
    out = np.empty((count, 3))
    j = 0
    for i, x in enumerate(targets):
        while j < len(seg) - 1 and cum[j + 1] < x:
            j += 1
        lam = (x - cum[j]) / max(cum[j + 1] - cum[j], 1e-18)
        out[i] = p[j] + np.clip(lam, 0, 1) * (p[j + 1] - p[j])
    return out


def grid_cylinder(v: np.ndarray, t: np.ndarray, target: int,
                  loops: Optional[List[np.ndarray]] = None) -> Optional[GridResult]:
    """圆筒：两条边界环为 t=0/1，等值线是闭合环。"""
    if loops is None:
        loops, closed = boundary_loops(t)
        loops = [l for l, c in zip(loops, closed) if c]
    if len(loops) < 2:
        return None
    # 取最大的两条环
    loops = sorted(loops, key=len, reverse=True)[:2]
    l0, l1 = loops[0], loops[1]
    fixed_idx = np.concatenate([l0, l1])
    fixed_val = np.concatenate([np.zeros(len(l0)), np.ones(len(l1))])
    f = harmonic_field(v, t, fixed_idx, fixed_val)
    # 周长与长度
    p0, p1 = v[l0], v[l1]
    circ = 0.5 * (float(np.linalg.norm(np.diff(np.vstack([p0, p0[:1]]), axis=0), axis=1).sum())
                  + float(np.linalg.norm(np.diff(np.vstack([p1, p1[:1]]), axis=0), axis=1).sum()))
    # 长度：两条环按弧长对应后逐点距离的均值（对同心圆环也成立）
    nn = min(len(p0), len(p1), 64)
    q0 = p0[np.linspace(0, len(p0) - 1, nn).astype(int)]
    q1 = p1[np.linspace(0, len(p1) - 1, nn).astype(int)]
    # 对齐：让 q1 与 q0 的起点最近
    best = None
    for shift in range(nn):
        cand = np.roll(q1, shift, axis=0)
        d = float(np.linalg.norm(cand - q0, axis=1).mean())
        if best is None or d < best[0]:
            best = (d, cand)
    length = max(float(np.linalg.norm(best[1] - q0, axis=1).mean()), 1e-6)
    area = float(face_areas(v, t).sum())
    n_pts, m_cells = _area_dims(target, area, circ, length, min_u=3, max_u=64)
    inner = _levels_along(v, t, f, m_cells, closed=True)
    inner = inner[: max(0, m_cells - 1)]
    # 边界环重采样；对齐到第一条内线的起点
    b0 = resample_polyline(np.vstack([p0, p0[:1]]), n_pts, closed=True)
    b1 = resample_polyline(np.vstack([p1, p1[:1]]), n_pts, closed=True)
    if inner:
        ref = inner[0][0]
        r = int(np.argmin(np.linalg.norm(b0 - ref[None, :], axis=1)))
        b0 = np.roll(b0, -r, axis=0)
        # b1 与 b0 的角向对应：取 b0 起点最近的点
        r = int(np.argmin(np.linalg.norm(b1 - b0[0][None, :], axis=1)))
        b1 = np.roll(b1, -r, axis=0)
        out = []
        prev = b0
        for pts in inner:
            d = np.linalg.norm(pts - prev[0][None, :], axis=1)
            r = int(np.argmin(d))
            pts = np.roll(pts, -r, axis=0)
            out.append(pts)
            prev = pts
        if out:
            r = int(np.argmin(np.linalg.norm(b1 - out[-1][0][None, :], axis=1)))
            b1 = np.roll(b1, -r, axis=0)
        inner = out
    levels = [b0] + inner + [b1]
    res = _grid_from_levels(levels, periodic=True, closed_flag=True)
    if res is None:
        return None
    vs, qs, n, m = res
    return GridResult(vs, qs, "cylinder", n, m, True, len(levels), "")


def grid_sphere(v: np.ndarray, t: np.ndarray, target: int,
                axis: Optional[np.ndarray] = None) -> Optional[GridResult]:
    """封闭细长体：沿主轴去掉两端小帽 -> 圆筒。返回的网格两端是小孔。"""
    v = np.asarray(v, dtype=np.float64)
    t = np.asarray(t, dtype=np.int64)
    if axis is None:
        c = v.mean(axis=0)
        x = v - c
        w, vec = np.linalg.eigh(x.T @ x / max(len(x), 1))
        axis = vec[:, -1]
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / max(np.linalg.norm(axis), 1e-18)
    proj = v @ axis
    lo, hi = float(proj.min()), float(proj.max())
    span = hi - lo
    cut = 0.04 * span
    # 删掉两端小帽的三角形
    keep_tri = []
    for tri in t:
        p = proj[tri]
        if p.max() > hi - cut or p.min() < lo + cut:
            continue
        keep_tri.append(tri)
    t2 = np.asarray(keep_tri, dtype=np.int64)
    if t2.shape[0] < 8:
        return None
    used = np.unique(t2.reshape(-1))
    remap = -np.ones(v.shape[0], dtype=np.int64)
    remap[used] = np.arange(used.size)
    v2 = v[used]
    t2 = remap[t2]
    loops, closed = boundary_loops(t2)
    loops = [l for l, c in zip(loops, closed) if c]
    if len(loops) < 2:
        return None
    res = grid_cylinder(v2, t2, target, loops=loops)
    if res is None:
        return None
    res.kind = "sphere"
    res.note = "两端去掉主轴两端 4% 的小帽；小孔直径见统计"
    return res


# --------------------------------------------------------------------------- #
# 保边界的模板路线（其它分量）
# --------------------------------------------------------------------------- #


def pin_boundary_to_original(vertices: np.ndarray, quads: np.ndarray,
                             orig_v: np.ndarray, orig_t: np.ndarray):
    """把笼的每条边界环按弧长重采样成原网格对应边界环，替换笼边界顶点。

    匹配规则：环的质心最近、周长比例最接近（每个原环只用一次）。
    返回 (新顶点, 匹配表)。
    """
    v = np.asarray(vertices, dtype=np.float64).copy()
    q = np.asarray(quads, dtype=np.int64)
    if q.shape[0] == 0:
        return v, []
    qt = quads_to_tris(q)
    oloops, oclosed = boundary_loops(np.asarray(orig_t, dtype=np.int64))
    oloops = [l for l, c in zip(oloops, oclosed) if c and len(l) >= 3]
    if not oloops:
        return v, []
    cloops, cclosed = boundary_loops(qt)
    cloops = [l for l, c in zip(cloops, cclosed) if c and len(l) >= 4]
    if not cloops:
        return v, []
    oinfo = []
    for ol in oloops:
        op = np.asarray(orig_v, dtype=np.float64)[ol]
        seg = np.linalg.norm(np.diff(np.vstack([op, op[:1]]), axis=0), axis=1)
        oinfo.append({"loop": ol, "center": op.mean(axis=0), "perimeter": float(seg.sum())})
    used = set()
    matches = []
    for cl in cloops:
        pc = v[cl]
        seg = np.linalg.norm(np.diff(np.vstack([pc, pc[:1]]), axis=0), axis=1)
        per = float(seg.sum())
        cen = pc.mean(axis=0)
        best = None
        for i, oi in enumerate(oinfo):
            if i in used:
                continue
            d = float(np.linalg.norm(oi["center"] - cen))
            r = abs(float(np.log(max(oi["perimeter"], 1e-9) / max(per, 1e-9))))
            cost = d + 0.10 * r
            if best is None or cost < best[0]:
                best = (cost, i)
        if best is None:
            continue
        i = best[1]
        used.add(i)
        ol = oinfo[i]["loop"]
        op = np.asarray(orig_v, dtype=np.float64)[ol]
        pts = resample_polyline(np.vstack([op, op[:1]]), len(cl) + 1, closed=True)[:-1]
        d = np.linalg.norm(pts - v[cl[0]][None, :], axis=1)
        r = int(np.argmin(d))
        pts = np.roll(pts, -r, axis=0)
        v[cl] = pts
        matches.append({"cage_loop": int(len(cl)), "orig_loop": int(len(ol)),
                        "perimeter_mm": per * 1000.0,
                        "orig_perimeter_mm": oinfo[i]["perimeter"] * 1000.0})
    return v, matches


def pin_boundary_in_unit(vertices, quads, orig_v, orig_t):
    """对整个单元（可能多个分量）做边界钉住：按分量拆开后分别处理。"""
    from .purequad import split_components

    v = np.asarray(vertices, dtype=np.float64)
    q = np.asarray(quads, dtype=np.int64)
    tris = []
    for f in q:
        tris.append([int(f[0]), int(f[1]), int(f[2])])
        tris.append([int(f[0]), int(f[2]), int(f[3])])
    comps = split_components(v, np.asarray(tris, dtype=np.int64))
    # 每个笼顶点属于哪个分量
    comp_of = -np.ones(v.shape[0], dtype=np.int64)
    for ci, (cv, cf) in enumerate(comps):
        # 用位置匹配回全局（split_components 保留原坐标顺序，可用 KD 树）
        tree = cKDTree(v)
        _, idx = tree.query(cv, k=1)
        comp_of[idx] = ci
    # 原网格分量
    ocomps = split_components(np.asarray(orig_v, dtype=np.float64),
                              np.asarray(orig_t, dtype=np.int64))
    out = v.copy()
    allm = []
    for ci, (cv, cf) in enumerate(comps):
        sel = comp_of == ci
        if not sel.any():
            continue
        # 该分量内的四边面（顶点都在 sel 里）
        qsel = q[np.all(sel[q], axis=1)]
        if qsel.shape[0] == 0:
            continue
        # 局部索引
        used = np.unique(qsel.reshape(-1))
        remap = -np.ones(v.shape[0], dtype=np.int64)
        remap[used] = np.arange(used.size)
        lv = v[used]
        lq = remap[qsel]
        # 找最近的原始分量
        best = None
        oc = lv.mean(axis=0)
        for ov, ot in ocomps:
            d = float(np.linalg.norm(ov.mean(axis=0) - oc))
            if best is None or d < best[0]:
                best = (d, ov, ot)
        if best is None:
            continue
        pv, m = pin_boundary_to_original(lv, lq, best[1], best[2])
        if _DEBUG_PIN:
            print("   pin comp", ci, "sel", int(sel.sum()), "qsel", qsel.shape, "match", len(m))
        out[used] = pv
        allm.extend(m)
    return out, allm


def boundary_polyline_deviation(vertices, quads, orig_v, orig_t):
    """笼边界与原网格边界的平均/最大偏差（mm），用最近的原始边界环点。"""
    qt = quads_to_tris(np.asarray(quads, dtype=np.int64))
    bedges, ends, _ = boundary_edges(qt)
    if not bedges:
        return {"mean_mm": 0.0, "max_mm": 0.0, "vertices": 0}
    bverts = sorted({v for k in bedges for v in ends[k]})
    p = np.asarray(vertices, dtype=np.float64)[bverts]
    oloops, oclosed = boundary_loops(np.asarray(orig_t, dtype=np.int64))
    op = [np.asarray(orig_v, dtype=np.float64)[l] for l, c in zip(oloops, oclosed) if c]
    if not op:
        return {"mean_mm": 0.0, "max_mm": 0.0, "vertices": len(bverts)}
    dense = []
    for loop in op:
        dense.append(resample_polyline(np.vstack([loop, loop[:1]]), 400, closed=True))
    tree = cKDTree(np.concatenate(dense, axis=0))
    d, _ = tree.query(p, k=1)
    return {"mean_mm": float(d.mean() * 1000.0), "max_mm": float(d.max() * 1000.0),
            "vertices": int(len(bverts))}


def grid_component(v: np.ndarray, t: np.ndarray, target: int, topo: Topo,
                   max_width: int | None = None,
                   ref_normals: Optional[np.ndarray] = None) -> Optional[GridResult]:
    """按拓扑类型选参数化路线；失败返回 None。返回的网格绕向与原网格一致。"""
    try:
        g = None
        if topo.kind == "disc":
            g = grid_disc(v, t, target, max_width=max_width)
        elif topo.kind == "cylinder":
            g = grid_cylinder(v, t, target)
        elif topo.kind == "sphere":
            g = grid_sphere(v, t, target)
        if g is None or g.vertices.shape[0] == 0:
            return g
        g.quads = orient_quads(g.vertices, g.quads, v, t, ref_normals=ref_normals)
        return g
    except Exception as exc:  # pragma: no cover - 离线工具容错
        return GridResult(np.zeros((0, 3)), np.zeros((0, 4)), "failed",
                          note=f"{type(exc).__name__}: {exc}")


# --------------------------------------------------------------------------- #
# 片状分量的扫掠网格（拓扑是「其它」、形状是薄片：发束、丝带、蝴蝶结等）
# --------------------------------------------------------------------------- #


def quads_to_tris(quads: np.ndarray) -> np.ndarray:
    q = np.asarray(quads, dtype=np.int64).reshape(-1, 4)
    return np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]], axis=0)


def _mesh_graph(v: np.ndarray, t: np.ndarray):
    """无向顶点图（边去重）。"""
    t = np.asarray(t, dtype=np.int64).reshape(-1, 3)
    a = np.concatenate([t[:, 0], t[:, 1], t[:, 2]])
    b = np.concatenate([t[:, 1], t[:, 2], t[:, 0]])
    lo = np.minimum(a, b)
    hi = np.maximum(a, b)
    key = lo.astype(np.int64) * (int(v.shape[0]) + 1) + hi
    _, idx = np.unique(key, return_index=True)
    e0 = lo[idx]
    e1 = hi[idx]
    w = np.linalg.norm(np.asarray(v)[e0] - np.asarray(v)[e1], axis=1)
    return e0, e1, np.maximum(w, 1e-9)


def geodesic_farthest(v: np.ndarray, t: np.ndarray, seed: int | None = None):
    """近似直径端点：从质心最近点出发两次 Dijkstra。返回 (路径顶点, 测地长度)。"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    v = np.asarray(v, dtype=np.float64)
    if v.shape[0] > 12000:
        idx = np.linspace(0, v.shape[0] - 1, 12000).astype(np.int64)
        # 太大时退化为 PCA 轴两端（避免 Dijkstra 过慢）
        c = v.mean(axis=0)
        x = v - c
        w2, vec = np.linalg.eigh(x.T @ x / max(len(x), 1))
        ax = vec[:, -1]
        a = int(np.argmax(x @ ax))
        b = int(np.argmin(x @ ax))
        return np.asarray([a, b], dtype=np.int64), float(np.linalg.norm(v[a] - v[b]))
    n = v.shape[0]
    e0, e1, w = _mesh_graph(v, t)
    g = coo_matrix((np.r_[w, w], (np.r_[e0, e1], np.r_[e1, e0])), shape=(n, n)).tocsr()
    if seed is None:
        c = v.mean(axis=0)
        seed = int(np.argmin(((v - c) ** 2).sum(axis=1)))
    d0 = dijkstra(g, indices=int(seed))
    a = int(np.argmax(np.where(np.isfinite(d0), d0, -1)))
    da, pred = dijkstra(g, indices=a, return_predecessors=True)
    b = int(np.argmax(np.where(np.isfinite(da), da, -1)))
    path = [b]
    cur = b
    while cur != a and len(path) < n + 1:
        cur = int(pred[cur])
        if cur < 0:
            break
        path.append(cur)
    path.reverse()
    return np.asarray(path, dtype=np.int64), float(da[b])


def _axis_positions(v: np.ndarray, path: np.ndarray):
    p = np.asarray(v, dtype=np.float64)[path]
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if len(seg) == 0:
        return p[:1], np.array([[0.0, 0.0, 1.0]]), np.zeros(1), 1e-9
    tang = np.diff(p, axis=0) / np.maximum(seg[:, None], 1e-12)
    return p, tang, cum, float(cum[-1])


def _project_to_axis(pts: np.ndarray, p: np.ndarray, tang: np.ndarray,
                     cum: np.ndarray):
    pts = np.asarray(pts, dtype=np.float64)
    n = pts.shape[0]
    s = np.zeros(n)
    q = np.zeros((n, 3))
    tt = np.zeros((n, 3))
    segs = np.diff(p, axis=0)
    seglen = np.linalg.norm(segs, axis=1)
    best = np.full(n, np.inf)
    for k in range(segs.shape[0]):
        a = p[k]
        d = segs[k]
        L2 = max(float(d @ d), 1e-18)
        lam = np.clip(((pts - a) @ d) / L2, 0.0, 1.0)
        proj = a + lam[:, None] * d
        dist = ((pts - proj) ** 2).sum(axis=1)
        take = dist < best
        best[take] = dist[take]
        s[take] = cum[k] + lam[take] * seglen[k]
        q[take] = proj[take]
        tt[take] = tang[k]
    return s, q, tt


def sheet_grid(v: np.ndarray, t: np.ndarray, target: int,
               max_width: int = 4, u_scale: float = 1.0) -> Optional[GridResult]:
    """薄片扫掠网格：轴 = 测地近似直径路径，按 (弧长, 横向偏移) 分箱平均。

    洞与非流形碎片不影响参数化（分箱后自然被网格跨过）。
    """
    v = np.asarray(v, dtype=np.float64)
    t = np.asarray(t, dtype=np.int64)
    if v.shape[0] < 8 or t.shape[0] < 6:
        return None
    path, diam = geodesic_farthest(v, t)
    if path.size < 2 or diam < 1e-6:
        return None
    p, tang, cum, total = _axis_positions(v, path)
    # 轴折线平滑 + 等距重采样，避免 Dijkstra 顶点路径的锯齿
    if p.shape[0] >= 5:
        for _ in range(3):
            p[1:-1] = 0.25 * p[:-2] + 0.5 * p[1:-1] + 0.25 * p[2:]
        seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        total = float(cum[-1])
        npts = max(3, int(total / 0.01))
        p2 = resample_polyline(p, npts, closed=False)
        p = p2
        seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        total = float(cum[-1])
        tang = np.diff(p, axis=0) / np.maximum(seg[:, None], 1e-12)
    s, q, tt = _project_to_axis(v, p, tang, cum)
    # 横向方向用全局第二主轴，避免局部法线翻转导致网格扭转
    c0 = v.mean(axis=0)
    x0 = v - c0
    w0, vec0 = np.linalg.eigh(x0.T @ x0 / max(len(x0), 1))
    e1g = vec0[:, -2]
    e_lat = e1g[None, :] - np.sum(e1g[None, :] * tt, axis=1, keepdims=True) * tt
    le = np.linalg.norm(e_lat, axis=1)
    bad = le < 1e-6
    if np.any(bad):
        fb = np.cross(tt, np.array([0.0, 1.0, 0.0]))
        nf = np.linalg.norm(fb, axis=1)
        nf[nf < 1e-9] = 1.0
        fb = fb / nf[:, None]
        e_lat[bad] = fb[bad]
        le[bad] = 1.0
    e_lat = e_lat / le[:, None]
    u = np.sum((v - q) * e_lat, axis=1)

    sn = s / max(total, 1e-9)
    u_lo, u_hi = np.percentile(u, 2.5), np.percentile(u, 97.5)
    width = max(float(u_hi - u_lo), 1e-6)
    area = float(face_areas(v, t).sum())
    n_cells, m_cells = _sheet_dims(target, area, width, total, max_width=max_width)
    rows, cols = m_cells + 1, n_cells + 1
    row_idx = np.clip((sn * m_cells).astype(np.int64), 0, m_cells)
    un = np.zeros(v.shape[0])
    for j in range(rows):
        sel = row_idx == j
        if not np.any(sel):
            continue
        lo, hi = np.percentile(u[sel], 0.5), np.percentile(u[sel], 99.5)
        if (hi - lo) < 1e-9:
            un[sel] = 0.5
        else:
            mid = 0.5 * (lo + hi)
            un[sel] = 0.5 + (u[sel] - mid) / (hi - lo) * u_scale
    col_idx = np.clip((np.clip(un, 0, 1) * n_cells).astype(np.int64), 0, n_cells)
    acc = np.zeros((rows, cols, 3))
    cnt = np.zeros((rows, cols))
    for i in range(v.shape[0]):
        acc[row_idx[i], col_idx[i]] += v[i]
        cnt[row_idx[i], col_idx[i]] += 1
    ok = cnt > 0
    grid = np.zeros((rows, cols, 3))
    grid[ok] = acc[ok] / cnt[ok][:, None]
    # 空格子不能直接复制相邻格的位置：那样会出现零面积的面，随后被拓扑清理删掉，
    # 留下大片空洞（M2.25 实测上衣袖口、肩带花边丢了一半到七成的面）。
    # 一行里有两个以上有效格时，把整行的列均匀铺在有效范围内（按列号线性插值）；
    # 不足两个有效格的行由相邻的完整行按行号线性插值。
    good = np.zeros(rows, dtype=bool)
    for j in range(rows):
        xs = np.nonzero(ok[j])[0]
        if xs.size >= 2:
            pos = np.linspace(float(xs[0]), float(xs[-1]), cols)
            row = grid[j, xs]
            grid[j] = np.stack([np.interp(pos, xs.astype(np.float64), row[:, a])
                                for a in range(3)], axis=1)
            good[j] = True
    gj = np.nonzero(good)[0]
    if gj.size == 0:
        return None
    for j in range(rows):
        if good[j]:
            continue
        if gj.size == 1 or j < gj[0] or j > gj[-1]:
            near = int(gj[np.argmin(np.abs(gj - j))])
            shift = np.zeros(3)
            if ok[j].any():
                shift = (acc[j][ok[j]].sum(axis=0) / cnt[j][ok[j]].sum()) - grid[near].mean(axis=0)
            grid[j] = grid[near] + shift
        else:
            a = int(gj[gj < j].max()); b = int(gj[gj > j].min())
            w = (j - a) / float(b - a)
            grid[j] = (1.0 - w) * grid[a] + w * grid[b]
    # 轻度平滑（保边界行），去掉分箱带来的抖动
    if rows >= 3 and cols >= 3:
        g2 = grid.copy()
        for _ in range(1):
            g2[1:-1, 1:-1] = (0.25 * grid[:-2, 1:-1] + 0.25 * grid[2:, 1:-1]
                              + 0.25 * grid[1:-1, :-2] + 0.25 * grid[1:-1, 2:])
        grid = g2
    verts = grid.reshape(-1, 3)
    quads = []
    for j in range(m_cells):
        for i in range(n_cells):
            a = j * cols + i
            quads.append([a, a + 1, a + cols + 1, a + cols])
    qs = np.asarray(quads, dtype=np.int64)
    return GridResult(verts, qs, "sheet", n_cells, m_cells, False, rows, "sweep")


def sheet_like(v: np.ndarray, t: np.ndarray) -> bool:
    """薄片判据：面积 / (2×对角线) 远小于对角线。"""
    v = np.asarray(v, dtype=np.float64)
    area = float(face_areas(v, t).sum())
    diag = float(np.linalg.norm(v.max(axis=0) - v.min(axis=0)))
    if diag < 1e-9:
        return False
    width = area / max(2.0 * diag, 1e-9)
    return width < 0.30 * diag and diag > 0.01


def tube_grid(v: np.ndarray, t: np.ndarray, target: int,
              axis: Optional[np.ndarray] = None,
              max_columns: int = 64) -> Optional[GridResult]:
    """管状/环状分量的扫掠网格：沿轴分层，每层按极角分扇区平均。

    适合裙子、上衣躯干、袖子、敞开的环带：横截面近凸，按角度排序即可；
    洞/缺口只会让某些扇区的点数变少，不会让网格破洞。
    """
    v = np.asarray(v, dtype=np.float64)
    t = np.asarray(t, dtype=np.int64)
    if v.shape[0] < 8 or t.shape[0] < 4:
        return None
    if axis is None:
        c = v.mean(axis=0)
        x = v - c
        w2, vec = np.linalg.eigh(x.T @ x / max(len(x), 1))
        axis = vec[:, -1]
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / max(np.linalg.norm(axis), 1e-18)
    # 轴向分段
    h = v @ axis
    lo, hi = float(h.min()), float(h.max())
    span = hi - lo
    if span < 1e-6:
        return None
    # 环向用垂直于轴的平面基
    e1 = np.cross(axis, np.array([0.0, 0.0, 1.0]))
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.cross(axis, np.array([0.0, 1.0, 0.0]))
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    e2 = e2 / max(np.linalg.norm(e2), 1e-18)
    # 估周长：用每层凸包周长中位数粗估（简单用外接圆）
    rad = v - np.outer(h, axis)
    rc = np.linalg.norm(rad - rad.mean(axis=0)[None, :], axis=1)
    # 每层按角度排序后的折线长度作为横截面周长估计
    per_rows = []
    h_bin = np.clip(((h - lo) / max(span, 1e-9) * 12).astype(np.int64), 0, 11)
    for j in range(12):
        sel = h_bin == j
        if sel.sum() < 8:
            continue
        pts = v[sel]
        ctr = pts.mean(axis=0)
        rel = pts - ctr - np.outer((pts - ctr) @ axis, axis)
        ang = np.arctan2(rel @ e2, rel @ e1)
        o = np.argsort(ang)
        pp = rel[o]
        per_rows.append(float(np.linalg.norm(np.diff(np.vstack([pp, pp[:1]]), axis=0), axis=1).sum()))
    circ = float(np.median(per_rows)) if per_rows else 2 * np.pi * float(np.percentile(rc, 90))
    area = float(face_areas(v, t).sum())
    n_cols, m_cells = _area_dims(target, area, circ, span, min_u=6, max_u=max_columns)
    # 小分量的 min_u=6 会把点数撑到目标的两三倍（睫毛、眉毛、小发束）；
    # 按目标反推环向行数，保证 n_cols × (m_cells+1) 不超过目标 15%。
    if n_cols * (m_cells + 1) > 1.15 * max(int(target), 1):
        m_cells = max(1, int(np.floor(max(int(target), 1) / float(n_cols))) - 1)
    rows = m_cells + 1
    row_idx = np.clip(((h - lo) / max(span, 1e-9) * m_cells).astype(np.int64), 0, m_cells)
    # 每层中心，按角度分扇区
    grid = np.zeros((rows, n_cols, 3))
    cnt = np.zeros((rows, n_cols))
    for j in range(rows):
        sel = row_idx == j
        if not np.any(sel):
            continue
        pts = v[sel]
        ctr = pts.mean(axis=0)
        rel = pts - ctr - np.outer((pts - ctr) @ axis, axis)
        ang = np.arctan2(rel @ e2, rel @ e1)
        bi = np.clip(((ang + np.pi) / (2 * np.pi) * n_cols).astype(np.int64), 0, n_cols - 1)
        for i in range(n_cols):
            m = bi == i
            if np.any(m):
                grid[j, i] = pts[m].mean(axis=0)
                cnt[j, i] = 1
    ok = cnt > 0
    # 空扇区：在同层内按环形插值
    for j in range(rows):
        if ok[j].any():
            idx = np.nonzero(ok[j])[0]
            for i in range(n_cols):
                if not ok[j, i]:
                    d = np.abs(idx - i)
                    d = np.minimum(d, n_cols - d)
                    k = int(np.argmin(d))
                    grid[j, i] = grid[j, idx[k]]
        else:
            near = int(np.argmin(np.abs(np.arange(rows) - j)))
            grid[j] = grid[near]
    # 让角度方向连续：相邻层之间按最小位移旋转对齐（避免扇区编号错位）
    for j in range(1, rows):
        best = None
        for shift in range(n_cols):
            cand = np.roll(grid[j], shift, axis=0)
            cost = float(np.linalg.norm(cand - grid[j - 1], axis=1).sum())
            if best is None or cost < best[0]:
                best = (cost, cand)
        grid[j] = best[1]
    verts = grid.reshape(-1, 3)
    quads = []
    for j in range(m_cells):
        for i in range(n_cols):
            i2 = (i + 1) % n_cols
            quads.append([j * n_cols + i, j * n_cols + i2,
                          (j + 1) * n_cols + i2, (j + 1) * n_cols + i])
    qs = np.asarray(quads, dtype=np.int64)
    return GridResult(verts, qs, "tube", n_cols, m_cells, True, rows, "ring-sweep")


def _simplify_closed_polyline(p: np.ndarray, count: int) -> np.ndarray:
    """闭合折线抽点到 count 个：每次去掉「与两个邻点围成的三角形面积最小」的点，
    褶子的峰和谷（面积大）会留下来。返回保留点的序号（升序）。"""
    n = int(p.shape[0])
    keep = list(range(n))
    while len(keep) > max(int(count), 3):
        q = p[keep]
        a = 0.5 * np.linalg.norm(np.cross(q - np.roll(q, 1, axis=0),
                                          np.roll(q, -1, axis=0) - q), axis=1)
        keep.pop(int(np.argmin(a)))
    return np.asarray(keep, dtype=np.int64)


def _loop_follow(lab: np.ndarray, own: np.ndarray):
    """一圈点各自带一个环上的参数 lab∈[0,1)（有噪声、有平台），整理成沿这圈严格递增、
    正好绕一周的参数。返回 (u, sign)：sign=-1 表示这圈的走向与参数方向相反。"""
    n = len(lab)
    u = np.unwrap(2.0 * np.pi * lab) / (2.0 * np.pi)
    sign = 1.0
    if u[-1] < u[0]:
        sign = -1.0
        u = np.unwrap(-2.0 * np.pi * lab) / (2.0 * np.pi)
    u = np.maximum.accumulate(u)
    span = max(float(u[-1] - u[0]), 1e-9)
    u = u[0] + 0.7 * (u - u[0]) / span * (1.0 - 1.0 / n) + 0.3 * own
    return u, sign


def _loop_points(loop_v: np.ndarray, s: np.ndarray, param: np.ndarray) -> np.ndarray:
    xp = np.concatenate([s, [1.0]])
    fp = np.vstack([loop_v, loop_v[:1]])
    q = np.mod(param, 1.0)
    return np.stack([np.interp(q, xp, fp[:, a]) for a in range(3)], axis=1)


def rim_grid(v: np.ndarray, t: np.ndarray, target: int) -> Optional[GridResult]:
    """两圈边界的环形褶带（袖口花边、肩带花边）：内圈—外缘折线—内圈，共 3 行。

    这种零件在原模型里是正反两层：两圈边界都在根部，两层在外缘（褶子最深的地方）
    相接。按极角分扇区求平均（tube_grid）对它不适用：对称轴不是主轴，褶子还会折返，
    大半扇区是空的。做法：
    - 沿网格边分别算到两圈边界的距离 dA、dB，dA = dB 的等值线就是外缘折线；
    - 外缘折线抽点成 n 列（保住褶子的峰谷），并做一次三次样条反解，让折痕曲线
      经过这些点（否则峰谷会被样条削掉约三分之一）；
    - 每个外缘点在两圈边界上的对应点由「最近的边界顶点的弧长参数」决定。
    中间一行（外缘）标成折痕，两层在那里尖锐相接。返回的 crease 是折痕边。
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    v = np.asarray(v, dtype=np.float64)
    t = np.asarray(t, dtype=np.int64).reshape(-1, 3)
    loops, _ = boundary_loops(t)
    if len(loops) < 2:
        return None

    def _length(l):
        return float(np.linalg.norm(np.diff(np.vstack([v[l], v[l][:1]]), axis=0), axis=1).sum())
    loops = sorted(loops, key=_length, reverse=True)
    A, B = np.asarray(loops[0], np.int64), np.asarray(loops[1], np.int64)
    if len(A) < 4 or len(B) < 4:
        return None
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    w = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1) + 1e-12
    g = coo_matrix((w, (e[:, 0], e[:, 1])), shape=(len(v), len(v))).tocsr()

    def _field(L):
        d, _p, src = dijkstra(g, directed=False, indices=L, min_only=True,
                              return_predecessors=True)
        seg = np.linalg.norm(np.diff(np.vstack([v[L], v[L][:1]]), axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)[:-1]]) / max(float(seg.sum()), 1e-12)
        pos = -np.ones(len(v), np.int64)
        pos[L] = np.arange(len(L))
        lab = np.where(src >= 0, s[pos[np.maximum(src, 0)]], 0.0)
        return d, lab, s
    dA, labA, sA = _field(A)
    dB, labB, sB = _field(B)
    if not (np.isfinite(dA).all() and np.isfinite(dB).all()):
        return None
    phi = dA - dB                       # 外缘折线：phi = 0
    # 等值线：每个跨过 0 的三角形给一段，按边连成环
    pts: Dict[Tuple[int, int], int] = {}
    P, LA, LB = [], [], []

    def _pt(i, j):
        k = (i, j) if i < j else (j, i)
        if k not in pts:
            a = phi[i] / (phi[i] - phi[j])
            pts[k] = len(P)
            P.append((1.0 - a) * v[i] + a * v[j])
            near_a, near_b = (i, j) if phi[i] < phi[j] else (j, i)
            LA.append(labA[near_a])
            LB.append(labB[near_b])
        return pts[k]
    nbr: Dict[int, List[int]] = {}
    sgn = phi >= 0
    for tri in t:
        cross = [(int(tri[k]), int(tri[(k + 1) % 3])) for k in range(3)
                 if sgn[tri[k]] != sgn[tri[(k + 1) % 3]]]
        if len(cross) == 2:
            a, b = _pt(*cross[0]), _pt(*cross[1])
            nbr.setdefault(a, []).append(b)
            nbr.setdefault(b, []).append(a)
    if not P:
        return None
    best: List[int] = []
    seen = set()
    for s0 in list(nbr.keys()):
        if s0 in seen:
            continue
        chain = [s0]
        seen.add(s0)
        cur, prev = s0, -1
        while True:
            nx = [x for x in nbr.get(cur, []) if x != prev and x not in seen]
            if not nx:
                break
            prev, cur = cur, nx[0]
            chain.append(cur)
            seen.add(cur)
        if len(chain) > len(best):
            best = chain
    if len(best) < 8:
        return None
    F = np.asarray(P)[best]
    fa = np.asarray(LA)[best]
    fb = np.asarray(LB)[best]
    n_cols = int(min(max(int(target) // 3, 4), len(F)))
    keep = _simplify_closed_polyline(F, n_cols)
    n_cols = int(len(keep))
    segF = np.linalg.norm(np.diff(np.vstack([F, F[:1]]), axis=0), axis=1)
    own = np.concatenate([[0.0], np.cumsum(segF)[:-1]]) / max(float(segF.sum()), 1e-12)
    ua, sa = _loop_follow(fa, own)
    ub, sb = _loop_follow(fb, own)
    rowA = _loop_points(v[A], sA, sa * ua[keep])
    rowB = _loop_points(v[B], sB, sb * ub[keep])
    rowF = F[keep]
    # 折痕曲线是闭合三次 B 样条，极限点 = (P[i-1] + 4 P[i] + P[i+1]) / 6；反解让它经过 rowF
    M = np.zeros((n_cols, n_cols))
    ii = np.arange(n_cols)
    M[ii, ii] = 4.0 / 6.0
    M[ii, (ii - 1) % n_cols] += 1.0 / 6.0
    M[ii, (ii + 1) % n_cols] += 1.0 / 6.0
    rowF = np.linalg.solve(M, rowF)
    verts = np.concatenate([rowA, rowF, rowB], axis=0)
    quads = []
    for r in range(2):
        for i in range(n_cols):
            i2 = (i + 1) % n_cols
            quads.append([r * n_cols + i, r * n_cols + i2, (r + 1) * n_cols + i2, (r + 1) * n_cols + i])
    res = GridResult(verts, np.asarray(quads, dtype=np.int64), "tube", n_cols, 2, True, 3, "rim")
    res.crease = np.asarray([[n_cols + i, n_cols + (i + 1) % n_cols] for i in range(n_cols)],
                            dtype=np.int64)
    return res


def tube_like(v: np.ndarray, t: np.ndarray) -> bool:
    """环状/管状判据：边界周长远大于外接尺寸（敞开或剪开的环）。"""
    v = np.asarray(v, dtype=np.float64)
    t = np.asarray(t, dtype=np.int64)
    loops, closed = boundary_loops(t)
    if not loops:
        return False
    per = 0.0
    for l in loops:
        p = v[l]
        per += float(np.linalg.norm(np.diff(np.vstack([p, p[:1]]), axis=0), axis=1).sum())
    diag = float(np.linalg.norm(v.max(axis=0) - v.min(axis=0)))
    return per > 2.2 * diag and diag > 0.02


def _subset_mesh(v, t, mask_centroid=None, mask_all=None):
    tri_in = None
    if mask_all is not None:
        keep = mask_all[t].all(axis=1)
    else:
        keep = mask_centroid[t].mean(axis=1) > 0.5
    tt = np.asarray(t)[keep]
    if tt.shape[0] == 0:
        return None, None
    used = np.unique(tt.reshape(-1))
    remap = -np.ones(v.shape[0], dtype=np.int64)
    remap[used] = np.arange(used.size)
    return np.asarray(v)[used], remap[tt]


def torso_grid(v: np.ndarray, t: np.ndarray, target: int,
               split_x: float | None = None) -> Optional[GridResult]:
    """T 形上衣：躯干用竖轴圆筒，两只袖子用各自的圆筒，再拼成一个笼。

    上衣是一个连通的 T 形壳（躯干 + 短袖），单一圆筒会把袖子压成平板，
    所以沿肩缝分开：|x| < split 的躯干、x > split / x < -split 的袖子。
    """
    v = np.asarray(v, dtype=np.float64)
    if split_x is None:
        # 用 |x| 的分位：躯干占中间 40%
        split_x = float(np.percentile(np.abs(v[:, 0]), 55))
        split_x = max(split_x, 0.12)
    out_v, out_q = [], []
    off = 0
    body_v, body_t = _subset_mesh(v, t, mask_all=np.abs(v[:, 0]) <= split_x)
    if body_v is not None and body_v.shape[0] > 20:
        g = tube_grid(body_v, body_t, int(target * 0.55), axis=np.array([0.0, 1.0, 0.0]))
        if g is not None and g.vertices.shape[0]:
            g.quads = orient_quads(g.vertices, g.quads, body_v, body_t)
            out_v.append(g.vertices)
            out_q.append(g.quads + off)
            off += g.vertices.shape[0]
    for sgn in (-1.0, 1.0):
        m = (sgn * v[:, 0]) > split_x * 0.85
        sv, st = _subset_mesh(v, t, mask_all=m)
        if sv is None or sv.shape[0] < 20:
            continue
        loops, closed = boundary_loops(st)
        loops = [l for l, c in zip(loops, closed) if c]
        g = None
        if len(loops) >= 2:
            g = grid_cylinder(sv, st, int(target * 0.22), loops=sorted(loops, key=len, reverse=True)[:2])
        if g is None:
            g = tube_grid(sv, st, int(target * 0.22), axis=np.array([1.0, 0.0, 0.0]))
        if g is not None and g.vertices.shape[0]:
            g.quads = orient_quads(g.vertices, g.quads, sv, st)
            out_v.append(g.vertices)
            out_q.append(g.quads + off)
            off += g.vertices.shape[0]
    if not out_v:
        return None
    vs = np.concatenate(out_v, axis=0)
    qs = np.concatenate(out_q, axis=0).astype(np.int64)
    return GridResult(vs, qs, "torso", 0, 0, False, 0, "body tube + 2 sleeve cylinders")


def snap_boundary_to_original(vertices: np.ndarray, quads: np.ndarray,
                              orig_v: np.ndarray, orig_t: np.ndarray,
                              max_move_frac: float = 0.15):
    """把笼的每个边界顶点吸附到原网格边界曲线上最近的点。

    不依赖「环 ↔ 环」对应关系（那个对应在非流形 / 环数不一致时会错配，
    把眼眶环钉到外轮廓上），只沿法向外的边界曲线收缩，消除锯齿。
    """
    v = np.asarray(vertices, dtype=np.float64).copy()
    q = np.asarray(quads, dtype=np.int64)
    if q.shape[0] == 0:
        return v, {"snapped": 0, "mean_mm": 0.0, "max_mm": 0.0}
    qt = quads_to_tris(q)
    bedges, ends, _ = boundary_edges(qt)
    if not bedges:
        return v, {"snapped": 0, "mean_mm": 0.0, "max_mm": 0.0}
    bverts = sorted({x for k in bedges for x in ends[k]})
    oloops, oclosed = boundary_loops(np.asarray(orig_t, dtype=np.int64))
    oloops = [l for l, c in zip(oloops, oclosed) if c and len(l) >= 3]
    if not oloops:
        return v, {"snapped": 0, "mean_mm": 0.0, "max_mm": 0.0}
    # 原边界折线细分到 ~1 mm
    dense = []
    for loop in oloops:
        p = np.asarray(orig_v, dtype=np.float64)[loop]
        per = float(np.linalg.norm(np.diff(np.vstack([p, p[:1]]), axis=0), axis=1).sum())
        n = max(8, int(per / 0.001))
        dense.append(resample_polyline(np.vstack([p, p[:1]]), n, closed=True))
    dense = np.concatenate(dense, axis=0)
    tree = cKDTree(dense)
    p = v[bverts]
    d, idx = tree.query(p, k=1)
    diag = float(np.linalg.norm(v.max(axis=0) - v.min(axis=0)))
    lim = max_move_frac * max(diag, 1e-6)
    take = d <= lim
    out = v.copy()
    sel = np.asarray(bverts)[take]
    out[sel] = dense[idx[take]]
    return out, {"snapped": int(take.sum()), "of": int(len(bverts)),
                 "mean_mm": float(d[take].mean() * 1000.0) if take.any() else 0.0,
                 "max_mm": float(d[take].max() * 1000.0) if take.any() else 0.0}


def ring_grid(v: np.ndarray, t: np.ndarray, target: int,
              n_pts: int | None = None, n_rows: int = 1) -> Optional[GridResult]:
    """环带（嘴唇、丝带环、光圈这类两条边界环的面）：两条环各重采样 n 点，
    沿环向连成一圈四边面。两条边界环的形状原样保留（不做调和映射）。
    """
    loops, closed = boundary_loops(np.asarray(t, dtype=np.int64))
    loops = [l for l, c in zip(loops, closed) if c and len(l) >= 6]
    if len(loops) < 2:
        return None
    loops = sorted(loops, key=len, reverse=True)[:2]
    l0, l1 = loops
    if n_pts is None:
        # 目标点数≈2n
        n_pts = max(6, int(round(target / 2)))
    n_pts = int(n_pts)
    p0 = np.asarray(v, dtype=np.float64)[l0]
    p1 = np.asarray(v, dtype=np.float64)[l1]
    r0 = resample_polyline(np.vstack([p0, p0[:1]]), n_pts, closed=True)
    r1 = resample_polyline(np.vstack([p1, p1[:1]]), n_pts, closed=True)
    # 让两条环的起点对齐（最近点），再整体对齐方向上相邻点的角度
    best = None
    for shift in range(n_pts):
        cand = np.roll(r1, shift, axis=0)
        cost = float(np.linalg.norm(cand - r0, axis=1).mean())
        if best is None or cost < best[0]:
            best = (cost, cand)
    r1 = best[1]
    rings = [r0]
    for k in range(1, n_rows):
        f = k / float(n_rows)
        mid = (1.0 - f) * r0 + f * r1
        # 中间环投影回原表面，保证控制点落在嘴唇面上
        mid, _ = closest_points_and_normals(mid, np.asarray(v), np.asarray(t), k=8)
        rings.append(mid)
    rings.append(r1)
    vs = np.concatenate(rings, axis=0)
    qs = []
    for j in range(n_rows):
        for i in range(n_pts):
            i2 = (i + 1) % n_pts
            a = j * n_pts
            b = (j + 1) * n_pts
            qs.append([a + i, a + i2, b + i2, b + i])
    qs = np.asarray(qs, dtype=np.int64)
    return GridResult(vs, qs, "ring", n_pts, n_rows, True, n_rows + 1,
                      f"{n_rows + 1} rings")


def underlap_boundary(v, q, other_boundary_pts, width, depth, tol):
    """把贴着另一个单元的笼边界顶点往外挪 width、再朝里压 depth，让两片曲面重叠。

    用途：两个单元在原网格里共用一条边界（嘴唇外圈与脸皮嘴部开口）。它们各自拟合成
    (双)三次面片后，两条边界的极限曲线对同一条折线的逼近不同，沿边会露出细缝。
    把其中一个单元的边界压到另一个单元下面，缝就被盖住了。

    参数
      v, q                 笼顶点 (N,3) 与纯四边面 (F,4)。
      other_boundary_pts   另一个单元原网格的边界顶点坐标 (K,3)。
      width                沿「曲面内、垂直于边界、朝外」移动的距离（米）。
      depth                沿曲面法线反方向（朝里）移动的距离（米）。
      tol                  只处理离 other_boundary_pts 不超过 tol 的边界顶点（米）。

    方向
      朝外 = 相邻两条边界边在切平面里的外法线平均：每条边界边按四边面的绕向取
             方向 t，外法线是 t × nhat（nhat 是面积加权法线）。绕向一致时这个叉积
             统一指向「离开曲面主体」的一侧，尖角/凹口处两条边的法线相加就得到
             凹口张开的方向。
             边界邻点不是两条的顶点（捏点）退回「离开非边界邻点平均位置」。
      法线 = 相邻四边面的面积加权法线（cross 的模长正比于面积），归一化后取反。

    为什么不用「离开非边界邻点平均位置」定方向：凹口底部的内层控制点可能比边界点
    还靠外（嘴唇上唇正中的人中凹口就是这样），该做法在凹口底会算成沿边界切向，
    外扩时把凹口拉宽而不是盖住。

    离 other_boundary_pts 远的边界顶点（上下唇之间的嘴缝）不动；没有可用的边界边时
    改用全部邻点的平均位置，法线退化的顶点不动。距离与法线部分全向量化，方向按
    选中的边界顶点（嘴唇外圈 40 个）逐个算两条边的叉积。

    返回 (新顶点, 被移动的顶点个数)。宽度与深度都为 0 时原样返回。
    """
    v = np.asarray(v, dtype=np.float64).reshape(-1, 3).copy()
    q = np.asarray(q, dtype=np.int64).reshape(-1, 4)
    width = float(width)
    depth = float(depth)
    if v.shape[0] == 0 or q.shape[0] == 0 or (width == 0.0 and depth == 0.0):
        return v, 0
    other = np.asarray(other_boundary_pts, dtype=np.float64).reshape(-1, 3)
    if other.shape[0] == 0:
        return v, 0

    # 1) 四边面的边：只被一个面使用的边就是开放边界边。
    qe_dir = np.concatenate([q[:, [0, 1]], q[:, [1, 2]],
                             q[:, [2, 3]], q[:, [3, 0]]], axis=0)
    qe = np.sort(qe_dir, axis=1)
    qe = qe[qe[:, 0] != qe[:, 1]]
    ue, cnt = np.unique(qe, axis=0, return_counts=True)
    be = ue[cnt == 1]
    if be.shape[0] == 0:
        return v, 0
    bmask = np.zeros(v.shape[0], dtype=bool)
    bmask[be.reshape(-1)] = True

    # 1b) 同上，但保留四边面的绕向：边界边 (a,b) 的方向用于第 5 步的外法线。
    valid = qe_dir[:, 0] != qe_dir[:, 1]
    qe_dir = qe_dir[valid]
    key = np.sort(qe_dir, axis=1)
    _ukey, first, ucnt = np.unique(key, axis=0, return_index=True,
                                  return_counts=True)
    be_dir = qe_dir[first[ucnt == 1]]
    v_edges: Dict[int, List[int]] = {}
    for ei, (a_, b_) in enumerate(be_dir):
        v_edges.setdefault(int(a_), []).append(ei)
        v_edges.setdefault(int(b_), []).append(ei)

    # 2) 邻接：把无向边拆成双向，按顶点累加非边界邻点的位置。
    a = np.concatenate([ue[:, 0], ue[:, 1]])
    b = np.concatenate([ue[:, 1], ue[:, 0]])
    nb_sum = np.zeros_like(v)
    nb_cnt = np.zeros(v.shape[0], dtype=np.float64)
    keep = ~bmask[b]
    np.add.at(nb_sum, a[keep], v[b[keep]])
    np.add.at(nb_cnt, a[keep], 1.0)
    # 没有非边界邻点的边界顶点（整圈都是边界、或相邻四边面被当退化面删掉）：
    # 用全部相邻顶点的平均位置代替。凸边界上 p - 邻点均值仍指向圈外。
    all_sum = np.zeros_like(v)
    all_cnt = np.zeros(v.shape[0], dtype=np.float64)
    np.add.at(all_sum, a, v[b])
    np.add.at(all_cnt, a, 1.0)

    # 3) 面积加权法线：每个面的 cross(p2-p0, p3-p1) 模长 = 2×面积，累加到四个角。
    p = v[q]
    fn = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
    nacc = np.zeros_like(v)
    for k in range(4):
        np.add.at(nacc, q[:, k], fn)
    nlen = np.linalg.norm(nacc, axis=1)

    # 4) 选出边界顶点里离另一个单元边界足够近的。
    bidx = np.nonzero(bmask & (all_cnt > 0.5) & (nlen > 1e-18))[0]
    if bidx.size == 0:
        return v, 0
    pts = v[bidx]
    if cKDTree is not None:
        dist, _ = cKDTree(other).query(pts, k=1)
        dist = np.asarray(dist, dtype=np.float64)
    else:  # pragma: no cover - gridcage 其它部分也依赖 scipy
        dist = np.empty(pts.shape[0], dtype=np.float64)
        for s in range(0, pts.shape[0], 256):
            d = pts[s:s + 256, None, :] - other[None, :, :]
            dist[s:s + 256] = np.sqrt((d * d).sum(axis=2).min(axis=1))
    take = dist <= float(tol)
    if not np.any(take):
        return v, 0
    idx = bidx[take]

    # 5) 朝外方向：相邻两条边界边的外法线平均 t × nhat。
    nhat = nacc[idx] / nlen[idx][:, None]
    outward = np.zeros_like(v[idx])
    fallback = np.ones(idx.size, dtype=bool)
    for k in range(idx.size):
        es = v_edges.get(int(idx[k]), [])
        if len(es) != 2:
            continue
        acc = np.zeros(3)
        ok_edges = True
        for ei in es:
            a_, b_ = be_dir[ei]
            t = v[b_] - v[a_]
            tl = float(np.linalg.norm(t))
            if tl < 1e-18:
                ok_edges = False
                break
            acc += np.cross(t / tl, nhat[k])
        ol = float(np.linalg.norm(acc))
        if ok_edges and ol > 1e-9:
            outward[k] = acc / ol
            fallback[k] = False
    # 退路：离开非边界邻点的平均位置，投影到切平面。
    if fallback.any():
        has_nb = nb_cnt[idx] > 0.5
        ref = np.where(has_nb[:, None],
                       nb_sum[idx] / np.maximum(nb_cnt[idx], 1.0)[:, None],
                       all_sum[idx] / np.maximum(all_cnt[idx], 1.0)[:, None])
        out_old = v[idx] - ref
        out_old -= (out_old * nhat).sum(axis=1)[:, None] * nhat
        olen = np.linalg.norm(out_old, axis=1)
        use = fallback & (olen > 1e-12)
        if not np.any(use):
            return v, 0
        outward[use] = out_old[use] / olen[use][:, None]
        keep_sel = (~fallback) | use
    else:
        keep_sel = ~fallback
        if not np.any(keep_sel):
            return v, 0
    idx = idx[keep_sel]
    out = v.copy()
    out[idx] += width * outward[keep_sel] - depth * nhat[keep_sel]
    return out, int(idx.size)


def fit_open_boundary(v, q, orig_v, orig_t, iters=24):
    """开放边界的极限曲线贴回原网格的边界折线（只移动边界顶点）。

    边界上的极限位置是 (4V + N1 + N2)/6，比控制笼往里缩；宽片（刘海）的下缘因此整体退一截。
    这里反复把每个边界顶点沿「目标点 - 极限位置」移动，目标点是极限位置在原边界折线上的最近点。
    边界邻点不是 2 个的顶点（拆片的捏点）不动。
    """
    v = np.array(v, np.float64)
    qe = np.sort(np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]]), 1)
    qe = qe[qe[:, 0] != qe[:, 1]]
    ue, cnt = np.unique(qe, axis=0, return_counts=True)
    be = ue[cnt == 1]
    oe = np.sort(np.concatenate([orig_t[:, [0, 1]], orig_t[:, [1, 2]], orig_t[:, [2, 0]]]), 1)
    uo, co = np.unique(oe, axis=0, return_counts=True)
    ob = uo[co == 1]
    if len(be) == 0 or len(ob) == 0:
        return v
    nb = {}
    for a_, b_ in be:
        nb.setdefault(int(a_), []).append(int(b_))
        nb.setdefault(int(b_), []).append(int(a_))
    idx = np.array([i for i, n in nb.items() if len(n) == 2], np.int64)
    if len(idx) == 0:
        return v
    n1 = np.array([nb[int(i)][0] for i in idx]); n2 = np.array([nb[int(i)][1] for i in idx])
    A, B = orig_v[ob[:, 0]], orig_v[ob[:, 1]]
    AB = B - A
    den = np.maximum((AB * AB).sum(1), 1e-18)
    def nearest(X):
        t = np.clip(((X[:, None, :] - A[None]) * AB[None]).sum(2) / den[None], 0, 1)
        P = A[None] + t[..., None] * AB[None]
        d = ((P - X[:, None, :]) ** 2).sum(2)
        return P[np.arange(len(X)), d.argmin(1)]

    # 边界边 (a, b) 的段中点在极限曲线上是 (Pa' + 23 Pa + 23 Pb + Pb')/48，Pa'、Pb' 是两端各自的另一个邻点。
    ok = set(int(i) for i in idx)
    seg = np.array([(a_, b_) for a_, b_ in be.tolist() if a_ in ok and b_ in ok], np.int64).reshape(-1, 2)
    if len(seg):
        pa = np.array([[x for x in nb[int(a_)] if x != int(b_)][0] for a_, b_ in seg])
        pb = np.array([[x for x in nb[int(b_)] if x != int(a_)][0] for a_, b_ in seg])
    for _ in range(iters):
        L = (4 * v[idx] + v[n1] + v[n2]) / 6
        step = np.zeros_like(v)
        wsum = np.zeros(len(v))
        np.add.at(step, idx, nearest(L) - L)
        np.add.at(wsum, idx, 1.0)
        if len(seg):
            M = (v[pa] + 23 * v[seg[:, 0]] + 23 * v[seg[:, 1]] + v[pb]) / 48
            r = nearest(M) - M
            for k in (0, 1):
                np.add.at(step, seg[:, k], r)
                np.add.at(wsum, seg[:, k], 1.0)
        v[idx] += step[idx] / np.maximum(wsum[idx], 1.0)[:, None]
    return v
