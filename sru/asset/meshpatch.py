"""沿非流形边把三角网格拆成流形片（M2.4e）。

`quadsimp` 要求网格的非流形边不增加；原网格自带的长非流形边（衣片接缝、裙摆褶）会把
整条弦链钉死，收缩在远高于目标处卡住。这里先按「面共享一条恰好两个面的边」把面聚成片，
再把顶点按片重新编号（切口上的顶点被复制），每片是自己带普通边界的流形网格。
收缩时切口是普通边界，可以正常抽行，复制出来的顶点也会随收缩减少。
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np


def _edge_faces(triangles: np.ndarray) -> dict:
    """{无向边 (u,v), u<v: [面编号...]}。"""
    emap: dict = {}
    for fi, tri in enumerate(triangles.tolist()):
        a, b, c = tri
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            emap.setdefault(key, []).append(fi)
    return emap


def _face_groups(nf: int, emap: dict, merge_nonmanifold: bool) -> np.ndarray:
    """按边连通面；merge_nonmanifold=False 时非流形边（>2 面）不算连通。"""
    parent = np.arange(nf)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for fl in emap.values():
        if len(fl) < 2:
            continue
        if len(fl) > 2 and not merge_nonmanifold:
            continue
        r0 = find(fl[0])
        for f in fl[1:]:
            r = find(f)
            if r != r0:
                parent[r] = r0
    return np.array([find(i) for i in range(nf)], np.int64)


def _reindex(v: np.ndarray, t: np.ndarray, faces: np.ndarray):
    sub = t[faces]
    used = np.unique(sub)
    remap = -np.ones(len(v), np.int64)
    remap[used] = np.arange(len(used))
    return v[used].copy(), remap[sub]


def split_nonmanifold(vertices: np.ndarray, triangles: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
    """沿非流形边拆成流形片，返回 [(vertices, triangles), ...]。"""
    v = np.asarray(vertices, dtype=np.float64)
    t = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    if t.shape[0] == 0:
        return []
    emap = _edge_faces(t)
    roots = _face_groups(t.shape[0], emap, merge_nonmanifold=False)
    return [_reindex(v, t, np.nonzero(roots == r)[0]) for r in np.unique(roots)]


def split_pinch_vertices(vertices: np.ndarray, triangles: np.ndarray, rounds: int = 3):
    """把边界捏点（一个顶点周围的三角形分成多个扇）按扇复制顶点。"""
    v = np.asarray(vertices, np.float64).copy()
    t = np.asarray(triangles, np.int64).reshape(-1, 3).copy()
    for _ in range(rounds):
        emap = _edge_faces(t)
        vf: dict = {}
        for fi, tri in enumerate(t.tolist()):
            for x in tri:
                vf.setdefault(x, []).append(fi)
        # 顶点 -> 与它相接的边
        ve: dict = {}
        for (a, b) in emap:
            ve.setdefault(a, []).append((a, b))
            ve.setdefault(b, []).append((a, b))
        changed = False
        for x, fs in vf.items():
            if len(fs) < 2:
                continue
            idx = {f: i for i, f in enumerate(fs)}
            parent = list(range(len(fs)))

            def find(a):
                while parent[a] != a:
                    parent[a] = parent[parent[a]]
                    a = parent[a]
                return a

            for e in ve.get(x, []):
                fl = [idx[f] for f in emap[e] if f in idx]
                if len(fl) == 2:
                    ra, rb = find(fl[0]), find(fl[1])
                    if ra != rb:
                        parent[rb] = ra
            fans: dict = {}
            for i, f in enumerate(fs):
                fans.setdefault(find(i), []).append(f)
            if len(fans) < 2:
                continue
            # 第一扇保留原顶点，其余每扇复制一份
            for k, fl in enumerate(list(fans.values())[1:], start=1):
                new = len(v)
                v = np.vstack([v, v[x][None, :]])
                for f in fl:
                    row = t[f]
                    t[f] = np.where(row == x, new, row)
                changed = True
        if not changed:
            break
    return v, t


def split_all(vertices: np.ndarray, triangles: np.ndarray,
              pinch: bool = True) -> List[Tuple[np.ndarray, np.ndarray]]:
    """非流形边切开 + 捏点按扇复制，返回流形片列表。"""
    out = []
    for pv, pt in split_nonmanifold(vertices, triangles):
        if pinch:
            pv, pt = split_pinch_vertices(pv, pt)
        out.append((pv, pt))
    return [p for p in out if len(p[1])]


def split_stats(vertices: np.ndarray, triangles: np.ndarray) -> dict:
    """拆前拆后的片数、非流形边数、边界捏点数、顶点数（按片重复计）。"""
    from .quadsimp import _topology_signature

    v = np.asarray(vertices, np.float64)
    t = np.asarray(triangles, np.int64)
    _, nm0, pinch0, nb0 = _topology_signature(np.zeros((0, 4), np.int64), t, len(v))
    patches = split_all(v, t)
    vsum = nm1 = pinch1 = 0
    for pv, pt in patches:
        vsum += len(pv)
        _, nm, pinch, _ = _topology_signature(np.zeros((0, 4), np.int64), pt, len(pv))
        nm1 += nm
        pinch1 += pinch
    return {"patches": len(patches), "vertices": int(len(v)), "vertex_sum": int(vsum),
            "nonmanifold_before": int(nm0), "boundary_edges_before": int(nb0),
            "pinch_before": int(pinch0), "nonmanifold_after": int(nm1),
            "pinch_after": int(pinch1)}
