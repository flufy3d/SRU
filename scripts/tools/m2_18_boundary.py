"""量刘海边界内缩：笼边界的三次 B 样条曲线到原网格边界折线的距离。"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path('.').resolve()))
from sru.asset import gridcage as gc

UNIT = 'hair_main_Hair_p0'
COMP = int(sys.argv[1]) if len(sys.argv) > 1 else 1


def boundary_loops(v, q):
    """返回边界折线（有序顶点序列）列表，按共享顶点串起来。"""
    edges = {}
    for f in q:
        for i in range(4):
            a, b = int(f[i]), int(f[(i + 1) % 4])
            if a == b:
                continue
            k = (a, b) if a < b else (b, a)
            edges[k] = edges.get(k, 0) + 1
    be = [k for k, c in edges.items() if c == 1]
    nxt = {}
    for a, b in be:
        nxt.setdefault(a, []).append(b)
        nxt.setdefault(b, []).append(a)
    seen = set()
    loops = []
    for a, b in be:
        if (a, b) in seen:
            continue
        loop = [a]
        seen.add((a, b)); seen.add((b, a))
        prev, cur = a, b
        while True:
            loop.append(cur)
            nbs = [x for x in nxt[cur] if x != prev]
            if not nbs:
                break
            nx = nbs[0]
            if (cur, nx) in seen:
                break
            seen.add((cur, nx)); seen.add((nx, cur))
            prev, cur = cur, nx
        loops.append(loop)
    return loops


def sample_bspline(pts, per_seg=8, closed=False):
    """均匀三次 B 样条（控制点 = 边界顶点），返回采样点。"""
    P = np.asarray(pts, float)
    n = len(P)
    if n < 4:
        return P
    idx = np.arange(n + (3 if closed else 0))
    out = []
    segs = n if closed else n - 3
    for s in range(segs):
        c = P[np.array([idx[(s + k) % n] for k in range(4)]) % n] if closed else P[s:s + 4]
        t = np.linspace(0, 1, per_seg, endpoint=False)[:, None]
        b0 = ((1 - t) ** 3) / 6
        b1 = (3 * t ** 3 - 6 * t ** 2 + 4) / 6
        b2 = (-3 * t ** 3 + 3 * t ** 2 + 3 * t + 1) / 6
        b3 = (t ** 3) / 6
        out.append(b0 * c[0] + b1 * c[1] + b2 * c[2] + b3 * c[3])
    if not closed:
        out.append(P[-3:][-1:])
    return np.concatenate(out, 0)


def dist_to_polyline(pts, poly, step=64):
    """点到折线（闭合）的最近距离。"""
    P = np.asarray(poly, float)
    Q = np.vstack([P, P[:1]])
    a, b = Q[:-1], Q[1:]
    d = np.full(len(pts), np.inf)
    for i in range(0, len(pts), step):
        p = pts[i:i + step]
        ab = b - a
        ap = p[:, None, :] - a[None, :, :]
        tt = np.clip((ap * ab[None]).sum(-1) / np.maximum((ab * ab).sum(-1)[None], 1e-18), 0, 1)
        proj = a[None] + tt[..., None] * ab[None]
        dd = np.linalg.norm(p[:, None, :] - proj, axis=-1).min(1)
        d[i:i + step] = dd
    return d


def orig_boundary(v, t):
    edges = {}
    for tri in t:
        for i in range(3):
            a, b = int(tri[i]), int(tri[(i + 1) % 3])
            k = (a, b) if a < b else (b, a)
            edges[k] = edges.get(k, 0) + 1
    be = [k for k, c in edges.items() if c == 1]
    if not be:
        return None
    # 取最长的一条边界环
    nxt = {}
    for a, b in be:
        nxt.setdefault(a, []).append(b)
        nxt.setdefault(b, []).append(a)
    seen = set(); best = []
    for a, b in be:
        if (a, b) in seen:
            continue
        loop = [a]; seen.add((a, b)); seen.add((b, a))
        prev, cur = a, b
        while True:
            loop.append(cur)
            nbs = [x for x in nxt[cur] if x != prev]
            if not nbs:
                break
            nx = nbs[0]
            if (cur, nx) in seen:
                break
            seen.add((cur, nx)); seen.add((nx, cur))
            prev, cur = cur, nx
        if len(loop) > len(best):
            best = loop
    return v[np.asarray(best)]


d = np.load(f'tmp/cage_grid/5000/{UNIT}.npz')
o = np.load(f'tmp/cage_grid/5000/orig/{UNIT}.npz')
V = np.asarray(d['vertices']); Q = np.asarray(d['quads']); cc = np.asarray(d['cage_comp'])
OV = np.asarray(o['vertices']); OT = np.asarray(o['triangles']); oc = np.asarray(o['orig_comp'])
sel = oc[OT[:, 0]] == COMP
idx = np.unique(OT[sel]); rm = -np.ones(len(OV), int); rm[idx] = np.arange(len(idx))
ov, ot = OV[idx], rm[OT[sel]]
poly = orig_boundary(ov, ot)
print('orig boundary pts', None if poly is None else len(poly))
qs = Q[cc[Q[:, 0]] == COMP]
print('cage comp faces', len(qs), 'verts', len(np.unique(qs)))
for li, loop in enumerate(boundary_loops(V, qs)):
    pts = V[np.asarray(loop)]
    cur = sample_bspline(pts, per_seg=10, closed=True)
    dd = dist_to_polyline(cur, poly) * 1000.0
    print(f'loop {li}: {len(loop)} verts, curve->orig boundary median {np.median(dd):.3f} '
          f'p95 {np.percentile(dd, 95):.3f} max {dd.max():.3f} mm')
