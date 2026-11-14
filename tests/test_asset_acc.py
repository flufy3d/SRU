from fractions import Fraction

import numpy as np
import pytest

from sru import patch
from sru.asset.stencil import (
    build_patch_rows, build_stencils, build_topology, _quantize_row,
    apply_stencils_float, WEIGHT_ONE,
)


def grid_mesh(n=7):
    v = np.array([[float(i), float(j), 0.0] for j in range(n) for i in range(n)])
    def vid(i, j):
        return j * n + i
    q = []
    for j in range(n - 1):
        for i in range(n - 1):
            q.append([vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1)])
    return v, np.asarray(q, dtype=np.int64)


def fan_mesh(nvals):
    """中心价 nvals 的圆盘：中心 C、内环 R、外环 O，n 个四边面。"""
    verts = [[0.0, 0.0, 0.0]]
    for i in range(nvals):
        a = 2 * np.pi * i / nvals
        verts.append([np.cos(a), np.sin(a), 0.0])
    for i in range(nvals):
        a = 2 * np.pi * i / nvals
        verts.append([2 * np.cos(a), 2 * np.sin(a), 0.0])
    v = np.asarray(verts, dtype=np.float64)
    q = []
    for i in range(nvals):
        q.append([0, 1 + i, 1 + nvals + i, 1 + (i + 1) % nvals])
    return v, np.asarray(q, dtype=np.int64)


def test_regular_grid_exact_bspline_to_bezier():
    v, q = grid_mesh(9)
    st = build_stencils(v, q)
    fi = 4 * 8 + 4
    P = np.zeros((4, 4, 3))
    for a in range(4):
        for b in range(4):
            P[a, b] = v[(3 + b) * 9 + (3 + a)]
    bz = patch.bspline_to_bezier((P * 36).astype(np.int64)) / 36.0
    C = apply_stencils_float(v, st)[fi]
    assert np.allclose(C, bz.transpose(1, 0, 2), atol=1e-12)


@pytest.mark.parametrize("n", [3, 4, 5, 6, 7, 8])
def test_shared_edge_rows_identical(n):
    v, q = fan_mesh(n)
    topo = build_topology(v, q)
    rows = build_patch_rows(topo)
    # 找内部边（两个面共享），比较两片上同一条边的所有控制点行
    checked = 0
    for (a, b), faces in topo.edge_faces.items():
        if len(faces) != 2:
            continue
        i, j = faces[0][0], faces[1][0]
        # 边上的控制点行：同时包含 a、b 的行
        # 只比较共享的边控制点行：按 V/W 的已知权重识别
        if (a, b) in topo.boundary_edges or (b, a) in topo.boundary_edges:
            wa, wb, want = Fraction(2, 3), Fraction(1, 3), 2
        else:
            nv = int(topo.valence[a])
            wa, wb, want = Fraction(nv, nv + 5), Fraction(2, nv + 5), 6
        ra = [r for r in rows[i] if len(r) == want and r.get(a) == wa and r.get(b) == wb]
        rb = [r for r in rows[j] if len(r) == want and r.get(a) == wa and r.get(b) == wb]
        assert ra, (i, j, a, b)
        for x in ra:
            assert any(x == y for y in rb), (n, a, b, x, rb)
        checked += 1
    assert checked >= 1
    # 同一顶点的角点行在所有相邻面里相同
    for vv in range(len(v)):
        fs = [i for i, f in enumerate(q) if vv in f]
        crows = [[r for r in rows[i] if vv in r and len(r) >= 3] for i in fs]
        if len(crows) >= 2:
            # 角点行 = 该顶点权重最大的那一行
            cand = []
            for i, rs in zip(fs, crows):
                cand.append(max(rs, key=lambda r: r.get(vv, 0)))
            assert all(c == cand[0] for c in cand)


def _cc_subdivide(v, q):
    v = np.asarray(v, dtype=np.float64)
    q = np.asarray(q, dtype=np.int64)
    edges = {}
    for fi, f in enumerate(q):
        for i in range(4):
            a, b = int(f[i]), int(f[(i + 1) % 4])
            k = (a, b) if a < b else (b, a)
            edges.setdefault(k, []).append(fi)
    face_pts = v[q].mean(axis=1)
    edge_index = {k: i for i, k in enumerate(edges)}
    edge_pts = []
    for k, fs in edges.items():
        a, b = k
        if len(fs) == 2:
            fp = face_pts[fs].mean(axis=0)
            edge_pts.append((v[a] + v[b] + fp * 2.0) / 4.0)
        else:
            edge_pts.append((v[a] + v[b]) / 2.0)
    edge_pts = np.asarray(edge_pts)
    # 顶点：只对内部顶点用标准 CC，边界用 (6P+R1+R2)/8 的近似
    n = len(v)
    newv = v.copy()
    vfaces = [[] for _ in range(n)]
    for fi, f in enumerate(q):
        for x in f:
            vfaces[int(x)].append(fi)
    for i in range(n):
        fs = vfaces[i]
        neigh = []
        for k, lst in edges.items():
            if i in k:
                other = k[1] if k[0] == i else k[0]
                neigh.append(other)
        if len(neigh) == 4:
            F = face_pts[fs].mean(axis=0)
            R = np.mean([(v[i] + v[j]) / 2.0 for j in neigh], axis=0)
            newv[i] = (F + 2.0 * R + (len(neigh) - 3) * v[i]) / len(neigh)
        elif len(neigh) == 2:
            newv[i] = (6.0 * v[i] + v[neigh[0]] + v[neigh[1]]) / 8.0
    out_v = np.concatenate([newv, edge_pts, face_pts], axis=0)
    ep = n
    fp = n + len(edges)
    out_q = []
    for fi, f in enumerate(q):
        for i in range(4):
            a = int(f[i]); b = int(f[(i + 1) % 4]); c = int(f[(i - 1) % 4])
            en = ep + edge_index[(a, b) if a < b else (b, a)]
            eprev = ep + edge_index[(a, c) if a < c else (c, a)]
            out_q.append([a, en, fp + fi, eprev])
    return out_v, np.asarray(out_q, dtype=np.int64)


def test_corner_limit_matches_numerical_cc():
    v, q = grid_mesh(5)
    topo = build_topology(v, q)
    rows = build_patch_rows(topo)
    center = 2 * 5 + 2
    # 取包含中心角点的任意一面
    fi = next(i for i, f in enumerate(q) if center in f)
    corner_row = rows[fi][0] if q[fi][0] == center else rows[fi][
        [0, 3, 15, 12][[int(x) for x in q[fi]].index(center)]]
    limit = sum(w * v[vid] for vid, w in corner_row.items())
    vv, qq = v.copy(), q.copy()
    for _ in range(5):
        vv, qq = _cc_subdivide(vv, qq)
    assert np.allclose(limit, vv[center], atol=1e-5)


def test_row_weights_sum_to_one():
    v, q = fan_mesh(5)
    st = build_stencils(v, q)
    for w in st.row_template_weights:
        assert int(np.sum(w)) == WEIGHT_ONE
    assert st.num_row_templates > 0
    assert st.stats["storage_bytes_row_template"] > 0
