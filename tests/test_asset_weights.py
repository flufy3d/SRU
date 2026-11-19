from fractions import Fraction

import numpy as np
import pytest

from sru.core import patch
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
    """一次 Catmull-Clark 细分（向量化）。

    顶点/边/面顺序与原 Python 版本不同（无向边按排序后的端点编号），但逐顶点位置
    相同；测试只取原始顶点索引处的极限位置。
    """
    v = np.asarray(v, dtype=np.float64)
    q = np.asarray(q, dtype=np.int64)
    m, n = q.shape[0], v.shape[0]
    a = q.reshape(-1)
    b = np.roll(q, -1, axis=1).reshape(-1)
    key_flat = np.minimum(a, b) * (n + 1) + np.maximum(a, b)
    uniq_flat, inv = np.unique(key_flat, return_inverse=True)
    u = uniq_flat.size
    e0 = uniq_flat // (n + 1)
    e1 = uniq_flat % (n + 1)
    counts = np.bincount(inv, minlength=u)

    face_pts = v[q].mean(axis=1)
    fdir = np.repeat(np.arange(m), 4)
    face_sum = np.zeros((u, 3), dtype=np.float64)
    np.add.at(face_sum, inv, face_pts[fdir])
    edge_pts = (v[e0] + v[e1]) * 0.5
    interior = counts == 2
    edge_pts[interior] = (v[e0[interior]] + v[e1[interior]] + face_sum[interior]) * 0.25

    val = np.bincount(np.concatenate([e0, e1]), minlength=n)
    nbr_sum = np.zeros((n, 3), dtype=np.float64)
    np.add.at(nbr_sum, e0, v[e1])
    np.add.at(nbr_sum, e1, v[e0])
    face_sum_v = np.zeros((n, 3), dtype=np.float64)
    np.add.at(face_sum_v, a, face_pts[fdir])
    newv = v.copy()
    # 内部顶点（价 4）：F + 2R + (n-3)P)/n；边界顶点（价 2）：(6P + R1 + R2)/8
    vi = np.nonzero(val == 4)[0]
    f_mean = face_sum_v[vi] / np.bincount(a, minlength=n)[vi, None]
    r_mean = (nbr_sum[vi] + 4.0 * v[vi]) * 0.125
    newv[vi] = (f_mean + 2.0 * r_mean + v[vi]) * 0.25
    bi = np.nonzero(val == 2)[0]
    newv[bi] = (6.0 * v[bi] + nbr_sum[bi]) * 0.125

    out_v = np.concatenate([newv, edge_pts, face_pts], axis=0)
    ep = n
    fp = n + u

    def edge_id(p, r):
        return np.searchsorted(uniq_flat,
                               np.minimum(p, r) * (n + 1) + np.maximum(p, r))

    out_q = np.empty((m * 4, 4), dtype=np.int64)
    for i in range(4):
        ai = q[:, i]
        en = ep + edge_id(ai, q[:, (i + 1) % 4])
        eprev = ep + edge_id(ai, q[:, (i - 1) % 4])
        out_q[i::4] = np.stack([ai, en, fp + np.arange(m), eprev], axis=1)
    return out_v, out_q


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
