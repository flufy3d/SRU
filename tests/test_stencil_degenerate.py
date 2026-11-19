"""M2.11 退化四边面（三角形切面）的模板与邻接。"""

from __future__ import annotations

import numpy as np

from sru.asset.stencil import apply_stencils_float, build_stencils, build_topology


def _pyramid():
    # 底面一个四边面 0..3，顶点 4 是锥顶；四个侧面都是三角形 [a,b,4,4]
    v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 0.5, 1.0]], float)
    q = np.array([[0, 1, 2, 3],
                  [0, 1, 4, 4], [1, 2, 4, 4], [2, 3, 4, 4], [3, 0, 4, 4]], np.int64)
    crease = []
    for f in q:
        for i in range(4):
            a, b = int(f[i]), int(f[(i + 1) % 4])
            if a != b:
                crease.append((a, b) if a < b else (b, a))
    return v, q, np.asarray(sorted(set(crease)), np.int64)


def test_pyramid_sides_are_planar_triangles_sharing_apex():
    v, q, cr = _pyramid()
    st = build_stencils(v, q, crease=cr)
    C = apply_stencils_float(v, st).reshape(-1, 4, 4, 3)
    assert st.topo.degenerate.sum() == 4
    assert int(st.topo.valence[4]) == 4
    for fi in range(1, 5):
        P = C[fi]
        # 三个不同的角（退化面里有两角重合）：0,0 / 3,0 / 3,3
        a, b, c = P[0, 0], P[3, 0], P[0, 3]
        n = np.cross(b - a, c - a)
        n = n / np.linalg.norm(n)
        off = float(n @ a)
        assert np.max(np.abs(P.reshape(-1, 3) @ n - off)) < 5e-3, fi
        # 塌陷的一整行（4 个控制点）都落在某个角上（= 锥顶），且该角是锥顶
        row = P[3]
        assert np.max(np.linalg.norm(row - row[0], axis=1)) < 1e-3
        assert np.linalg.norm(row[0] - v[4]) < 5e-3
        # 四个角控制点里有三个不同的三角形顶点
        cs = np.stack([P[0, 0], P[0, 3], P[3, 0], P[3, 3]])
        assert min(np.linalg.norm(x - v[4]) for x in cs) < 5e-3


def test_pyramid_shared_edges_identical_no_crack():
    v, q, cr = _pyramid()
    st = build_stencils(v, q, crease=cr)
    C = apply_stencils_float(v, st).reshape(-1, 4, 4, 3)
    # 侧棱（底面角 → 锥顶）是折痕边：两侧都用 (2V+W)/3、(V+2W)/3，公式相同即逐位相同。
    for fi in range(1, 5):
        c = q[fi]
        corner, apex = v[c[1]], v[c[2]]
        col = C[fi][:, 3, :]          # b30(c1) → b33(c2=锥顶)
        assert np.allclose(col[0], corner, atol=1e-3)
        assert np.allclose(col[3], apex, atol=1e-3)
        assert np.allclose(col[1], (2 * corner + apex) / 3, atol=1e-3)
        assert np.allclose(col[2], (corner + 2 * apex) / 3, atol=1e-3)


def test_single_triangle_next_to_quad_keeps_shared_edge():
    # 一个四边面 + 一个三角形共享边 1-2，不带折痕：三角形的三个角控制点就是 1、4、2，
    # 共享边的两个角与四边面在同一条边上（角控制点按顶点缓存，逐位相同）。
    v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0.5, 0]], float)
    q = np.array([[0, 1, 2, 3], [1, 4, 2, 2]], np.int64)
    st = build_stencils(v, q)
    C = apply_stencils_float(v, st).reshape(-1, 4, 4, 3)
    T = C[1]
    Q = C[0]
    # 三角形的 4 个角控制点里恰有一个重复（塌陷行），另 3 个是三个顶点；
    # 共享边两端点的角控制点按顶点缓存，与四边面的对应角逐位相同 → 至少 2 对重合。
    tc = np.stack([T[0, 0], T[3, 0], T[0, 3], T[3, 3]])
    qc = np.stack([Q[0, 0], Q[3, 0], Q[0, 3], Q[3, 3]])
    d = np.linalg.norm(tc[:, None, :] - qc[None, :, :], axis=2)
    matches = int((d.min(axis=1) < 1e-6).sum())
    assert matches >= 2, d
    # 塌陷行是一个点
    row = T[3]
    assert np.max(np.linalg.norm(row - row[0], axis=1)) < 1e-9
    # 三角形是平的（所有控制点共面）
    n = np.cross(v[4] - v[1], v[2] - v[1])
    n = n / np.linalg.norm(n)
    assert np.max(np.abs(T.reshape(-1, 3) @ n - float(n @ v[1]))) < 5e-3


def test_no_degenerate_faces_matches_reference():
    v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                  [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
    q = np.array([[0, 1, 2, 3], [4, 7, 6, 5], [0, 4, 5, 1]], np.int64)
    a = build_stencils(v, q)
    b = build_stencils(v, q, crease=np.zeros((0, 2), np.int64))
    assert np.array_equal(a.patch_template, b.patch_template)
    assert not build_topology(v, q).degenerate.any()
