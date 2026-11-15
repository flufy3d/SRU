"""M2.10 折痕模板：立方体、90° 对折、无折痕回归。"""

from __future__ import annotations

import numpy as np

from sru.asset import quadsimp
from sru.asset.stencil import apply_stencils_float, build_stencils, build_topology


def _cube():
    v = np.array([[-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5],
                  [-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5]], float)
    q = np.array([[0, 1, 2, 3], [4, 7, 6, 5], [0, 4, 5, 1], [1, 5, 6, 2],
                  [2, 6, 7, 3], [3, 7, 4, 0]], np.int64)
    return v, q


def _cube_creases():
    v, q = _cube()
    edges = set()
    for f in q:
        for i in range(4):
            a, b = int(f[i]), int(f[(i + 1) % 4])
            edges.add((a, b) if a < b else (b, a))
    return np.asarray(sorted(edges), np.int64)


def _patches(v, q, crease=None):
    st = build_stencils(v, q, crease=crease)
    C = apply_stencils_float(v, st).reshape(len(q), 4, 4, 3)
    return st, C


def test_cube_creased_faces_are_planar_and_edges_straight():
    v, q = _cube()
    cr = _cube_creases()
    st, C = _patches(v, q, cr)
    assert st.topo.crease_edges and len(st.topo.crease_edges) == 12
    for fi, f in enumerate(q):
        P = C[fi]
        axis = int(np.argmax(np.abs(v[f].mean(0))))
        coord = v[f, axis].mean()
        # 每个面片的所有控制点都停在该面所在平面上（棱是直的、面是平的）
        assert np.allclose(P[..., axis], coord, atol=1e-12), (fi, P[..., axis], coord)
        # 面内另外两个方向不超出 [-0.5, 0.5]
        others = [a for a in range(3) if a != axis]
        for a in others:
            assert P[..., a].min() >= -0.5 - 1e-12 and P[..., a].max() <= 0.5 + 1e-12


def test_cube_corner_control_points_equal_cage_vertices():
    v, q = _cube()
    cr = _cube_creases()
    st, C = _patches(v, q, cr)
    for fi, f in enumerate(q):
        corners = [C[fi, 0, 0], C[fi, 0, 3], C[fi, 3, 0], C[fi, 3, 3]]
        for c in corners:
            assert min(np.linalg.norm(c - v[i]) for i in f) < 1e-12


def _fold():
    """3 行 × 左右各 4 列：左半 z=0，右半绕 x=0 折 90°（竖直），折痕是共享的那一列。"""
    v = []
    for j in range(3):
        for i in range(4):
            v.append([-1.0 + i / 3.0, float(j), 0.0])
    for j in range(3):
        for i in range(4):
            v.append([0.0, float(j), i / 3.0])
    v = np.asarray(v, float)
    idx_l = lambda i, j: j * 4 + i
    idx_r = lambda i, j: 12 + j * 4 + i
    q = []
    for j in range(2):
        for i in range(3):
            q.append([idx_l(i, j), idx_l(i + 1, j), idx_l(i + 1, j + 1), idx_l(i, j + 1)])
    for j in range(2):
        for i in range(3):
            q.append([idx_r(i, j), idx_r(i + 1, j), idx_r(i + 1, j + 1), idx_r(i, j + 1)])
    q = np.asarray(q, np.int64)
    crease = np.array([[idx_l(3, 0), idx_r(0, 0)],
                       [idx_l(3, 1), idx_r(0, 1)],
                       [idx_l(3, 2), idx_r(0, 2)]], np.int64)
    return v, q, crease


def test_folded_mesh_has_90_degree_normal_jump_and_shared_edge_identical():
    v, q, crease = _fold()
    st, C = _patches(v, q, crease)
    # 折痕列左右两侧的边控制点逐位相同（公共边不裂缝）：左第 3 个面的右边 = 右第 0 个面的左边
    e_left = C[2][:, 3, :]      # 左侧 j=0 最右的面
    e_right = C[6][:, 0, :]     # 右侧 j=0 最左的面
    assert np.allclose(e_left, e_right, atol=1e-12)
    # 两侧法线夹角 90°（用两组边界控制点差分）
    def normal(P):
        du = P[3, :, :].mean(0) - P[0, :, :].mean(0)
        dv = P[:, 3, :].mean(0) - P[:, 0, :].mean(0)
        n = np.cross(du, dv)
        return n / np.linalg.norm(n)
    assert abs(float(normal(C[2]) @ normal(C[6]))) < 1e-9


def test_no_crease_matches_reference_bits():
    v, q = _cube()
    a = build_stencils(v, q)
    b = build_stencils(v, q, crease=np.zeros((0, 2), np.int64))
    assert np.array_equal(a.patch_template, b.patch_template)
    for x, y in zip(a.row_template_weights, b.row_template_weights):
        assert np.array_equal(x, y)


def test_crease_limit_positions_match_quadsimp():
    # 折痕顶点的极限位置：普通折痕点 = (4V + 两邻点)/6，角点不动
    v, q = _cube()
    cr = _cube_creases()
    lim = quadsimp.limit_positions(v, q, sharp=cr)
    assert np.allclose(lim, v)          # 立方体的角点全是折痕角点 → 全部不动
    # 普通折痕点：一条直的折痕线中间的点
    v2, q2, cr2 = _fold()
    lim2 = quadsimp.limit_positions(v2, q2, sharp=cr2)
    # 折痕两端的点是角点（不动），中间那个（折痕边数 2）用 (4V + 两邻点)/6
    assert np.allclose(lim2[3], v2[3]) and np.allclose(lim2[11], v2[11])
    vi = 7
    nb = [3, 11]
    expect = (4.0 * v2[vi] + v2[nb].sum(0)) / 6.0
    assert np.allclose(lim2[vi], expect, atol=1e-12)
