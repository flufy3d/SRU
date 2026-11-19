"""`sru.asset.bake._closest_bary` 的最近点重心坐标，以及 `closest_uv` 的选片。

重点：投影落在三角形外时返回边上的最近点（不是平面外推），退化三角形不出 NaN/负分量。
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from sru.asset import bake as bk

A = np.array([0.0, 0.0, 0.0])
B = np.array([1.0, 0.0, 0.0])
C = np.array([0.0, 1.0, 0.0])


def _nearest_point(p, a, b, c):
    """用重心坐标算出三角形上的最近点。"""
    bary = bk._closest_bary(np.asarray(p, dtype=np.float64),
                            np.asarray(a, dtype=np.float64),
                            np.asarray(b, dtype=np.float64),
                            np.asarray(c, dtype=np.float64))
    return np.einsum("...k,...kc->...c", bary, np.stack(np.broadcast_arrays(a, b, c), axis=-2))


def _brute_min_dist(p, a, b, c, n=2500):
    """在三角形上铺 n×n 的重心坐标格点，返回到 p 的最小距离（暴力参考）。"""
    t = np.linspace(0.0, 1.0, n)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    best = np.inf
    step = 200
    for i in range(0, n, step):
        uu = t[i:i + step][:, None]                 # a 的权重
        vv = t[None, :]                             # b 的权重
        ww = 1.0 - uu - vv
        ok = ww >= 0.0
        pts = uu[..., None] * a + vv[..., None] * b + ww[..., None] * c
        d2 = ((pts - p) ** 2).sum(-1)
        m = float(d2[ok].min())
        best = min(best, m)
    return np.sqrt(best)


def test_inside_projection_matches_analytic_bary():
    p = np.array([0.2, 0.3, 0.5])
    bary = bk._closest_bary(p, A, B, C)
    assert np.allclose(bary, [0.5, 0.2, 0.3], atol=1e-12, rtol=0)
    assert np.allclose(_nearest_point(p, A, B, C), [0.2, 0.3, 0.0], atol=1e-12)
    # 广播形状也要成立
    pb = p[None, None, :]
    bb = bk._closest_bary(pb, A[None, None, :], B[None, None, :], C[None, None, :])
    assert bb.shape == (1, 1, 3)
    assert np.allclose(bb[0, 0], [0.5, 0.2, 0.3], atol=1e-12)


def test_outside_edge_and_vertex_match_bruteforce():
    cases = {
        "near_edge": np.array([0.5, -0.2, 0.1]),
        "near_vertex": np.array([-0.3, -0.4, 0.2]),
    }
    for name, p in cases.items():
        bary = bk._closest_bary(p, A, B, C)
        assert (bary >= -1e-12).all(), name
        assert abs(float(bary.sum()) - 1.0) <= 1e-9, name
        q = _nearest_point(p, A, B, C)
        d_exact = float(np.linalg.norm(q - p))
        d_brute = _brute_min_dist(p, A, B, C)
        # 暴力格点只可能比精确值远，且误差不超过格点间距级别
        assert d_brute >= d_exact - 1e-9, name
        assert abs(d_brute - d_exact) <= 1e-3, (name, d_brute, d_exact)

    # 具体解析值：靠近边 AB 时最近点是 AB 上的脚点
    q = _nearest_point(cases["near_edge"], A, B, C)
    assert np.allclose(q, [0.5, 0.0, 0.0], atol=1e-9)
    # 靠近顶点时最近点是该顶点
    q = _nearest_point(cases["near_vertex"], A, B, C)
    assert np.allclose(q, A, atol=1e-9)


def test_random_points_bary_valid_and_closer_than_vertices():
    rng = np.random.default_rng(20261116)
    tris = rng.uniform(-1.0, 1.0, size=(50, 3, 3))
    pts = rng.uniform(-2.0, 2.0, size=(2000, 3))

    a = tris[None, :, 0, :]
    b = tris[None, :, 1, :]
    c = tris[None, :, 2, :]
    bary = bk._closest_bary(pts[:, None, :], a, b, c)
    assert bary.shape == (2000, 50, 3)
    assert np.isfinite(bary).all()
    assert bary.min() >= -1e-12
    assert np.abs(bary.sum(-1) - 1.0).max() <= 1e-9

    q = bary[..., 0:1] * a + bary[..., 1:2] * b + bary[..., 2:3] * c
    dq = np.linalg.norm(q - pts[:, None, :], axis=-1)
    dv = np.minimum(np.minimum(np.linalg.norm(pts[:, None, :] - a, axis=-1),
                              np.linalg.norm(pts[:, None, :] - b, axis=-1)),
                    np.linalg.norm(pts[:, None, :] - c, axis=-1))
    assert (dq <= dv + 1e-9).all()


def test_degenerate_triangles_no_nan_no_negative():
    pts = np.array([[0.3, -0.2, 0.7], [5.0, -1.0, 2.0], [0.1, 0.1, 0.1]])
    cases = {
        "collinear": (np.array([0.0, 0.0, 0.0]),
                      np.array([1.0, 1.0, 0.0]),
                      np.array([2.0, 2.0, 0.0])),
        "coincident": (np.array([0.5, 0.5, 0.5]),
                       np.array([0.5, 0.5, 0.5]),
                       np.array([0.5, 0.5, 0.5])),
        "almost_collinear": (np.array([0.0, 0.0, 0.0]),
                             np.array([1.0, 1.0, 0.0]),
                             np.array([2.0, 2.0 + 1e-16, 0.0])),
    }
    for name, (a, b, c) in cases.items():
        bary = bk._closest_bary(pts, a, b, c)
        assert np.isfinite(bary).all(), name
        assert bary.min() >= -1e-12, name
        assert np.abs(bary.sum(-1) - 1.0).max() <= 1e-9, name


def test_closest_uv_picks_near_triangle_not_near_plane():
    """点贴着三角形 A，但另一个远处三角形 B 的平面离点更近；应选 A 的 UV。"""
    tri_pos = np.array([
        [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.2, 0.0]],     # A：近，距离 0.01
        [[10.0, 10.0, 0.005], [10.2, 10.0, 0.005], [10.0, 10.2, 0.005]],  # B：远，平面 0.005
    ], dtype=np.float64)
    tri_uv = np.array([
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        [[0.7, 0.7], [0.9, 0.7], [0.7, 0.9]],
    ], dtype=np.float64)
    tree = cKDTree(tri_pos.mean(axis=1))
    p = np.array([[0.05, 0.05, 0.01]])

    uv = bk.closest_uv(p, tri_pos, tri_uv, tree, k=6)
    # A 上的最近点为 (0.05, 0.05, 0)，重心 (0.5, 0.25, 0.25) -> UV (0.25, 0.25)
    assert np.allclose(uv, [[0.25, 0.25]], atol=1e-9)
    # 对照：B 的平面投影 UV 远离 A 的块（旧实现会返回它）
    bary_b = bk._closest_bary(p[0], tri_pos[1, 0], tri_pos[1, 1], tri_pos[1, 2])
    assert (bary_b >= 0).all()
    uv_b = bary_b @ tri_uv[1]
    assert not np.allclose(uv_b, uv[0], atol=1e-3)
