"""M2.47：手部轮廓鼓包的两条几何约束（命中面同向、位移不超过层间距离的比例）。

两条都只在共享边模式里打开（`shared_edges=True`），旧模式（disp_edge 为空）的烘焙
调用不传这两个参数，输出与之前逐位相同（见 tests/test_format_shared_disp.py 的
往返检查与 docs/results/m2_47_shared_followup.md 的数组对比）。

背景与实测见 docs/results/m2_47_shared_followup.md 第 1 节：手是薄壳，掌心/指缝处
沿法线的射线会打到折回去的另一层；位移幅度一旦超过层间距离，粗笼的片内位移就会把
表面推到原曲面外侧，在轮廓上形成 2–3 像素的包。
"""

from __future__ import annotations

import numpy as np

from sru.asset.bake import _opp_layer_dist, _ray_search, bake_patch
from scipy.spatial import cKDTree


def _tri(normal, z, size=1.0):
    """一个面向 normal、位于 z 高度上的三角形（法线由顶点顺序决定）。"""
    n = np.asarray(normal, np.float64)
    n = n / np.linalg.norm(n)
    if abs(n[2]) > 0.9:
        a = np.array([-size, -size, 0.0])
        b = np.array([size, -size, 0.0])
        c = np.array([0.0, size, 0.0])
        if n[2] > 0:          # 逆时针从 +z 看 -> 法线 +z
            tri = np.stack([a, b, c])
        else:
            tri = np.stack([a, c, b])
        tri = tri + np.array([0.0, 0.0, z])
        return tri
    raise ValueError("只支持沿 z 的三角形")


def _scene():
    """+z 方向：同向面在 1.0 mm，反向面在 0.4 mm。"""
    same = _tri((0, 0, 1), 1.0e-3)[None]
    back = _tri((0, 0, -1), 0.4e-3)[None]
    return np.concatenate([same, back], axis=0)


def test_opp_layer_dist_measures_only_opposite_faces():
    tris = _scene()
    pts = np.zeros((1, 3))
    dirs = np.array([[0.0, 0.0, 1.0]])
    d = _opp_layer_dist(pts, dirs, tris)
    assert abs(float(d[0]) - 0.4e-3) < 5e-6, d


def test_same_face_ray_rejects_hit_on_opposite_layer():
    tris = _scene()
    tree = cKDTree(tris.mean(axis=1))
    pts = np.zeros((1, 3))
    dirs = np.array([[0.0, 0.0, 1.0]])
    _t, tri_abs, _b, hit_abs = _ray_search(pts, dirs, tris, tree, 5.0)
    assert bool(hit_abs[0]) and abs(float(_t[0]) - 0.4e-3) < 5e-6
    _t2, tri_same, _b2, hit_same = _ray_search(pts, dirs, tris, tree, 5.0, same_face=True)
    assert bool(hit_same[0]) and abs(float(_t2[0]) - 1.0e-3) < 5e-6, (hit_same, _t2)


def test_opp_cap_limits_displacement_to_layer_distance():
    tris = _scene()
    # 一片平面 patch：控制点在 z=0 的平面上（片本身在层之间）
    C = np.zeros((4, 4, 3))
    for j in range(4):
        for i in range(4):
            C[j, i] = ((i / 3.0 - 0.5) * 0.4, (j / 3.0 - 0.5) * 0.4, 0.0)
    corners = C.reshape(-1, 3)[[0, 3, 12, 15]]
    tex = (np.zeros((4, 4, 3), np.uint8), np.full((4, 4), 255, np.uint8))
    uv = np.zeros((2, 3, 2))
    disp0, _rgb, _a, _h = bake_patch(C, 8, corners, tris, uv, tex, cap_mm=5.0,
                                     dir_sign=1.0)
    disp1, _rgb1, _a1, _h1 = bake_patch(C, 8, corners, tris, uv, tex, cap_mm=5.0,
                                        dir_sign=1.0, same_face_hits=True,
                                        opp_cap_ratio=0.5)
    # 没有上限时打到 0.4 mm 的反向层；加上限后 ≤ 0.5 × 0.4 mm
    assert np.max(np.abs(disp0)) > 0.3e-3
    assert np.max(np.abs(disp1)) <= 0.5 * 0.4e-3 + 1e-6, np.max(np.abs(disp1))


def test_opp_cap_zero_is_bitwise_identical():
    tris = _scene()
    C = np.zeros((4, 4, 3))
    for j in range(4):
        for i in range(4):
            C[j, i] = ((i / 3.0 - 0.5) * 0.4, (j / 3.0 - 0.5) * 0.4, 0.0)
    corners = C.reshape(-1, 3)[[0, 3, 12, 15]]
    tex = (np.zeros((4, 4, 3), np.uint8), np.full((4, 4), 255, np.uint8))
    uv = np.zeros((2, 3, 2))
    a = bake_patch(C, 8, corners, tris, uv, tex, cap_mm=5.0, dir_sign=1.0)
    b = bake_patch(C, 8, corners, tris, uv, tex, cap_mm=5.0, dir_sign=1.0,
                   opp_cap_ratio=0.0, same_face_hits=False)
    assert np.array_equal(a[0], b[0])
