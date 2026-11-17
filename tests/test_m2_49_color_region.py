"""M2.49：区域取色的合成测试。

1. 两层平行薄片（相距 1 mm、彼此不连通）：控制笼面片斜穿在两层之间时，
   「全网格最近点」会在片内一半纹素上取到下层，区域取色只取到种子那一层。
2. UV 接缝两侧的顶点位置相同但不共享索引：按位置焊接后三角形邻接要连通。
"""

from __future__ import annotations

import numpy as np

from sru.asset import bake
from sru.asset.colorregion import _adjacency, build_unit_regions


def _sheet(x0, x1, y0, y1, z, up=True, nx=100, ny=10):
    """一块 z 常数的细网格片（1 mm 一格，接近真实原网格的三角形尺度）。"""
    xs = np.linspace(x0, x1, int(nx) + 1)
    ys = np.linspace(y0, y1, int(ny) + 1)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    v = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, z)], axis=1)
    t = []
    for j in range(int(ny)):
        for i in range(int(nx)):
            a = j * (nx + 1) + i
            b = a + 1
            c = a + (nx + 1)
            d = c + 1
            if up:
                t += [[a, b, d], [a, d, c]]
            else:
                t += [[a, d, b], [a, c, d]]
    return v, np.asarray(t, np.int64)


def _layer_patch():
    """上片（红，z=0）与下片（蓝，z=-1mm），笼面片从 +0.3mm 斜到 -0.7mm。"""
    vt, tt = _sheet(0.0, 0.1, 0.0, 0.010, 0.0, up=True)
    vb, tb = _sheet(0.0, 0.1, 0.0, 0.010, -1e-3, up=False)
    tris = np.concatenate([vt[tt], vb[tb]], axis=0).astype(np.float64)
    # 贴图：左右两半，左红右蓝。UV 按层分开（上片红、下片蓝）。
    tuv = np.zeros((tris.shape[0], 3, 2))
    tuv[:len(tt)] = [[0.25, 0.5]] * 3
    tuv[len(tt):] = [[0.75, 0.5]] * 3
    tex = (np.array([[[255, 0, 0], [0, 0, 255]]], np.uint8),
           np.full((1, 2), 255, np.uint8))
    # 笼面片：x 45–55 mm，z 从 +0.3 到 -0.7 mm（线性）
    u = np.arange(4, dtype=float)
    C = np.zeros((4, 4, 3))
    for j in range(4):
        for i in range(4):
            C[j, i] = [45e-3 + 10e-3 * i / 3.0, 10e-3 * j / 3.0,
                       (0.3 - 1.0 * i / 3.0) * 1e-3]
    quads = np.array([[0, 1, 2, 3]], np.int64)
    return tris, tuv, tex, C[None], quads


def test_region_color_does_not_cross_parallel_layers():
    tris, tuv, tex, Cp, quads = _layer_patch()
    # 每个纹素：全网格最近点取色（现状）会在片内取到两层
    S = bake.patch_grid_color_points(Cp[0], 9)
    from scipy.spatial import cKDTree
    full_tree = cKDTree(tris.mean(axis=1))
    uv_full = bake.closest_uv(S.reshape(-1, 3), tris, tuv, full_tree, k=8)
    rgb_full, _ = bake._sample_tex(tex, uv_full)
    rgb_full = rgb_full.reshape(-1, 3)
    red_full = (rgb_full[:, 0] > 200) & (rgb_full[:, 2] < 60)
    blue_full = (rgb_full[:, 2] > 200) & (rgb_full[:, 0] < 60)
    assert red_full.any() and blue_full.any(), "合成数据本身没有让最近点串层"

    # 区域取色：种子在上层，区域只包含上层三角形
    regions, st = build_unit_regions(quads, Cp, tris, None, None)
    assert st["fallback"] == 0
    reg = regions[0]
    assert reg is not None and len(reg) > 0
    assert np.all(np.abs(tris[reg][..., 2]) < 1e-6), "区域跨到了下层"

    from scipy.spatial import cKDTree
    rt = cKDTree(tris[reg].mean(axis=1))
    uv_reg = bake.closest_uv(S.reshape(-1, 3), tris[reg], tuv[reg], rt, k=8)
    rgb_reg, _ = bake._sample_tex(tex, uv_reg)
    rgb_reg = rgb_reg.reshape(-1, 3)
    assert np.all(rgb_reg[:, 0] > 200) and np.all(rgb_reg[:, 2] < 60), \
        "区域取色仍然取到了下层"


def test_uv_seam_vertices_are_welded_for_adjacency():
    # 共享一条边、但两侧各有一套顶点（UV 接缝的典型情况）
    tp = np.array([
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
    ])
    adj, _cent, _ = _adjacency(tp)
    assert 1 in adj[0].indices.tolist()
    assert 0 in adj[1].indices.tolist()
