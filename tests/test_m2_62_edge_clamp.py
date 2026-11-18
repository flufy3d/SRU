"""M2.62：手部轮廓小鼓包的三条可选几何约束（默认全关，输出逐位不变）。

背景与实测见 docs/results/m2_62_candidate_checks.md 第 3 节：
- 手部 399 片在候选资产里位移等级全是 16（相邻片同级、边列长度也全是 16），
  所以「1–16 级不等」不是这一处的原因；
- 真正落在轮廓上的是**最外一圈**（共享边列 / 角点样本）——实测边界圈的位移
  误差 p95 0.90 mm，片内只有 0.13 mm；每一片于是各自鼓一个包。

三条约束都只在共享边模式（`shared_edges=True`）里生效，默认 None/0 不改变任何
输出（`--disp-edge shared` 默认规则重编仍与 tmp/m247_shared.sru 逐字节相同，
见 `tmp/m262_default.sru` 的 MD5 核对）。
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial import cKDTree

from sru.asset.bake import (_clamp_edge_rings, _nohit_projection, _ray_search,
                            bake_patch)


def _plane_tris(z, normal_z=1.0, size=1.0):
    a = np.array([-size, -size, z])
    b = np.array([size, -size, z])
    c = np.array([0.0, size, z])
    if normal_z > 0:
        return np.stack([a, b, c])[None]
    return np.stack([a, c, b])[None]


def _flat_patch(z=0.0, half=0.2):
    C = np.zeros((4, 4, 3))
    for j in range(4):
        for i in range(4):
            C[j, i] = ((i / 3.0 - 0.5) * 2 * half, (j / 3.0 - 0.5) * 2 * half, z)
    corners = C.reshape(-1, 3)[[0, 3, 12, 15]]
    tex = (np.zeros((4, 4, 3), np.uint8), np.full((4, 4), 255, np.uint8))
    uv = np.zeros((2, 3, 2))
    return C, corners, tex, uv


def test_edge_ring_clamp_is_per_sample_and_only_touches_the_outer_ring():
    d = np.zeros((8, 8))
    d[:, 0] = 0.001          # u0 边：比内圈大 1 mm
    d[:, -1] = -0.002
    d[0, :] = 0.0005
    d[-1, :] = 0.0
    inner = d.copy()
    orig = d.copy()
    out = _clamp_edge_rings(d, 0.05)
    # 只动最外一圈，内圈逐位不变
    assert np.array_equal(out[1:-1, 1:-1], inner[1:-1, 1:-1])
    # 每条边与它相邻的内圈相差不超过 0.05 mm（边界行/列上除角点外）
    assert np.all(np.abs(out[1:-1, 0] - inner[1:-1, 1]) <= 0.05e-3 + 1e-12)
    assert np.all(np.abs(out[1:-1, -1] - inner[1:-1, -2]) <= 0.05e-3 + 1e-12)
    # 而且确实是夹住了，不是整体搬移（角点被两条边各夹一次，最多 2×tol）
    assert np.max(np.abs(out[1:-1, 0])) <= 0.05e-3 + 1e-12
    assert np.max(np.abs(out[:, 0])) <= 2 * 0.05e-3 + 1e-12
    # 输入不被修改
    assert np.array_equal(d, orig)


def test_edge_ring_clamp_is_a_noop_when_tolerance_covers_the_jump():
    rng = np.random.default_rng(7)
    d = rng.normal(scale=2e-4, size=(8, 8))
    out = _clamp_edge_rings(d, 10.0)
    assert np.array_equal(out, d)


def test_hit_proj_tolerance_zero_replaces_every_ray_hit_by_the_projection():
    """`hit_proj_tol_mm` 取 0 时，只要射线命中与最近点投影不同就换成投影。"""
    # 上表面在 1.5 mm，法线 +z；patch 在 z=0
    tris = _plane_tris(1.5e-3)
    tree = cKDTree(tris.mean(axis=1))
    C, corners, tex, uv = _flat_patch()
    d_def, _r, _a, _h = bake_patch(C, 8, corners, tris, uv, tex, cap_mm=5.0,
                                   dir_sign=1.0, validate_hits=True)
    d_tol, _r2, _a2, _h2 = bake_patch(C, 8, corners, tris, uv, tex, cap_mm=5.0,
                                      dir_sign=1.0, validate_hits=True,
                                      hit_proj_tol_mm=0.0)
    assert np.max(np.abs(d_def)) == pytest.approx(1.5e-3, abs=1e-6)
    # 全部换成「最近点在法线上的投影」
    S = C  # 用四角近似检查量级（投影对上表面 = 1.5 mm 处的最近点）
    proj = _nohit_projection(np.array([[0.0, 0.0, 0.0]]), np.array([[0.0, 0.0, 1.0]]),
                             tris, cap_mm=None)
    assert float(proj[0]) == pytest.approx(1.5e-3, abs=1e-6)
    assert np.all(d_tol == pytest.approx(float(proj[0]), abs=1e-6))


def test_hit_proj_default_keeps_ray_hits():
    """默认（None）保留 1.5×|near| + 0.5 mm 的旧口径，与 M2.45 逐位一致。"""
    tris = np.concatenate([_plane_tris(1.5e-3), _plane_tris(0.9e-3, -1.0)], 0)
    tree = cKDTree(tris.mean(axis=1))
    C, corners, tex, uv = _flat_patch()
    d1, _r, _a, _h = bake_patch(C, 8, corners, tris, uv, tex, cap_mm=5.0,
                                dir_sign=1.0, validate_hits=True)
    d2, _r2, _a2, _h2 = bake_patch(C, 8, corners, tris, uv, tex, cap_mm=5.0,
                                   dir_sign=1.0, validate_hits=True,
                                   hit_proj_tol_mm=None)
    assert np.array_equal(d1, d2)
