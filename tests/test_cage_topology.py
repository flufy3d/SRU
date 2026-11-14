"""M2.4d：笼拓扑清理（非流形捏点/超价边拆分、退化四边面删除）与候选打分。"""
from __future__ import annotations

import numpy as np

from sru.asset import gridcage as gc
from sru.asset.stencil import check_patch_geometry

_CUBE_Q = np.array([[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4],
                    [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]], dtype=np.int64)


def _cube(base):
    b = np.asarray(base, dtype=float)
    v = b + np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
                      [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]], dtype=float)
    return v, _CUBE_Q


def _two_cubes_sharing_edge():
    # 两个闭合立方体只共享一条棱 (0,1)：超价边 + 捏点
    va, qa = _cube([0, 0, 0])
    b = np.array([[0, -1, 0], [1, -1, 0], [0, 0, -1], [1, 0, -1],
                  [0, -1, -1], [1, -1, -1]], dtype=float)
    v = np.vstack([va, b])
    mp = np.array([0, 1, 8, 9, 10, 11, 12, 13], dtype=np.int64)
    q = np.vstack([qa, mp[_CUBE_Q]])
    return v, q


def test_overshared_edge_split():
    v, q = _two_cubes_sharing_edge()
    r0 = check_patch_geometry(v, q)
    assert r0["nonmanifold_count"] > 0
    v2, q2, st = gc.clean_cage_topology(v, q)
    assert st["nonmanifold_edges_remaining"] == 0
    assert st["nonmanifold_edges_split"] >= 1
    assert st["pinch_vertices_split"] >= 1
    assert q2.shape[0] == q.shape[0]
    assert check_patch_geometry(v2, q2)["nonmanifold_count"] == 0
    # 几何位置不变（只复制顶点）
    assert np.allclose(np.unique(np.round(v2, 6), axis=0),
                       np.unique(np.round(v, 6), axis=0))


def test_degenerate_quads_removed():
    v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                  [2, 0, 0], [2, 0, 0], [3, 0, 0], [3, 0, 0]], dtype=float)
    q = np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int64)
    v2, q2, st = gc.clean_cage_topology(v, q)
    assert st["degenerate_quads_removed"] == 1
    assert q2.shape[0] == 1 and v2.shape[0] == 4


def test_duplicate_quads_removed():
    v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
    q = np.array([[0, 1, 2, 3], [3, 2, 1, 0]], dtype=np.int64)
    _, q2, st = gc.clean_cage_topology(v, q)
    assert st["duplicate_quads_removed"] == 1
    assert q2.shape[0] == 1


def test_silhouette_and_distance_scores():
    # 16 边圆柱侧壁：原网格与笼是同一组四边面，剪影 IoU 应为 1、距离接近 0
    n = 16
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    v = np.stack([np.cos(th) * 0.05, np.zeros(n), np.sin(th) * 0.05], axis=1)
    vr = np.vstack([v, v + np.array([0, 0.2, 0])])
    q = np.array([[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)])
    sil = gc.silhouette_iou(vr, gc.quads_to_tris(q), vr, q, n=3, res=96)
    assert sil["front"] > 0.85 and sil["side"] > 0.7
    d = gc.distance_both_ways(vr, q, vr, gc.quads_to_tris(q), n=3)
    assert d["fwd_median_mm"] < 3.0
    assert d["rev_median_mm"] < 3.0
