"""M2.4e：沿非流形边把三角网格拆成流形片（sru/asset/meshpatch.py）。"""

from __future__ import annotations

import numpy as np

from sru.asset import meshpatch
from sru.asset.quadsimp import _topology_signature


def _nm(v, t):
    return _topology_signature(np.zeros((0, 4), np.int64), t, len(v))[1]


def test_three_faces_on_one_edge_split_into_three():
    # 三个三角形共享一条边（非流形边）：拆分后每片是普通边界
    v = np.array([[0, 0, 0], [1, 0, 0], [0.5, 1, 0], [0.5, -1, 0], [2, 0, 0]], float)
    t = np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4]])
    assert _nm(v, t) == 1
    patches = meshpatch.split_nonmanifold(v, t)
    assert len(patches) == 3
    for pv, pt in patches:
        assert len(pt) == 1
        assert _nm(pv, pt) == 0


def test_manifold_mesh_is_untouched():
    # 两个共享边的三角形 = 一个流形片，拆分不改变任何东西
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], float)
    t = np.array([[0, 1, 2], [1, 3, 2]])
    patches = meshpatch.split_nonmanifold(v, t)
    assert len(patches) == 1
    pv, pt = patches[0]
    assert pv.shape == v.shape and pt.shape == t.shape


def test_split_pinch_vertex_duplicates_vertex():
    # 两个三角形只在一个顶点相接（边界捏点）
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], float)
    t = np.array([[0, 1, 2], [0, 3, 4]])
    pv, pt = meshpatch.split_pinch_vertices(v, t)
    assert len(pv) == len(v) + 1          # 捏点被复制一份
    assert len(pt) == 2


def test_split_stats_reports_counts():
    v = np.array([[0, 0, 0], [1, 0, 0], [0.5, 1, 0], [0.5, -1, 0], [2, 0, 0]], float)
    t = np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4]])
    st = meshpatch.split_stats(v, t)
    assert st["nonmanifold_before"] == 1
    assert st["nonmanifold_after"] == 0
    assert st["patches"] == 3
    assert st["vertex_sum"] == 9          # 三个三角形各自独立编号
