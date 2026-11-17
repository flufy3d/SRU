"""M2.4.1 线框对照工具的纯函数：边界提取、类别统计、笼边去重。

都用 2×2 / 5×5 的合成编号图，不渲染资产，1 秒内跑完。
"""

import importlib.util
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "m2_41_wireframe", REPO / "scripts" / "m2_41_wireframe.py")
wf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(wf)


def test_boundary_masks_2x2():
    pid = np.array([[0, 0], [0, 1]])
    interior, silhouette = wf.boundary_masks(pid)
    assert interior.tolist() == [[False, True], [True, False]]
    assert not silhouette.any()


def test_boundary_silhouette_and_frame_edge():
    pid = np.array([[0, -1], [-1, -1]])
    interior, silhouette = wf.boundary_masks(pid)
    assert not interior.any()
    assert silhouette.tolist() == [[True, False], [False, False]]
    # 对象占满画框时不沿画框画轮廓
    full = np.zeros((3, 3), dtype=np.int64)
    interior, silhouette = wf.boundary_masks(full)
    assert not interior.any() and not silhouette.any()


def test_boundary_between_patches_is_one_pixel():
    pid = np.zeros((5, 5), dtype=np.int64)
    pid[:, 3:] = 1
    interior, _ = wf.boundary_masks(pid)
    assert int(interior.sum()) == 5
    assert interior[:, 2].all()


def test_category_stats_sorted_and_counted():
    materials = [{"category": "A"}, {"category": "B"}]
    patch_material = [0, 0, 1]
    pid = np.array([[0, 0], [2, 2]])
    rows = wf.category_stats(patch_material, materials, pid)
    assert [r["category"] for r in rows] == ["A", "B"]
    a, b = rows
    assert a["patches"] == 2 and b["patches"] == 1
    assert a["visible_px"] == 2 and b["visible_px"] == 2
    assert a["visible_patches"] == 1 and b["visible_patches"] == 1
    assert abs(a["share"] - 2 / 3) < 1e-12
    assert a["px_per_patch"] == 1.0 and b["px_per_patch"] == 2.0


def test_category_stats_ignores_out_of_range_ids():
    rows = wf.category_stats([0], [{"category": "A"}], np.array([[0, 99]]))
    assert rows[0]["visible_px"] == 1


def test_quad_edges_share_edge_once():
    quads = np.array([[0, 1, 2, 3], [1, 4, 5, 2]])
    edges = wf.quad_edges(quads)
    assert edges.shape == (7, 2)
    keys = {tuple(sorted(e)) for e in edges.tolist()}
    assert len(keys) == 7
    assert (1, 2) in keys and (0, 1) in keys and (2, 5) in keys
