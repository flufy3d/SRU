"""M2.42 减点实验台的纯函数：视角生成、指标汇总、门槛判定。

不建笼、不拟合、不渲染，1 秒内跑完。
"""

import importlib.util
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "m2_42_rd", REPO / "scripts" / "m2_42_rd.py")
rd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rd)


def test_orbit_directions_six_horizontal_plus_one_top():
    views = rd.orbit_directions()
    assert len(views) == 7
    assert [v[1] for v in views[:6]] == [0, 60, 120, 180, 240, 300]
    assert all(v[2] == 0.0 for v in views[:6])
    assert views[6][1] == 0.0
    assert views[6][2] == 30.0


def test_direction_vector_axes():
    np.testing.assert_allclose(rd.direction_vector(0, 0), [0, 0, 1], atol=1e-12)
    np.testing.assert_allclose(rd.direction_vector(90, 0), [1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(rd.direction_vector(0, 90), [0, 1, 0], atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(rd.direction_vector(37, 12)), 1.0)


def test_views_frame_a_tall_part_to_80_percent_height():
    bmin = np.array([-0.05, -0.20, -0.05])
    bmax = np.array([0.05, 0.20, 0.05])
    views = rd.make_views(0.5 * (bmin + bmax), bmin, bmax)
    assert len(views) == 7
    for v in views:
        assert v["distance"] > 0
        cam = rd.view_camera(v)
        px, py, depth = rd.project_points(
            cam, np.array([[x, y, z] for x in (bmin[0], bmax[0])
                           for y in (bmin[1], bmax[1])
                           for z in (bmin[2], bmax[2])]))
        ok = depth > cam.near
        assert ok.all()
        h = py[ok].max() - py[ok].min()
        w = px[ok].max() - px[ok].min()
        assert 0.78 * 512 <= h <= 0.82 * 512
        assert w <= 0.93 * 512


def test_views_are_finite_and_repeatable():
    bmin = np.array([-0.15, 0.0, -0.1])
    bmax = np.array([0.15, 0.3, 0.1])
    a = rd.make_views((bmin + bmax) / 2, bmin, bmax)
    b = rd.make_views((bmin + bmax) / 2, bmin, bmax)
    assert a == b
    assert all(np.isfinite(v["eye"]).all() for v in a)


def test_aggregate_views_mean_and_worst():
    views = [
        {"iou": 0.90, "depth_p95": 1.0, "depth_p50": 0.2, "color_mae": 4.0,
         "color_mae_1px": 2.0},
        {"iou": 0.95, "depth_p95": 3.0, "depth_p50": 0.4, "color_mae": 6.0,
         "color_mae_1px": 3.0},
        {"iou": 0.85, "depth_p95": 2.0, "depth_p50": 0.3, "color_mae": 5.0,
         "color_mae_1px": 2.5},
    ]
    agg = rd.aggregate_views(views)
    assert abs(agg["iou_mean"] - 0.90) < 1e-12
    assert abs(agg["iou_worst"] - 0.85) < 1e-12
    assert abs(agg["depth_p95_mean"] - 2.0) < 1e-12
    assert abs(agg["depth_p95_worst"] - 3.0) < 1e-12
    assert abs(agg["color_mae_1px_mean"] - 2.5) < 1e-12
    assert agg["color_mae_1px_worst"] == 3.0


def _row(ratio, iou_mean, iou_worst, p95, color):
    return {"ratio": ratio, "patches": 1000,
            "agg": {"iou_mean": iou_mean, "iou_worst": iou_worst,
                    "depth_p95_mean": p95, "color_mae_1px_mean": color}}


def test_lowest_acceptable_uses_the_four_thresholds():
    base = _row(1.0, 0.980, 0.970, 10.0, 3.0)
    pass_row = _row(0.7, 0.978, 0.965, 12.0, 3.3)      # 恰好四舍五入在门槛上
    fail_row = _row(0.5, 0.9779, 0.965, 12.0, 3.3)     # 平均 IoU 多降 0.0002
    idx, det = rd.lowest_acceptable([base, pass_row, fail_row])
    assert idx == 1
    assert det["chosen"]["ratio"] == 0.7


def test_lowest_acceptable_falls_back_to_base_when_nothing_reduces():
    base = _row(1.0, 0.980, 0.970, 10.0, 3.0)
    fail = _row(0.7, 0.977, 0.970, 10.0, 3.0)
    idx, det = rd.lowest_acceptable([base, fail])
    assert idx == 0
    assert det["chosen"]["ratio"] == 1.0
    assert det["checked"][1]["ok"] is False


def test_lowest_acceptable_picks_lowest_passing_ratio_not_first():
    base = _row(1.0, 0.980, 0.970, 10.0, 3.0)
    mid_bad = _row(0.7, 0.970, 0.960, 11.0, 3.1)
    low_ok = _row(0.5, 0.979, 0.966, 11.0, 3.2)
    idx, _ = rd.lowest_acceptable([base, mid_bad, low_ok])
    assert idx == 2


def test_lowest_acceptable_skips_rows_without_agg():
    base = _row(1.0, 0.980, 0.970, 10.0, 3.0)
    err = {"ratio": 0.7, "error": "collapsed"}
    ok = _row(0.5, 0.979, 0.968, 11.0, 3.2)
    idx, _ = rd.lowest_acceptable([base, err, ok])
    assert idx == 2


def test_lowest_acceptable_depth_is_relative_not_absolute():
    base = _row(1.0, 0.98, 0.97, 100.0, 3.0)
    row = _row(0.7, 0.979, 0.968, 119.0, 3.2)
    idx, _ = rd.lowest_acceptable([base, row])
    assert idx == 1


def test_ratio_label_and_jsonable():
    assert rd.ratio_label(1.0) == "1.0"
    assert rd.ratio_label(0.35) == "0.35"
    assert rd.ratio_label(0.7) == "0.7"
    out = rd.jsonable({"a": np.float32(1.5), "b": [np.int64(2)],
                       "c": np.array([1, 2]), "d": np.bool_(True)})
    assert out == {"a": 1.5, "b": [2], "c": [1, 2], "d": True}
