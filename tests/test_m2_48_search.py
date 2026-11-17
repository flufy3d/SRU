"""M2.48：搜索驱动的纯函数（档位推进与「代价 / 省片」归一化）。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import m2_48_eval as EV  # noqa: E402
import m2_48_search as S  # noqa: E402


def test_next_level_skips_levels_that_do_not_reduce():
    rows = [(1.0, 4668, 4152), (0.9, 5587, 5309), (0.6, 5013, 4768)]
    assert S.next_level(rows, 1.0) is None          # 上衣：每一档都更多
    rows = [(1.0, 1796, 1759), (0.9, 1599, 1567), (0.8, 1433, 1410)]
    assert S.next_level(rows, 1.0) == (0.9, 1599, 1567)
    assert S.next_level(rows, 0.9) == (0.8, 1433, 1410)
    assert S.next_level(rows, 0.8) is None


def test_normalization_is_zero_when_candidate_matches_baseline():
    base = {"shot_x.iou": {"cand": 0.98, "base": 0.98, "delta": 0.0, "ok": True},
            "shot_x.depth_p95_mm": {"cand": 4.0, "base": 4.0, "rel": 0.0, "ok": True}}
    pen, worst, detail = S.normalization(base)
    assert pen == 0.0 and worst == 0.0 and detail == {}


def test_normalization_hits_one_at_the_tolerance():
    items = {"shot_x.iou": {"cand": 0.98 - EV.TOL_IOU, "base": 0.98,
                            "delta": -EV.TOL_IOU, "ok": True},
             "shot_x.color_mae": {"cand": 1.02, "base": 1.0, "rel": 0.02, "ok": True}}
    pen, worst, _ = S.normalization(items)
    assert pen == pytest.approx(2.0)
    assert worst == pytest.approx(1.0)


def test_compare_flags_the_four_metric_families():
    base = {"shots": {"upper": {"iou": 0.98, "category_agreement": 0.97,
                                "depth_median_mm": 1.0, "depth_p95_mm": 4.0,
                                "color_mae_1px": 3.0, "color_mae": 6.0}},
            "orbit": {}}
    cand = {"shots": {"upper": {"iou": 0.98 - 0.001, "category_agreement": 0.97,
                                "depth_median_mm": 1.0, "depth_p95_mm": 4.0,
                                "color_mae_1px": 3.0, "color_mae": 6.0}},
            "orbit": {}}
    checks = EV.compare(cand, base)
    assert checks["shot_upper.iou"]["ok"] is False          # 掉 0.001 > 0.0005
    assert checks["shot_upper.category_agreement"]["ok"] is True
