"""颜色误差的 1 像素错位口径（已定事项 24）。"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import evaluate_bake as ev  # noqa: E402


def test_radius_zero_is_plain_mae():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 256, (12, 16, 3)); b = rng.integers(0, 256, (12, 16, 3))
    m = np.ones((12, 16), bool)
    assert abs(ev.color_mae_shift(a, b, m, m, radius=0) - np.abs(a - b).mean()) < 1e-9


def test_one_pixel_shift_is_forgiven_two_is_not():
    rng = np.random.default_rng(1)
    ref = rng.integers(0, 256, (20, 24, 3))
    m = np.zeros((20, 24), bool); m[4:16, 4:20] = True
    full = np.ones_like(m)
    assert ev.color_mae_shift(np.roll(ref, 1, axis=1), ref, m, full, radius=1) == 0.0
    assert ev.color_mae_shift(np.roll(ref, 2, axis=1), ref, m, full, radius=1) > 20.0


def test_uncovered_reference_pixels_are_not_candidates():
    ref = np.zeros((6, 6, 3)); ref[:, 3:] = 200
    ours = np.full((6, 6, 3), 200.0)
    m = np.zeros((6, 6), bool); m[:, 2] = True          # 我们在第 2 列，参考第 3 列起才是 200
    covered = np.ones((6, 6), bool)
    assert ev.color_mae_shift(ours, ref, m, covered, radius=1) == 0.0
    covered[:, 3:] = False                               # 参考的那几列没有覆盖，不能拿来比
    assert ev.color_mae_shift(ours, ref, m, covered, radius=1) == 200.0
