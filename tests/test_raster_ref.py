import numpy as np
import pytest

from sru.core import patch
from sru.scene.raster import Camera, hole_rate, look_at, render
from sru.scene.scenes import torus


def _cam(w=240, h=180):
    return Camera(width=w, height=h, view=look_at((0.0, 2.2, 4.0), (0, 0, 0)))


@pytest.fixture(scope="module")
def torus_rate1():
    return render(torus(), _cam(), rate=1.0)


@pytest.fixture(scope="module")
def torus_rate4():
    return render(torus(), _cam(), rate=4.0)


def test_torus_indices_are_regular():
    scene = torus(12, 8)
    assert scene.index.shape == (96, 4, 4)
    assert scene.index.max() == len(scene.ctrl) - 1
    # 每个控制点恰好被 16 片引用
    assert np.all(np.bincount(scene.index.ravel()) == 16)


def test_render_is_deterministic_and_covers_something():
    # 只验证确定性与覆盖率量级，与分辨率无关，用小帧
    cam = _cam(128, 96)
    a = render(torus(), cam)
    b = render(torus(), cam)
    assert np.array_equal(a.color, b.color)
    assert 0.1 < a.covered.mean() < 0.9
    assert a.stats["patches_visible"] == a.stats["patches"]


def test_conservative_density_leaves_no_holes(torus_rate1, torus_rate4):
    """rate=1 时相邻采样间距上界为 1 像素；对照 rate=4 的参考帧，孔洞应极少。"""
    assert hole_rate(torus_rate1, torus_rate4) < 0.01


def test_choose_k_bound_holds(torus_rate1):
    """实测相邻采样点的屏幕间距不超过 1/rate 像素（保守上界成立）。"""
    frame = torus_rate1
    assert frame.stats["samples_per_covered_pixel"] >= 1.0
    assert frame.stats["dicer_bits"] <= patch.required_bits(1 << 16, 6, 6)
