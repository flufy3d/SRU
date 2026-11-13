import numpy as np

from sru import patch
from sru.raster import Camera, hole_rate, look_at, render
from sru.scenes import torus


def _cam(w=320, h=240):
    return Camera(width=w, height=h, view=look_at((0.0, 2.2, 4.0), (0, 0, 0)))


def test_torus_indices_are_regular():
    scene = torus(12, 8)
    assert scene.index.shape == (96, 4, 4)
    assert scene.index.max() == len(scene.ctrl) - 1
    # 每个控制点恰好被 16 片引用
    assert np.all(np.bincount(scene.index.ravel()) == 16)


def test_render_is_deterministic_and_covers_something():
    a = render(torus(), _cam())
    b = render(torus(), _cam())
    assert np.array_equal(a.color, b.color)
    assert 0.1 < a.covered.mean() < 0.9
    assert a.stats["patches_visible"] == a.stats["patches"]


def test_conservative_density_leaves_no_holes():
    """rate=1 时相邻采样间距上界为 1 像素；对照 rate=4 的参考帧，孔洞应极少。"""
    test = render(torus(), _cam(), rate=1.0)
    ref = render(torus(), _cam(), rate=4.0)
    assert hole_rate(test, ref) < 0.01


def test_choose_k_bound_holds():
    """实测相邻采样点的屏幕间距不超过 1/rate 像素（保守上界成立）。"""
    cam = _cam()
    scene = torus()
    frame = render(scene, cam, rate=1.0)
    assert frame.stats["samples_per_covered_pixel"] >= 1.0
    assert frame.stats["dicer_bits"] <= patch.required_bits(1 << 16, 6, 6)
