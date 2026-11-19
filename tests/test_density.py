"""M1.3 密度与位宽实验的验收测试。"""

from __future__ import annotations

import numpy as np
import pytest

from sru.scene.raster import Camera, look_at
from sru.scene.scenes import teapot, torus
from sru.core import quantize
from sru.scene.reference import render_reference, hole_metrics
from sru.core import golden, patch


def _cam(eye=(0.0, 2.2, 4.0)):
    return Camera(width=800, height=600, view=look_at(eye, (0, 0, 0)))


@pytest.fixture(scope="session")
def teapot_ref():
    return render_reference(teapot(), _cam(), steps=256, steps_v=256)


@pytest.fixture(scope="session")
def teapot_frame(point_frame_teapot_800):
    return point_frame_teapot_800[0]


@pytest.fixture(scope="session")
def torus_ref():
    return render_reference(torus(), _cam(), steps=32, steps_v=32)


@pytest.fixture(scope="session")
def torus_frame(point_frame_torus_800):
    return point_frame_torus_800[0]


def test_teapot_hole_rate(teapot_frame, teapot_ref):
    m = hole_metrics(teapot_frame, teapot_ref, depth_threshold=0.1)
    assert m["total_hole_rate"] < 0.002, m
    assert abs(m["golden_covered_pixels"] - m["ref_covered_pixels"]) / m["ref_covered_pixels"] < 0.01
    assert m["samples_per_covered_pixel_x100"] <= 1000, m


def test_torus_hole_rate(torus_frame, torus_ref):
    m = hole_metrics(torus_frame, torus_ref, depth_threshold=0.1)
    assert m["samples_per_covered_pixel_x100"] <= 900, m
    assert abs(m["golden_covered_pixels"] - m["ref_covered_pixels"]) / m["ref_covered_pixels"] < 0.01


def test_undersampled_patches_zero(teapot_frame, torus_frame):
    assert teapot_frame.stats["undersampled_patches"] == 0
    assert torus_frame.stats["undersampled_patches"] == 0


def test_split_deviation_bound():
    rng = np.random.default_rng(0)
    ctrl = rng.integers(-5, 6, size=(4, 4, 3)).astype(np.int64)
    left, right = patch.split_bezier_ctrl(ctrl, 0)
    vs = np.array([0.25, 0.5, 0.75])
    us_orig = np.linspace(0.0, 0.5, 9)
    us_sub = np.linspace(0.0, 1.0, 9)
    Uo, Vo = np.meshgrid(us_orig, vs, indexing="ij")
    Us, Vs = np.meshgrid(us_sub, vs, indexing="ij")
    orig = patch.eval_float(ctrl, Uo.ravel(), Vo.ravel(), basis="bezier").reshape(Uo.shape + (3,))
    sub = patch.eval_float(left, Us.ravel(), Vs.ravel(), basis="bezier").reshape(Us.shape + (3,))
    dev = np.abs(sub - orig).max()
    assert dev <= 0.5 + 1e-9, float(dev)

    edge_left = patch.eval_float(left, np.array([1.0]), vs, basis="bezier")
    edge_right = patch.eval_float(right, np.array([0.0]), vs, basis="bezier")
    edge_dev = np.abs(edge_left - edge_right).max()
    assert edge_dev <= 1e-6 + 1e-9, float(edge_dev)


def test_dicer_bits_within_limit(teapot_frame, torus_frame):
    assert teapot_frame.stats["dicer_bits"] <= 48
    assert torus_frame.stats["dicer_bits"] <= 48


def test_determinism_and_order_independence():
    scene = teapot()
    # 只验证确定性与面片顺序无关性，与分辨率无关，用小帧
    cam = Camera(width=128, height=96, view=look_at((0.0, 2.2, 4.0), (0, 0, 0)))
    f1 = quantize.render_scene(scene, cam, rate=1.0, k_cap=3)
    f2 = quantize.render_scene(scene, cam, rate=1.0, k_cap=3)
    assert np.array_equal(f1.depth, f2.depth)
    idx = np.asarray(scene.index).copy()
    perm = np.random.default_rng(1).permutation(idx.shape[0])
    scene2 = type(scene)(ctrl=scene.ctrl, index=idx[perm], basis=scene.basis)
    f3 = quantize.render_scene(scene2, cam, rate=1.0, k_cap=3, order=np.argsort(perm))
    assert np.array_equal(f1.depth, f3.depth)


def test_dicer_reg_bits_not_exceeded(teapot_frame, torus_frame):
    assert teapot_frame.stats["dicer_bits"] <= golden.DICER_REG_BITS
    assert torus_frame.stats["dicer_bits"] <= golden.DICER_REG_BITS


def test_split_edge_deviation(teapot_frame, torus_frame):
    assert teapot_frame.stats["max_split_edge_deviation_px"] <= 1.0
    assert torus_frame.stats["max_split_edge_deviation_px"] <= 1.0
