import numpy as np
import pytest

from sru.core import golden, zbuffer, quantize
from sru.scene.raster import Camera, look_at
from sru.scene.scenes import teapot, torus


@pytest.fixture(scope="session")
def small_frame():
    cam = Camera(width=64, height=48, view=look_at((0.0, 2.2, 4.0), (0, 0, 0)))
    return quantize.render_scene(teapot(), cam, rate=1.0, k_cap=2, visibility="point")


def test_zbuffer_equivalence_large_D(small_frame):
    fr = small_frame
    samples = list(zip(fr.sample_pixel.tolist(), fr.sample_depth.tolist(),
                       [0] * fr.sample_pixel.size))
    depth_out, _ = zbuffer.run_zbuffer(samples, fr.depth.size, forward_depth=1000)
    depth_out = np.asarray(depth_out).reshape(fr.depth.shape)
    assert np.array_equal(depth_out, fr.depth)


def test_zbuffer_D0_has_errors(small_frame):
    fr = small_frame
    samples = list(zip(fr.sample_pixel.tolist(), fr.sample_depth.tolist(),
                       [0] * fr.sample_pixel.size))
    depth_out, _ = zbuffer.run_zbuffer(samples, fr.depth.size, read_latency=2,
                                       forward_depth=0)
    depth_out = np.asarray(depth_out).reshape(fr.depth.shape)
    errs = np.sum(depth_out != fr.depth)
    assert errs > 0


def test_zbuffer_deterministic(small_frame):
    fr = small_frame
    samples = list(zip(fr.sample_pixel.tolist(), fr.sample_depth.tolist(),
                       [0] * fr.sample_pixel.size))
    a, _ = zbuffer.run_zbuffer(samples, fr.depth.size, forward_depth=8)
    b, _ = zbuffer.run_zbuffer(samples, fr.depth.size, forward_depth=8)
    assert np.array_equal(a, b)


def test_pixel_hit_stats():
    pix = np.array([1,1,1,2,2,3,1], dtype=np.int64)
    st = zbuffer.pixel_hit_stats(pix)
    assert st["hit_rate_lag1"] == (3/6)  # positions 1,2,3? Actually pix[1:]==pix[:-1]: [1,1,2,2,3] vs [1,1,2,2,? wait]
    assert st["longest_run"] == 3


def test_zbuffer_model_class():
    m = zbuffer.ZBufferModel(4, forward_depth=2)
    samples = [(0, 5, 'a'), (0, 3, 'b'), (1, 7, 'c')]
    d, p = m.run(samples)
    assert d[0] == 3
    assert p[0] == 'b'
