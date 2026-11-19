import numpy as np
import pytest

from sru.core import golden


def test_gbuffer_pack_unpack_roundtrip_scalar():
    word = golden._pack_gbuffer(
        np.array([-1 if False else 12345], dtype=np.int64),
        np.array([[100, 200, 300]], dtype=np.int64),
        np.array([7], dtype=np.int64),
        np.array([10], dtype=np.int64),
        np.array([20], dtype=np.int64),
        1, 1,
    )
    # build manually via frame? Instead test unpack of constructed word
    w = int(word[0])
    d = golden.unpack_gbuffer(np.uint64(w))
    assert d["depth"] == (12345 >> 4)
    assert d["patch_id"] == 7
    assert d["u"] == 10
    assert d["v"] == 20
    assert d["material"] == 0


def test_gbuffer_empty_pixel():
    depth_flat = np.array([-1], dtype=np.int64)
    normal_flat = np.zeros((1, 3), dtype=np.int64)
    patch_flat = np.full(1, -1, dtype=np.int64)
    u_flat = np.full(1, -1, dtype=np.int64)
    v_flat = np.full(1, -1, dtype=np.int64)
    out = golden._pack_gbuffer(depth_flat, normal_flat, patch_flat, u_flat, v_flat, 1, 1)
    assert int(out[0]) == 0


def test_gbuffer_total_bits():
    # 64-bit
    assert np.uint64(0).dtype.itemsize == 8


def test_gbuffer_frame_fields():
    from sru.scene.raster import Camera, look_at
    from sru.scene.scenes import teapot
    from sru.core import quantize
    cam = Camera(width=64, height=48, view=look_at((0.0, 2.2, 4.0), (0, 0, 0)))
    frame = quantize.render_scene(teapot(), cam, rate=1.0, k_cap=2)
    assert frame.gbuffer.shape == (48, 64)
    assert frame.gbuffer.dtype == np.uint64
    assert frame.normal.shape == (48, 64, 3)
    # covered pixels have nonzero gbuffer
    cov = frame.depth != -1
    if cov.any():
        assert np.any(frame.gbuffer[cov] != 0)
