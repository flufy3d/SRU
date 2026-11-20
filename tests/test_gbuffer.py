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


# --------------------------------------------------------------------------- #
# 颜色模式：G-buffer 低 16 位是 RGB565（gbuffer-v0 0.2.0，已定事项第 40 条）
# --------------------------------------------------------------------------- #


def test_gbuffer_rgb565_roundtrip():
    depth = np.array([12345], dtype=np.int64)
    normal = np.array([[100, 200, 300]], dtype=np.int64)
    patch = np.array([7], dtype=np.int64)
    u = np.array([10], dtype=np.int64)
    v = np.array([20], dtype=np.int64)
    param = golden._pack_gbuffer(depth, normal, patch, u, v, 1, 1)
    rgb = (10 << 11) | (20 << 5) | 30
    color = golden._pack_gbuffer(depth, normal, patch, u, v, 1, 1,
                                 rgb565=np.array([rgb], dtype=np.int64))
    assert int(color[0]) & 0xFFFF == rgb
    # 高 48 位与参数模式逐位相同
    assert int(color[0]) >> 16 == int(param[0]) >> 16
    d = golden.unpack_gbuffer(color[0])
    assert d["rgb565"] == rgb
    assert d["depth"] == (12345 >> 4)
    assert d["patch_id"] == 7
    # u/v 仍是按参数模式拆的两个字节（颜色模式下没有意义，只是照旧给出）
    assert d["u"] == (rgb >> 8) & 0xFF
    assert d["v"] == rgb & 0xFF


def _teapot_color_case():
    """茶壶 200×150，参数模式与颜色模式各渲一帧，返回 (base, col, cm, use, 排除数)。"""
    from sru.scene.raster import Camera, look_at
    from sru.scene.scenes import teapot
    from sru.core import quantize
    cam = Camera(width=200, height=150,
                 view=look_at((0.0, 2.2, 4.0), (0, 0, 0)))
    scene = teapot()
    P = int(scene.index.shape[0])
    rng = np.random.default_rng(20261120)
    cm = rng.integers(0, 1 << 16, size=(P, 64, 64), dtype=np.int64)
    base = quantize.render_scene(scene, cam, rate=1.0, k_cap=2)
    col = quantize.render_scene(scene, cam, rate=1.0, k_cap=2, color_map=cm)
    cov = base.depth != -1
    # 与参数模式下 (patch_id, u8, v8) 完全一致、才要求低 16 位等于重算的 RGB565。
    # 两种模式只差深度并列时的裁决键低 16 位，这样的像素极少（茶壶实测 0 个）。
    excl = cov & ((base.patch_id != col.patch_id)
                  | (base.u != col.u) | (base.v != col.v))
    return base, col, cm, cov & ~excl, int(excl.sum())


@pytest.fixture(scope="module")
def teapot_color_case():
    return _teapot_color_case()


def test_color_mode_gbuffer_low16_is_sampled_rgb565(teapot_color_case):
    base, col, cm, use, n_excl = teapot_color_case
    assert bool(base.color_bound) is False
    assert bool(col.color_bound) is True
    # 深度图两种模式逐位相同
    assert np.array_equal(base.depth, col.depth)
    # 高 48 位相同
    assert np.array_equal(base.gbuffer >> np.uint64(16),
                          col.gbuffer >> np.uint64(16))
    d = golden.unpack_gbuffer(base.gbuffer)
    r5, g6, b5 = golden.sample_patch_map_565(cm, d["patch_id"], d["u"], d["v"])
    want = (r5 << 11) | (g6 << 5) | b5
    got = (col.gbuffer & np.uint64(0xFFFF)).astype(np.int64)
    assert np.array_equal(got[use], want[use]), \
        f"{int((got[use] != want[use]).sum())} 个像素不同（排除 {n_excl} 个）"
    assert n_excl == 0


def test_color_mode_shade_matches_parameter_mode(teapot_color_case):
    from types import SimpleNamespace
    from sru.shading import shade as sh
    from tests.test_shade import lights, mat

    base, col, cm, use, _n_excl = teapot_color_case
    pmat = np.zeros(int(np.max(base.patch_id)) + 1, dtype=np.int64)
    table = sh.ShadeTable.from_materials([mat()])
    cam = SimpleNamespace(focal=400.0, width=base.depth.shape[1],
                          height=base.depth.shape[0])
    a = sh.shade(base, cm, table, pmat, lights(), cam, outline=False,
                 background=235)
    b = sh.shade(col, cm, table, pmat, lights(), cam, outline=False,
                 background=235)
    assert np.array_equal(a[use], b[use])
