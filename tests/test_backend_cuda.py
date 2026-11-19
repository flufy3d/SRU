"""CUDA（CuPy）后端的逐位一致性测试（没有 CuPy 或没有显卡时整个文件 skip）。

约定：GPU 后端只换「用哪个数组库算」，不换算法与整数语义，所以同一帧的
G-buffer、延迟着色、写入流与统计必须与 CPU 逐位相同。这里用小分辨率茶壶
（160×120）把整条可见性一级 + 延迟着色跑一遍，并对 `_resolve` 的裁决
（GPU 用散射取最小、CPU 用 lexsort+unique）单独做一次含并列的随机对照。

小帧的微四边形数远小于默认阈值；测试里把 `xp.MIN_QUADS` 设为 0 强制走
GPU 填充，否则验证不到那段代码。单项都在 1 秒内（GPU 预热一次，
内核编译不计入断言）。
"""

from __future__ import annotations

import numpy as np
import pytest

from sru.core import fill, golden, quantize, xp
from sru.scene.raster import Camera, look_at
from sru.scene.scenes import teapot

if not xp.cp_available():
    pytest.skip("CuPy 或显卡不可用", allow_module_level=True)

SIZE = (160, 120)


@pytest.fixture(scope="module")
def scene():
    sc = teapot()
    cam = Camera(width=SIZE[0], height=SIZE[1],
                 view=look_at((0.0, 2.2, 4.0), (0, 0, 0)))
    ctrl_q, index, basis = quantize.quantize_scene(sc)
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    return sc, ctrl_q, index, basis, cam_q


def _render(backend, scene_data, min_quads=0):
    sc, ctrl_q, index, basis, cam_q = scene_data
    old = xp.MIN_QUADS
    xp.MIN_QUADS = int(min_quads)
    try:
        xp.set_backend(backend)
        frame = golden.render(ctrl_q, index, basis, cam_q, visibility="microquad",
                              double_sided=sc.double_sided, flip=sc.flip)
        rgb, keep = golden.deferred_color(frame, ambient=255, diffuse=0)
        xp.sync()
        return frame, np.asarray(rgb), np.asarray(keep)
    finally:
        xp.MIN_QUADS = old
        xp.set_backend("cpu")


@pytest.fixture(scope="module")
def pair(scene):
    """先预热 GPU（内核编译），再 CPU 与 GPU 各渲一次。"""
    _render("cuda", scene)
    cpu = _render("cpu", scene)
    gpu = _render("cuda", scene)
    return cpu, gpu


def test_gbuffer_bitwise_equal(pair):
    (ref, _rrgb, _rkeep), (fr, _grgb, _gkeep) = pair
    for name in ("patch_id", "depth", "u", "v", "normal", "gbuffer", "color"):
        a = np.asarray(getattr(ref, name))
        b = np.asarray(getattr(fr, name))
        assert a.shape == b.shape, name
        assert np.array_equal(a, b), f"{name} 不逐位一致"


def test_color_bitwise_equal(pair):
    (_ref, rrgb, rkeep), (_fr, grgb, gkeep) = pair
    assert np.array_equal(rrgb, grgb), "deferred_color 的 rgb 不逐位一致"
    assert np.array_equal(rkeep, gkeep), "deferred_color 的 keep 不逐位一致"


def test_write_stream_and_stats_equal(pair):
    (ref, _a, _b), (fr, _c, _d) = pair
    assert np.array_equal(np.asarray(ref.sample_pixel), np.asarray(fr.sample_pixel))
    for key in ("writes", "quads", "subpatches", "covered_pixels",
                "vertices", "seam_pixels", "hit_rate_lag1_q16"):
        assert ref.stats.get(key) == fr.stats.get(key), key


def test_backend_switch_is_lossless(scene):
    """切回 cpu 后结果与一开始的 cpu 结果相同（缓存/后端状态不粘住）。"""
    a = _render("cpu", scene)
    _render("cuda", scene)
    b = _render("cpu", scene)
    assert np.array_equal(np.asarray(a[0].depth), np.asarray(b[0].depth))
    assert np.array_equal(a[1], b[1])


def test_resolve_matches_cpu_on_ties():
    """GPU 裁决（散射取最小）与 CPU 裁决（lexsort+unique）在并列时逐位相同。

    构造大量「同像素 / 同深度 / 同子片 / 同局部序号」的写入，专门压并列裁决。
    """
    cp = xp.cp
    if cp is None:
        xp.set_backend("cuda")
        cp = xp.cp
    rng = np.random.default_rng(7)
    n = 60000
    H, W = 90, 120
    npix = H * W
    pixel = rng.integers(0, npix, n).astype(np.int64)
    # 深度只有 3 档 -> 大量同深度并列
    depth = rng.integers(0, 3, n).astype(np.int64) * 1000 + 1000
    sub = rng.integers(0, 5, n).astype(np.int64)
    loc = rng.integers(0, 4, n).astype(np.int64)
    py = pixel // W
    px = pixel % W
    attrs = {k: rng.integers(0, 1 << 20, n).astype(np.int64)
             for k in ("patch", "u", "v", "nx", "ny", "nz")}
    seam = (rng.integers(0, 2, n) > 0)
    keys = ("pixel", "depth", "patch", "u", "v", "nx", "ny", "nz", "sub",
            "py", "px", "local", "seam")
    vals = (pixel, depth, attrs["patch"], attrs["u"], attrs["v"], attrs["nx"],
            attrs["ny"], attrs["nz"], sub, py, px, loc, seam)
    cpu_w = {k: v for k, v in zip(keys, vals)}
    gpu_w = {k: (cp.asarray(v) if k != "seam" else cp.asarray(v))
             for k, v in zip(keys, vals)}
    try:
        ref = fill._resolve(cpu_w, W, H, "exact_interp")
        got = fill._resolve(gpu_w, W, H, "exact_interp")
        for i, (a, b) in enumerate(zip(ref, got)):
            b = xp.asnumpy(b)
            if isinstance(a, int):
                assert a == b, f"字段 {i} 不一致"
            else:
                assert np.array_equal(np.asarray(a), np.asarray(b)), f"字段 {i} 不一致"
    finally:
        xp.set_backend("cpu")
