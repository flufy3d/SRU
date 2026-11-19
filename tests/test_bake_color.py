"""M2.5 颜色量化：RGB565 按解码值最近取整 + 4x4 Bayer 有序抖动。

只测离线工具 `sru/asset/bake.py` 的量化函数，不跑完整资产编译。
解码端用 `sru.core.golden.unpack_rgb565`（位复制，不改）。
"""

import numpy as np
import pytest

from sru.core import golden
from sru.asset import bake as bk


def _decode565(vals):
    return np.asarray(golden.unpack_rgb565(vals), dtype=np.int64)


def _levels(bits):
    """码值 -> 解码后的 8 位值（与 unpack_rgb565 的位复制一致）。"""
    c = np.arange(1 << bits, dtype=np.int64)
    s = 8 - bits
    return (c << s) | (c >> (bits - s))


def _block_mean(a, f=4):
    h, w = a.shape[:2]
    if a.ndim == 2:
        return a.reshape(h // f, f, w // f, f).mean(axis=(1, 3))
    return a.reshape(h // f, f, w // f, f, a.shape[2]).mean(axis=(1, 3))


def _smooth_gradient(L=32, base=80.0, span=20.0):
    """32x32 平滑渐变：三个通道都从 base 到 base+span 沿对角线跨 span 个灰度级。

    角到角跨 20 级（分到两个方向，每方向 10 级），是脸皮这类平滑渐变的典型情形。
    """
    t = np.linspace(0.0, 1.0, L)
    plane = 0.5 * span * (t[:, None] + t[None, :])
    img = base + plane
    return np.repeat(img[:, :, None], 3, axis=2).astype(np.float64)


def _nearest565(img):
    """最近取整（不抖动）：浮点 (L,L,3) -> (L,L) uint16。"""
    L = img.shape[0]
    rgb8 = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    return bk.rgb_to_565(rgb8.reshape(-1, 3)).reshape(L, L).astype(np.uint16)


# ---------------------------------------------------------------- (a) 最近取整

def test_nearest_code_is_closest_for_all_256_values():
    x = np.arange(256, dtype=np.int64)
    v = bk.rgb_to_565(np.stack([x, x, x], axis=1))
    dec = _decode565(v)
    err_r = np.abs(dec[:, 0] - x)
    err_g = np.abs(dec[:, 1] - x)
    err_b = np.abs(dec[:, 2] - x)
    # 不超过半档：R/B 半档是 4（留 1 级余量），G 半档是 2（留 1 级余量）
    assert err_r.max() <= 5
    assert err_b.max() <= 5
    assert err_g.max() <= 3
    # 每一个输入都取到了所有码里解码值最近的那个
    for bits, dec_ch in ((5, dec[:, 0]), (6, dec[:, 1]), (5, dec[:, 2])):
        best = np.abs(_levels(bits)[None, :] - x[:, None]).min(axis=1)
        assert np.array_equal(np.abs(dec_ch - x), best)


def test_nearest_code_matches_truncation_only_where_it_is_nearest():
    """截断低位不是处处最近：至少有一批值被改到了相邻档（防止有人退回 >>3/>>2）。"""
    x = np.arange(256, dtype=np.int64)
    v = bk.rgb_to_565(np.stack([x, x, x], axis=1))
    trunc_r = (x >> 3) & 31
    trunc_g = (x >> 2) & 63
    assert int(((v >> 11) & 31 != trunc_r).sum()) > 0
    assert int(((v >> 5) & 63 != trunc_g).sum()) > 0


# ---------------------------------------------------------------- (b) 块均值

def test_dither_block_means_match_source_better_than_nearest():
    L = 32
    img = _smooth_gradient(L)
    dith = _decode565(bk.rgb_to_565_dither(img, L)).astype(np.float64)
    near = _decode565(_nearest565(img)).astype(np.float64)
    src = _block_mean(img)
    e_d = float(np.abs(_block_mean(dith) - src).max())
    e_n = float(np.abs(_block_mean(near) - src).max())
    assert e_d <= 1.5, f"抖动后 4x4 块均值最大差 {e_d:.3f} > 1.5"
    assert e_n > e_d, f"最近取整 {e_n:.3f} 应明显大于抖动 {e_d:.3f}"
    assert e_n > 2.0


# ---------------------------------------------------------------- (c) 边界

def test_dither_edges_use_nearest_rounding():
    L = 32
    img = _smooth_gradient(L)
    dith = bk.rgb_to_565_dither(img, L)
    near = _nearest565(img)
    assert dith.shape == (L, L) and dith.dtype == np.uint16
    assert np.array_equal(dith[0, :], near[0, :])
    assert np.array_equal(dith[-1, :], near[-1, :])
    assert np.array_equal(dith[:, 0], near[:, 0])
    assert np.array_equal(dith[:, -1], near[:, -1])
    # 内部确实和最近取整不同（否则抖动没生效）
    inner = dith[1:-1, 1:-1]
    inner_near = near[1:-1, 1:-1]
    assert int((inner != inner_near).sum()) > 0


# ---------------------------------------------------------------- (d) 常数

@pytest.mark.parametrize("value", [0, 1, 37, 128, 201, 254, 255])
def test_constant_input_dither_stays_within_two_adjacent_levels(value):
    L = 16
    img = np.full((L, L, 3), value, dtype=np.uint8)
    dec = _decode565(bk.rgb_to_565_dither(img, L)).astype(np.int64)
    for bits, ch in ((5, 0), (6, 1), (5, 2)):
        lv = _levels(bits)
        uniq = np.unique(dec[..., ch])
        assert uniq.size <= 2
        if uniq.size == 2:
            k = int(np.searchsorted(lv, uniq[0]))
            assert lv[k] == uniq[0] and lv[k + 1] == uniq[1]
