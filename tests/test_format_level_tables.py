"""M2.58：资产格式 0.5.0 —— 颜色/alpha 与位移各用一张等级表。

覆盖：
  - 两张表往返（0.5.0 布局，ver=4）；
  - 常数片（位移 / 颜色 / alpha 三个常数标记）在两张表下往返；
  - 两张表逐片相同时按 0.4.1 布局写出（含文件头版本），与显式单表逐字节相同；
  - 0.4.1 资产读回时两张表相同；
  - render.dense_maps 按各自的表展开（位移表小、颜色表大的片）；
  - 位移内容判据（M2.58 分位数版）：平坦片降档、尖刺片不降。
"""

import struct

import numpy as np

from sru.asset import bake as bk
from sru.asset.format import (FORMAT_VERSION, FORMAT_VERSION_LEGACY, SruAsset,
                              read_sru, write_sru)
from sru.asset.levels import disp_content_level
from sru.asset.textures import bake_bytes, dense_maps, patch_levels


def _asset(lc, ld=None, flags=None, cmode=False):
    P = int(len(lc))
    lc = np.asarray(lc, np.int64)
    ld = lc if ld is None else np.asarray(ld, np.int64)
    disp = [np.arange((1 << int(ld[p])) ** 2, dtype=np.uint8).reshape(
        1 << int(ld[p]), 1 << int(ld[p])) for p in range(P)]
    color = [(np.arange((1 << int(lc[p])) ** 2, dtype=np.uint16) * 1024).reshape(
        1 << int(lc[p]), 1 << int(lc[p])) for p in range(P)]
    alpha = [np.full(((1 << int(lc[p])), (1 << int(lc[p]))), 255, np.uint8)
             for p in range(P)]
    if flags is None:
        flags = np.zeros(P, np.uint8)
    return SruAsset(
        control_points=np.zeros((4, 3), np.int64),
        patch_indices=np.zeros((P, 4, 4), np.int64),
        patch_basis=np.zeros(P, np.int8),
        patch_material=np.zeros(P, np.int32),
        patch_double_sided=np.ones(P, np.uint8),
        patch_flip=np.zeros(P, np.uint8),
        patch_texture_slot=np.full(P, -1, np.int32),
        patch_max_displacement=np.zeros(P, np.int32),
        materials=[{"category": "test", "color": [200, 200, 200]}],
        metadata={"source": "synthetic"},
        bake_level_log2=lc.astype(np.uint8),
        bake_disp_level_log2=(None if np.array_equal(lc, ld) else ld.astype(np.uint8)),
        bake_disp_step_q16=np.full(P, 17, np.int32),
        bake_disp=disp,
        bake_color=color,
        bake_alpha=alpha,
        bake_flags=np.asarray(flags, np.uint8),
        bake_color_mode=(1 if cmode else 0),
    )


def _version(path):
    return struct.unpack("<I", open(path, "rb").read(8)[4:8])[0]


def test_two_level_tables_roundtrip(tmp_path):
    a = _asset([2, 1, 0], [0, 1, 0])
    p = tmp_path / "split.sru"
    write_sru(p, a)
    assert _version(p) == FORMAT_VERSION
    b = read_sru(p)
    lc, ld = b.level_log2_tables()
    assert np.array_equal(lc, [2, 1, 0])
    assert np.array_equal(ld, [0, 1, 0])
    assert b.has_split_levels()
    # 每张图按自己的等级
    for i in range(3):
        assert b.bake_disp[i].shape == (1 << int(ld[i]), 1 << int(ld[i]))
        assert b.bake_color[i].shape == (1 << int(lc[i]), 1 << int(lc[i]))
        assert b.bake_alpha[i].shape == (1 << int(lc[i]), 1 << int(lc[i]))
        assert np.array_equal(b.bake_disp[i], a.bake_disp[i])
        assert np.array_equal(b.bake_color[i], a.bake_color[i])
        assert np.array_equal(b.bake_alpha[i], a.bake_alpha[i])


def test_constant_patches_roundtrip_split_tables(tmp_path):
    # flags: bit0 位移常数, bit1 颜色常数, bit2 alpha 常数
    flags = np.array([0b111, 0b001, 0b000], np.uint8)
    a = _asset([2, 2, 1], [0, 2, 1], flags=flags, cmode=True)
    p = tmp_path / "const.sru"
    write_sru(p, a)
    b = read_sru(p)
    assert np.array_equal(np.asarray(b.bake_flags), flags)
    lc, ld = b.level_log2_tables()
    assert np.array_equal(lc, [2, 2, 1]) and np.array_equal(ld, [0, 2, 1])
    # 常数片的三个图都按常数展开
    assert np.all(np.asarray(b.bake_disp[0]) == a.bake_disp[0].reshape(-1)[0])
    assert np.all(np.asarray(b.bake_color[0]) == a.bake_color[0].reshape(-1)[0])
    assert np.all(np.asarray(b.bake_alpha[0]) == 255)
    # 字节数：位移用位移表（1 B 常数 / L²），颜色与 alpha 用颜色表（BC1 = L²/2）
    sz = bake_bytes(b)
    # 位移：p0 常数 1、p1 常数 1、p2 Ld=2 -> 4
    assert sz["disp"] == 1 + 1 + 4
    # 颜色：p0 常数 2、p1 Lc=4 -> 8、p2 Lc=2 -> 8
    assert sz["color"] == 2 + 8 + 8
    # alpha：p0 常数 0、p1 16、p2 4
    assert sz["alpha"] == 0 + 16 + 4
    assert sz["level_tables"] == 2 * 3


def test_equal_tables_write_legacy_layout(tmp_path):
    a = _asset([2, 1], [2, 1])
    b = _asset([2, 1], None)
    p1, p2 = tmp_path / "same.sru", tmp_path / "none.sru"
    write_sru(p1, a)
    write_sru(p2, b)
    assert _version(p1) == FORMAT_VERSION_LEGACY == _version(p2)
    assert p1.read_bytes() == p2.read_bytes()
    r = read_sru(p1)
    lc, ld = r.level_log2_tables()
    assert np.array_equal(lc, ld)
    assert r.bake_level_log2.tolist() == [2, 1]
    # 0.4.1 布局只有一张表：BAKE ver 是 2
    raw = p1.read_bytes()
    assert raw[0:4] == b"SRU\x00"


def test_legacy_asset_reads_two_equal_tables(tmp_path):
    a = _asset([3, 0], None)
    p = tmp_path / "legacy.sru"
    write_sru(p, a)
    r = read_sru(p)
    lc, ld = r.level_log2_tables()
    assert np.array_equal(lc, ld)
    assert not r.has_split_levels()


def test_render_dense_maps_use_their_own_tables():
    # 片 0：颜色 4、位移 1；片 1：颜色 1、位移 4
    a = _asset([2, 0], [0, 2])
    dm, cm, am = dense_maps(a, stride=8)
    assert dm.shape == (2, 8, 8) and cm.shape == (2, 8, 8)
    # 位移用位移表：片 0 是常数（1×1 的 0），片 1 是 4×4 的 arange(16)
    assert np.all(dm[0] == 0)
    assert dm[1].max() == 15
    # 颜色用颜色表：片 0 是 4×4 的 1024*k，片 1 是常数
    assert cm[0].max() == 15 * 1024
    assert np.all(cm[1] == 0)
    lc, ld = patch_levels(a)
    assert lc.tolist() == [4, 1] and ld.tolist() == [1, 4]


def test_bake_result_bytes_and_dense_split():
    n = 8
    res = bk.BakeResult(
        levels=np.array([n, n]), disp_levels=np.array([2, n]),
        disp=[np.zeros((2, 2), np.uint8), np.zeros((n, n), np.uint8)],
        color=[np.zeros((n, n), np.uint16)] * 2,
        alpha=[np.full((n, n), 255, np.uint8)] * 2,
        step_q16=np.array([1, 1], np.int32), max_disp_mm=np.zeros(2, np.float32),
        disp_const=np.array([False, True]), color_const=np.array([False, False]),
        alpha_const=np.array([False, False]))
    # 片 0：位移 2²、颜色 2·8²、alpha 8²；片 1：位移 1 B、颜色 + alpha 同片 0
    assert res.bytes_by_patch().tolist() == [4 + 128 + 64, 1 + 128 + 64]
    dm, cm, am = res.dense(bk.N_MAX)
    assert dm.shape == (2, bk.N_MAX, bk.N_MAX)


def test_disp_criterion_percentile_ignores_single_spike():
    """M2.58：位移判据是分位数 + 最大值宽限，不是「最大纹素」。

    - 平坦场带 1 个 0.05 mm 的离群纹素（1/256 < 5%）：95 分位判据照样降到 1 级，
      纯 max 判据（quantile=100）留在 16；
    - 同一个场里 1 个 0.5 mm 的尖刺：95 分位满足、RMS 放得下时，`max_factor`
      仍把它挡住（4× 阈值 = 0.08 mm < 0.5 mm）；放开 max_factor 才降。
    """
    rng = np.random.default_rng(0)
    base = 0.005 * np.sin(np.linspace(0, 3, 16))[None, :] * np.ones((16, 1))
    kw = dict(max_err_mm=0.02)
    small = base.copy()
    small[3, 3] = 0.05
    assert disp_content_level(small, rms_err_mm=1.0, quantile=95, **kw) == 1
    assert disp_content_level(small, rms_err_mm=1.0, quantile=100, **kw) == 16
    spike = base.copy()
    spike[3, 3] = 0.5
    assert disp_content_level(spike, rms_err_mm=1.0, max_factor=4.0, quantile=95, **kw) == 16
    assert disp_content_level(spike, rms_err_mm=1.0, max_factor=100.0, quantile=95, **kw) == 1
    # 真实默认 RMS（0.006 mm）下尖刺也让整片留在 16
    assert disp_content_level(spike, rms_err_mm=0.006, quantile=95, **kw) == 16

    flat = rng.normal(0.0, 1e-5, (16, 16))
    assert disp_content_level(flat, 0.02, 0.006) < 16


def test_disp_criterion_monotone_in_threshold():
    t = np.linspace(0, 1, 16)
    d = 0.05 * (np.sin(3 * np.pi * t)[None, :] * np.cos(2 * np.pi * t)[:, None])
    lo = disp_content_level(d, 0.002, 0.001)
    hi = disp_content_level(d, 0.050, 0.020)
    assert hi <= lo
