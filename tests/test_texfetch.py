"""按等级存储的贴图块采样（`sru.core.texfetch`）与 DDR 映像（`sru.asset.ddrimage`）。

三处采样各用 64 个等级 × 3200 个采样（合计 204 800 个）与金模型逐位对照：
- `disp_sample` 对 `fill._sample_attr_q16`；
- `alpha_sample` 对 `fill._sample_alpha_frag`；
- `color_sample_565` 对 `golden.sample_patch_map_565`。

除随机值外还喂 0、65535、各级下标换算的边界与边界两侧（u8 / v8 的 0 与 255）。
贴图块用随机字节 / 随机 RGB565，稠密图按 `sru.asset.textures.dense_maps` 的
`(arange(64) * L) // 64` 最近邻展开，所以对照的就是金模型实际吃的形态。

依赖资产的那一条只在 `tmp/m41_shade.sru` 存在时跑，取前 200 片核对映像读回值。
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from sru.asset import ddrimage
from sru.core import fill, golden, texfetch

LEVELS = (1, 2, 4, 8, 16, 32, 64)
PER_LEVEL = 30000                    # 7 个等级 × 30000 = 210 000 个采样
DENSE = 64

REPO = Path(__file__).resolve().parents[1]
ASSET_M41 = REPO / "tmp" / "m41_shade.sru"


# ------------------------------------------------------------------ 工具

def expand(tile, L: int) -> np.ndarray:
    """把 L×L 贴图块最近邻展开成 64×64（照 `dense_maps` 的 `li` 写法）。"""
    li = (np.arange(DENSE, dtype=np.int64) * int(L)) // DENSE
    return np.asarray(tile)[li][:, li]


def edges_q16() -> np.ndarray:
    """Q16 的边界值：每个稠密下标换算档 `k*65536/63` 的两侧，加 0 与 65535。"""
    k = np.arange(DENSE, dtype=np.int64)
    base = (k * (1 << 16) + (DENSE - 2)) // (DENSE - 1)
    vals = np.concatenate([base - 1, base, base + 1,
                           np.array([0, 1, 65534, 65535])])
    return np.clip(np.unique(vals), 0, 65535)


def edges_q8() -> np.ndarray:
    """8 位参数的边界值：`4k` 是下标档（`p = t*64`、`i = p >> 8`）的两侧，加 0/255。"""
    k = np.arange(DENSE, dtype=np.int64)
    base = k * 4
    vals = np.concatenate([base - 1, base, base + 1,
                           np.array([0, 1, 254, 255])])
    return np.clip(np.unique(vals), 0, 255)


def batch(rng, n: int, hi: int, edges: np.ndarray) -> np.ndarray:
    """n 个 0..hi-1 的随机值，前若干项换成边界值。"""
    x = rng.integers(0, hi, n, dtype=np.int64)
    x[:edges.size] = edges
    return x


# ------------------------------------------------------------------ 三处采样

def test_disp_sample_matches_golden():
    rng = np.random.default_rng(20261120)
    edges = edges_q16()
    total = 0
    for L in LEVELS:
        tile = rng.integers(0, 256, (L, L), dtype=np.uint8)
        dense = expand(tile, L).astype(np.int64)[None]
        u = batch(rng, PER_LEVEL, 1 << 16, edges)
        v = batch(rng, PER_LEVEL, 1 << 16, edges)
        got = texfetch.disp_sample(tile, L, u, v)
        ref = fill._sample_attr_q16(dense, np.zeros(PER_LEVEL, dtype=np.int64), u, v)
        assert np.array_equal(got, ref), f"位移采样不一致：L={L}"
        assert got.dtype == np.int64
        total += PER_LEVEL
    assert total >= 200_000


def test_alpha_sample_matches_golden():
    rng = np.random.default_rng(20261121)
    edges = edges_q16()
    total = 0
    for L in LEVELS:
        tile = rng.integers(0, 256, (L, L), dtype=np.uint8)
        dense = expand(tile, L).astype(np.int64)[None]
        u = batch(rng, PER_LEVEL, 1 << 16, edges)
        v = batch(rng, PER_LEVEL, 1 << 16, edges)
        got = texfetch.alpha_sample(tile, L, u, v)
        ref = fill._sample_alpha_frag(dense, 0, u, v, np)
        assert np.array_equal(got, ref), f"alpha 采样不一致：L={L}"
        assert got.dtype == np.int64
        total += PER_LEVEL
    assert total >= 200_000


def test_color_sample_matches_golden():
    rng = np.random.default_rng(20261122)
    edges = edges_q8()
    total = 0
    for L in LEVELS:
        tile = rng.integers(0, 1 << 16, (L, L), dtype=np.uint16)
        dense = expand(tile, L).astype(np.int64)[None]
        u8 = batch(rng, PER_LEVEL, 256, edges)
        v8 = batch(rng, PER_LEVEL, 256, edges)
        got = texfetch.color_sample_565(tile, L, u8, v8)
        ref = golden.sample_patch_map_565(dense, 0, u8, v8)
        for ch, (a, b) in enumerate(zip(got, ref)):
            assert np.array_equal(a, b), f"颜色采样不一致：L={L} 通道 {ch}"
            assert a.dtype == np.int64
        total += PER_LEVEL
    assert total >= 200_000


def test_addr_indices_stay_inside_the_tile():
    """地址级只给出 L×L 内的下标与 16/8 位权重（硬件不会读到块外）。"""
    rng = np.random.default_rng(7)
    for L in LEVELS:
        for fn, hi, wmax in ((texfetch.disp_addr, 1 << 16, 65535),
                             (texfetch.alpha_addr, 1 << 16, 255),
                             (texfetch.color_addr, 256, 255)):
            a, b = rng.integers(0, hi, 512), rng.integers(0, hi, 512)
            w = fn(L, a, b)
            for key in ("iu0", "iu1", "iv0", "iv1"):
                assert w[key].min() >= 0 and w[key].max() < L, (L, key)
            for key in ("fu", "fv"):
                assert w[key].min() >= 0 and w[key].max() <= wmax, (L, key)
        # 块内线性下标 = iv*L + iu，行优先
        w = texfetch.disp_addr(L, 128, 256)
        i00, i10, i01, i11 = texfetch.texel_index(L, w)
        assert np.all(i00 == w["iv0"] * L + w["iu0"])
        assert np.all(i11 == w["iv1"] * L + w["iu1"])


def test_constant_tile_is_exact():
    """L = 1 的常数片：四个抽头同值，混合必须原样还原（不发散、不偏移）。"""
    for val in (0, 1, 127, 128, 254, 255):
        tile = np.full((1, 1), val, dtype=np.uint8)
        u = np.array([0, 1, 32768, 65534, 65535], dtype=np.int64)
        assert np.array_equal(texfetch.disp_sample(tile, 1, u, u), np.full(5, val))
        assert np.array_equal(texfetch.alpha_sample(tile, 1, u, u), np.full(5, val))
        r, g, b = texfetch.color_sample_565(
            np.full((1, 1), (val << 8) | val, dtype=np.uint16), 1,
            np.array([0, 255], dtype=np.int64), np.array([0, 255], dtype=np.int64))
        packed = (val << 8) | val
        assert np.all(r == ((packed >> 11) & 31))
        assert np.all(g == ((packed >> 5) & 63))
        assert np.all(b == (packed & 31))


# ------------------------------------------------------------------ 假资产

class FakeAsset:
    """手工构造的小资产：几片、不同等级、8 种标志组合里挑代表。"""

    def __init__(self):
        # (等级 log2 位移, 等级 log2 颜色, 标志)
        spec = [(3, 2, 0), (0, 0, 1), (2, 4, 2), (1, 3, 4),
                (0, 0, 7), (1, 1, 3)]
        rng = np.random.default_rng(99)
        self.num_patches = len(spec)
        self.bake_level_log2 = np.array([c for _d, c, _f in spec], dtype=np.uint8)
        self.bake_disp_level_log2 = np.array([d for d, _c, _f in spec], dtype=np.uint8)
        self.bake_flags = np.array([f for _d, _c, f in spec], dtype=np.uint8)
        self.bake_disp_step_q16 = np.array([1000 + 7 * i for i in range(len(spec))],
                                           dtype=np.int32)
        self.bake_disp, self.bake_color, self.bake_alpha = [], [], []
        for d, c, f in spec:
            Ld, Lc = 1 << d, 1 << c
            dv = int(rng.integers(0, 256))
            cv = int(rng.integers(0, 1 << 16))
            self.bake_disp.append(
                (np.full(Ld * Ld, dv, np.uint8) if (f & 1) else
                 rng.integers(0, 256, Ld * Ld, dtype=np.uint8)).reshape(Ld, Ld))
            self.bake_color.append(
                (np.full(Lc * Lc, cv, np.uint16) if (f & 2) else
                 rng.integers(0, 1 << 16, Lc * Lc, dtype=np.uint16)).reshape(Lc, Lc))
            self.bake_alpha.append(
                (np.full(Lc * Lc, 255, np.uint8) if (f & 4) else
                 rng.integers(0, 256, Lc * Lc, dtype=np.uint8)).reshape(Lc, Lc))
        self.bake_color_mode = 1

    def level_log2_tables(self):
        return self.bake_level_log2, self.bake_disp_level_log2


def reference_tile(asset, p: int, kind: str):
    """一块的应有内容：常数片按 1×1 + L = 1，其余按烘焙值。"""
    f = int(asset.bake_flags[p])
    bit = {"disp": 1, "color": 2, "alpha": 4}[kind]
    ref = np.asarray(getattr(asset, "bake_" + kind)[p])
    if f & bit:
        return np.full((1, 1), ref[0, 0], ref.dtype), 1
    return ref, ref.shape[0]


# ------------------------------------------------------------------ 映像往返

def test_build_image_roundtrip():
    asset = FakeAsset()
    P = asset.num_patches
    base = 0x234
    image, meta = ddrimage.build_image(asset, base=base)

    assert isinstance(image, bytes)
    assert len(image) % ddrimage.WORD_BYTES == 0
    assert meta["words"] == len(image) // ddrimage.WORD_BYTES
    assert meta["words"] <= 1 << ddrimage.ADDR_BITS
    assert base + meta["words"] <= 1 << ddrimage.ADDR_BITS

    # 目录：4 条一字，P 条的字节数向上取整
    assert meta["dir_words"] == -(-P * ddrimage.REC_BYTES // ddrimage.WORD_BYTES)
    for p in range(P):
        dw, cw, aw, lvb, f, dv, res = struct.unpack_from(
            "<IIIBBBB", image, p * ddrimage.REC_BYTES)
        assert f == int(asset.bake_flags[p])
        assert lvb & 0xF == int(asset.bake_disp_level_log2[p])
        assert lvb >> 4 == int(asset.bake_level_log2[p])
        assert res == 0
        if f & 1:
            assert dw == dv == int(asset.bake_disp[p][0, 0])
        if f & 2:
            assert cw == int(asset.bake_color[p][0, 0])
        if f & 4:
            assert aw == 0

    # 数据块：字对齐、互不重叠、按面片号顺序
    spans = []
    for kind in ("disp", "color", "alpha"):
        off = meta[kind + "_off"]
        ln = meta[kind + "_len"]
        for p in range(P):
            if off[p] < 0:
                continue
            assert off[p] % ddrimage.WORD_BYTES == 0
            assert off[p] >= meta["data_word0"] * ddrimage.WORD_BYTES
            assert off[p] + ln[p] <= len(image)
            spans.append((int(off[p]), int(off[p] + ln[p]), kind, p))
    spans.sort()
    for (a0, a1, _k0, _p0), (b0, b1, _k1, _p1) in zip(spans, spans[1:]):
        assert a1 <= b0, "数据块重叠"

    # 每片三块读回与烘焙值相同
    for p in range(P):
        for kind in ("disp", "color", "alpha"):
            tile, L = ddrimage.read_tile(image, meta, p, kind)
            ref, Lr = reference_tile(asset, p, kind)
            assert L == Lr, (p, kind)
            assert np.array_equal(tile, ref), (p, kind)
        assert ddrimage.read_step_q16(image, meta, p) == int(
            asset.bake_disp_step_q16[p])

    # 报表里的字数与字节数自洽
    rep = ddrimage.image_report(meta)
    assert rep["total_words"] == meta["words"]
    assert rep["total_bytes"] == len(image)
    assert (rep["dir_words"] + rep["step_words"] + rep["disp_words"]
            + rep["color_words"] + rep["alpha_words"]) == rep["total_words"]
    assert rep["align_pad_bytes"] >= 0


def test_image_tiles_sample_like_the_asset():
    """从映像读回的块展开后，三次采样与资产原始烘焙值展开的稠密图逐位相同。"""
    asset = FakeAsset()
    image, meta = ddrimage.build_image(asset)
    rng = np.random.default_rng(5)
    n = 2000
    for p in range(asset.num_patches):
        Ld = 1 << int(asset.bake_disp_level_log2[p])
        Lc = 1 << int(asset.bake_level_log2[p])
        u = rng.integers(0, 1 << 16, n)
        v = rng.integers(0, 1 << 16, n)
        u8 = rng.integers(0, 256, n)
        v8 = rng.integers(0, 256, n)
        td, Ld_img = ddrimage.read_tile(image, meta, p, "disp")
        tc, Lc_img = ddrimage.read_tile(image, meta, p, "color")
        ta, La_img = ddrimage.read_tile(image, meta, p, "alpha")
        dense_d = expand(asset.bake_disp[p], Ld).astype(np.int64)[None]
        dense_c = expand(asset.bake_color[p], Lc).astype(np.int64)[None]
        dense_a = expand(asset.bake_alpha[p], Lc).astype(np.int64)[None]
        assert np.array_equal(texfetch.disp_sample(td, Ld_img, u, v),
                              fill._sample_attr_q16(dense_d, np.zeros(n, np.int64), u, v))
        assert np.array_equal(texfetch.alpha_sample(ta, La_img, u, v),
                              fill._sample_alpha_frag(dense_a, 0, u, v, np))
        for a, b in zip(texfetch.color_sample_565(tc, Lc_img, u8, v8),
                        golden.sample_patch_map_565(dense_c, 0, u8, v8)):
            assert np.array_equal(a, b)


def test_frame_read_trace_consistency():
    """命令序列自洽：每条 1..64 字、字数字节自洽、下界不超过整块。"""
    asset = FakeAsset()
    image, meta = ddrimage.build_image(asset)
    patches = [0, 2, 4, 5]
    rng = np.random.default_rng(11)
    n = 300
    samples = {
        "disp": (np.repeat(np.array(patches), n),
                 rng.integers(0, 1 << 16, n * len(patches)),
                 rng.integers(0, 1 << 16, n * len(patches))),
        "alpha": (np.repeat(np.array(patches), n),
                  rng.integers(0, 1 << 16, n * len(patches)),
                  rng.integers(0, 1 << 16, n * len(patches))),
        "color": (np.repeat(np.array(patches), n),
                  rng.integers(0, 256, n * len(patches)),
                  rng.integers(0, 256, n * len(patches))),
    }
    tr = ddrimage.frame_read_trace(meta, patches, samples)
    assert tr["commands"] == int(tr["cmd_len"].size)
    assert tr["cmd_len"].min() >= 1 and tr["cmd_len"].max() <= ddrimage.CMD_MAX_WORDS
    assert tr["words"] == int(tr["cmd_len"].sum())
    assert tr["bytes"] == tr["words"] * ddrimage.WORD_BYTES
    assert tr["commands"] == sum(tr["burst_hist"].values())
    assert sum(v["words"] for v in tr["per_kind"].values()) == tr["words"]
    # 地址都在映像里（相对 base 0）
    assert tr["cmd_addr"].min() >= 0
    assert int((tr["cmd_addr"] + tr["cmd_len"]).max()) <= meta["words"]
    # 常数块不读数据区：只出现位移/颜色/alpha 里非常数的那几种
    assert tr["per_kind"]["alpha"]["words"] > 0
    # 实际碰到的字不超过整块读的字
    assert 0 < tr["touch"]["words"] <= tr["touch"]["whole_block_words"]
    assert tr["mb_per_s"] > 0 and tr["pct_of_ddr"] > 0
    assert tr["buffer_bytes_level6"] == {"disp": 4096, "color": 8192, "alpha": 4096}


# ------------------------------------------------------------------ 真资产

@pytest.mark.skipif(not ASSET_M41.exists(), reason="tmp/m41_shade.sru 不在")
def test_asset_image_roundtrip():
    from sru.asset.format import read_sru

    asset = read_sru(ASSET_M41)
    image, meta = ddrimage.build_image(asset)
    P = min(200, int(asset.num_patches))
    for p in range(P):
        for kind in ("disp", "color", "alpha"):
            tile, L = ddrimage.read_tile(image, meta, p, kind)
            ref, Lr = reference_tile(asset, p, kind)
            assert L == Lr, (p, kind)
            assert np.array_equal(tile, ref), (p, kind)
        assert ddrimage.read_step_q16(image, meta, p) == int(
            asset.bake_disp_step_q16[p])
    # 颜色块存的就是 format.py 解出来的 RGB565（不是 BC1 字节）
    assert int(meta["color_len"].max()) >= 2
