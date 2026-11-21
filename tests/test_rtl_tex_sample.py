"""贴图采样单元（`sru_tex_sample`）的测试。

两部分：

1. 纯 Python（numpy 整批）：`tex_disp / tex_alpha / tex_color` 的用例登记；小规模
   导出把输入流里的装载字重建成贴图块，再逐条对 `sru.core.texfetch` 的金模型；
   字的内容与 `sru.asset.ddrimage.build_image / read_tile` 的排块往返一致；
   四个抽头的字号奇偶性质（所有等级、所有帧内下标组合穷举）。不启动仿真。
2. 需要 Questa（没有设置 `SRU_RTL_SIM=all`、没有仿真器或仿真器正忙就跳过）：
   三个用例各用小片数跑一遍，返回 0。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from tools import rtl_sim
from tools.rtl import questa as Q
from tools.rtl.cases import CASES
from tools.rtl.cases_tex_sample import (
    SAMPLES_PER_TILE,
    TILE_LEVELS,
    WORD_BYTES,
    _boundary_values,
    tile_bytes,
    tile_words,
)

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()
RTL_SIM_LEVEL = os.environ.get("SRU_RTL_SIM", "")

KINDS = (("tex_disp", 0), ("tex_alpha", 1), ("tex_color", 2))
ADDR_FN = {0: "disp_addr", 1: "alpha_addr", 2: "color_addr"}
KIND_NAME = {0: "disp", 1: "alpha", 2: "color"}


# --------------------------------------------------------------------------- 纯 Python

def _decode_tiles(cols, kind: int):
    """按装载字把输入流重建成贴图块：[(lvl, tile, 采样数据的 slice), ...]。"""
    n = int(cols["ld"].size)
    tpw = 32 if kind == 2 else 64
    pos = 0
    out = []
    while pos < n:
        assert int(cols["ld"][pos]) == 1, f"第 {pos} 条不是装载记录"
        lvl = int(cols["lvl"][pos])
        L = 1 << lvl
        n_tex = L * L
        n_word = (n_tex + tpw - 1) // tpw
        assert np.array_equal(cols["word"][pos:pos + n_word], np.arange(n_word))
        raw = b"".join(int(cols["wdata"][pos + w]).to_bytes(WORD_BYTES, "little")
                       for w in range(n_word))
        if kind == 2:
            tile = np.frombuffer(raw[:2 * n_tex], dtype="<u2").reshape(L, L)
            tile = tile.astype(np.int64)
        else:
            tile = np.frombuffer(raw[:n_tex], dtype=np.uint8).reshape(L, L)
            tile = tile.astype(np.int64)
        s = pos + n_word
        e = s
        while e < n and int(cols["ld"][e]) == 0:
            e += 1
        out.append((lvl, tile, slice(s, e)))
        pos = e
    return out


def _ref(kind: int, tile, L: int, u, v):
    """逐条独立调金模型；颜色打包成 {r5,g6,b5}。"""
    from sru.core import texfetch

    if kind == 0:
        return np.asarray(texfetch.disp_sample(tile, L, u, v), dtype=np.int64)
    if kind == 1:
        return np.asarray(texfetch.alpha_sample(tile, L, u, v), dtype=np.int64)
    # KIND 2：只有低 8 位是 u8 / v8。
    r5, g6, b5 = texfetch.color_sample_565(tile, L, u & 0xff, v & 0xff)
    return ((np.asarray(r5, dtype=np.int64) << 11)
            | (np.asarray(g6, dtype=np.int64) << 5)
            | np.asarray(b5, dtype=np.int64))


def test_tex_case_registration():
    for name, _kind in KINDS:
        assert name in CASES
        case = CASES[name]
        assert case.top == f"tb_{name}"
        assert case.default_n == 14
        for src in case.sources:
            assert (REPO / src).is_file(), f"{name} 缺少源文件 {src}"


@pytest.mark.parametrize("name,kind", KINDS)
def test_tex_export_matches_texfetch(name, kind):
    """小规模导出：重建每片贴图块，输入流里的采样与期望输出都等于 texfetch。"""
    ins, exps = CASES[name].export({"n": 2, "seed": 5})
    assert [s.arg for s in ins] == ["in"]
    assert [s.arg for s in exps] == ["out"]
    cols = ins[0].columns
    exp = exps[0].columns
    assert exps[0].mode == "ordered"
    assert [f.name for f in exps[0].fields] == ["user", "data"]

    tiles = _decode_tiles(cols, kind)
    levels = [lvl for lvl, _t, _s in tiles]
    assert levels == [0, 1]
    n_samples = int((cols["ld"] == 0).sum())
    n_words = int((cols["ld"] == 1).sum())
    tpw = 32 if kind == 2 else 64
    expect_words = sum(((1 << lvl) ** 2 + tpw - 1) // tpw for lvl in (0, 1))
    assert n_words == expect_words == 2
    assert n_samples == 2 * SAMPLES_PER_TILE
    assert exp["data"].size == n_samples

    done = 0
    for lvl, tile, sl in tiles:
        L = 1 << lvl
        u = cols["u"][sl]
        v = cols["v"][sl]
        if kind == 2:
            # 高 8 位确实是随机的非零值：这条用例验证硬件忽略它。
            assert np.any((u >> 8) != 0) and np.any((v >> 8) != 0)
        ref = _ref(kind, tile, L, u, v)
        assert np.array_equal(exp["data"][done:done + ref.size], ref)
        assert np.array_equal(cols["user"][sl], np.arange(done, done + ref.size))
        assert np.array_equal(exp["user"][done:done + ref.size], cols["user"][sl])
        done += ref.size
    assert done == n_samples


class _FakeAsset:
    """给 ddrimage.build_image 用的小资产：七个等级各一片、非常数块。"""

    def __init__(self, seed: int = 3):
        rng = np.random.default_rng(seed)
        levels = np.arange(TILE_LEVELS, dtype=np.uint8)
        self.num_patches = TILE_LEVELS
        self.bake_level_log2 = levels.copy()
        self.bake_disp_level_log2 = levels.copy()
        self.bake_flags = np.zeros(TILE_LEVELS, dtype=np.uint8)
        self.bake_disp_step_q16 = np.zeros(TILE_LEVELS, dtype=np.int32)
        self.bake_disp = []
        self.bake_color = []
        self.bake_alpha = []
        for lvl in range(TILE_LEVELS):
            L = 1 << lvl
            self.bake_disp.append(rng.integers(0, 256, (L, L), dtype=np.uint8))
            self.bake_color.append(rng.integers(0, 1 << 16, (L, L), dtype=np.uint16))
            self.bake_alpha.append(rng.integers(0, 256, (L, L), dtype=np.uint8))
        self.bake_color_mode = 1

    def level_log2_tables(self):
        return self.bake_level_log2, self.bake_disp_level_log2


def test_tex_words_match_ddrimage():
    """字的字节序与 ddrimage 排块一致：build_image 的块字节 == tile_words，且 read_tile 往返。"""
    from sru.asset import ddrimage

    asset = _FakeAsset()
    image, meta = ddrimage.build_image(asset)
    for p in range(asset.num_patches):
        lvl = int(asset.bake_disp_level_log2[p])
        L = 1 << lvl
        for kind, key in ((0, "disp"), (1, "alpha"), (2, "color")):
            tile, got_L = ddrimage.read_tile(image, meta, p, key)
            assert got_L == L
            ref = np.asarray(getattr(asset, "bake_" + key)[p])
            assert np.array_equal(tile, ref)
            words = tile_words(ref, kind)
            nbytes = len(tile_bytes(ref, kind))
            off = int(meta[key + "_off"][p])
            block = image[off:off + len(words) * WORD_BYTES]
            expect = b"".join(w.to_bytes(WORD_BYTES, "little") for w in words)
            assert block == expect, (p, key)
            # 不足一字的尾巴补 0（build_image 的映像本来就是 0 填充）。
            assert block[nbytes:] == b"\x00" * (len(block) - nbytes)


@pytest.mark.parametrize("kind", (0, 1, 2))
def test_tex_boundary_values_cover_grid(kind):
    """边界值表覆盖每个稠密下标（0..63），并含 0 与最大值。"""
    vals = _boundary_values(kind)
    assert int(vals.min()) == 0
    assert int(vals.max()) == (255 if kind == 2 else 65535)
    assert np.all(np.diff(vals) > 0)
    if kind == 0:
        dense0 = (vals * 63) >> 16
    elif kind == 1:
        dense0 = (vals >> 8) >> 2
    else:
        dense0 = vals >> 2
    dense1 = np.minimum(dense0 + 1, 63)
    assert set(range(64)) <= set(int(x) for x in dense0) | set(int(x) for x in dense1)


@pytest.mark.parametrize("kind", (0, 1, 2))
def test_tex_word_parity_and_ports(kind):
    """穷举：所有等级、所有帧内下标组合，每个奇偶最多 2 个不同的字（两个读口够用）。"""
    sh = 5 if kind == 2 else 6
    for lvl in range(TILE_LEVELS):
        L = 1 << lvl
        for iv0 in range(L):
            for iu0 in range(L):
                iv1 = min(iv0 + 1, L - 1)
                iu1 = min(iu0 + 1, L - 1)
                idxs = (iv0 * L + iu0, iv0 * L + iu1,
                        iv1 * L + iu0, iv1 * L + iu1)
                words = [i >> sh for i in idxs]
                ev = {w for w in words if w % 2 == 0}
                od = {w for w in words if w % 2 == 1}
                assert len(ev) <= 2, (kind, lvl, iv0, iu0, words)
                assert len(od) <= 2, (kind, lvl, iv0, iu0, words)
                # 硬件的选口：口 0 = 该体第一个抽头的字，口 1 = 第一个不同的字。
                for bank in (0, 1):
                    taps = [w for w in words if w % 2 == bank]
                    if not taps:
                        continue
                    p0 = taps[0]
                    p1 = next((w for w in taps if w != p0), p0)
                    assert all(w == p0 or w == p1 for w in taps)


def test_tex_sampling_mix_is_half_boundary():
    """每片采样里边界坐标确实占一半（u 或 v 至少一个在边界值表里）。"""
    ins, _exps = CASES["tex_disp"].export({"n": 2, "seed": 9})
    cols = ins[0].columns
    vals = _boundary_values(0)
    for _lvl, _tile, sl in _decode_tiles(cols, 0):
        u = cols["u"][sl]
        v = cols["v"][sl]
        on_u = np.isin(u, vals)
        on_v = np.isin(v, vals)
        assert int(on_u.sum()) >= SAMPLES_PER_TILE // 3
        assert int(on_v.sum()) >= SAMPLES_PER_TILE // 3
        assert int((on_u | on_v).sum()) >= SAMPLES_PER_TILE // 2


# --------------------------------------------------------------------------- 需要 Questa

def _require_questa() -> None:
    if RTL_SIM_LEVEL != "all":
        pytest.skip("RTL 全量仿真：设置 SRU_RTL_SIM=all")
    if QUESTA is None:
        pytest.skip("没有 Questa")
    try:
        with Q.questa_session(wait_s=0):
            pass
    except Q.QuestaBusy:
        pytest.skip("Questa 正忙")


@pytest.mark.parametrize("name,kind", KINDS)
def test_tex_sim_small(name, kind):
    _require_questa()
    rc = rtl_sim.run_case(name, n=3, seed=1, bp=50, wait_s=0)
    assert rc == 0
