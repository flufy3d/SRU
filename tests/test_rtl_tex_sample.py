"""贴图采样单元（`sru_tex_sample`）的测试。

两部分：

1. 纯 Python（numpy 整批）：`tex_disp / tex_alpha / tex_color` 的用例登记；小规模
   导出把输入流里的装载记录重建成贴图块，再逐条对 `sru.core.texfetch` 的金模型；
   地址的「四个抽头两两不同体」性质（对全部等级、边界值与随机坐标）。不启动仿真。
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
    _boundary_values,
)

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()
RTL_SIM_LEVEL = os.environ.get("SRU_RTL_SIM", "")

KINDS = (("tex_disp", 0), ("tex_alpha", 1), ("tex_color", 2))
ADDR_FN = {0: "disp_addr", 1: "alpha_addr", 2: "color_addr"}


# --------------------------------------------------------------------------- 纯 Python

def _decode_tiles(cols):
    """按装载记录把输入流重建成贴图块：[(lvl, tile, 采样数据的 slice), ...]。"""
    n = int(cols["ld"].size)
    pos = 0
    out = []
    while pos < n:
        assert int(cols["ld"][pos]) == 1, f"第 {pos} 条不是装载记录"
        lvl = int(cols["lvl"][pos])
        L = 1 << lvl
        n_tex = L * L
        assert np.array_equal(cols["idx"][pos:pos + n_tex], np.arange(n_tex))
        tile = cols["texel"][pos:pos + n_tex].astype(np.int64).reshape(L, L)
        s = pos + n_tex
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

    tiles = _decode_tiles(cols)
    levels = [lvl for lvl, _t, _s in tiles]
    assert levels == [0, 1]
    n_samples = int((cols["ld"] == 0).sum())
    n_loads = int((cols["ld"] == 1).sum())
    assert n_samples == 2 * SAMPLES_PER_TILE
    assert n_loads == 1 + 4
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
def test_tex_address_and_bank_property(kind):
    """地址性质：四个抽头的块内下标只差 0 或 1，体号相同当且仅当是同一个纹素。"""
    from sru.core import texfetch

    fn = getattr(texfetch, ADDR_FN[kind])
    vals = _boundary_values(kind)
    hi = 256 if kind == 2 else 65536
    rng = np.random.default_rng(0)
    for lvl in range(TILE_LEVELS):
        L = 1 << lvl
        u = np.concatenate([vals, vals[::-1], vals, rng.integers(0, hi, 512)])
        v = np.concatenate([vals, vals, vals[::-1], rng.integers(0, hi, 512)])
        w = fn(L, u, v)
        iu0 = np.asarray(w["iu0"], np.int64)
        iu1 = np.asarray(w["iu1"], np.int64)
        iv0 = np.asarray(w["iv0"], np.int64)
        iv1 = np.asarray(w["iv1"], np.int64)
        # 块内下标 = 稠密下标 >> (6 - lvl)，差只能是 0 或 1。
        assert np.all(iu0 < L) and np.all(iu1 < L)
        assert np.all(iv0 < L) and np.all(iv1 < L)
        d_iu = iu1 - iu0
        d_iv = iv1 - iv0
        assert np.all((d_iu == 0) | (d_iu == 1))
        assert np.all((d_iv == 0) | (d_iv == 1))
        # 体号 = (iv&1, iu&1)。两个抽头的体号相同当且仅当它们是同一个纹素。
        taps = ((iv0, iu0), (iv0, iu1), (iv1, iu0), (iv1, iu1))
        banks = [((iv & 1) * 2 + (iu & 1)) for iv, iu in taps]
        for a in range(4):
            for b in range(a + 1, 4):
                same_tap = (taps[a][0] == taps[b][0]) & (taps[a][1] == taps[b][1])
                same_bank = banks[a] == banks[b]
                assert np.array_equal(same_tap, same_bank)


def test_tex_sampling_mix_is_half_boundary():
    """每片采样里边界坐标确实占一半（u 或 v 至少一个在边界值表里）。"""
    ins, _exps = CASES["tex_disp"].export({"n": 2, "seed": 9})
    cols = ins[0].columns
    vals = _boundary_values(0)
    for _lvl, _tile, sl in _decode_tiles(cols):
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
