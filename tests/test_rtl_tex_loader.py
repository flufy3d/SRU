"""贴图装载单元（`sru_tex_loader`）的测试。

两部分：

1. 纯 Python（< 2 秒）：`sru.asset.ddrimage.LoaderModel` 对假资产的每一片，
   信息记录的等级 / 标志 / 步长与 `asset.bake_*`、`read_step_q16` 一致；把装载
   记录的字拼回贴图块，与 `read_tile` 逐位相同（常数块按等级 0 取第一个纹素）；
   目录 / 步长缓存命中时不发命令；等级 6 的颜色块分两条 64 字的命令。
   另检查用例登记与导出的三路期望流自洽。
2. 需要 Questa（没有设置 `SRU_RTL_SIM=all`、没有仿真器或仿真器正忙就跳过）：
   `tex_loader_synth` 用小请求数跑一遍，返回 0。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from sru.asset import ddrimage
from tools import rtl_sim
from tools.rtl import questa as Q
from tools.rtl.cases import CASES
from tools.rtl.cases_tex_loader import SYNTH_BASE, synth_events, synth_image

REPO = Path(__file__).resolve().parents[1]
ASSET = REPO / "tmp" / "m41_shade.sru"
QUESTA = Q.find_questa()
RTL_SIM_LEVEL = os.environ.get("SRU_RTL_SIM", "")

KIND_OF = {"disp": 0, "alpha": 1, "color": 2}


# --------------------------------------------------------------------------- 纯 Python

@pytest.fixture(scope="module")
def synth():
    return synth_image()


def test_synth_case_registration():
    for name, default_n in (("tex_loader_synth", 400), ("tex_loader_asset", 300)):
        assert name in CASES
        assert CASES[name].top == "tb_tex_loader"
        assert CASES[name].default_n == default_n
        assert CASES[name].export is not None
        for src in CASES[name].sources:
            assert (REPO / src).is_file(), f"{name} 缺少源文件 {src}"


def test_synth_asset_covers_levels_and_flags(synth):
    """假资产确实覆盖位移 / 颜色等级 0..6 与 8 种常数标志组合，base 非零。"""
    asset, image, meta = synth
    assert asset.num_patches == 64
    assert set(int(v) for v in asset.bake_disp_level_log2) == set(range(7))
    assert set(int(v) for v in asset.bake_level_log2) == set(range(7))
    assert set(int(v) for v in asset.bake_flags) == set(range(8))
    assert int(meta["base"]) == SYNTH_BASE != 0
    assert len(image) == int(meta["words"]) * ddrimage.WORD_BYTES
    assert meta["dir_words"] > 0 and meta["step_words"] > 0


def test_loader_info_matches_asset(synth):
    """每一片：信息记录的等级 / 标志 / 步长与资产、read_step_q16 一致。"""
    asset, image, meta = synth
    model = ddrimage.LoaderModel(image, meta)
    for p in range(asset.num_patches):
        out = model.load(p, True, True, True)
        info = out["info"]
        flags = int(asset.bake_flags[p])
        assert info["patch"] == p
        assert info["flags"] == flags
        assert info["disp_lvl"] == (0 if flags & ddrimage.FLAG_DISP_CONST
                                    else int(asset.bake_disp_level_log2[p]))
        assert info["color_lvl"] == (0 if flags & ddrimage.FLAG_COLOR_CONST
                                     else int(asset.bake_level_log2[p]))
        assert info["alpha_lvl"] == (0 if flags & ddrimage.FLAG_ALPHA_CONST
                                     else int(asset.bake_level_log2[p]))
        step = ddrimage.read_step_q16(image, meta, p)
        assert step == int(asset.bake_disp_step_q16[p])
        assert info["step_q16"] == step
        assert out["done"] == (out["loads"][-1]["done"] if out["loads"] else True)


def _tile_from_loads(loads, kind: int, L: int) -> np.ndarray:
    """把一种块的装载字按小端拼回贴图块（取前 L*L 个纹素）。"""
    recs = [r for r in loads if r["kind"] == kind]
    assert [int(r["word"]) for r in recs] == list(range(len(recs)))
    assert recs and recs[-1]["last"] == 1
    assert all(r["last"] == 0 for r in recs[:-1])
    raw = b"".join(int(r["data"]).to_bytes(ddrimage.WORD_BYTES, "little")
                   for r in recs)
    if kind == 2:
        return np.frombuffer(raw[:2 * L * L], dtype="<u2").reshape(L, L).copy()
    return np.frombuffer(raw[:L * L], dtype=np.uint8).reshape(L, L).copy()


def test_loader_tiles_match_read_tile(synth):
    """每一片、三种块：装载字按各自的有效等级拼回，与 read_tile 逐位相同。"""
    asset, image, meta = synth
    model = ddrimage.LoaderModel(image, meta)
    for p in range(asset.num_patches):
        out = model.load(p, True, True, True)
        info = out["info"]
        for name, kind in KIND_OF.items():
            lvl = {"disp": info["disp_lvl"], "alpha": info["alpha_lvl"],
                   "color": info["color_lvl"]}[name]
            L = 1 << lvl
            tile = _tile_from_loads(out["loads"], kind, L)
            ref, ref_L = ddrimage.read_tile(image, meta, p, name)
            assert tile.shape == ref.shape == (L, L) == (ref_L, ref_L), (p, name)
            assert np.array_equal(tile, ref), (p, name)


def test_alpha_lvl_is_independent_of_color_lvl(synth):
    """颜色常数 / alpha 非常数与反过来的片：color_lvl、alpha_lvl 各自正确。"""
    _asset, image, meta = synth
    model = ddrimage.LoaderModel(image, meta)

    # p = 12：flags = 4，颜色非常数（等级 4）、alpha 常数。
    out = model.load(12, False, True, True)
    assert out["info"]["flags"] == 4
    assert out["info"]["color_lvl"] == 4
    assert out["info"]["alpha_lvl"] == 0
    assert any(r["kind"] == 2 for r in out["loads"])       # 颜色块真读了
    assert ([r for r in out["loads"] if r["kind"] == 1][0]["data"] & 0xFF) == 255

    # p = 11：flags = 3，颜色常数、alpha 非常数（等级 3）。
    model.reset_frame()
    out = model.load(11, False, True, True)
    assert out["info"]["flags"] == 3
    assert out["info"]["color_lvl"] == 0
    assert out["info"]["alpha_lvl"] == 3
    alpha = [r for r in out["loads"] if r["kind"] == 1]
    ref, ref_L = ddrimage.read_tile(image, meta, 11, "alpha")
    tile = _tile_from_loads(out["loads"], 1, 1 << out["info"]["alpha_lvl"])
    assert ref_L == 1 << out["info"]["alpha_lvl"]
    assert np.array_equal(tile, ref)
    assert len(alpha) == (ref_L * ref_L + 63) // 64       # 每字 64 个 8 位纹素


def test_synth_requests_cover_both_color_alpha_const_combos(synth):
    """合成请求里两种片都被要了颜色 + alpha：颜色常数 / alpha 非常数，反之亦然。"""
    asset, _image, _meta = synth
    seen = set()
    for start, p, _wd, wc, wa in synth_events(24, 7):
        if start or not (wc and wa):
            continue
        f = int(asset.bake_flags[p])
        if (f & 2) and not (f & 4):
            seen.add("color_const_alpha_textured")
        if not (f & 2) and (f & 4):
            seen.add("color_textured_alpha_const")
    assert seen == {"color_const_alpha_textured", "color_textured_alpha_const"}


def test_loader_cache_hits_send_no_command(synth):
    """目录 / 步长各自缓存一个字：命中不发命令，frame_start 后重新读。"""
    _asset, image, meta = synth
    model = ddrimage.LoaderModel(image, meta)

    first = model.load(5, False, False, False)
    assert len(first["cmds"]) == 1                      # 目录字
    again = model.load(5, False, False, False)
    assert again["cmds"] == []
    assert again["info"]["step_q16"] == 0               # 不要位移就不读步长
    assert again["info"]["done"] and again["loads"] == []

    # 6 与 5 在同一个目录字、同一个步长字：目录命中，步长读一次。
    step = model.load(6, True, False, False)
    assert len(step["cmds"]) == 2                       # 步长 + 位移块（同一块字）
    step_again = model.load(6, True, False, False)
    assert len(step_again["cmds"]) == 1                 # 只剩位移块

    model.reset_frame()
    after = model.load(6, False, False, False)
    assert len(after["cmds"]) == 1                      # 缓存清了，重读目录


def test_loader_does_not_read_step_without_disp(synth):
    _asset, image, meta = synth
    model = ddrimage.LoaderModel(image, meta)
    out = model.load(0, False, True, False)
    assert out["info"]["step_q16"] == 0
    assert len(out["cmds"]) == 2                        # 目录 + 颜色块
    assert all(length <= 63 for _addr, length in out["cmds"])


def test_loader_level6_color_splits_into_two_commands(synth):
    """等级 6 的颜色块 128 字：两条 64 字命令；位移等级 6 是 64 字一条。"""
    _asset, image, meta = synth
    model = ddrimage.LoaderModel(image, meta)
    out = model.load(40, False, True, False)            # 颜色等级 6、非常数
    assert out["info"]["color_lvl"] == 6
    assert len(out["cmds"]) == 3                        # 目录 + 两条颜色
    assert out["cmds"][1][1] == 63 and out["cmds"][2][1] == 63
    assert out["cmds"][2][0] == out["cmds"][1][0] + 64
    assert len(out["loads"]) == 128

    model.reset_frame()
    out = model.load(48, False, False, False)           # 位移等级 6、只要目录之外不读
    assert out["cmds"] == [(SYNTH_BASE + (48 >> 2), 0)]

    model = ddrimage.LoaderModel(image, meta)
    out = model.load(48, True, False, False)            # 位移等级 6：一条 64 字
    assert len(out["cmds"]) == 3                        # 目录 + 步长 + 位移块
    assert out["cmds"][2][1] == 63
    assert len(out["loads"]) == 64


def test_synth_export_streams_are_consistent():
    """小规模导出：三路期望流的条数与 done、命令长度自洽。"""
    ins, exps = CASES["tex_loader_synth"].export({"n": 24, "seed": 7})
    assert [s.arg for s in ins] == ["cfg", "img", "in"]
    assert [s.arg for s in exps] == ["cmd", "info", "ld"]
    cfg = ins[0].columns
    assert int(cfg["base"][0]) == SYNTH_BASE
    # 64 片 × 16 字节 = 1024 字节 = 16 个字（4 条记录一字）。
    assert int(cfg["dir_words"][0]) == 16
    events = synth_events(24, 7)
    req = int(sum(1 for e in events if e[0] == 0))
    info = exps[1].columns
    ld = exps[2].columns
    cmd = exps[0].columns
    assert info["patch"].size == req
    # 有块的请求在装载记录上结束，没块的请求在信息记录上结束：两者相加每个请求一次。
    n_info_done = int(info["done"].sum())
    assert n_info_done >= 1
    assert int(ld["done"].sum()) == req - n_info_done
    assert cmd["len"].size and cmd["len"].min() >= 0 and cmd["len"].max() <= 63
    # 输入流里 start 记录数与 frame_start 次数一致。
    assert int(ins[2].columns["start"].sum()) == sum(1 for e in events if e[0] == 1)
    # 8 种 want 组合都出现，且至少有全 0。
    combos = (ins[2].columns["want_disp"]
              | (ins[2].columns["want_color"] << 1)
              | (ins[2].columns["want_alpha"] << 2))
    assert set(int(v) for v in np.unique(combos)) == set(range(8))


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


def test_tex_loader_sim_small():
    _require_questa()
    rc = rtl_sim.run_case("tex_loader_synth", n=12, seed=3, bp=50, wait_s=0)
    assert rc == 0
