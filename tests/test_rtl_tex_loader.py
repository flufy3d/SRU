"""贴图装载单元（`sru_tex_loader`）的测试。

两部分：

1. 纯 Python（< 2 秒）：`sru.asset.ddrimage.LoaderModel` 对假资产的每一片，
   信息记录的等级 / 标志 / 步长与 `asset.bake_*`、`read_step_q16` 一致；把装载
   记录的字拼回贴图块，与 `read_tile` 逐位相同（常数块按等级 0 取第一个纹素）；
   目录 / 步长缓存命中时不发命令；等级 6 的颜色块分两条 64 字的命令。
   边界记录：`read_boundary` 与 `dispedge.boundary_record` 逐位相同；没有共享边
   数据时每片经 `dispedge.select` 在边界顶点上给出 (128, 1)；`LoaderModel` 在
   要位移时先输出两条 `kind = 3` 的装载记录、不要位移时不读也不输出；映像顺延
   后 `read_tile` / `read_step_q16` 的内容不变。另检查用例登记与导出的三路期望
   流自洽。
2. 需要 Questa（没有设置 `SRU_RTL_SIM=all`、没有仿真器或仿真器正忙就跳过）：
   `tex_loader_synth` 用小请求数跑一遍，返回 0。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from sru.asset import ddrimage
from sru.asset.textures import disp_edge_of
from sru.core import dispedge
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


@pytest.fixture(scope="module")
def synth_noedge():
    return synth_image(shared_edge=False)


def test_synth_case_registration():
    for name, default_n in (("tex_loader_synth", 400),
                            ("tex_loader_synth_noedge", 400),
                            ("tex_loader_asset", 300)):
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
    # 边界记录表插在步长表与贴图数据之间，每片两个字。
    assert meta["bnd_word0"] == meta["dir_words"] + meta["step_words"]
    assert meta["bnd_words"] == 2 * asset.num_patches
    assert meta["data_word0"] == meta["bnd_word0"] + meta["bnd_words"]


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


def reference_tile(asset, p: int, kind: str):
    """一块的应有内容：常数片按 1×1 + L = 1，其余按烘焙值。"""
    f = int(asset.bake_flags[p])
    bit = {"disp": 1, "color": 2, "alpha": 4}[kind]
    ref = np.asarray(getattr(asset, "bake_" + kind)[p])
    if f & bit:
        return np.full((1, 1), ref[0, 0], ref.dtype), 1
    return ref, ref.shape[0]


def test_read_boundary_matches_dispedge(synth):
    """假资产带共享边数据：每片的边界记录与 dispedge 打包的逐位相同。"""
    asset, image, meta = synth
    de = disp_edge_of(asset)
    assert de is not None
    for p in range(asset.num_patches):
        assert (ddrimage.read_boundary(image, meta, p)
                == dispedge.boundary_record(de, p)), p
    # 记录里既有有效的边，也有无效的边（否则这条用例没覆盖到 128 / 1）。
    flags = np.array([np.frombuffer(ddrimage.read_boundary(image, meta, p),
                                    np.uint8)[64:68]
                      for p in range(asset.num_patches)])
    valid = ((flags >> 4) & 1).astype(bool)
    assert valid.any() and (~valid).any()


def test_noedge_boundary_is_neutral(synth_noedge):
    """没有共享边数据：每条记录在边界顶点上给出码值 128、步长 1。"""
    asset, image, meta = synth_noedge
    assert disp_edge_of(asset) is None
    vu = np.array([0, 0, 65536, 65536, 0, 32768, 65536, 32768], dtype=np.int64)
    vv = np.array([0, 65536, 0, 65536, 32768, 0, 32768, 65536], dtype=np.int64)
    for p in range(asset.num_patches):
        rec = ddrimage.read_boundary(image, meta, p)
        code, step = dispedge.select(rec, 200, 7, vu, vv)
        assert np.array_equal(code, np.full(vu.size, dispedge.ZERO)), p
        assert np.array_equal(step, np.ones(vu.size)), p
        # 内部点仍是输入的码值与步长（记录只影响边界）。
        code, step = dispedge.select(rec, 200, 7,
                                     np.array([32768]), np.array([16384]))
        assert int(code[0]) == 200 and int(step[0]) == 7, p


def test_loader_boundary_loads(synth):
    """要位移时：先两条 kind = 3 的记录，拼起来等于 read_boundary；不要时不读。"""
    _asset, image, meta = synth
    model = ddrimage.LoaderModel(image, meta)
    for p in (0, 5, 12, 40):
        out = model.load(p, True, False, False)
        bnd = [r for r in out["loads"] if r["kind"] == 3]
        assert [int(r["word"]) for r in bnd] == [0, 1]
        assert [int(r["last"]) for r in bnd] == [0, 1]
        assert all(int(r["done"]) == 0 for r in bnd)
        raw = b"".join(int(r["data"]).to_bytes(ddrimage.WORD_BYTES, "little")
                       for r in bnd)
        assert raw == ddrimage.read_boundary(image, meta, p), p
        # 装载记录的 order：边界记录在位移块之前，done 仍随最后一条块记录。
        assert [int(r["kind"]) for r in out["loads"][:2]] == [3, 3]
        assert int(out["loads"][-1]["done"]) == 1
        # 一条两字的命令，地址在边界记录表里、按 2p 递增。
        addr = int(meta["base"]) + int(meta["bnd_word0"]) + 2 * p
        assert (addr, 1) in out["cmds"]

        # 不请求位移：没有 kind = 3 的记录，也没有那条命令。
        model.reset_frame()
        out = model.load(p, False, False, False)
        assert not any(r["kind"] == 3 for r in out["loads"]), p
        assert all(a != addr for a, _n in out["cmds"]), p


def test_image_layout_shift_keeps_readback(synth):
    """边界记录表插入后，贴图块与步长的内容与改布局前相同（按资产值核对）。"""
    asset, image, meta = synth
    P = int(meta["patches"])
    for p in range(P):
        for kind in ("disp", "color", "alpha"):
            tile, L = ddrimage.read_tile(image, meta, p, kind)
            ref, Lr = reference_tile(asset, p, kind)
            assert L == Lr and np.array_equal(tile, ref), (p, kind)
        assert (ddrimage.read_step_q16(image, meta, p)
                == int(asset.bake_disp_step_q16[p])), p
    rep = ddrimage.image_report(meta)
    assert rep["bnd_words"] == 2 * P
    assert rep["bnd_bytes"] == 128 * P
    assert (rep["dir_words"] + rep["step_words"] + rep["bnd_words"]
            + rep["disp_words"] + rep["color_words"] + rep["alpha_words"]
            == rep["total_words"])


def test_frame_read_trace_counts_boundary(synth):
    """一片要位移时多一条两字的边界读命令，排在该片的贴图块之前。"""
    _asset, _image, meta = synth
    patches = [0, 4, 4, 5]                     # 去重后 3 片，每片都至少有一个数据块
    tr = ddrimage.frame_read_trace(meta, patches)
    assert tr["per_kind"]["bnd"]["commands"] == 3
    assert tr["per_kind"]["bnd"]["words"] == 3
    assert tr["per_kind"]["bnd"]["bytes"] == 3 * ddrimage.WORD_BYTES
    names = tr["kind_names"]
    seq = [(int(a), int(n), names[int(k)], int(p))
           for a, n, k, p in zip(tr["cmd_addr"], tr["cmd_len"],
                                 tr["cmd_kind"], tr["cmd_patch"])]
    for p in (0, 4, 5):
        bnd_at = [i for i, c in enumerate(seq) if c[2] == "bnd" and c[3] == p]
        assert len(bnd_at) == 1, p
        i = bnd_at[0]
        assert seq[i][1] == 1                     # 两个字
        assert seq[i][0] == (int(meta["base"]) + int(meta["bnd_word0"]) + 2 * p)
        blocks = [j for j, c in enumerate(seq)
                  if c[2] in ("disp", "color", "alpha") and c[3] == p]
        assert blocks and i < blocks[0], p


def test_asset_boundary_records_match(asset_m41):
    """正式资产：抽 300 片的边界记录与 dispedge 打包的逐位相同。"""
    image, meta = ddrimage.build_image(asset_m41)
    de = disp_edge_of(asset_m41)
    assert de is not None
    P = int(meta["patches"])
    rng = np.random.default_rng(20261121)
    idx = np.sort(rng.choice(P, 300, replace=False))
    for p in idx:
        p = int(p)
        assert (ddrimage.read_boundary(image, meta, p)
                == dispedge.boundary_record(de, p)), p
    rep = ddrimage.image_report(meta)
    assert rep["bnd_words"] == 2 * P
    assert rep["bnd_bytes"] == 128 * P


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

    # 6 与 5 在同一个目录字、同一个步长字：目录命中，步长读一次，边界记录每片都读。
    step = model.load(6, True, False, False)
    assert len(step["cmds"]) == 3                       # 步长 + 边界记录 + 位移块
    step_again = model.load(6, True, False, False)
    assert len(step_again["cmds"]) == 2                 # 边界记录 + 位移块（步长命中）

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
    assert len(out["cmds"]) == 4                        # 目录 + 步长 + 边界记录 + 位移块
    assert out["cmds"][3][1] == 63
    assert sum(1 for r in out["loads"] if r["kind"] == 3) == 2
    assert len(out["loads"]) == 66                      # 两条边界记录 + 64 字位移块


def test_synth_export_streams_are_consistent():
    """小规模导出：三路期望流的条数与 done、命令长度自洽。"""
    ins, exps = CASES["tex_loader_synth"].export({"n": 24, "seed": 7})
    assert [s.arg for s in ins] == ["cfg", "img", "in"]
    assert [s.arg for s in exps] == ["cmd", "info", "ld"]
    cfg = ins[0].columns
    assert int(cfg["base"][0]) == SYNTH_BASE
    # 64 片 × 16 字节 = 1024 字节 = 16 个字（4 条记录一字）。
    assert int(cfg["dir_words"][0]) == 16
    # 边界记录表在步长表之后：16 个目录字 + 4 个步长字（64 片 × 4 字节）。
    assert int(cfg["bnd_base"][0]) == SYNTH_BASE + 20
    events = synth_events(24, 7)
    req = int(sum(1 for e in events if e[0] == 0))
    info = exps[1].columns
    ld = exps[2].columns
    cmd = exps[0].columns
    assert info["patch"].size == req
    # 要位移的请求各两条边界记录，它们排在贴图块之前（word = 0 / 1、last 在第二条）。
    n_disp = int(ins[2].columns["want_disp"].sum())
    assert int((ld["kind"] == 3).sum()) == 2 * n_disp
    assert set(np.unique(ld["word"][ld["kind"] == 3])) == {0, 1}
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
