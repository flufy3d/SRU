"""顶点位移级（`sru_vertex_disp`）的测试。

两部分：

1. 纯 Python（< 2 秒）：假资产上把硬件链
   `LoaderModel → texfetch.disp_sample → dispedge.select → displace_q16` 与金模型
   自己的对应函数逐个比较：
   - 装载记录拼回的贴图块 / 边界记录与 `read_tile` / `read_boundary` 一致；
   - 5×5 网格（ku = kv = 2、iu = iv = su = sv = 0）上 `disp_sample` 与
     `fill._sample_attr_q16`（稠密 64×64 图）逐位相同；
   - `dispedge.select` 与 `fill._shared_edge_samples` 逐位相同；
   - 小用例的装载顺序（同一片分两段、frame_start 后同号片重装）给出正确的
     装载数与读命令数，输出与那一条链一致。
2. 需要 Questa（`SRU_RTL_SIM` 不是 `all`、没有仿真器或仿真器正忙时跳过）：
   `vertex_disp_small` 返回 0。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from sru.asset import ddrimage
from sru.asset.textures import dense_maps
from sru.core import dispedge, fill, texfetch
from tools import rtl_sim
from tools.rtl import questa as Q
from tools.rtl.cases import CASES
from tools.rtl.cases_vertex_disp import (
    SMALL_BASE,
    SMALL_PATCHES,
    _GRID,
    _run_chain,
    small_image,
    small_records,
)

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()
RTL_SIM_LEVEL = os.environ.get("SRU_RTL_SIM", "")


# --------------------------------------------------------------------------- 纯 Python

@pytest.fixture(scope="module")
def small():
    return small_image()


def test_small_case_registration():
    for name, default_n in (("vertex_disp_asset", 400),
                            ("vertex_disp_bypass", 400),
                            ("vertex_disp_small", 0)):
        assert name in CASES
        assert CASES[name].top == "tb_vertex_disp"
        assert CASES[name].default_n == default_n
        assert CASES[name].export is not None
        for src in CASES[name].sources:
            assert (REPO / src).is_file(), f"{name} 缺少源文件 {src}"


def test_small_asset_covers_levels_flags_edges(small):
    asset, image, meta = small
    assert asset.num_patches == SMALL_PATCHES == 24
    assert set(int(v) for v in asset.bake_disp_level_log2) == set(range(5))
    assert set(int(v) for v in asset.bake_flags) == set(range(8))
    assert int(meta["base"]) == SMALL_BASE != 0
    assert meta["bnd_words"] == 2 * SMALL_PATCHES
    assert len(image) == int(meta["words"]) * ddrimage.WORD_BYTES
    de = asset.disp_edge
    assert set(int(v) for v in np.unique(de["edge_len"])) == {1, 2, 4, 8, 16}
    assert (de["patch_edge_id"] < 0).any()
    assert de["patch_edge_pinned"].any()


def test_loader_tiles_and_records_match_readback(small):
    """装载记录拼回的位移块与边界记录和映像读回逐位相同。"""
    asset, image, meta = small
    model = ddrimage.LoaderModel(image, meta)
    for p in range(asset.num_patches):
        out = model.load(p, True, False, False)
        info = out["info"]
        L = 1 << info["disp_lvl"]
        rec = b"".join(int(r["data"]).to_bytes(64, "little")
                       for r in out["loads"] if int(r["kind"]) == 3)
        words = b"".join(int(r["data"]).to_bytes(64, "little")
                         for r in out["loads"] if int(r["kind"]) == 0)
        tile = np.frombuffer(words[:L * L], dtype=np.uint8).reshape(L, L)
        ref, ref_L = ddrimage.read_tile(image, meta, p, "disp")
        assert L == ref_L and np.array_equal(tile, ref.reshape(L, L)), p
        assert rec == ddrimage.read_boundary(image, meta, p), p


def _patch_chain_arrays(asset, image, meta):
    """每片的 5×5 网格上：链的采样码值、选择结果与金模型对应函数。"""
    dm, _cm, _am = dense_maps(asset)
    model = ddrimage.LoaderModel(image, meta)
    got = {"dense": [], "sample": [], "code": [], "step": [],
           "exp_code": [], "exp_step": [], "pos": [], "exp_pos": []}
    for p in range(asset.num_patches):
        out = model.load(p, True, False, False)
        info = out["info"]
        L = 1 << info["disp_lvl"]
        rec = ddrimage.read_boundary(image, meta, p)
        tile, ref_L = ddrimage.read_tile(image, meta, p, "disp")
        assert L == ref_L
        u = np.array([_GRID[k % 5] for k in range(25)], dtype=np.int64)
        v = np.array([_GRID[k // 5] for k in range(25)], dtype=np.int64)
        u16 = np.minimum(u, 65535)
        v16 = np.minimum(v, 65535)
        dense = np.asarray(fill._sample_attr_q16(
            dm, np.full(25, p, dtype=np.int64), u16, v16), dtype=np.int64)
        samp = np.asarray(texfetch.disp_sample(tile, L, u16, v16), dtype=np.int64)
        step_in = int(asset.bake_disp_step_q16[p])
        code, step = dispedge.select(rec, samp, step_in, u, v)
        exp_code, exp_step = fill._shared_edge_samples(
            samp, np.full(25, step_in, dtype=np.int64),
            np.full(25, p, dtype=np.int64), u, v,
            np.array([p], dtype=np.int64), np.array([0]), np.array([0]),
            np.array([0]), np.array([0]), np.array([2]), np.array([2]),
            5, 5, asset.disp_edge)
        x = np.arange(25, dtype=np.int64) * 37 - 400
        y = np.arange(25, dtype=np.int64) * -19 + 250
        d = 5000 + np.arange(25, dtype=np.int64) * 23
        nx = np.full(25, 16384, dtype=np.int64)
        ny = np.full(25, -8192, dtype=np.int64)
        nz = np.full(25, 8192, dtype=np.int64)
        from sru.core.displace import displace_q16
        pos = displace_q16(x, y, d, nx, ny, nz, code, step)
        exp_pos = displace_q16(x, y, d, nx, ny, nz, exp_code, exp_step)
        got["dense"].append(dense)
        got["sample"].append(samp)
        got["code"].append(code)
        got["step"].append(step)
        got["exp_code"].append(exp_code)
        got["exp_step"].append(exp_step)
        got["pos"].append(np.stack(pos, axis=1))
        got["exp_pos"].append(np.stack(exp_pos, axis=1))
    return {k: np.concatenate(v, axis=0) for k, v in got.items()}


def test_chain_matches_golden_functions(small):
    """假资产 600 个顶点：链的每一级都与金模型自己的函数逐位相同。"""
    asset, image, meta = small
    a = _patch_chain_arrays(asset, image, meta)
    n = asset.num_patches * 25
    assert a["dense"].size == n
    assert np.array_equal(a["sample"], a["dense"]), "disp_sample != _sample_attr_q16"
    assert np.array_equal(a["code"], a["exp_code"]), "select != _shared_edge_samples"
    assert np.array_equal(a["step"], a["exp_step"])
    assert np.array_equal(a["pos"], a["exp_pos"]), "displace_q16 输入不同"
    # 角点 / 边 / 内部三种来源都出现过。
    assert np.any(a["code"] != a["sample"])


def test_small_records_cover_reload_and_frame_start(small):
    """小用例的装载序列：同一片分两段重装、两帧、第二帧第一片与第一帧最后同号。"""
    _asset, image, meta = small
    recs = small_records()
    verts = [r for r in recs if r is not None]
    assert len(recs) - len(verts) == 2
    out, _mid, st = _run_chain(image, meta, recs)
    assert out["x"].size == len(verts)
    assert st["loads"] == 22 and st["frame_loads"] == 10
    # 第二帧第一片与第一帧最后一片同号（frame_start 后必须重新装载）。
    first2 = recs[recs.index(None, 1) + 1]
    last1 = [r for r in recs[:recs.index(None, 1)] if r is not None][-1]
    assert first2["pid"] == last1["pid"]
    # 同一片 7 / 21 都分成两段到达，中间隔着别的片。
    pids = [r["pid"] for r in verts]
    assert pids.count(7) == 50 and pids.count(21) == 75
    i7 = pids.index(7)
    assert pids[i7 + 13] != 7
    # 5×5 网格含四角、四边、内部。
    us = {r["u"] for r in verts}
    vs = {r["v"] for r in verts}
    assert us == set(_GRID) and vs == set(_GRID)
    assert any(0 < r["u"] < 65536 and 0 < r["v"] < 65536 for r in verts)


def test_small_export_streams(small):
    """导出流自洽：条数、统计与链的结果一致。"""
    ins, exps = CASES["vertex_disp_small"].export({"n": 0, "seed": 1})
    assert [s.arg for s in ins] == ["cfg", "img", "in"]
    assert [s.arg for s in exps] == ["out", "stat"]
    cfg = ins[0].columns
    assert int(cfg["disp_en"][0]) == 1
    assert int(cfg["tex_base"][0]) == SMALL_BASE
    assert int(ins[2].columns["start"].sum()) == 2
    assert int(exps[0].columns["x"].size) == 500
    assert int(exps[1].columns["loads"][0]) == 10
    assert int(exps[1].columns["cmds"][0]) == 57
    assert int(exps[1].columns["err"][0]) == 0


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


def test_vertex_disp_small_sim():
    _require_questa()
    rc = rtl_sim.run_case("vertex_disp_small", n=None, seed=3, bp=50, wait_s=0)
    assert rc == 0
