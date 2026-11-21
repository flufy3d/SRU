"""位移来源选择（`sru.core.dispedge` / `sru_disp_select`）的测试。

四部分：

1. 纯 Python：手工构造的小 `de` 上，`select` 与金模型
   `fill._shared_edge_samples` 在若干组真实子片参数（含 t = 65535 / 65536、
   角点、无效边）上逐个相同。
2. 纯 Python：`boundary_record` 的字节布局（边列、标志、步长、角点、补 0）
   与错误检查。
3. 纯 Python：正式资产存在时取 300 片，比较 `select` 与金模型
   `_shared_edge_samples`（17x17 网格；不重复读资产，用会话级夹具 `asset_m41`）。
4. 需要 Questa（没有设置 `SRU_RTL_SIM=all`、没有仿真器或仿真器正忙就跳过）：
   `disp_select_random` 用小 n 跑一次，返回 0。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from sru.core import dispedge, fill
from tools import rtl_sim
from tools.rtl import questa as Q
from tools.rtl.cases import CASES

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()
RTL_SIM_LEVEL = os.environ.get("SRU_RTL_SIM", "")


# --------------------------------------------------------------------------- 小 de

def _small_de():
    """3 片、6 条边（长度 1/2/4/8/16）、方向位与钉住 / 无效边的各种组合。"""
    edge_cols = np.zeros((6, 16), dtype=np.uint8)
    edge_len = np.array([1, 2, 4, 8, 16, 1], dtype=np.int32)
    vals = [
        [200],
        [10, 250],
        [0, 64, 128, 255],
        [1, 2, 3, 4, 5, 6, 7, 8],
        [16, 32, 48, 64, 96, 128, 160, 192, 208, 220, 230, 240, 245, 250, 252, 254],
        [77],
    ]
    for e, row in enumerate(vals):
        edge_cols[e, :len(row)] = row
    de = {
        "patch_edge_id": np.array([[0, 1, 2, 3], [1, 4, 5, 2], [-1, 3, 0, 4]],
                                   dtype=np.int32),
        "patch_edge_flip": np.array([[0, 1, 0, 1], [1, 0, 1, 1], [0, 0, 1, 0]],
                                    dtype=np.uint8),
        "patch_edge_pinned": np.array([[0, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0]],
                                      dtype=np.uint8),
        "patch_corner_vid": np.arange(12, dtype=np.int32).reshape(3, 4),
        "edge_cols": edge_cols,
        "edge_len": edge_len,
        "edge_step_q16": np.array([1, 2, 3, 4, 5, 6], dtype=np.int32),
        "vert_disp": np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120],
                              dtype=np.uint8),
        "vert_step_q16": np.array([1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2],
                                  dtype=np.int32),
    }
    return de


def _sub_grid(patch, iu, su, ku, iv, sv, kv):
    """一个子片的 (vu, vv) 网格与金模型需要的逐子片参数；u 快变。"""
    nu1 = (1 << ku) + 1
    nv1 = (1 << kv) + 1
    us = np.arange(nu1, dtype=np.int64)
    vs = np.arange(nv1, dtype=np.int64)
    d_u = su + ku
    d_v = sv + kv
    n_u = iu * (1 << ku) + us
    n_v = iv * (1 << kv) + vs
    t_u = (n_u * 65536 + (1 << (d_u - 1))) >> d_u if d_u > 0 else np.zeros_like(n_u)
    t_v = (n_v * 65536 + (1 << (d_v - 1))) >> d_v if d_v > 0 else np.zeros_like(n_v)
    vu = np.tile(t_u, nv1)
    vv = np.repeat(t_v, nu1)
    return vu, vv, (patch, iu, su, ku, iv, sv, kv, nu1, nv1)


def _compare(de, specs, code_in, step_in):
    """把若干子片逐个比较 select 与金模型（每个子片的网格大小可以不同）。"""
    got_codes, got_steps, exp_codes, exp_steps = [], [], [], []
    for spec, c0, s0 in zip(specs, code_in, step_in):
        vu, vv, (p, iu, su, ku, iv, sv, kv, nu1, nv1) = _sub_grid(*spec)
        rec = dispedge.boundary_record(de, p)
        got_code, got_step = dispedge.select(rec, c0, s0, vu, vv)
        exp_code, exp_step = fill._shared_edge_samples(
            np.full(vu.size, c0, dtype=np.int64),
            np.full(vu.size, s0, dtype=np.int64),
            np.full(vu.size, p, dtype=np.int64), vu, vv,
            np.array([p], dtype=np.int64), np.array([iu]), np.array([iv]),
            np.array([su]), np.array([sv]), np.array([ku]), np.array([kv]),
            nu1, nv1, de)
        got_codes.append(got_code)
        got_steps.append(got_step)
        exp_codes.append(exp_code)
        exp_steps.append(exp_step)
    return (np.concatenate(got_codes), np.concatenate(got_steps),
            np.concatenate(exp_codes), np.concatenate(exp_steps))


def test_select_matches_shared_edge_samples():
    de = _small_de()
    specs = [
        (0, 1, 1, 2, 0, 0, 1),          # u: 32768..65536，v: 0/32768
        (1, 65535, 16, 0, 0, 1, 2),     # u: 65535 / 65536
        (2, 0, 0, 4, 0, 0, 4),          # 17x17 整网格（含四个角）
    ]
    code_in = [17, 129, 200]
    step_in = [1, 2, 3]
    got_code, got_step, exp_code, exp_step = _compare(de, specs, code_in, step_in)
    assert np.array_equal(got_code, exp_code)
    assert np.array_equal(got_step, exp_step)

    # t = 65535 与角点确实出现了。
    assert np.any(got_code == 120)          # patch 1 的右端角点
    assert np.any(got_step == 2)


def test_select_hand_cases():
    """角点 / 边 / 内部的返回值逐个手算。"""
    de = _small_de()
    rec = dispedge.boundary_record(de, 0)
    # patch 0：eid [0,1,2,3]，flip [0,1,0,1]。
    # 内部
    c, s = dispedge.select(rec, 55, 9, 30000, 40000)
    assert int(c[0]) == 55 and int(s[0]) == 9
    # 角点 (u0,v0) -> c0，顶点样本 vid 0
    c, s = dispedge.select(rec, 55, 9, 0, 0)
    assert int(c[0]) == 10 and int(s[0]) == 1
    # 角点 (u0,v1) -> c1，vid 1
    c, s = dispedge.select(rec, 55, 9, 0, 65536)
    assert int(c[0]) == 20 and int(s[0]) == 2
    # 角点 (u1,v0) -> c3，vid 3
    c, s = dispedge.select(rec, 55, 9, 65536, 0)
    assert int(c[0]) == 40 and int(s[0]) == 2
    # 角点 (u1,v1) -> c2，vid 2
    c, s = dispedge.select(rec, 55, 9, 65536, 65536)
    assert int(c[0]) == 30 and int(s[0]) == 1
    # u=0 边（槽位 0，len 1，无翻转）-> 恒 200，步长 1
    c, s = dispedge.select(rec, 55, 9, 0, 30000)
    assert int(c[0]) == 200 and int(s[0]) == 1
    # u=1 边（槽位 1，len 2，翻转）：v=1 -> t=65536-1 -> 裁成 65535 ->
    # p=65535, f=65535 -> (10*1 + 250*65535)>>16 = 249
    c, s = dispedge.select(rec, 55, 9, 65536, 0)
    assert int(c[0]) == 40          # 角点优先
    c, s = dispedge.select(rec, 55, 9, 65536, 1)
    assert int(c[0]) == 249 and int(s[0]) == 2
    # v=0 边（槽位 2，len 4，不翻转）：u=32768 -> t=32768 -> p=3*32768=98304,
    # i0=1, f=32768 -> (64*32768 + 128*32768)>>16 = 96
    c, s = dispedge.select(rec, 55, 9, 32768, 0)
    assert int(c[0]) == 96 and int(s[0]) == 3
    # v=1 边（槽位 3，len 8，翻转）：u=0 -> t=65536 -> 裁成 65535 ->
    # p=7*65535, i0=6, f=65520 -> c0=7, c1=8 -> 7
    c, s = dispedge.select(rec, 55, 9, 0, 65536)
    assert int(c[0]) == 20          # 角点优先
    c, s = dispedge.select(rec, 55, 9, 1, 65536)
    assert int(c[0]) == 7 and int(s[0]) == 4


def test_boundary_record_layout_and_errors():
    de = _small_de()
    rec = dispedge.boundary_record(de, 0)
    assert len(rec) == 128
    raw = np.frombuffer(rec, dtype=np.uint8)
    # 边列：槽位 0 只有 1 个样本 200，其余补 0。
    assert raw[0] == 200 and np.all(raw[1:16] == 0)
    assert raw[16] == 10 and raw[17] == 250 and np.all(raw[18:32] == 0)
    assert raw[32:36].tolist() == [0, 64, 128, 255]
    assert raw[48:56].tolist() == [1, 2, 3, 4, 5, 6, 7, 8]
    # 标志：len log2 + flip<<3 + valid<<4；槽位 0..3 长度 1/2/4/8。
    assert raw[64] == 0b10000                  # len 1, flip 0, valid
    assert raw[65] == 0b11001                  # len 2, flip 1, valid
    assert raw[66] == 0b10010                  # len 4, flip 0, valid
    assert raw[67] == 0b11011                  # len 8, flip 1, valid
    # 边步长
    assert raw[68:72].tolist() == [1, 2, 3, 4]
    # 角点：patch 0 的 vid 0..3
    assert raw[72:76].tolist() == [10, 20, 30, 40]
    assert raw[76:80].tolist() == [1, 2, 1, 2]
    # 笼顶点号（16 位小端）与标志：不退化、顶点号有效
    assert raw[80:88].tolist() == [0, 0, 1, 0, 2, 0, 3, 0]
    assert raw[88] == 2
    assert np.all(raw[89:] == 0)
    # 顶点号超过 8 位、退化面片（两个相邻角点同号）
    de2 = _small_de()
    de2["patch_corner_vid"] = np.array([[0, 1, 2, 3], [4, 4, 6, 7], [8, 9, 10, 11]], dtype=np.int32)
    raw2 = np.frombuffer(dispedge.boundary_record(de2, 1), dtype=np.uint8)
    assert raw2[80:88].tolist() == [4, 0, 4, 0, 6, 0, 7, 0] and raw2[88] == 3
    de2["patch_degenerate"] = np.array([0, 0, 1], dtype=np.uint8)
    assert np.frombuffer(dispedge.boundary_record(de2, 1), dtype=np.uint8)[88] == 2
    assert np.frombuffer(dispedge.boundary_record(de2, 2), dtype=np.uint8)[88] == 3

    # patch 1 槽位 2 钉住：样本照抄 edge 5，但有效位 0、步长写 1。
    raw1 = np.frombuffer(dispedge.boundary_record(de, 1), dtype=np.uint8)
    assert raw1[32] == 77 and np.all(raw1[33:48] == 0)
    assert raw1[66] == 0b01000                 # len 1, flip 1, invalid
    assert raw1[70] == 1

    # patch 2 槽位 0 边号 -1：样本全 0、有效位 0、步长 1。
    raw2 = np.frombuffer(dispedge.boundary_record(de, 2), dtype=np.uint8)
    assert np.all(raw2[0:16] == 0)
    assert raw2[64] == 0
    assert raw2[68] == 1

    # 错误：步长 > 255、长度不是 2 的幂、长度 > 16。
    bad = dict(de)
    bad["edge_step_q16"] = np.array([1, 2, 3, 4, 5, 256], dtype=np.int32)
    with pytest.raises(ValueError, match="步长"):
        dispedge.boundary_records(bad)
    bad = dict(de)
    bad["edge_len"] = np.array([1, 2, 3, 8, 16, 1], dtype=np.int32)
    with pytest.raises(ValueError, match="2 的幂"):
        dispedge.boundary_records(bad)
    bad = dict(de)
    bad["edge_len"] = np.array([1, 2, 4, 8, 32, 1], dtype=np.int32)
    with pytest.raises(ValueError, match="超出"):
        dispedge.boundary_records(bad)


# --------------------------------------------------------------------------- 正式资产

def test_asset_select_matches_golden(asset_m41):
    de = asset_m41.disp_edge
    P = int(np.asarray(de["patch_edge_id"]).shape[0])
    n = 300
    rng = np.random.default_rng(5)
    patches = rng.choice(P, n, replace=False)
    recs = dispedge.boundary_records(de, patches)

    grid = np.arange(17, dtype=np.int64) * 4096
    vu = np.tile(np.tile(grid, 17), n)          # u 快变
    vv = np.tile(np.repeat(grid, 17), n)        # v 慢变
    pv = np.repeat(np.asarray(patches, dtype=np.int64), 17 * 17)
    code_in = ((np.arange(vu.size, dtype=np.int64) * 37 + pv * 11) % 256)
    step_in = 1 + (pv & 1)

    got_code, got_step = dispedge.select(
        recs, code_in, step_in, vu, vv,
        rec_index=np.repeat(np.arange(n, dtype=np.int64), 17 * 17))
    zeros = np.zeros(n, dtype=np.int64)
    k4 = np.full(n, 4, dtype=np.int64)
    exp_code, exp_step = fill._shared_edge_samples(
        code_in, step_in, pv, vu, vv, np.asarray(patches, dtype=np.int64),
        zeros, zeros, zeros, zeros, k4, k4, 17, 17, de)
    assert np.array_equal(got_code, exp_code)
    assert np.array_equal(got_step, exp_step)


def test_case_registration():
    for name, default_n in (("disp_select_random", 300), ("disp_select_asset", 400)):
        assert name in CASES
        case = CASES[name]
        assert case.top == "tb_disp_select"
        assert case.default_n == default_n
        for src in case.sources:
            assert (REPO / src).is_file(), f"{name} 缺少源文件 {src}"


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


def test_disp_select_sim_small():
    _require_questa()
    rc = rtl_sim.run_case("disp_select_random", n=5, seed=1, bp=50, wait_s=0)
    assert rc == 0
