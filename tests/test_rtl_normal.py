"""法线通路的对拍测试：倒数平方根单元 `sru_rsqrt`、顶点法线 `sru_normal_tan`、
片段法线归一化 `sru_normalize_q14`。

纯 Python 部分始终跑（导出条数、边界值、用 Python 整数按文档算法重算）；需要 Questa 的
部分在没有设置 `SRU_RTL_SIM=all`、没有仿真器或仿真器正忙时跳过，整个文件只在 module 级
夹具里启动仿真。
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from sru.core import normal
from tools import rtl_sim
from tools.rtl import cases_normal as CN
from tools.rtl import questa as Q
from tools.rtl.cases import CASES

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()

RSQRT_ODD_C = 370728      # round(2^19 / sqrt(2))
RSQRT_MAX_X = (1 << 63) - 1

NORMAL_T_BITS = 16        # 块浮点有效位数（含符号），= sru.core.normal.NORMAL_T_BITS
NORMAL_TAN_CASE = "normal_tan"
NORMALIZE_Q14_CASE = "normalize_q14"


# --------------------------------------------------------------------------- 纯 Python

def _rsqrt_ref(x: int) -> tuple[int, int]:
    """照 RTL / 规范的整数算法重算一遍（纯 Python 整数，不用金模型的数组实现）。"""
    if x <= 0:
        return 0, 0
    bl = x.bit_length()
    e = bl - 25                        # fl - 24，fl = bl - 1
    if e < 0:
        m = x << (-e)
        e = 0
    else:
        m = x >> e
    idx = (m >> 16) & 0xFF
    y = int(normal._RSQRT_LUT[idx])
    for _ in range(2):
        t = (m * y * y) >> 38
        factor = (3 << 24) - t
        y = (y * factor) >> 25
    if e & 1:
        y = (y * RSQRT_ODD_C) >> 19
    s = 31 + e // 2
    return y, s


def test_rsqrt_case_registration():
    assert "rsqrt" in CASES
    case = CASES["rsqrt"]
    assert case.top == "tb_rsqrt"
    assert case.default_n == 200000
    for src in case.sources:
        assert (REPO / src).is_file(), f"缺少源文件 {src}"
    assert (REPO / "rtl/src/common/sru_rsqrt.sv").is_file()
    assert (REPO / "rtl/tb/common/tb_rsqrt.sv").is_file()


def test_rsqrt_odd_constant():
    """RTL 里写死的奇数指数常数与金模型的钱算法一致。"""
    assert int(round((1 << 19) / math.sqrt(2))) == RSQRT_ODD_C


def test_rsqrt_export():
    """n = 4000：条数正确，边界值在最前，期望值与金模型（也重算一遍）逐位相同。"""
    ins, exps = CASES["rsqrt"].export({"n": 4000, "seed": 1})
    assert [s.arg for s in ins] == ["lut", "in"]
    assert [s.arg for s in exps] == ["out"]
    lut, stream_in = ins
    stream_out = exps[0]

    addr = lut.columns["addr"]
    data = lut.columns["data"]
    assert np.array_equal(addr, np.arange(1 << 8))
    assert np.array_equal(data, normal._RSQRT_LUT)
    assert lut.source == "sru.core.normal._RSQRT_LUT"
    assert int(data.max()) < (1 << 19), "查找表项必须 < 2^19（RTL 位宽推导的前提）"

    x = stream_in.columns["x"]
    n = len(x)
    assert n == 4000
    assert list(x[:7]) == [0, 1, 2, 3, (1 << 62) - 1, 1 << 62, RSQRT_MAX_X]
    for k in range(1, 63):
        pos = 7 + (k - 1) * 3
        assert list(x[pos:pos + 3]) == [(1 << k) - 1, 1 << k, (1 << k) + 1]
    assert int(x.min()) == 0 and int(x.max()) == RSQRT_MAX_X

    y = stream_out.columns["y"]
    s = stream_out.columns["s"]
    assert len(y) == n and len(s) == n
    assert np.array_equal(stream_in.columns["tag"], np.arange(n))
    assert np.array_equal(stream_out.columns["tag"], np.arange(n))
    assert stream_out.mode == "ordered"
    assert stream_out.source == "sru.core.normal._rsqrt_unit"
    assert int(y.min()) == 0 and int(y.max()) < (1 << 20)
    assert int(s.min()) == 0 and int(s.max()) <= 50

    # 500 条：边界值里的前 200 条 + 其余部分均匀抽 300 条。
    rest = np.linspace(200, n - 1, 300).round().astype(int)
    idxs = list(range(200)) + [int(i) for i in rest]
    assert len(idxs) == 500 and len(set(idxs)) == 500

    n_odd = n_even = 0
    for i in idxs:
        got_y, got_s = _rsqrt_ref(int(x[i]))
        assert got_y == int(y[i]), f"第 {i} 条 x={int(x[i])} 的 y"
        assert got_s == int(s[i]), f"第 {i} 条 x={int(x[i])} 的 s"
        want_y, want_s = normal._rsqrt_unit(np.array([int(x[i])], dtype=np.int64))
        assert (got_y, got_s) == (int(want_y[0]), int(want_s[0]))
        if int(x[i]) > 0:
            e = int(x[i]).bit_length() - 25
            if e < 0:
                e = 0
            if e & 1:
                n_odd += 1
            else:
                n_even += 1
    assert n_odd > 0 and n_even > 0, "重算的样本里 e 的奇偶都该出现"


# --------------------------------------------------------------------------- 纯 Python：法线通路

def _bit_len(x: int) -> int:
    """非负整数的位长（0 时为 0）。"""
    return x.bit_length() if x > 0 else 0


def _block_float_ref(v) -> list[int]:
    """照金模型 `_block_float(v, T = 16)` 用 Python 整数重算一个三分量向量。"""
    maxabs = max(abs(int(c)) for c in v)
    sh = min(max(_bit_len(maxabs) - (NORMAL_T_BITS - 1), 0), 62)
    out = []
    for c in v:
        c = int(c)
        if sh == 0:
            out.append(c)
        else:
            half = 1 << (sh - 1)
            sign = (c > 0) - (c < 0)     # sign(0) = 0
            out.append((c + sign * half) >> sh)
    return out


def _normalize_core_ref(c) -> list[int]:
    """归一化核心：mag2、rsqrt、num = c*y、右移 s-14（加带符号的半个再向下取整）。"""
    mag2 = int(c[0]) * int(c[0]) + int(c[1]) * int(c[1]) + int(c[2]) * int(c[2])
    if mag2 == 0:
        return [0, 0, 1 << 14]
    y, s = _rsqrt_ref(mag2)
    den = s - 14
    half = 1 << (den - 1)
    out = []
    for cc in c:
        num = int(cc) * y
        sign = (num > 0) - (num < 0)     # sign(0) = 0
        out.append((num + sign * half) >> den)
    return out


def _normal_tan_ref(du, dv) -> list[int]:
    """`sru.core.normal.normal_from_tangents`：块浮点 → 叉乘 → 右移 1 位（半数远离零）→ 归一化。"""
    a = _block_float_ref(du)
    b = _block_float_ref(dv)
    cx = a[1] * b[2] - a[2] * b[1]
    cy = a[2] * b[0] - a[0] * b[2]
    cz = a[0] * b[1] - a[1] * b[0]
    cs = []
    for c in (cx, cy, cz):
        cs.append((c + 1) >> 1 if c >= 0 else -((-c + 1) >> 1))
    return _normalize_core_ref(cs)


def _normalize_q14_ref(vec) -> list[int]:
    """`sru.core.fill._normalize_q14`：块浮点 → 归一化核心。"""
    return _normalize_core_ref(_block_float_ref(vec))


def _pick_indices(n: int, n_fix: int, total: int) -> list[int]:
    """全部固定边界（前 n_fix 条）+ 其余均匀抽，凑够 total 条，互不重复。"""
    rest = np.linspace(n_fix, n - 1, total - n_fix).round().astype(int)
    idxs = list(range(n_fix)) + [int(i) for i in rest]
    assert len(idxs) == total and len(set(idxs)) == total
    return idxs


def test_normal_cases_registration():
    """两个用例的名称、顶层、条数上限、源文件都在。"""
    for name, top in ((NORMAL_TAN_CASE, "tb_normal_tan"),
                      (NORMALIZE_Q14_CASE, "tb_normalize_q14")):
        case = CASES[name]
        assert case.name == name
        assert case.top == top
        assert case.default_n == 50000
        for src in case.sources:
            assert (REPO / src).is_file(), f"{name} 缺少源文件 {src}"
    assert "rtl/src/common/sru_block_float.sv" in CASES[NORMAL_TAN_CASE].sources
    assert "rtl/src/common/sru_normalize_core.sv" in CASES[NORMAL_TAN_CASE].sources


def test_normal_tan_export():
    """n = 300：条数 = 边界 + 全部真实切向量 + 300；前 300 条（含全部边界）逐位重算一致。"""
    ins, exps = CASES[NORMAL_TAN_CASE].export({"n": 300, "seed": 2})
    assert [s.arg for s in ins] == ["lut", "in"]
    assert [s.arg for s in exps] == ["out"]
    lut, stream_in = ins
    stream_out = exps[0]

    assert np.array_equal(lut.columns["addr"], np.arange(1 << 8))
    assert np.array_equal(lut.columns["data"], normal._RSQRT_LUT)
    assert lut.source == "sru.core.normal._RSQRT_LUT"

    assert [f.name for f in stream_in.fields] == [
        "tag", "dux", "duy", "duz", "dvx", "dvy", "dvz"]
    assert [f.name for f in stream_out.fields] == ["tag", "nx", "ny", "nz"]
    assert all(f.bits == 52 and f.signed for f in stream_in.fields[1:])
    assert all(f.bits == 16 and f.signed for f in stream_out.fields[1:])
    assert stream_out.mode == "ordered"
    assert stream_out.source == "sru.core.normal.normal_from_tangents"

    du_fix, dv_fix = CN._normal_tan_boundary()
    n_fix = du_fix.shape[0]
    n = len(stream_in.columns["tag"])
    assert n == n_fix + CN._real_tangents()[0].shape[0] + 300
    assert np.array_equal(stream_in.columns["tag"], np.arange(n))
    assert np.array_equal(stream_out.columns["tag"], np.arange(n))
    for k, name in enumerate(("dux", "duy", "duz")):
        assert np.array_equal(stream_in.columns[name][:n_fix], du_fix[:, k])
    for k, name in enumerate(("dvx", "dvy", "dvz")):
        assert np.array_equal(stream_in.columns[name][:n_fix], dv_fix[:, k])

    # 固定边界里有全零（输出 (0,0,16384)）、平行（叉乘为零）与块浮点的移位分界。
    assert tuple(int(v) for v in du_fix[0]) == (0, 0, 0)
    assert tuple(int(v) for v in dv_fix[0]) == (0, 0, 0)
    assert int(np.abs(stream_out.columns["nz"][0])) == 1 << 14
    assert int(stream_out.columns["nx"][0]) == 0 and int(stream_out.columns["ny"][0]) == 0

    for idx in _pick_indices(n, n_fix, 300):
        du = [int(stream_in.columns[f"du{c}"][idx]) for c in "xyz"]
        dv = [int(stream_in.columns[f"dv{c}"][idx]) for c in "xyz"]
        got = _normal_tan_ref(du, dv)
        for k, name in enumerate(("nx", "ny", "nz")):
            want = int(stream_out.columns[name][idx])
            assert got[k] == want, \
                f"第 {idx} 条 du={du} dv={dv} 的 {name}：重算 {got[k]}，期望 {want}"


def test_normalize_q14_export():
    """n = 300：条数 = 边界 + 全部真实插值 + 300；前 300 条（含全部边界）逐位重算一致。"""
    ins, exps = CASES[NORMALIZE_Q14_CASE].export({"n": 300, "seed": 2})
    assert [s.arg for s in ins] == ["lut", "in"]
    assert [s.arg for s in exps] == ["out"]
    stream_in = ins[1]
    stream_out = exps[0]

    assert [f.name for f in stream_in.fields] == ["tag", "vx", "vy", "vz"]
    assert all(f.bits == 32 and f.signed for f in stream_in.fields[1:])
    assert [f.name for f in stream_out.fields] == ["tag", "nx", "ny", "nz"]
    assert all(f.bits == 16 and f.signed for f in stream_out.fields[1:])
    assert stream_out.mode == "ordered"
    assert stream_out.source == "sru.core.fill._normalize_q14"

    vec_fix = CN._normalize_q14_boundary()
    n_fix = vec_fix.shape[0]
    n = len(stream_in.columns["tag"])
    assert n == n_fix + CN._real_tangents()[0].shape[0] + 300
    assert np.array_equal(stream_in.columns["tag"], np.arange(n))
    assert np.array_equal(stream_out.columns["tag"], np.arange(n))
    for k, name in enumerate(("vx", "vy", "vz")):
        assert np.array_equal(stream_in.columns[name][:n_fix], vec_fix[:, k])

    # 全零是第一条边界：输出 (0, 0, 16384)。
    assert tuple(int(v) for v in vec_fix[0]) == (0, 0, 0)
    assert [int(stream_out.columns[name][0]) for name in ("nx", "ny", "nz")] == \
        [0, 0, 1 << 14]

    for idx in _pick_indices(n, n_fix, 300):
        vec = [int(stream_in.columns[name][idx]) for name in ("vx", "vy", "vz")]
        got = _normalize_q14_ref(vec)
        for k, name in enumerate(("nx", "ny", "nz")):
            want = int(stream_out.columns[name][idx])
            assert got[k] == want, \
                f"第 {idx} 条 vec={vec} 的 {name}：重算 {got[k]}，期望 {want}"


# --------------------------------------------------------------------------- 需要 Questa

@pytest.fixture(scope="module")
def rsqrt_run(rtl_sim_level):
    if rtl_sim_level != "all":
        pytest.skip("RTL 全量仿真：设置 SRU_RTL_SIM=all")
    if QUESTA is None:
        pytest.skip("没有 Questa")
    try:
        with Q.questa_session(wait_s=0):
            pass
    except Q.QuestaBusy:
        pytest.skip("Questa 正忙")
    rc = rtl_sim.run_case("rsqrt", n=3000, seed=1, bp=50, wait_s=0)
    assert rc == 0
    return rc


def test_rsqrt_sim(rsqrt_run):
    assert rsqrt_run == 0


@pytest.fixture(scope="module")
def normal_tan_run(rtl_sim_level):
    if rtl_sim_level != "all":
        pytest.skip("RTL 全量仿真：设置 SRU_RTL_SIM=all")
    if QUESTA is None:
        pytest.skip("没有 Questa")
    try:
        with Q.questa_session(wait_s=0):
            pass
    except Q.QuestaBusy:
        pytest.skip("Questa 正忙")
    rc = rtl_sim.run_case(NORMAL_TAN_CASE, n=2000, seed=1, bp=50, wait_s=0)
    assert rc == 0
    return rc


def test_normal_tan_sim(normal_tan_run):
    assert normal_tan_run == 0


@pytest.fixture(scope="module")
def normalize_q14_run(rtl_sim_level):
    if rtl_sim_level != "all":
        pytest.skip("RTL 全量仿真：设置 SRU_RTL_SIM=all")
    if QUESTA is None:
        pytest.skip("没有 Questa")
    try:
        with Q.questa_session(wait_s=0):
            pass
    except Q.QuestaBusy:
        pytest.skip("Questa 正忙")
    rc = rtl_sim.run_case(NORMALIZE_Q14_CASE, n=2000, seed=1, bp=50, wait_s=0)
    assert rc == 0
    return rc


def test_normalize_q14_sim(normalize_q14_run):
    assert normalize_q14_run == 0
