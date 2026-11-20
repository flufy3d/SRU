"""倒数平方根单元：金模型 `_rsqrt_unit` 与 RTL `sru_rsqrt` 的测试。

纯 Python 部分始终跑（导出条数、边界值、用 Python 整数按文档算法重算）；需要 Questa 的
部分在没有设置 `SRU_RTL_SIM=all`、没有仿真器或仿真器正忙时跳过，整个文件只在 module 级
夹具里启动一次仿真。
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from sru.core import normal
from tools import rtl_sim
from tools.rtl import questa as Q
from tools.rtl.cases import CASES

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()

RSQRT_ODD_C = 370728      # round(2^19 / sqrt(2))
RSQRT_MAX_X = (1 << 63) - 1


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
    assert (REPO / "rtl/src/sru_rsqrt.sv").is_file()
    assert (REPO / "rtl/tb/tb_rsqrt.sv").is_file()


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
