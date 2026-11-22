"""精确向下取整除法器（`sru_div_floor`）的测试。

三部分：

1. 纯 Python：`div_floor` 用例导出 `n = 2000` 条时条数正确，期望值与 Python 整数的
   `//` 逐条相同，并且负数且不整除、负数且整除、正数三类都出现。
2. 纯 Python：照 RTL 的做法重算一遍（|num| 做 64 位无符号恢复余数长除法、每级 1 位，
   负数有余额时 `-Q-1`），与 `//` 逐条比较——这一条只验证算法，不需要仿真器。
3. 需要 Questa：跑一次 `div_floor` 仿真（没有设置 `SRU_RTL_SIM=all`、没有仿真器或
   仿真器正忙就跳过）。
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tools import rtl_sim
from tools.rtl import questa as Q
from tools.rtl.cases import CASES

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()
RTL_SIM_LEVEL = os.environ.get("SRU_RTL_SIM", "")

NW = 64
BITS_PER_STAGE = 1
M64 = (1 << 64) - 1


# --------------------------------------------------------------------------- 纯 Python：算法

def _rtl_floor_div(num: int, den: int, nw: int = NW,
                   bits_per_stage: int = BITS_PER_STAGE) -> int:
    """照 RTL 算 floor(num / den)，返回有符号 64 位整数。

    RTL 先取 |num| 做无符号恢复余数长除法（每级 bits_per_stage 位商、级内逐位试减），
    最后换回向下取整：num < 0 且余数非 0 时是 -Q-1，否则 -Q。
    """
    if den == 0:
        den = 1
    mask = (1 << nw) - 1
    neg = num < 0
    mag = (-num) & mask if neg else num & mask
    rem = 0
    quo = 0
    for k in range(nw // bits_per_stage):
        bits = (mag >> (nw - bits_per_stage * (k + 1))) & ((1 << bits_per_stage) - 1)
        for b in range(bits_per_stage - 1, -1, -1):
            t = (rem << 1) | ((bits >> b) & 1)
            rem = t - den if t >= den else t
            quo = (quo << 1) | (1 if t >= den else 0)
    quo &= mask
    if neg:
        res = ((~quo) & mask) if rem != 0 else ((-quo) & mask)
    else:
        res = quo
    return res - (1 << nw) if res >> (nw - 1) else res


def _export(n: int = 2000, seed: int = 1):
    ins, exps = CASES["div_floor"].export({"n": n, "seed": seed})
    assert [s.arg for s in ins] == ["in"]
    assert [s.arg for s in exps] == ["out"]
    return ins[0], exps[0]


# --------------------------------------------------------------------------- 用例与导出

def test_div_floor_case_registration():
    assert "div_floor" in CASES
    case = CASES["div_floor"]
    assert case.top == "tb_div_floor"
    assert case.default_n == 100000
    for src in case.sources:
        assert (REPO / src).is_file(), f"缺少源文件 {src}"
    assert (REPO / "rtl/src/common/sru_div_floor.sv").is_file()
    assert (REPO / "rtl/tb/common/tb_div_floor.sv").is_file()


def test_div_floor_export_matches_python_floor_div():
    """n = 2000：条数正确，期望值与 Python 整数的 `//` 逐条相同。"""
    stream_in, stream_out = _export(2000, 1)
    assert [f.name for f in stream_in.fields] == ["tag", "num", "den"]
    assert [f.name for f in stream_out.fields] == ["tag", "quo"]
    assert stream_out.mode == "ordered"
    assert stream_out.source == "numpy.floor_divide（同 sru.core.fill._fill_quads 的 interp）"

    num = stream_in.columns["num"]
    den = stream_in.columns["den"]
    quo = stream_out.columns["quo"]
    tag = stream_in.columns["tag"]
    assert num.size == 2000 and den.size == 2000 and quo.size == 2000
    assert (den > 0).all()
    assert (num >= -(1 << 63)).all() and (num <= (1 << 63) - 1).all()
    assert (den >= 1).all() and (den <= (1 << 32) - 1).all()
    assert list(tag) == list(range(2000))
    assert list(stream_out.columns["tag"]) == list(range(2000))

    want = [int(num[i]) // int(den[i]) for i in range(num.size)]
    assert want == [int(q) for q in quo]


def test_div_floor_export_covers_signs_and_remainders():
    """负数且不整除、负数且整除、正数三类都出现；边界（整除及其两侧）真的排在最前。"""
    stream_in, _ = _export(2000, 1)
    num = [int(v) for v in stream_in.columns["num"]]
    den = [int(v) for v in stream_in.columns["den"]]

    neg_rem = neg_exact = pos = 0
    for n, d in zip(num, den):
        if n >= 0:
            pos += 1
        elif n % d:
            neg_rem += 1
        else:
            neg_exact += 1
    assert pos > 0 and neg_exact > 0 and neg_rem > 0

    # 前 7 组是 num = 0 配 7 个除数边界；num = ±(k*den) 在边界段的尾部。
    assert num[0] == 0 and den[0] == 1
    exact = [i for i in range(len(num)) if num[i] != 0 and num[i] % den[i] == 0]
    assert exact, "边界里应有恰好整除的记录"
    assert exact[0] < 200, "整除边界应排在最前"
    assert any(num[i] == -(1 << 63) for i in range(200))
    assert any(num[i] == (1 << 63) - 1 for i in range(200))


def test_div_floor_algorithm_matches_floor_div():
    """RTL 的算法（含负数、-2^63、除数 1/2^k/全 1）与 `//` 逐条相同。"""
    stream_in, stream_out = _export(2000, 1)
    num = stream_in.columns["num"]
    den = stream_in.columns["den"]
    quo = stream_out.columns["quo"]
    for i in range(num.size):
        n, d = int(num[i]), int(den[i])
        got = _rtl_floor_div(n, d)
        assert got == int(quo[i]) == n // d, f"第 {i} 条 num={n} den={d}：期望 {n // d}，算得 {got}"

    # 极值单独补一遍（-2^63 的绝对值是 2^63，靠 64 位无符号运算才装得下）。
    for n in (0, 1, -1, 2, -2, (1 << 63) - 1, -(1 << 63), -(1 << 63) + 1):
        for d in (1, 2, 3, 7, 1 << 16, 1 << 31, (1 << 32) - 1):
            assert _rtl_floor_div(n, d) == n // d, f"num={n} den={d}"


# --------------------------------------------------------------------------- 需要 Questa

@pytest.fixture(scope="module")
def div_floor_run():
    if RTL_SIM_LEVEL != "all":
        pytest.skip("RTL 全量仿真：设置 SRU_RTL_SIM=all")
    if QUESTA is None:
        pytest.skip("没有 Questa")
    try:
        with Q.questa_session(wait_s=0):
            pass
    except Q.QuestaBusy:
        pytest.skip("Questa 正忙")
    rc = rtl_sim.run_case("div_floor", n=3000, seed=1, bp=50, wait_s=0)
    assert rc == 0
    return rc


def test_div_floor_sim(div_floor_run):
    assert div_floor_run == 0
