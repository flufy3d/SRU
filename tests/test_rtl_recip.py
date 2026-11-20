"""倒数单元：金模型 `reciprocal` 与 RTL `sru_recip` 的测试。

纯 Python 部分始终跑；需要 Questa 的部分在没有仿真器或仿真器正忙时跳过，
整个文件只在 module 级夹具里启动一次仿真。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sru.core import golden
from tools import rtl_sim
from tools.rtl import questa as Q
from tools.rtl.cases import CASES

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()


# --------------------------------------------------------------------------- 纯 Python

def test_recip_case_sources():
    case = CASES["recip"]
    assert case.top == "tb_recip"
    assert case.default_n == 200000
    for src in case.sources:
        assert (REPO / src).is_file(), f"缺少源文件 {src}"


def test_recip_export():
    """n = 2000：lut 流是 256 项表，in 流前几条是边界值，期望与逐个标量调用一致。"""
    ins, exps = CASES["recip"].export({"n": 2000, "seed": 1})
    assert [s.arg for s in ins] == ["lut", "in"]
    assert [s.arg for s in exps] == ["out"]
    lut, stream_in = ins
    stream_out = exps[0]

    assert np.array_equal(lut.columns["addr"], np.arange(1 << golden.RECIP_LUT_INDEX_BITS))
    assert np.array_equal(lut.columns["data"], golden.RECIP_LUT)
    assert lut.source == "sru.core.golden.RECIP_LUT"

    d = stream_in.columns["d"]
    n = len(d)
    assert n == 2000
    assert list(d[:5]) == [0, 1, 2, 3, (1 << golden.RECIP_INPUT_MAX_BITS) - 1]
    for k in range(1, golden.RECIP_INPUT_MAX_BITS):
        pos = 5 + (k - 1) * 3
        assert list(d[pos:pos + 3]) == [(1 << k) - 1, 1 << k, (1 << k) + 1]
    assert np.array_equal(stream_in.columns["tag"], np.arange(n))
    assert np.array_equal(stream_out.columns["tag"], np.arange(n))
    assert int(d.min()) == 0 and int(d.max()) < (1 << golden.RECIP_INPUT_MAX_BITS)

    r = stream_out.columns["r"]
    s = stream_out.columns["s"]
    assert len(r) == n and len(s) == n
    assert int(r.max()) < (1 << 25)
    assert int(s.min()) >= 1 and int(s.max()) <= 51
    for i in range(0, n, n // 200):
        want_r, want_s = golden.reciprocal(int(d[i]))
        assert int(r[i]) == want_r, f"第 {i} 条 d={int(d[i])} 的 r"
        assert int(s[i]) == want_s, f"第 {i} 条 d={int(d[i])} 的 s"


# --------------------------------------------------------------------------- 需要 Questa

@pytest.fixture(scope="module")
def recip_run(rtl_sim_level):
    if rtl_sim_level != "all":
        pytest.skip("RTL 全量仿真：设置 SRU_RTL_SIM=all")
    if QUESTA is None:
        pytest.skip("没有 Questa")
    try:
        with Q.questa_session(wait_s=0):
            pass
    except Q.QuestaBusy:
        pytest.skip("Questa 正忙")
    rc = rtl_sim.run_case("recip", n=3000, seed=1, bp=50, wait_s=0)
    assert rc == 0
    return rc


def test_recip_sim(recip_run):
    assert recip_run == 0
