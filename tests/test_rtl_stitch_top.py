"""缝合单元顶层（`sru_stitch`）的测试。

两部分：

1. 纯 Python（小分辨率 200x150，不到 1 秒）：用例登记齐全；导出的期望输出条数等于
   `stitch_stream.build_stream` 的三角形数（导出自带逐位对账，这里再单独断言一次），
   并且小规模用例里既有角落三角形也有 `pid / local / pad` 字段。
2. 需要 Questa 的仿真（`SRU_RTL_SIM` 不是 `all`、没有仿真器或仿真器正忙就跳过）：
   `stitch_top_teapot` 跑一次 800x600 的全量用例，返回 0。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from tools import rtl_sim
from tools.rtl import cases_stitch_top as C
from tools.rtl import questa as Q
from tools.rtl.cases import CASES

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()
RTL_SIM_LEVEL = os.environ.get("SRU_RTL_SIM", "")


# --------------------------------------------------------------------------- 用例登记


def test_stitch_top_case_registration():
    names = {f"stitch_top_{n}" for n in
             ("teapot", "torus", "teapot_close", "torus_inside")}
    assert names <= set(CASES)
    for name in names:
        case = CASES[name]
        assert case.top == "tb_stitch_top"
        assert case.default_n == 0
        for src in case.sources:
            assert (REPO / src).is_file(), f"{name} 缺少源文件 {src}"
    assert (REPO / "rtl/src/stitch/sru_stitch.sv").is_file()
    assert (REPO / "rtl/tb/stitch/tb_stitch_top.sv").is_file()
    out = C.OUT_FIELDS
    assert [f.name for f in out[:1]] == ["keep"]
    assert [f.name for f in out[-4:]] == ["pid", "local", "corner", "pad"]
    assert CASES["stitch_top_teapot"].export.__name__ == "_run"


# --------------------------------------------------------------------------- 纯 Python


@pytest.fixture(scope="module")
def small():
    """200x150 的近景茶壶：三角形、角落三角形都有，跑一次共用。"""
    return C.build_streams("teapot_close", (0.0, 1.2, 2.0), (0.0, 0.0, 0.0),
                           200, 150, 0, "test")


def test_export_triangle_count_matches_build_stream(small):
    _ins, outs, stats = small
    out = outs[0]
    assert stats["triangles"] > 0
    # 导出的记录条数 = build_stream 追加的三角形数
    assert stats["records"] == stats["triangles"]
    assert len(out.columns["keep"]) == stats["triangles"]
    assert stats["corners"] > 0, "小规模用例里没有角落三角形"
    assert stats["pairs"] > 0


def test_export_columns_self_consistent(small):
    _ins, outs, stats = small
    cols = outs[0].columns
    n = stats["triangles"]
    assert int(np.sum(cols["corner"])) == stats["corners"]
    # keep = 三个顶点的 dvalid 都为真；这四个机位里没有深度无效的边界顶点
    assert set(np.unique(cols["keep"])) == {1}
    assert set(np.unique(cols["pad"])) == {1}
    # 角点 0 = 角点 3 = apex
    assert np.array_equal(cols["x0"], cols["x3"])
    assert np.array_equal(cols["y0"], cols["y3"])
    assert np.array_equal(cols["d0"], cols["d3"])
    # pid / local 在导出范围内
    assert int(cols["pid"].max()) < 32
    assert int(cols["local"].max()) >= 1
    assert all(len(cols[name]) == n for name in cols)


# --------------------------------------------------------------------------- 需要 Questa


@pytest.fixture(scope="module")
def stitch_top_run():
    if RTL_SIM_LEVEL != "all":
        pytest.skip("RTL 全量仿真：设置 SRU_RTL_SIM=all")
    if QUESTA is None:
        pytest.skip("没有 Questa")
    try:
        with Q.questa_session(wait_s=0):
            pass
    except Q.QuestaBusy:
        pytest.skip("Questa 正忙")
    return rtl_sim.run_case("stitch_top_teapot", n=0, seed=1, bp=50, wait_s=0)


def test_stitch_top_sim(stitch_top_run):
    assert stitch_top_run == 0
