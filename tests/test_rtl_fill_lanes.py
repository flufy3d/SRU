"""多路填充（`sru_fill_lane`，LANES > 1）的测试。

两部分：

1. 纯 Python：3 个 `fill_lanes*` 用例的登记（顶层、默认条数、源文件、期望值复用
   `gbuf_pipe_*` 的导出函数）。
2. 需要 Questa：`fill_lanes4_teapot` 前 6 个根面片跑一次仿真（没有设置
   `SRU_RTL_SIM=all`、没有仿真器或仿真器正忙就跳过）。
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

CASE = "fill_lanes4_teapot"

# (用例名, 顶层, 期望值来源)
NAMES = [
    ("fill_lanes2_teapot", "tb_fill_lanes2", "gbuf_pipe_teapot"),
    ("fill_lanes4_teapot", "tb_fill_lanes4", "gbuf_pipe_teapot"),
    ("fill_lanes4_torus_inside", "tb_fill_lanes4", "gbuf_pipe_torus_inside"),
]


def test_fill_lanes_case_registration():
    for name, top, ref in NAMES:
        assert name in CASES
        case = CASES[name]
        assert case.top == top
        assert case.default_n == 0
        assert case.export is CASES[ref].export
        for src in ("rtl/src/fill/sru_lane_map.sv",
                    "rtl/src/dice/sru_quad_front.sv",
                    "rtl/src/fill/sru_fill_lane.sv",
                    "rtl/tb/fill/tb_fill_lanes.sv"):
            assert src in case.sources, f"{name} 缺少源文件 {src}"
        for src in case.sources:
            assert (REPO / src).is_file(), f"{name} 缺少源文件 {src}"


# --------------------------------------------------------------------------- 需要 Questa

@pytest.fixture(scope="module")
def fill_lanes_run():
    if RTL_SIM_LEVEL != "all":
        pytest.skip("RTL 全量仿真：设置 SRU_RTL_SIM=all")
    if QUESTA is None:
        pytest.skip("没有 Questa")
    try:
        with Q.questa_session(wait_s=0):
            pass
    except Q.QuestaBusy:
        pytest.skip("Questa 正忙")
    rc = rtl_sim.run_case(CASE, n=6, seed=1, bp=50, wait_s=0)
    assert rc == 0
    return rc


def test_fill_lanes_sim(fill_lanes_run):
    assert fill_lanes_run == 0
