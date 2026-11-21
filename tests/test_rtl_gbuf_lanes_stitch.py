"""多路填充顶层 `sru_gbuf_lanes` 打开缝合的测试。

两部分：

1. 纯 Python：七个 `gbuf_lanes{1,2,4}_stitch_*` 用例都登记了（顶层、默认条数、
   源文件、期望值复用对应的单路 `gbuf_stitch_*` 导出函数），根面片记录带邻接表。
2. 需要 Questa：`gbuf_lanes4_stitch_teapot` 前 6 个根面片跑一次仿真（没有设置
   `SRU_RTL_SIM=all`、没有仿真器或仿真器正忙就跳过）。
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tools import rtl_sim
from tools.rtl import questa as Q
from tools.rtl.cases import CASES
from tools.rtl.cases_gbuf_pipe import GBUF_IN_FIELDS_STITCH

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()
RTL_SIM_LEVEL = os.environ.get("SRU_RTL_SIM", "")

CASE = "gbuf_lanes4_stitch_teapot"

# (用例名, 路数, 顶层, 单路缝合参考用例)
STITCH_CASES = (
    ("gbuf_lanes1_stitch_teapot", 1, "tb_gbuf_lanes_1_stitch",
     "gbuf_stitch_teapot"),
    ("gbuf_lanes2_stitch_teapot", 2, "tb_gbuf_lanes_2_stitch",
     "gbuf_stitch_teapot"),
    ("gbuf_lanes4_stitch_teapot", 4, "tb_gbuf_lanes_4_stitch",
     "gbuf_stitch_teapot"),
    ("gbuf_lanes4_stitch_teapot_close", 4, "tb_gbuf_lanes_4_stitch",
     "gbuf_stitch_teapot_close"),
    ("gbuf_lanes4_stitch_torus", 4, "tb_gbuf_lanes_4_stitch",
     "gbuf_stitch_torus"),
    ("gbuf_lanes4_stitch_torus_inside", 4, "tb_gbuf_lanes_4_stitch",
     "gbuf_stitch_torus_inside"),
    ("gbuf_lanes4_stitch_teapot_hiz", 4, "tb_gbuf_lanes_4_stitch_hiz",
     "gbuf_stitch_teapot_hiz"),
)


def test_gbuf_lanes_stitch_case_registration():
    assert len(STITCH_CASES) == 7
    for name, _lanes, top, ref in STITCH_CASES:
        assert name in CASES, f"缺少用例 {name}"
        case = CASES[name]
        assert case.top == top
        assert case.default_n == 0
        assert "rtl/src/top/sru_gbuf_lanes.sv" in case.sources
        assert "rtl/tb/top/tb_gbuf_lanes.sv" in case.sources
        assert "rtl/src/top/sru_gbuf_pipe.sv" not in case.sources
        assert "rtl/tb/top/tb_gbuf_pipe.sv" not in case.sources
        for src in ("rtl/src/stitch/sru_stitch.sv", "rtl/src/stitch/sru_edge_capture.sv",
                    "rtl/src/stitch/sru_stitch_dir.sv", "rtl/src/stitch/sru_stitch_pair.sv"):
            assert src in case.sources, f"{name} 缺少源文件 {src}"
        for src in case.sources:
            assert (REPO / src).is_file(), f"{name} 缺少源文件 {src}"

        assert ref in CASES
        assert case.export is CASES[ref].export

    names = [f.name for f in GBUF_IN_FIELDS_STITCH]
    assert names[:10] == ["pid", "eid0", "eid1", "eid2", "eid3",
                          "flip", "count0", "count1", "count2", "count3"]


# --------------------------------------------------------------------------- 需要 Questa

@pytest.fixture(scope="module")
def gbuf_lanes_stitch_run():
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


def test_gbuf_lanes_stitch_sim(gbuf_lanes_stitch_run):
    assert gbuf_lanes_stitch_run == 0
