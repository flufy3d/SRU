"""带缝合的 G-buffer 通路（`sru_gbuf_pipe` 的 cfg_stitch_en）对金模型的对拍测试。

两部分：

1. 纯 Python：五个 `gbuf_stitch_*` 用例都已登记，顶层与源文件（含缝合单元的三个
   子模块）齐全，根面片记录带邻接表的三个字段。只查登记，不导出向量。
2. 需要 Questa：`gbuf_stitch_teapot` 前 6 个根面片跑一次仿真（没有设置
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

CASE = "gbuf_stitch_teapot"
STITCH_CASES = (
    "gbuf_stitch_teapot",
    "gbuf_stitch_torus",
    "gbuf_stitch_teapot_close",
    "gbuf_stitch_torus_inside",
    "gbuf_stitch_teapot_hiz",
)


def test_gbuf_stitch_case_registration():
    for name in STITCH_CASES:
        case = CASES[name]
        assert case.default_n == 0
        assert case.sources[0] == "rtl/src/common/sru_pkg.sv"
        for src in ("rtl/src/top/sru_gbuf_pipe.sv", "rtl/src/stitch/sru_stitch.sv",
                    "rtl/src/stitch/sru_edge_capture.sv", "rtl/src/stitch/sru_stitch_dir.sv",
                    "rtl/src/stitch/sru_stitch_pair.sv",
                    "rtl/tb/top/tb_gbuf_pipe.sv"):
            assert src in case.sources, f"{name} 缺少源文件 {src}"
        for src in case.sources:
            assert (REPO / src).is_file(), f"{name} 缺少源文件 {src}"

    for name in ("gbuf_stitch_teapot", "gbuf_stitch_torus",
                 "gbuf_stitch_teapot_close", "gbuf_stitch_torus_inside"):
        assert CASES[name].top == "tb_gbuf_pipe_stitch"
    assert CASES["gbuf_stitch_teapot_hiz"].top == "tb_gbuf_pipe_stitch_hiz"

    names = [f.name for f in GBUF_IN_FIELDS_STITCH]
    assert names[:10] == ["pid", "eid0", "eid1", "eid2", "eid3",
                          "flip", "count0", "count1", "count2", "count3"]


# --------------------------------------------------------------------------- 需要 Questa

@pytest.fixture(scope="module")
def gbuf_stitch_run():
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


def test_gbuf_stitch_sim(gbuf_stitch_run):
    assert gbuf_stitch_run == 0
