"""多路填充顶层 `sru_gbuf_lanes` 的测试。

两部分：

1. 纯 Python：24 个 `gbuf_lanes<N>_<场景>_<on|off>` 用例都登记了（顶层、默认条数、
   源文件、期望值复用同场景同 Hi-Z 开关的 `gbuf_hiz_*` 导出函数）。
2. 需要 Questa：`gbuf_lanes4_teapot_on` 前 6 个根面片跑一次仿真（没有设置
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

CASE = "gbuf_lanes4_teapot_on"

SCENES = ("teapot", "torus", "teapot_close", "torus_inside")
LANES = (1, 2, 4)
MODES = ("on", "off")

TOP = {
    (1, "off"): "tb_gbuf_lanes_1",
    (1, "on"):  "tb_gbuf_lanes_1_hiz",
    (2, "off"): "tb_gbuf_lanes_2",
    (2, "on"):  "tb_gbuf_lanes_2_hiz",
    (4, "off"): "tb_gbuf_lanes_4",
    (4, "on"):  "tb_gbuf_lanes_4_hiz",
}

NAMES = [f"gbuf_lanes{n}_{s}_{m}" for n in LANES for s in SCENES for m in MODES]


def test_gbuf_lanes_case_registration():
    assert len(NAMES) == 24
    for n in LANES:
        for scene in SCENES:
            for mode in MODES:
                name = f"gbuf_lanes{n}_{scene}_{mode}"
                assert name in CASES, f"缺少用例 {name}"
                case = CASES[name]
                assert case.top == TOP[(n, mode)]
                assert case.default_n == 0
                assert "rtl/src/top/sru_gbuf_lanes.sv" in case.sources
                assert "rtl/tb/top/tb_gbuf_lanes.sv" in case.sources
                assert "rtl/src/top/sru_gbuf_pipe.sv" not in case.sources
                assert "rtl/tb/top/tb_gbuf_pipe.sv" not in case.sources
                for src in case.sources:
                    assert (REPO / src).is_file(), f"{name} 缺少源文件 {src}"

                ref = f"gbuf_hiz_{scene}_{mode}"
                assert ref in CASES
                assert case.export is CASES[ref].export


# --------------------------------------------------------------------------- 需要 Questa

@pytest.fixture(scope="module")
def gbuf_lanes_run():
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


def test_gbuf_lanes_sim(gbuf_lanes_run):
    assert gbuf_lanes_run == 0
