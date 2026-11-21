"""多路填充顶层打开位移 / 属主复制 / 颜色的整帧对拍测试。

两部分：

1. 纯 Python：18 个 `gbuf_lanes<N>_color_<机位>_<on|off>` 用例都已登记（顶层、
   默认条数、源文件表），配置流布局与测试平台里写死的常数一致。只查登记与文件，
   不读资产、不渲染。
2. 需要 Questa：`gbuf_lanes2_color_upper_off` 前 600 个面片跑一次仿真（没有设置
   `SRU_RTL_SIM=all`、没有正式资产、没有仿真器或仿真器正忙就跳过）。
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

from tools import rtl_sim
from tools.rtl import questa as Q
from tools.rtl.cases import CASES
from tools.rtl.cases_gbuf_disp import ASSET, CFG_LSB, CFG_RECORD_BYTES

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()
RTL_SIM_LEVEL = os.environ.get("SRU_RTL_SIM", "")

CASE = "gbuf_lanes2_color_upper_off"
TB = "rtl/tb/top/tb_gbuf_lanes.sv"

LANES = (1, 2, 4)
CAMERAS = ("upper", "face", "full")
MODES = ("on", "off")

TOP = {
    (1, "off"): "tb_gbuf_lanes_1_disp",
    (1, "on"):  "tb_gbuf_lanes_1_disp_hiz",
    (2, "off"): "tb_gbuf_lanes_2_disp",
    (2, "on"):  "tb_gbuf_lanes_2_disp_hiz",
    (4, "off"): "tb_gbuf_lanes_4_disp",
    (4, "on"):  "tb_gbuf_lanes_4_disp_hiz",
}

NAMES = [f"gbuf_lanes{n}_color_{cam}_{mode}"
         for n in LANES for cam in CAMERAS for mode in MODES]


def test_gbuf_lanes_color_case_registration():
    assert len(NAMES) == 18
    for n in LANES:
        for cam in CAMERAS:
            for mode in MODES:
                name = f"gbuf_lanes{n}_color_{cam}_{mode}"
                assert name in CASES, f"缺少用例 {name}"
                case = CASES[name]
                assert case.top == TOP[(n, mode)]
                assert case.default_n == 0
                for src in ("rtl/src/top/sru_gbuf_lanes.sv",
                            "rtl/tb/top/tb_gbuf_lanes.sv",
                            "rtl/tb/top/tb_gbuf_pipe_ddr.sv",
                            "rtl/src/stitch/sru_owner_buf.sv",
                            "rtl/src/tex/sru_frag_color.sv",
                            "rtl/src/tex/sru_rd_arb.sv"):
                    assert src in case.sources, f"{name} 缺少源文件 {src}"
                assert "rtl/src/top/sru_gbuf_pipe.sv" not in case.sources
                assert "rtl/tb/top/tb_gbuf_pipe.sv" not in case.sources
                for src in case.sources:
                    assert (REPO / src).is_file(), f"{name} 缺少源文件 {src}"

                # 期望值：与单路颜色用例同一套导出函数（同机位、owner + color）。
                assert f"gbuf_color_{cam}" in CASES
                assert case.export is not CASES[f"gbuf_color_{cam}"].export


def test_gbuf_lanes_color_cfg_layout():
    """配置流的记录布局与 rtl/tb/top/tb_gbuf_lanes.sv 里写死的常数一致。"""
    assert CFG_RECORD_BYTES == 16
    assert CFG_LSB == {"disp_en": 120, "tex_base": 88, "dir_words": 56,
                       "bnd_base": 24, "owner_en": 16, "color_en": 8}

    text = (REPO / TB).read_text(encoding="utf-8")
    got = {name.lower(): int(value) for name, value in re.findall(
        r"localparam int CFG_(\w+)_LSB\s*=\s*(\d+);", text)}
    assert got == CFG_LSB
    rb = re.search(r"localparam int CFG_RB\s*=\s*(\d+);", text)
    assert rb is not None and int(rb.group(1)) == CFG_RECORD_BYTES
    assert "parameter int DISP_EN   = 0" in text
    for top in TOP.values():
        assert f"module {top}" in text

    # 多路顶层的颜色统计是各路之和，端口是 32 位。
    src = (REPO / "rtl/src/top/sru_gbuf_lanes.sv").read_text(encoding="utf-8")
    assert "output logic [31:0]             st_color_loads" in src
    assert "output logic [31:0]             st_color_wait" in src
    assert "sru_rd_arb #(.N(LANES + 1))" in src


# --------------------------------------------------------------------------- 需要 Questa

@pytest.fixture(scope="module")
def gbuf_lanes_color_run():
    if RTL_SIM_LEVEL != "all":
        pytest.skip("RTL 全量仿真：设置 SRU_RTL_SIM=all")
    if QUESTA is None:
        pytest.skip("没有 Questa")
    if not ASSET.is_file():
        pytest.skip("没有正式资产 tmp/m41_shade.sru")
    try:
        with Q.questa_session(wait_s=0):
            pass
    except Q.QuestaBusy:
        pytest.skip("Questa 正忙")
    rc = rtl_sim.run_case(CASE, n=600, seed=1, bp=50, wait_s=0)
    assert rc == 0
    return rc


def test_gbuf_lanes_color_sim(gbuf_lanes_color_run):
    assert gbuf_lanes_color_run == 0
