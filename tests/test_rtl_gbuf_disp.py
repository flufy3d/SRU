"""正式资产带顶点位移的整帧（`sru_gbuf_pipe` 的 cfg_disp_en）对金模型的对拍测试。

两部分：

1. 纯 Python：三个 `gbuf_disp_*` 用例都已登记、顶层与源文件（含位移级的各子模块）
   齐全，配置流的记录布局与测试平台里写死的 LSB 常数一致。只查登记，不读资产、
   不渲染。
2. 需要 Questa：`gbuf_disp_face` 前 300 个面片跑一次仿真（没有设置
   `SRU_RTL_SIM=all`、没有正式资产、没有仿真器或仿真器正忙就跳过）。资产的前 300
   片在 face 机位的画面外（全部被剔除），这一帧是空的，只验证不会多出像素；真实的
   位移对照用 `gbuf_disp_upper / _face / _full` 的整帧跑。
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

from tools import rtl_sim
from tools.rtl import questa as Q
from tools.rtl import vec
from tools.rtl.cases import CASES
from tools.rtl.cases_gbuf_disp import (ASSET, CFG_FIELDS, CFG_LSB,
                                       CFG_RECORD_BYTES)

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()
RTL_SIM_LEVEL = os.environ.get("SRU_RTL_SIM", "")

CASE = "gbuf_disp_face"
DISP_CASES = ("gbuf_disp_upper", "gbuf_disp_face", "gbuf_disp_full")
TB = "rtl/tb/top/tb_gbuf_pipe.sv"


def test_gbuf_disp_case_registration():
    for name in DISP_CASES:
        case = CASES[name]
        assert case.top == "tb_gbuf_pipe_disp"
        assert case.default_n == 0
        assert case.sources[0] == "rtl/src/common/sru_pkg.sv"
        for src in ("rtl/src/top/sru_gbuf_pipe.sv", "rtl/src/dice/sru_quad_front.sv",
                    "rtl/src/tex/sru_vertex_disp.sv", "rtl/src/tex/sru_tex_loader.sv",
                    "rtl/src/tex/sru_tex_sample.sv", "rtl/src/tex/sru_disp_select.sv",
                    "rtl/src/tex/sru_displace.sv", "rtl/src/stitch/sru_stitch.sv", TB):
            assert src in case.sources, f"{name} 缺少源文件 {src}"
        for src in case.sources:
            assert (REPO / src).is_file(), f"{name} 缺少源文件 {src}"


def test_gbuf_disp_cfg_layout():
    """配置流的记录布局与 rtl/tb/top/tb_gbuf_pipe.sv 里写死的常数一致。"""
    assert vec.record_bytes(CFG_FIELDS) == CFG_RECORD_BYTES
    lsb = {d["name"]: d["lsb"] for d in vec.field_layout(CFG_FIELDS)}
    assert lsb == CFG_LSB

    text = (REPO / TB).read_text(encoding="utf-8")
    got = {name.lower(): int(value) for name, value in re.findall(
        r"localparam int CFG_(\w+)_LSB\s*=\s*(\d+);", text)}
    assert got == CFG_LSB
    rb = re.search(r"localparam int CFG_RB\s*=\s*(\d+);", text)
    assert rb is not None and int(rb.group(1)) == CFG_RECORD_BYTES
    assert "parameter int DISP_EN   = 0" in text
    assert "module tb_gbuf_pipe_disp" in text


# --------------------------------------------------------------------------- 需要 Questa

@pytest.fixture(scope="module")
def gbuf_disp_run():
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
    rc = rtl_sim.run_case(CASE, n=300, seed=1, bp=50, wait_s=0)
    assert rc == 0
    return rc


def test_gbuf_disp_sim(gbuf_disp_run):
    assert gbuf_disp_run == 0


def test_gbuf_owner_cases_registered():
    """属主复制打开的三个整帧用例已登记，源文件表里有 sru_owner_buf。"""
    for cam in ("upper", "face", "full"):
        case = CASES[f"gbuf_owner_{cam}"]
        assert case.top == "tb_gbuf_pipe_disp"
        assert "rtl/src/stitch/sru_owner_buf.sv" in case.sources
    names = [f.name for f in CFG_FIELDS]
    assert names[-2:] == ["owner_en", "color_en"]
    for cam in ("upper", "face", "full"):
        assert "rtl/src/tex/sru_frag_color.sv" in CASES[f"gbuf_color_{cam}"].sources
