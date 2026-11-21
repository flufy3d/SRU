"""端到端整帧（RTL 填充 → RTL 着色 → 成品帧写出）的对拍测试。

纯 Python 部分始终跑（不读资产、不渲染、不启动仿真，合计远小于 0.5 秒）：

- 三个 `frame_e2e_*` 用例已登记，顶层、默认 n、源文件表齐全（三段模块都在）；
- 测试平台里的位移配置布局与 `cases_gbuf_disp` 一致，三路输出流与
  `tools.rtl.cases_frame_e2e` 的字段定义一致；
- 帧缓冲的期望字布局（一行 50 字、一帧 30000 字、基址 0）与测试平台的常数一致。

需要 Questa 的部分只在 `SRU_RTL_SIM=all`、有正式资产、仿真器空闲时跑：
`frame_e2e_upper --n 600`（前 600 片，三路逐位一致）。
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

from tools import rtl_sim
from tools.rtl import cases_frame_e2e as CE
from tools.rtl import questa as Q
from tools.rtl import vec
from tools.rtl.cases import CASES
from tools.rtl.cases_gbuf_disp import CFG_LSB, CFG_RECORD_BYTES, CFG_FIELDS

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()
RTL_SIM_LEVEL = os.environ.get("SRU_RTL_SIM", "")

CASE = "frame_e2e_upper"
CASES_ALL = ("frame_e2e_upper", "frame_e2e_face", "frame_e2e_full")
TB = "rtl/tb/top/tb_frame_e2e.sv"
ASSET = REPO / "tmp" / "m41_shade.sru"


def test_frame_e2e_case_registration():
    for name in CASES_ALL:
        assert name in CASES, f"没有登记用例 {name}"
        case = CASES[name]
        assert case.name == name
        assert case.top == "tb_frame_e2e"
        assert case.default_n == 0
        for src in ("rtl/src/top/sru_gbuf_pipe.sv", "rtl/src/shade/sru_shade.sv",
                    "rtl/src/tex/sru_frame_writer.sv", "rtl/tb/top/tb_gbuf_pipe_ddr.sv",
                    "rtl/src/common/sru_normalize_core.sv", "rtl/src/common/sru_rsqrt.sv", TB):
            assert src in case.sources, f"{name} 缺少源文件 {src}"
        # tb_gbuf_pipe.sv 是别的顶层，不要编进这个用例（会多一个 800x600 的顶层）。
        assert "rtl/tb/top/tb_gbuf_pipe.sv" not in case.sources
        for src in case.sources:
            assert (REPO / src).is_file(), f"{name} 缺少源文件 {src}"


def test_frame_e2e_tb_wiring():
    """测试平台里三段相连、三路输出、统计打印都在。"""
    text = (REPO / TB).read_text(encoding="utf-8")
    assert "module tb_frame_e2e" in text
    for inst in ("sru_gbuf_pipe ", "sru_shade ", "sru_frame_writer ",
                 "tb_gbuf_pipe_ddr "):
        assert inst in text, f"测试平台里没有实例化 {inst.strip()}"

    # 位移配置的记录布局与 tb_gbuf_pipe.sv / cases_gbuf_disp.py 一致。
    got = {name.lower(): int(value) for name, value in re.findall(
        r"localparam int CFG_(\w+)_LSB\s*=\s*(\d+);", text)}
    assert got == CFG_LSB
    rb = re.search(r"localparam int CFG_RB\s*=\s*(\d+);", text)
    assert rb is not None and int(rb.group(1)) == CFG_RECORD_BYTES

    # 三路输出流的 plusarg 名与统计行。
    for arg in ("gb", "rgb", "fb"):
        assert re.search(rf'ARG\("{arg}"\)', text), f"没有 {arg} 输出流"
    assert "TB_STAT render_cycles=" in text
    assert "shade_cycles=" in text
    assert "wr_cmds=" in text
    assert "wr_words=" in text


def test_frame_e2e_expected_layout():
    """期望输出的字段与帧缓冲布局常数。"""
    from tools.rtl import cases_shade as CS

    assert ["addr", "filled", "depth", "word"] == [f.name for f in CE.OUT_FIELDS]
    assert ["addr", "r", "g", "b"] == [f.name for f in CE.RGB_FIELDS]
    assert ["addr", "data"] == [f.name for f in CE.FB_FIELDS]
    assert CE.WIDTH == 800 and CE.HEIGHT == 600
    assert CE.ROW_WORDS == 50 and CE.FRAME_WORDS == 30000
    assert CE.FB_BASE == 0
    # 着色配置流沿用 cases_shade 的字段表（用例里只把 arg 改成 scfg）。
    assert CE._shade_cfg.__module__ == "tools.rtl.cases_shade"
    assert CS.CFG_FIELDS[0].name == "l0x"
    assert CS.CFG_FIELDS[-1].name == "unlit_eyes"
    assert vec.record_bytes(CFG_FIELDS) == CFG_RECORD_BYTES


# --------------------------------------------------------------------------- 需要 Questa

@pytest.fixture(scope="module")
def frame_e2e_run():
    if RTL_SIM_LEVEL != "all":
        pytest.skip("RTL 全量仿真：设置 SRU_RTL_SIM=all")
    if QUESTA is None:
        pytest.skip("没有 Questa")
    if not ASSET.is_file():
        pytest.skip(f"缺少资产 {ASSET.relative_to(REPO).as_posix()}")
    try:
        with Q.questa_session(wait_s=0):
            pass
    except Q.QuestaBusy:
        pytest.skip("Questa 正忙")
    return rtl_sim.run_case(CASE, n=600, seed=1, bp=50, wait_s=0)


def test_frame_e2e_sim(frame_e2e_run):
    assert frame_e2e_run == 0
