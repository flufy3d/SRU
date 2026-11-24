"""外壳 PCIe 端口单元 `sru_shell_port` 的用例登记与仿真测试。

分三部分：

1. 纯 Python（始终跑）：用例登记检查（`tools/rtl/cases_shell_port.py` 的
   11 个名字、顶层、源文件）、自检式测试平台不导出向量、10 个测试的顶层模块
   都在 `rtl/tb/shell/tb_shell_port.sv` 里、复制文件头有来源与改动说明。
2. 需要 Questa（没有设置 `SRU_RTL_SIM=all`、没有仿真器或仿真器正忙就跳过）：
   跑 `shell_port_all`（10 个测试）一次，seed 1、bp 50，返回 0。
3. 完整的 10 项 × 种子 1 / 7 / 23 矩阵是手工跑的，数字见 docs/board.md 3.4 节。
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

EXPECTED_TOPS = {
    "shell_port_all": "tb_shell_port_all",
    "shell_port_contract": "tb_shell_port_contract",
    "shell_port_h2d_a": "tb_shell_port_h2d_a",
    "shell_port_ddr_loop": "tb_shell_port_ddr_loop",
    "shell_port_chunk_wrap": "tb_shell_port_chunk_wrap",
    "shell_port_unaligned": "tb_shell_port_unaligned",
    "shell_port_pattern": "tb_shell_port_pattern",
    "shell_port_alt_read": "tb_shell_port_alt_read",
    "shell_port_simult": "tb_shell_port_simult",
    "shell_port_status": "tb_shell_port_status",
    "shell_port_abort": "tb_shell_port_abort",
}

COPIED_FILES = [
    "rtl/src/shell/sru_dma_pkg.sv",
    "rtl/src/shell/sru_dma_engine.sv",
    "rtl/src/shell/sru_dma_pattern.sv",
    "rtl/src/shell/sru_shell_port.sv",
]


def test_shell_port_cases_registered():
    for name, top in EXPECTED_TOPS.items():
        assert name in CASES, f"没有登记用例 {name}"
        case = CASES[name]
        assert case.name == name
        assert case.top == top
        assert case.default_n == 1
        assert case.sources, f"{name} 没有源文件"
        for src in case.sources:
            assert (REPO / src).is_file(), f"{name} 缺少源文件 {src}"
        assert "rtl/src/shell/sru_shell_port.sv" in case.sources
        assert "rtl/tb/shell/tb_shell_port.sv" in case.sources
        ins, exps = case.export({"n": 1, "seed": 1})
        assert ins == [] and exps == [], "自检式测试平台不应导出向量"

    # 只有 all 之外的 10 个顶层各对应一项测试，名字不能漏、不能重。
    assert len(EXPECTED_TOPS) == 11


def test_shell_port_testbenches_present():
    text = (REPO / "rtl/tb/shell/tb_shell_port.sv").read_text(encoding="utf-8")
    for top in EXPECTED_TOPS.values():
        assert f"module {top}" in text, f"tb_shell_port.sv 里没有 {top}"
    for name in ("contract", "h2d_ddr_a", "ddr_loopback_b", "chunk_wrap",
                 "unaligned", "pattern", "alt_read", "simultaneous",
                 "status_record", "abort"):
        assert f'begin_test("{name}")' in text, f"tb 里没有测试 {name}"


def test_copied_file_headers():
    for path in COPIED_FILES:
        text = (REPO / path).read_text(encoding="utf-8")
        assert "MS-FPGA1768-Hardware-Lab" in text, f"{path} 缺来源仓库"
        assert "3c131eb" in text, f"{path} 缺对方仓库提交"
        assert "2026-11-24" in text, f"{path} 缺复制日期"
        assert "2026-11-20" in text, f"{path} 缺板卡实测日期"


def test_package_and_module_names():
    pkg = (REPO / "rtl/src/shell/sru_dma_pkg.sv").read_text(encoding="utf-8")
    assert "package sru_dma_pkg;" in pkg
    assert "function automatic logic [31:0] pat_dw" in pkg
    assert "function automatic logic [255:0] pat_beat" in pkg

    engine = (REPO / "rtl/src/shell/sru_dma_engine.sv").read_text(encoding="utf-8")
    assert "module sru_dma_dir" in engine
    assert "module sru_dma_txs_writer" in engine
    assert "import sru_dma_pkg::*;" in engine

    pattern = (REPO / "rtl/src/shell/sru_dma_pattern.sv").read_text(encoding="utf-8")
    assert "module sru_dma_pattern" in pattern
    assert "module sru_dma_checker" in pattern

    port = (REPO / "rtl/src/shell/sru_shell_port.sv").read_text(encoding="utf-8")
    assert "module sru_shell_port" in port
    assert "sru_dma_ddr u_ddr" in port
    assert "sru_dma_dir #(.IS_WRITE(1'b0)) u_h2d" in port
    assert "sru_dma_dir #(.IS_WRITE(1'b1)) u_d2h" in port


# --------------------------------------------------------------------------- 需要 Questa

def _require_questa() -> None:
    if RTL_SIM_LEVEL != "all":
        pytest.skip("RTL 全量仿真：设置 SRU_RTL_SIM=all")
    if QUESTA is None:
        pytest.skip("没有 Questa")
    try:
        with Q.questa_session(wait_s=0):
            pass
    except Q.QuestaBusy:
        pytest.skip("Questa 正忙")


def test_shell_port_all_sim():
    _require_questa()
    assert rtl_sim.run_case("shell_port_all", seed=1, bp=50, wait_s=0) == 0
