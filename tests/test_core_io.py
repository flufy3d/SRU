"""突发读适配（`sru_rd_adapt`）与根面片送入（`sru_patch_feed`）的仿真测试。

纯 Python 的记录格式与用例向量自洽在 `tests/test_patchrec.py`。这里只做：

1. RTL 自查：两个新模块里没有 `initial`、没有声明处赋初值、没有 `$readmem`（PR 区的规矩）。
2. 需要 Questa（没有设置 `SRU_RTL_SIM=all`、没有仿真器或仿真器正忙就跳过）：
   三个用例各跑一次（seed 1、bp 50），返回 0。

完整矩阵（种子 1 / 7 / 23 × 反压 0 / 50 / 80）见 `docs/board.md` 第 3.6 节。
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

from tools import rtl_sim
from tools.rtl import questa as Q

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()
RTL_SIM_LEVEL = os.environ.get("SRU_RTL_SIM", "")

CASES = ["rd_adapt_random", "patch_feed_teapot", "patch_feed_random"]

NEW_RTL = ["rtl/src/shell/sru_rd_adapt.sv", "rtl/src/top/sru_patch_feed.sv"]


# --------------------------------------------------------------------------- 纯 Python

def test_no_initial_or_decl_initializer():
    """PR 区的规矩：没有 initial、没有声明处赋初值、存储器不带初值。"""
    decl_assign = re.compile(r"^\s*(logic|reg|wire|bit)\b[^;:=]*=[^;]*;")
    for name in NEW_RTL:
        text = (REPO / name).read_text(encoding="utf-8")
        assert text.strip(), f"{name} 是空文件"
        for lineno, line in enumerate(text.splitlines(), 1):
            code = line.split("//")[0]
            assert not re.search(r"\binitial\b", code), \
                f"{name}:{lineno} 出现 initial：{line.strip()}"
            assert not re.search(r"\$readmem", code), \
                f"{name}:{lineno} 出现 $readmem：{line.strip()}"
            assert not decl_assign.search(code), \
                f"{name}:{lineno} 声明处赋初值：{line.strip()}"


def test_new_rtl_has_reset_on_state_registers():
    """状态、valid、计数器都在 rst 分支里赋值（粗查：都有 if (rst) 与 always_ff）。"""
    for name in NEW_RTL:
        text = (REPO / name).read_text(encoding="utf-8")
        assert "if (rst" in text, f"{name} 没有复位分支"
        assert "always_ff @(posedge clk" in text


def test_rd_adapt_has_no_r_valid_to_c_valid_path():
    """`c_valid` 不能直接由 `r_valid` 驱动（按文本粗查：c_valid 的赋值只来自寄存器）。"""
    text = (REPO / "rtl/src/shell/sru_rd_adapt.sv").read_text(encoding="utf-8")
    assert re.search(r"assign\s+c_valid\s*=\s*c_valid_r\s*;", text)
    assert not re.search(r"assign\s+c_valid\s*=[^;]*r_valid", text)
    assert re.search(r"assign\s+r_ready\s*=\s*!wd_valid\s*\|\|\s*rd_dat_ready\s*;", text)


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


@pytest.mark.parametrize("name", CASES)
def test_core_io_sim(name):
    _require_questa()
    assert rtl_sim.run_case(name, seed=1, bp=50, wait_s=0) == 0
