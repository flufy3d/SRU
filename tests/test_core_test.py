"""测试核心（`sru_core_test`）与突发写适配（`sru_wr_adapt`）的仿真测试。

纯 Python 的图案、用例登记与向量自洽在 `tests/test_board_pattern.py`。这里只做：

1. RTL 自查：两个新模块里没有 `initial`、没有声明处赋初值（PR 区的规矩）。
2. 需要 Questa（没有设置 `SRU_RTL_SIM=all`、没有仿真器或仿真器正忙就跳过）：
   七个用例各跑一次（seed 1、bp 50），返回 0。测试平台自己核对寄存器读值、
   延迟合理范围、帧缓冲 30000 个字与 `framebuf.pack_frame(pattern.frame)` 逐位一致
   （`rtl_sim` 比较 `frame` 输出流）。

完整矩阵（种子 1 / 7 / 23 × 反压 0 / 50 / 80）见 `docs/board.md` 第 3.5 节。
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

CASES = ["core_test_rw", "core_test_be", "core_test_lat", "core_test_frame",
         "core_test_fault", "core_test_abort", "wr_adapt_random"]

NEW_RTL = ["rtl/src/top/sru_core_test.sv", "rtl/src/shell/sru_wr_adapt.sv"]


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
    """状态、valid、计数器都在 rst 分支里赋值（粗查：两个模块都有 if (rst) 分支）。"""
    for name in NEW_RTL:
        text = (REPO / name).read_text(encoding="utf-8")
        assert "if (rst" in text, f"{name} 没有复位分支"
        assert "always_ff @(posedge clk" in text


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
def test_core_test_sim(name):
    _require_questa()
    assert rtl_sim.run_case(name, seed=1, bp=50, wait_s=0) == 0
