"""片段颜色级（`sru_frag_color`）的测试。

两部分：

1. 纯 Python（不读资产、不渲染）：用例登记表与源文件表。
2. 需要 Questa（`SRU_RTL_SIM` 不是 `all`、没有仿真器或仿真器正忙时跳过）：
   `frag_color_small` 返回 0。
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


# --------------------------------------------------------------------------- 纯 Python

def test_case_registration():
    for name, default_n in (("frag_color_asset", 20000),
                            ("frag_color_bypass", 20000),
                            ("frag_color_small", 0)):
        assert name in CASES
        assert CASES[name].top == "tb_frag_color"
        assert CASES[name].default_n == default_n
        assert CASES[name].export is not None
        for src in CASES[name].sources:
            assert (REPO / src).is_file(), f"{name} 缺少源文件 {src}"
        assert "rtl/src/tex/sru_frag_color.sv" in CASES[name].sources
        assert "rtl/tb/tex/tb_frag_color.sv" in CASES[name].sources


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


def test_frag_color_small_sim():
    _require_questa()
    rc = rtl_sim.run_case("frag_color_small", n=None, seed=3, bp=50, wait_s=0)
    assert rc == 0
