"""G-buffer 通路顶层（`sru_gbuf_pipe`）对金模型的对拍测试。

两部分：

1. 纯 Python：`gbuf_pipe_teapot` 前 4 个根面片的导出，输出恒为 480000 条、被覆盖像素数
   > 0、空像素的深度与字为 0、字非零的像素数 = 被覆盖像素数。
2. 需要 Questa：`gbuf_pipe_teapot` 前 6 个根面片跑一次仿真（没有设置
   `SRU_RTL_SIM=all`、没有仿真器或仿真器正忙就跳过）。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from tools import rtl_sim
from tools.rtl import questa as Q
from tools.rtl.cases import CASES

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()
RTL_SIM_LEVEL = os.environ.get("SRU_RTL_SIM", "")

CASE = "gbuf_pipe_teapot"
NPIX = 480000


def test_gbuf_pipe_case_registration():
    assert {"gbuf_pipe_teapot", "gbuf_pipe_torus",
            "gbuf_pipe_teapot_close", "gbuf_pipe_torus_inside"} <= set(CASES)
    for name in ("gbuf_pipe_teapot", "gbuf_pipe_torus",
                 "gbuf_pipe_teapot_close", "gbuf_pipe_torus_inside"):
        case = CASES[name]
        assert case.top == "tb_gbuf_pipe"
        assert case.default_n == 0
        assert case.sources[0] == "rtl/src/common/sru_pkg.sv"
        assert "rtl/src/top/sru_gbuf_pipe.sv" in case.sources
        for src in case.sources:
            assert (REPO / src).is_file(), f"{name} 缺少源文件 {src}"


def test_gbuf_pipe_export_shape():
    """前 4 个根面片：输出恒为 480000 条，被覆盖像素 > 0，空像素的深度与字为 0。"""
    ins, exps = CASES[CASE].export({"n": 4, "seed": 1})
    assert [s.arg for s in ins] == ["lut", "rlut", "cam", "in"]
    assert [s.arg for s in exps] == ["out"]
    assert [f.name for f in ins[3].fields] == ["pid"] + [
        f"p_{a}_{b}_{c}" for a in range(4) for b in range(4) for c in range(3)]
    assert [f.name for f in exps[0].fields] == ["addr", "filled", "depth", "word"]
    assert exps[0].mode == "ordered"
    assert exps[0].source == "sru.core.fill.render_prepared（不缝合的 depth + gbuffer）"
    assert np.array_equal(np.asarray(ins[3].columns["pid"]), np.arange(4))

    out = exps[0].columns
    addr = np.asarray(out["addr"], dtype=np.int64)
    filled = np.asarray(out["filled"], dtype=np.int64).astype(bool)
    depth = np.asarray(out["depth"], dtype=np.int64)
    word = np.asarray(out["word"], dtype=np.uint64)
    assert addr.size == filled.size == depth.size == word.size == NPIX
    assert list(addr) == list(range(NPIX))
    assert int(filled.sum()) > 0, "没有被覆盖的像素"
    assert np.all(depth[~filled] == 0)
    assert np.all(word[~filled] == 0)
    assert np.all(depth[filled] >= 0)
    assert int(depth.max()) < (1 << 28)
    assert int((word != 0).sum()) == int(filled.sum())


# --------------------------------------------------------------------------- 需要 Questa

@pytest.fixture(scope="module")
def gbuf_pipe_run():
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


def test_gbuf_pipe_sim(gbuf_pipe_run):
    assert gbuf_pipe_run == 0
