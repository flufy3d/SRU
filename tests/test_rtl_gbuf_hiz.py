"""带四边形级 Hi-Z 的 G-buffer 通路（`sru_gbuf_pipe` + `sru_hiz`）的测试。

两部分：

1. 纯 Python：8 个新用例的登记（顶层、默认条数、源文件），以及 `gbuf_hiz_teapot_on`
   前 4 个根面片的导出形状：输出恒为 480000 条、被覆盖像素数 > 0、空像素的深度与
   字为 0；提交顺序（`pid`）是 0..n-1 的排列（按 `depth_bucket_order` 排过，
   不再是自然顺序）。
2. 需要 Questa：`gbuf_hiz_teapot_on` 前 6 个根面片跑一次仿真（没有设置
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

CASE = "gbuf_hiz_teapot_on"
NPIX = 480000
SCENES = ("teapot", "torus", "teapot_close", "torus_inside")
NAMES = [f"gbuf_hiz_{s}_{mode}" for s in SCENES for mode in ("on", "off")]


def test_gbuf_hiz_case_registration():
    assert set(NAMES) <= set(CASES)
    for scene in SCENES:
        for mode in ("on", "off"):
            name = f"gbuf_hiz_{scene}_{mode}"
            case = CASES[name]
            assert case.top == ("tb_gbuf_pipe_hiz" if mode == "on" else "tb_gbuf_pipe")
            assert case.default_n == 0
            assert case.sources[0] == "rtl/src/common/sru_pkg.sv"
            assert "rtl/src/fill/sru_hiz.sv" in case.sources
            assert "rtl/src/top/sru_gbuf_pipe.sv" in case.sources
            for src in case.sources:
                assert (REPO / src).is_file(), f"{name} 缺少源文件 {src}"

    # 原有的 gbuf_pipe_* 也必须能编译到 sru_hiz（sru_gbuf_pipe 实例化了它）。
    for name in ("gbuf_pipe_teapot", "gbuf_pipe_torus",
                 "gbuf_pipe_teapot_close", "gbuf_pipe_torus_inside"):
        assert "rtl/src/fill/sru_hiz.sv" in CASES[name].sources


def test_gbuf_hiz_export_shape():
    """前 4 个根面片：输出恒为 480000 条，提交顺序是 0..3 的排列，空像素为 0。"""
    ins, exps = CASES[CASE].export({"n": 4, "seed": 1})
    assert [s.arg for s in ins] == ["lut", "rlut", "cam", "in"]
    assert [s.arg for s in exps] == ["out"]
    assert [f.name for f in ins[3].fields] == ["pid"] + [
        f"p_{a}_{b}_{c}" for a in range(4) for b in range(4) for c in range(3)]
    assert [f.name for f in exps[0].fields] == ["addr", "filled", "depth", "word"]
    assert exps[0].mode == "ordered"
    assert exps[0].source == "sru.core.fill.render_prepared（不缝合的 depth + gbuffer）"

    pid = np.asarray(ins[3].columns["pid"], dtype=np.int64)
    assert sorted(pid.tolist()) == [0, 1, 2, 3]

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
    assert int(depth.max()) < (1 << 28)
    assert int((word != 0).sum()) == int(filled.sum())


# --------------------------------------------------------------------------- 需要 Questa

@pytest.fixture(scope="module")
def gbuf_hiz_run():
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


def test_gbuf_hiz_sim(gbuf_hiz_run):
    assert gbuf_hiz_run == 0
