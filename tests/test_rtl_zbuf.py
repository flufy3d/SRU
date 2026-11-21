"""z-buffer 读-改-写单元（`sru_zbuf`）的测试。

四部分：

1. 用例登记：三个用例的顶层、默认条数、源文件都在。
2. 纯 Python：`zbuf_small` 小规模导出，输出恒为 64 条、空像素恰好 8 个，
   空像素的深度与载荷都是 0。
3. 纯 Python：`zbuf_teapot` 的输入按另一个种子重新打乱，用 numpy 直接算
   「每像素取 (depth, payload) 字典序最小」，与导出的期望逐位相同
   （裁决与写入顺序无关）。
4. 需要 Questa：跑一次 `zbuf_small` 仿真（没有设置 `SRU_RTL_SIM=all`、没有
   仿真器或仿真器正忙就跳过）。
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

SMALL_NPIX = 64
SMALL_EMPTY = 8


def _export(name: str, n: int = 0, seed: int = 1):
    ins, exps = CASES[name].export({"n": n, "seed": seed})
    assert [s.arg for s in ins] == ["in"]
    assert [s.arg for s in exps] == ["out"]
    return ins[0], exps[0]


# --------------------------------------------------------------------------- 用例与导出

def test_zbuf_case_registration():
    assert {"zbuf_small", "zbuf_teapot", "zbuf_torus"} <= set(CASES)
    assert CASES["zbuf_small"].top == "tb_zbuf_small"
    assert CASES["zbuf_small"].default_n == 20000
    assert CASES["zbuf_teapot"].top == "tb_zbuf_frame"
    assert CASES["zbuf_teapot"].default_n == 0
    assert CASES["zbuf_torus"].top == "tb_zbuf_frame"
    assert CASES["zbuf_torus"].default_n == 0
    for name in ("zbuf_small", "zbuf_teapot", "zbuf_torus"):
        for src in CASES[name].sources:
            assert (REPO / src).is_file(), f"{name} 缺少源文件 {src}"
    assert (REPO / "rtl/src/fill/sru_zbuf.sv").is_file()
    assert (REPO / "rtl/tb/fill/tb_zbuf.sv").is_file()


def test_zbuf_small_export_shape():
    """n = 3000：输入 3000 条，输出恒为 64 条，空像素恰好 8 个。"""
    stream_in, stream_out = _export("zbuf_small", 3000, 1)
    assert [f.name for f in stream_in.fields] == ["addr", "depth", "payload"]
    assert [f.name for f in stream_out.fields] == ["addr", "filled", "depth", "payload"]
    assert stream_in.mode == "ordered"
    assert stream_out.mode == "ordered"
    assert stream_out.source == "sru.core.zbuffer.run_zbuffer"

    addr = stream_in.columns["addr"]
    assert addr.size == 3000
    assert addr.min() >= 0 and addr.max() < SMALL_NPIX
    assert stream_in.columns["depth"].min() >= 0
    assert stream_in.columns["depth"].max() < (1 << 28)

    out_addr = stream_out.columns["addr"]
    filled = stream_out.columns["filled"].astype(np.int64)
    depth = stream_out.columns["depth"].astype(np.int64)
    payload = stream_out.columns["payload"]
    assert out_addr.size == SMALL_NPIX
    assert list(out_addr) == list(range(SMALL_NPIX))
    assert int(filled.sum()) == SMALL_NPIX - SMALL_EMPTY
    assert int((filled == 0).sum()) == SMALL_EMPTY
    assert np.all(depth[filled == 0] == 0)
    assert np.all(payload[filled == 0] == 0)
    assert np.all(depth[filled == 1] >= 0)
    # 5 档深度之一（下限按地址 % 4 分档，最终结果覆盖多档）。
    assert set(int(x) for x in depth[filled == 1]) <= {
        1, 4096, 100_000, 1 << 27, (1 << 28) - 1}


def test_zbuf_teapot_export_matches_direct_lexmin():
    """整帧写入重新打乱后，numpy 直接算的每像素最小值与期望逐位相同。"""
    stream_in, stream_out = _export("zbuf_teapot", 0, 1)
    assert stream_out.source == "sru.core.fill.render_prepared（depth + gbuffer）"
    assert stream_out.mode == "ordered"
    assert stream_out.columns["addr"].size == 480000

    addr = stream_in.columns["addr"]
    depth = stream_in.columns["depth"]
    payload = stream_in.columns["payload"]
    assert addr.size == depth.size == payload.size
    assert addr.size > 100_000
    assert payload.dtype == np.uint64

    # 换一个种子重新打乱（裁决与顺序无关）。
    perm = np.random.default_rng(20261120).permutation(addr.size)
    a = addr[perm].astype(np.uint64)
    d = depth[perm].astype(np.uint64)
    p = payload[perm].astype(np.uint64)

    order = np.lexsort((p, d, a))            # 最后一个键最优先
    uniq, first = np.unique(a[order], return_index=True)
    win = order[first]
    ref_filled = np.zeros(480000, dtype=bool)
    ref_depth = np.zeros(480000, dtype=np.int64)
    ref_payload = np.zeros(480000, dtype=np.uint64)
    ref_filled[uniq.astype(np.int64)] = True
    ref_depth[uniq.astype(np.int64)] = depth[perm][win]
    ref_payload[uniq.astype(np.int64)] = payload[perm][win]

    exp_filled = stream_out.columns["filled"].astype(np.int64).astype(bool)
    exp_depth = stream_out.columns["depth"].astype(np.int64)
    exp_payload = stream_out.columns["payload"]
    assert int(exp_filled.sum()) > 0
    assert np.array_equal(exp_filled, ref_filled)
    assert np.array_equal(exp_depth, ref_depth)
    assert np.array_equal(exp_payload, ref_payload)


# --------------------------------------------------------------------------- 需要 Questa

@pytest.fixture(scope="module")
def zbuf_small_run():
    if RTL_SIM_LEVEL != "all":
        pytest.skip("RTL 全量仿真：设置 SRU_RTL_SIM=all")
    if QUESTA is None:
        pytest.skip("没有 Questa")
    try:
        with Q.questa_session(wait_s=0):
            pass
    except Q.QuestaBusy:
        pytest.skip("Questa 正忙")
    rc = rtl_sim.run_case("zbuf_small", n=5000, seed=1, bp=50, wait_s=0)
    assert rc == 0
    return rc


def test_zbuf_small_sim(zbuf_small_run):
    assert zbuf_small_run == 0
