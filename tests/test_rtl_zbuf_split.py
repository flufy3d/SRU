"""z-buffer 拆分单元（`sru_zbuf_split`）的测试。

三部分：

1. 用例登记：五个用例的顶层、默认条数、源文件都在（含流式读口的
   `zbuf_split_stream`）。
2. 纯 Python：`zbuf_split_small` 小规模导出，输出恒为 64 条、空像素恰好 8 个；
   输入满足拆分单元的前提（载荷 [63:48] = clip(depth >> 4, 0, 65535)）；
   并列比例达到要求（一半以上同深度、其中一半以上键也相同且低 40 位不同、
   少量整个载荷相同）；`zbuf_split_stream` 的地址序列覆盖同字连续 / 跨字 /
   重复地址 / 空像素。
3. 需要 Questa：跑一次 `zbuf_split_small` 仿真（没有设置 `SRU_RTL_SIM=all`、
   没有仿真器或仿真器正忙就跳过）。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from tools import rtl_sim
from tools.rtl import questa as Q
from tools.rtl.cases import CASES
from tools.rtl.cases_zbuf import _SMALL_EMPTY
from tools.rtl.cases_zbuf_split import _check_key_premise, _tie_stats

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()
RTL_SIM_LEVEL = os.environ.get("SRU_RTL_SIM", "")

SMALL_NPIX = 64
SMALL_EMPTY = 8


def _export(name: str, n: int = 0, seed: int = 1):
    ins, exps = CASES[name].export({"n": n, "seed": seed})
    assert [s.arg for s in ins] == ["in"]
    assert [s.arg for s in exps][0] == "out"
    return ins[0], exps[0], exps[1:]


# --------------------------------------------------------------------------- 用例与导出

def test_zbuf_split_case_registration():
    names = ("zbuf_split_small", "zbuf_split_teapot", "zbuf_split_torus",
             "zbuf_split_rd", "zbuf_split_stream")
    assert set(names) <= set(CASES)
    assert CASES["zbuf_split_small"].top == "tb_zbuf_split_small"
    assert CASES["zbuf_split_small"].default_n == 20000
    assert CASES["zbuf_split_rd"].top == "tb_zbuf_split_rd"
    assert CASES["zbuf_split_rd"].default_n == 20000
    assert CASES["zbuf_split_stream"].top == "tb_zbuf_stream"
    assert CASES["zbuf_split_stream"].default_n == 20000
    for name in ("zbuf_split_teapot", "zbuf_split_torus"):
        assert CASES[name].top == "tb_zbuf_split_frame"
        assert CASES[name].default_n == 0
    for name in names:
        for src in CASES[name].sources:
            assert (REPO / src).is_file(), f"{name} 缺少源文件 {src}"
    assert (REPO / "rtl/src/fill/sru_zbuf_split.sv").is_file()
    assert (REPO / "rtl/tb/fill/tb_zbuf_split.sv").is_file()
    assert (REPO / "rtl/tb/fill/tb_zbuf_split_ddr.sv").is_file()


def test_zbuf_split_stream_export_shape():
    """流式读口的地址序列覆盖同字连续 / 跨字 / 重复 / 空像素，输出按请求顺序。"""
    ins, exps = CASES["zbuf_split_stream"].export({"n": 512, "seed": 3})
    assert [s.arg for s in ins] == ["in", "seq"]
    assert [s.arg for s in exps] == ["out", "stat"]
    seq = ins[1]
    assert [f.name for f in seq.fields] == ["addr"]
    out = exps[0]
    assert [f.name for f in out.fields] == ["addr", "filled", "depth", "payload"]
    assert out.mode == "ordered"
    a = seq.columns["addr"].astype(np.int64)
    assert a.size == 512
    assert a.min() >= 0 and a.max() < SMALL_NPIX
    assert np.array_equal(out.columns["addr"], a)
    # 同一个字里连续 8 个像素的段存在；重复地址存在；空像素存在。
    same_word_runs = 0
    for i in range(7, len(a)):
        if np.all((a[i - 7:i + 1] >> 3) == (a[i] >> 3)) and \
                np.array_equal(a[i - 7:i + 1], np.arange(a[i - 7], a[i - 7] + 8)):
            same_word_runs += 1
    assert same_word_runs > 0
    assert int((a[1:] == a[:-1]).sum()) > 0
    assert len(set(a.tolist()) & set(_SMALL_EMPTY.tolist())) > 0
    filled = out.columns["filled"].astype(np.int64)
    assert np.all(out.columns["depth"][filled == 0] == 0)
    assert np.all(out.columns["payload"][filled == 0] == 0)


def test_zbuf_split_small_export_shape_and_ties():
    """n = 3000：64 条输出、8 个空像素，并列比例满足要求。"""
    stream_in, stream_out, extra = _export("zbuf_split_small", 3000, 1)
    assert [s.arg for s in extra] == ["stat"]
    assert [f.name for f in stream_in.fields] == ["addr", "depth", "payload"]
    assert [f.name for f in stream_out.fields] == ["addr", "filled", "depth", "payload"]
    assert stream_in.mode == "ordered"
    assert stream_out.mode == "ordered"
    assert stream_out.source == "sru.core.zbuffer.run_zbuffer"

    addr = stream_in.columns["addr"]
    depth = stream_in.columns["depth"]
    payload = stream_in.columns["payload"]
    assert addr.size == 3000
    assert addr.min() >= 0 and addr.max() < SMALL_NPIX
    assert payload.dtype == np.uint64
    _check_key_premise(depth, payload, "zbuf_split_small")

    out_addr = stream_out.columns["addr"]
    filled = stream_out.columns["filled"].astype(np.int64)
    out_depth = stream_out.columns["depth"].astype(np.int64)
    out_payload = stream_out.columns["payload"]
    assert out_addr.size == SMALL_NPIX
    assert list(out_addr) == list(range(SMALL_NPIX))
    assert int(filled.sum()) == SMALL_NPIX - SMALL_EMPTY
    assert int((filled == 0).sum()) == SMALL_EMPTY
    assert np.all(out_depth[filled == 0] == 0)
    assert np.all(out_payload[filled == 0] == 0)
    assert np.array_equal(np.flatnonzero(filled == 0), np.sort(_SMALL_EMPTY))

    stats = _tie_stats(addr, depth, payload)
    n = stats["n"]
    assert n == 3000
    # 一半以上的片段与同像素的另一个片段深度相同。
    assert stats["same_depth"] > n // 2
    # 其中一半以上键也相同、只有低 40 位不同。
    assert stats["same_key"] > stats["same_depth"] // 2
    assert stats["same_key_diff"] > stats["same_depth"] // 2
    # 少量整个载荷相同。
    assert 0 < stats["identical"] < n // 20

    # 统计流（一条记录）：按输入顺序独立数一遍，与导出值逐项相同。
    stat = extra[0]
    assert [f.name for f in stat.fields] == ["writes", "ties", "firsts"]
    cur: dict[int, tuple[int, int]] = {}
    writes = ties = firsts = 0
    for a, d, p in zip(addr.tolist(), depth.tolist(), payload.tolist()):
        if a not in cur:
            cur[a] = (d, p)
            writes += 1
            firsts += 1
            continue
        cd, cp = cur[a]
        if d < cd:
            cur[a] = (d, p)
            writes += 1
        elif d == cd:
            k = (p >> 40) & 0xFF
            ck = (cp >> 40) & 0xFF
            if k < ck:
                cur[a] = (d, p)
                writes += 1
            elif k == ck:
                ties += 1
                if p < cp:
                    cur[a] = (d, p)
                    writes += 1
    assert int(stat.columns["writes"][0]) == writes
    assert int(stat.columns["ties"][0]) == ties
    assert int(stat.columns["firsts"][0]) == firsts
    assert firsts == SMALL_NPIX - SMALL_EMPTY
    assert ties > 0 and firsts <= writes <= n


# --------------------------------------------------------------------------- 需要 Questa

@pytest.fixture(scope="module")
def zbuf_split_small_run():
    if RTL_SIM_LEVEL != "all":
        pytest.skip("RTL 全量仿真：设置 SRU_RTL_SIM=all")
    if QUESTA is None:
        pytest.skip("没有 Questa")
    try:
        with Q.questa_session(wait_s=0):
            pass
    except Q.QuestaBusy:
        pytest.skip("Questa 正忙")
    rc = rtl_sim.run_case("zbuf_split_small", n=5000, seed=1, bp=50, wait_s=0)
    assert rc == 0
    return rc


def test_zbuf_split_small_sim(zbuf_split_small_run):
    assert zbuf_split_small_run == 0
