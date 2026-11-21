"""缝合单元的查询口（`sru_stitch` 的 `oq_* / or_*`）的测试。

三部分：

1. 用例登记：三个用例的顶层、默认条数、源文件都在；字段表与测试平台一致。
2. 纯 Python（200x150 的近景茶壶，不到 1 秒）：导出的查询与应答自洽——应答条数
   等于 Σ(n + 1)、每个查询的 t 从 0 到 n 且只有最后一条 last、非笼顶点查询数与命中
   数大于 0；同一个面片第二个及以后子片的查询、夹在提交顺序中间的被剔除面片都存在；
   `owner_stream.edge_lookups` 的命中与期望列一致。
3. 需要 Questa 的仿真（`SRU_RTL_SIM` 不是 `all`、没有仿真器或仿真器正忙就跳过）：
   `stitch_owner_split` 跑一个包含被剔除面片与第二个子片查询的小规模前缀，退出码 0。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from tools import rtl_sim
from tools.rtl import cases_stitch_owner as C
from tools.rtl import questa as Q
from tools.rtl.cases import CASES

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()
RTL_SIM_LEVEL = os.environ.get("SRU_RTL_SIM", "")

WIDTH, HEIGHT = 200, 150


# --------------------------------------------------------------------------- 用例登记

def test_stitch_owner_case_registration():
    names = {"stitch_owner_teapot", "stitch_owner_torus", "stitch_owner_split"}
    assert names <= set(CASES)
    for name in names:
        case = CASES[name]
        assert case.top == "tb_stitch_owner"
        assert case.default_n == 0
        for src in case.sources:
            assert (REPO / src).is_file(), f"{name} 缺少源文件 {src}"
    assert (REPO / "rtl/tb/stitch/tb_stitch_owner.sv").is_file()

    assert [f.name for f in C.Q_FIELDS] == [
        "before", "eid", "e", "num0", "flip", "n"]
    assert [f.name for f in C.OR_FIELDS] == [
        "t", "hit", "x", "y", "d", "dvalid", "last"]
    assert (C.Q_FIELDS[0].bits, C.Q_FIELDS[0].signed) == (32, False)
    assert (C.OR_FIELDS[2].bits, C.OR_FIELDS[2].signed) == (20, True)
    assert (C.OR_FIELDS[4].bits, C.OR_FIELDS[4].signed) == (28, False)
    assert [name for name, *_rest in C._SCENES] == ["teapot", "torus", "split"]


# --------------------------------------------------------------------------- 纯 Python

@pytest.fixture(scope="module")
def small():
    """200x150 的近景茶壶：有拆分、有公共边，查询和命中都不少，跑一次共用。"""
    return C.build_streams("teapot_close", (0.0, 1.2, 2.0), (0.0, 0.0, 0.0),
                           WIDTH, HEIGHT, 0, "test")


def test_export_has_queries_and_hits(small):
    _ins, _outs, stats = small
    assert stats["subs"] > 0
    assert stats["queries"] > 0
    assert stats["lookups"] > 0
    assert stats["hits"] > 0
    assert stats["hits"] < stats["lookups"]
    assert stats["max_pieces"] >= 2
    assert stats["triangles"] > 0
    assert stats["responses"] > stats["queries"]
    # 同一个面片拆成多个子片、第二个及以后的子片也有查询（否则测不到空闲判定的死锁）
    assert stats["second_sub_queries"] > 0
    assert stats["second_sub_patches"] > 0
    # 面片信息流里有被剔除的面片，而且夹在提交顺序中间
    assert stats["culled"] > 0
    assert stats["culled_mid"] > 0


def test_export_response_stream_self_consistent(small):
    ins, outs, stats = small
    q = ins[-1].columns
    or_cols = outs[-1].columns
    assert ins[-1].arg == "q" and outs[-1].arg == "or"
    assert len(q["before"]) == stats["queries"]
    assert len(or_cols["t"]) == stats["responses"]

    # 查询在 in 流里的位置单调不减；每条查询的应答是 t = 0..n 连续的一段。
    assert np.all(np.diff(q["before"]) >= 0)
    assert int(q["before"][0]) == 0
    assert int(q["before"].max()) < stats["verts"]

    pos = 0
    for n in q["n"].tolist():
        t = or_cols["t"][pos:pos + n + 1]
        last = or_cols["last"][pos:pos + n + 1]
        hit = or_cols["hit"][pos:pos + n + 1]
        assert t.tolist() == list(range(n + 1))
        assert last.tolist() == [0] * n + [1]
        # hit = 0 的应答其余字段全 0
        miss = hit == 0
        for name in ("x", "y", "d", "dvalid"):
            assert np.all(or_cols[name][pos:pos + n + 1][miss] == 0)
        pos += n + 1
    assert pos == stats["responses"]

    # 命中的条数与非笼顶点的查询数（导出时已与 edge_lookups 的统计对过账）
    assert int(or_cols["hit"].sum()) == stats["hits"]
    assert stats["lookups"] >= stats["hits"]


def test_export_triangle_stream_matches_stitch_top(small):
    """查询不改变三角形流：导出里的 out 流就是 stitch_top 的那一份。"""
    from tools.rtl import cases_stitch_top as _st

    ins, outs, stats = small
    assert outs[0].arg == "out"
    assert outs[0].mode == "sorted"
    assert len(outs[0].columns["keep"]) == stats["triangles"]
    # 顶点流 / 面片信息流与 stitch_top 的导出走同一个函数：字段表相同、条数相同。
    # pi 流末尾多一位 culled（被剔除的面片 = 1）。
    ref_ins, _ref_outs, ref_stats = _st.build_streams(
        "teapot_close", (0.0, 1.2, 2.0), (0.0, 0.0, 0.0), WIDTH, HEIGHT, 0, "ref")
    assert [s.arg for s in ins[:2]] == [s.arg for s in ref_ins]
    ref_pi, ref_in = ref_ins
    got_pi, got_in = ins[0], ins[1]

    ref_names = [f.name for f in ref_pi.fields]
    got_names = [f.name for f in got_pi.fields]
    assert got_names[:len(ref_names)] == ref_names
    assert got_names[len(ref_names):] == ["culled"]
    for name in ref_pi.columns:
        assert np.array_equal(np.asarray(ref_pi.columns[name]),
                              np.asarray(got_pi.columns[name]))
    assert set(np.unique(np.asarray(got_pi.columns["culled"])).tolist()) <= {0, 1}
    assert int(np.sum(got_pi.columns["culled"])) == stats["culled"]

    assert [f.name for f in ref_in.fields] == [f.name for f in got_in.fields]
    for name in ref_in.columns:
        assert np.array_equal(np.asarray(ref_in.columns[name]),
                              np.asarray(got_in.columns[name]))
    assert ref_stats["triangles"] == stats["triangles"]
    for name, col in outs[0].columns.items():
        # stitch_top 的期望流与这里逐位相同（查询不改变三角形）
        assert name in _ref_outs[0].columns
        assert np.array_equal(np.asarray(col), np.asarray(_ref_outs[0].columns[name]))


# --------------------------------------------------------------------------- 需要 Questa

@pytest.fixture(scope="module")
def stitch_owner_run():
    if RTL_SIM_LEVEL != "all":
        pytest.skip("RTL 全量仿真：设置 SRU_RTL_SIM=all")
    if QUESTA is None:
        pytest.skip("没有 Questa")
    try:
        with Q.questa_session(wait_s=0):
            pass
    except Q.QuestaBusy:
        pytest.skip("Questa 正忙")
    return rtl_sim.run_case("stitch_owner_split", n=40, seed=1, bp=50, wait_s=0)


def test_stitch_owner_sim(stitch_owner_run):
    assert stitch_owner_run == 0
