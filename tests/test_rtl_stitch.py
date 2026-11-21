"""缝合配对单元（`sru_stitch_pair`）的测试。

三部分：

1. 用例登记：两个用例的顶层、默认条数、源文件都在。
2. 纯 Python（小规模、不到 1.5 秒）：导出的记录自洽（每对恰好一条结束记录、三角形
   记录不带 last、地址都在 2^AW 内）；随机用例里「E 相等且出了三角形」的配对数 > 0；
   把合成配对的 `s_a_first` 取反后，E 相等的那些配对的期望输出会变。
3. 需要 Questa 的仿真（没有设置 `SRU_RTL_SIM=all`、没有仿真器或仿真器正忙就跳过）：
   两个用例各跑一次小规模，退出码都是 0。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from tools import rtl_sim
from tools.rtl import cases_stitch as C
from tools.rtl import questa as Q
from tools.rtl.cases import CASES

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()
RTL_SIM_LEVEL = os.environ.get("SRU_RTL_SIM", "")

N_PLAN = 60          # 纯 Python 部分的配对数（合计不到 1.5 秒）


# --------------------------------------------------------------------------- 用例登记

def test_stitch_case_registration():
    assert {"stitch_pair_scenes", "stitch_pair_random"} <= set(CASES)
    assert CASES["stitch_pair_scenes"].top == "tb_stitch_pair"
    assert CASES["stitch_pair_scenes"].default_n == 0
    assert CASES["stitch_pair_random"].top == "tb_stitch_pair"
    assert CASES["stitch_pair_random"].default_n == 3000
    for name in ("stitch_pair_scenes", "stitch_pair_random"):
        for src in CASES[name].sources:
            assert (REPO / src).is_file(), f"{name} 缺少源文件 {src}"
    assert (REPO / "rtl/src/stitch/sru_stitch_pair.sv").is_file()
    assert (REPO / "rtl/tb/stitch/tb_stitch_pair.sv").is_file()
    out = C.STITCH_OUT_FIELDS
    assert [f.name for f in out] == ["tag", "tri", "last", "apex", "a", "b",
                                    "local", "corner", "fine_is_a"]
    assert CASES["stitch_pair_random"].export.__name__ == "_random_export"


# --------------------------------------------------------------------------- 纯 Python

@pytest.fixture(scope="module")
def plan():
    return C._random_plan(N_PLAN, 1)


@pytest.fixture(scope="module")
def streams(plan):
    return C._plan_streams(plan)


def _by_tag(outs):
    """{tag: [记录]}（保持顺序）。"""
    out: dict = {}
    for r in outs:
        out.setdefault(int(r[0]), []).append(r)
    return out


def test_random_export_records_self_consistent(plan, streams):
    """每对恰好一条结束记录；三角形记录不带 last；地址在 2^AW 内；字段范围合法。"""
    ops, outs = streams
    tags = [int(r[1]) for r in ops if r[0] == C.KIND_PAIR]
    assert tags == list(range(len(plan))), "配对记录的 tag 必须是 0..n-1"

    by_tag = _by_tag(outs)
    assert sorted(by_tag) == list(range(len(plan)))
    n_tri = 0
    for tag, recs in by_tag.items():
        last = [r for r in recs if r[2] == 1]
        assert len(last) == 1, f"第 {tag} 对的结束记录有 {len(last)} 条"
        assert last[0][1] == 0 and last[0][3:] == (0, 0, 0, 0, 0, 0)
        assert recs[-1][2] == 1, f"第 {tag} 对的结束记录不是最后一条"
        for r in recs:
            if r[2] == 0:
                assert r[1] == 1
                n_tri += 1
            for addr in r[3:6]:
                assert 0 <= addr < C.MEMN, f"第 {tag} 对的地址越界：{addr}"
            assert 0 <= r[6] < (1 << 6), f"第 {tag} 对的 local 越界：{r[6]}"
            assert r[7] in (0, 1) and r[8] in (0, 1)
    assert n_tri > 0

    # 写记录的地址也都在范围内，且配对记录的段数 / 幂次在 RTL 的位宽里
    write_addr = np.asarray([r[2] for r in ops if r[0] == C.KIND_WRITE], dtype=np.int64)
    assert write_addr.size > 0
    assert int(write_addr.min()) >= 0 and int(write_addr.max()) < C.MEMN
    for r in ops:
        if r[0] == C.KIND_PAIR:
            assert 1 <= r[9] < (1 << 6) and 1 <= r[10] < (1 << 6)
            assert 0 <= r[11] < (1 << 13) and 0 <= r[12] < (1 << 13)
            assert 0 <= r[13] < (1 << 14) and 0 <= r[14] < (1 << 14)


def test_random_eq_power_pairs_have_triangles(plan):
    """幂次相等的配对里必须有出了三角形的（「相等时先到的是细侧」只能靠这个验证）。"""
    n_eq = 0
    n_eq_tri = 0
    for pa, pb, res, _vx, _vy in plan:
        if int(pa["E"]) != int(pb["E"]):
            continue
        n_eq += 1
        ap = res[0]
        if ap is not None and int(np.asarray(ap).size) > 0:
            n_eq_tri += 1
    assert n_eq > 0
    assert n_eq_tri > 0, f"E 相等的 {n_eq} 对里没有一个出三角形"


def test_a_first_flip_changes_equal_power_pairs(plan, streams):
    """`s_a_first` 取反后，E 相等的配对（有三角形的）期望输出必须变。"""
    _ops, outs = streams
    ops_flip, outs_flip = C._plan_streams(plan, flip_first=True)
    base = _by_tag(outs)
    flip = _by_tag(outs_flip)
    n_eq = sum(1 for pa, pb, _r, _vx, _vy in plan if int(pa["E"]) == int(pb["E"]))
    n_changed = 0
    for tag in base:
        if base[tag] != flip[tag]:
            n_changed += 1
    assert n_eq > 0
    assert n_changed > 0, "取反 s_a_first 后期望输出一点没变"
    # 取反只该影响幂次相等的配对
    assert n_changed <= n_eq
    # 配对记录里的 a_first 字段确实取反了（配对记录元组的最后一个字段），两种取值都有
    a0 = [int(r[-1]) for r in _ops if r[0] == C.KIND_PAIR]
    a1 = [int(r[-1]) for r in ops_flip if r[0] == C.KIND_PAIR]
    assert set(a0) == {0, 1}
    assert a1 == [1 - v for v in a0]


# --------------------------------------------------------------------------- 需要 Questa

@pytest.fixture(scope="module")
def stitch_runs():
    if RTL_SIM_LEVEL != "all":
        pytest.skip("RTL 全量仿真：设置 SRU_RTL_SIM=all")
    if QUESTA is None:
        pytest.skip("没有 Questa")
    try:
        with Q.questa_session(wait_s=0):
            pass
    except Q.QuestaBusy:
        pytest.skip("Questa 正忙")
    return {
        "stitch_pair_random": rtl_sim.run_case(
            "stitch_pair_random", n=200, seed=1, bp=50, wait_s=0),
        "stitch_pair_scenes": rtl_sim.run_case(
            "stitch_pair_scenes", n=40, seed=1, bp=50, wait_s=0),
    }


def test_stitch_sim(stitch_runs):
    assert stitch_runs == {"stitch_pair_random": 0, "stitch_pair_scenes": 0}
