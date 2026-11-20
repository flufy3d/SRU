"""Bézier 子片对半拆分单元（`sru_bezier_split`）与金模型 `patch.split_bezier_ctrl` 的对拍测试。

纯 Python 部分始终跑；需要 Questa 的部分在没有仿真器或仿真器正忙时跳过，
整个文件只在 module 级夹具里启动一次仿真（`bezier_split` 用例的 1500 条记录）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tools import rtl_sim
from tools.rtl import questa as Q
from tools.rtl.cases import CASES

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()

RECHECK = 100          # 用纯 Python 整数重算的条数


# --------------------------------------------------------------------------- 纯 Python

def _rdiv(x: int, k: int) -> int:
    """四舍五入、半数远离零的除法，den = 2^k。

    x >= 0 时 (x + 2^(k-1)) >> k，x < 0 时 -((-x + 2^(k-1)) >> k)，与 RTL 的 rdiv 逐位一致。
    """
    half = 1 << (k - 1)
    if x >= 0:
        return (x + half) >> k
    return -((-x + half) >> k)


def _split_py(ctrl: list, axis: int) -> tuple[list, list]:
    """按定义重算一片 4x4x3 控制点的 left / right（纯 Python 整数，不用金模型）。"""
    left = [[[0] * 3 for _ in range(4)] for _ in range(4)]
    right = [[[0] * 3 for _ in range(4)] for _ in range(4)]
    for outer in range(4):
        for c in range(3):
            if axis == 0:
                p = [ctrl[j][outer][c] for j in range(4)]
            else:
                p = [ctrl[outer][j][c] for j in range(4)]
            p0, p1, p2, p3 = p
            lv = [p0,
                  _rdiv(p0 + p1, 1),
                  _rdiv(p0 + 2 * p1 + p2, 2),
                  _rdiv(p0 + 3 * p1 + 3 * p2 + p3, 3)]
            rv = [lv[3],
                  _rdiv(p1 + 2 * p2 + p3, 2),
                  _rdiv(p2 + p3, 1),
                  p3]
            for j in range(4):
                if axis == 0:
                    left[j][outer][c] = lv[j]
                    right[j][outer][c] = rv[j]
                else:
                    left[outer][j][c] = lv[j]
                    right[outer][j][c] = rv[j]
    return left, right


def test_bezier_split_case_sources():
    case = CASES["bezier_split"]
    assert case.name == "bezier_split"
    assert case.top == "tb_bezier_split"
    assert case.default_n == 20000
    for src in case.sources:
        assert (REPO / src).is_file(), f"缺少源文件 {src}"


def test_bezier_split_export():
    """n = 500：输入输出各 500 条，两个拆分方向都出现，字段顺序与 source 符合约定。"""
    ins, exps = CASES["bezier_split"].export({"n": 500, "seed": 1})
    assert len(ins) == 1 and len(exps) == 1
    stream_in, stream_out = ins[0], exps[0]
    assert stream_in.arg == "in" and stream_out.arg == "out"

    assert [f.name for f in stream_in.fields] == ["tag", "axis"] + [
        f"p_{a}_{b}_{c}" for a in range(4) for b in range(4) for c in range(3)]
    assert [f.name for f in stream_out.fields] == ["tag"] + [
        f"l_{a}_{b}_{c}" for a in range(4) for b in range(4) for c in range(3)] + [
        f"r_{a}_{b}_{c}" for a in range(4) for b in range(4) for c in range(3)]

    assert len(stream_in.columns["tag"]) == 500
    assert len(stream_out.columns["tag"]) == 500
    assert np.array_equal(stream_in.columns["tag"], np.arange(500))
    assert np.array_equal(stream_out.columns["tag"], np.arange(500))

    axis = np.asarray(stream_in.columns["axis"])
    assert set(np.unique(axis).tolist()) == {0, 1}

    assert stream_out.mode == "ordered"
    assert stream_out.source == "sru.core.patch.split_bezier_ctrl"
    assert stream_in.source


def test_bezier_split_export_matches_definition():
    """取 100 条（含两个拆分方向）：用纯 Python 整数按拆分定义重算，与期望值逐位相同。"""
    ins, exps = CASES["bezier_split"].export({"n": 500, "seed": 1})
    stream_in, stream_out = ins[0], exps[0]

    axis_col = np.asarray(stream_in.columns["axis"])
    # 两个拆分方向都要覆盖：axis = 1 的记录全取（最多一半），其余取前面的 axis = 0 记录。
    ones = np.flatnonzero(axis_col == 1)
    zeros = np.flatnonzero(axis_col == 0)
    n_one = min(ones.size, RECHECK // 2)
    recheck = np.concatenate([zeros[:RECHECK - n_one], ones[:n_one]])
    assert len(recheck) == RECHECK
    assert set(axis_col[recheck].tolist()) == {0, 1}

    left = np.zeros((RECHECK, 4, 4, 3), dtype=np.int64)
    right = np.zeros((RECHECK, 4, 4, 3), dtype=np.int64)
    for pos, i in enumerate(recheck):
        i = int(i)
        ctrl = [[[int(stream_in.columns[f"p_{a}_{b}_{c}"][i]) for c in range(3)]
                 for b in range(4)] for a in range(4)]
        axis = int(axis_col[i])
        lv, rv = _split_py(ctrl, axis)
        for a in range(4):
            for b in range(4):
                for c in range(3):
                    left[pos, a, b, c] = lv[a][b][c]
                    right[pos, a, b, c] = rv[a][b][c]

    for a in range(4):
        for b in range(4):
            for c in range(3):
                name = f"l_{a}_{b}_{c}"
                assert np.array_equal(
                    np.asarray(stream_out.columns[name], dtype=np.int64)[recheck],
                    left[:, a, b, c]), name
                name = f"r_{a}_{b}_{c}"
                assert np.array_equal(
                    np.asarray(stream_out.columns[name], dtype=np.int64)[recheck],
                    right[:, a, b, c]), name


# --------------------------------------------------------------------------- 需要 Questa

@pytest.fixture(scope="module")
def bezier_split_run():
    if QUESTA is None:
        pytest.skip("没有 Questa")
    try:
        with Q.questa_session(wait_s=0):
            pass
    except Q.QuestaBusy:
        pytest.skip("Questa 正忙")
    rc = rtl_sim.run_case("bezier_split", n=1500, seed=1, bp=50, wait_s=0)
    assert rc == 0
    return rc


def test_bezier_split_sim(bezier_split_run):
    assert bezier_split_run == 0
