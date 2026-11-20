"""控制点前端 RTL（`sru_view_xform`、`sru_bs2bz`）与金模型的对拍测试。

纯 Python 部分用整数重算两段公式，与金模型逐位比较；需要 Questa 的部分在没有
仿真器或仿真器正忙时跳过。本文件一共两次仿真：`view_xform` 3000 条、`bs2bz` 300 条。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tools import rtl_sim
from tools.rtl import questa as Q
from tools.rtl.cases import CASES
from tools.rtl.cases_ctrl import (
    _half_even_points,
    _half_even_rows,
    _scene_data,
)

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()

BS2BZ_M = (
    (1, 4, 1, 0),
    (0, 4, 2, 0),
    (0, 2, 4, 0),
    (0, 1, 4, 1),
)


# --------------------------------------------------------------------------- 纯 Python

def _view_xform_py(c, view) -> np.ndarray:
    """按视图变换公式用 Python 整数重算（不调用金模型）。

    q = acc >> 12（向下取整），r = acc 的低 12 位；inc 为半到偶舍入。
    """
    c = np.asarray(c, dtype=np.int64)
    view = np.asarray(view, dtype=np.int64)
    out = np.empty_like(c)
    for n in range(c.shape[0]):
        for i in range(3):
            acc = (int(c[n, 0]) * int(view[i, 0])
                   + int(c[n, 1]) * int(view[i, 1])
                   + int(c[n, 2]) * int(view[i, 2]))
            q, r = divmod(acc, 1 << 12)          # Python divmod：r 在 0..4095
            inc = 1 if (r > 2048 or (r == 2048 and (q & 1))) else 0
            out[n, i] = q + inc + int(view[i, 3])
    return out


def _bs2bz_py(P: np.ndarray) -> np.ndarray:
    """按 M * P * M^T 用 Python 整数重算（不调用金模型）。"""
    P = np.asarray(P, dtype=np.int64)
    pc = np.empty_like(P)
    for n in range(P.shape[0]):
        E = [[[0] * 3 for _ in range(4)] for _ in range(4)]
        for i in range(4):
            for b in range(4):
                for c in range(3):
                    E[i][b][c] = sum(BS2BZ_M[i][a] * int(P[n, a, b, c])
                                     for a in range(4))
        for i in range(4):
            for j in range(4):
                for c in range(3):
                    pc[n, i, j, c] = sum(BS2BZ_M[j][b] * E[i][b][c]
                                         for b in range(4))
    return pc


def test_view_xform_formula_matches_golden():
    """2000 个点（含构造的半到偶点）：公式重算与 golden.view_transform 逐位相同。"""
    from sru.core import golden

    _, view, _ = _scene_data()
    half = _half_even_points(view)
    assert half.shape[0] >= 20
    assert _half_even_rows(half, view).all()

    rng = np.random.default_rng(7)
    n_rand = 2000 - half.shape[0]
    rand = rng.integers(-(1 << 19) + 1, 1 << 19, (n_rand, 3), dtype=np.int64)
    c = np.concatenate([rand, half], axis=0)
    assert c.shape == (2000, 3)

    expected = golden.view_transform(c, view)
    got = _view_xform_py(c, view)
    assert np.array_equal(got, expected)


def test_bs2bz_formula_matches_golden():
    """圆环前 64 片：M * P * M^T 与 patch.bspline_to_bezier_int(P * 36) 逐位相同。"""
    from sru.core import golden, patch

    _, _, scenes = _scene_data()
    torus = scenes[0]
    assert torus["name"] == "torus" and torus["basis"] == "bspline"
    P = np.ascontiguousarray(torus["ctrl_view"][torus["index"]][:64], dtype=np.int64)
    expected = patch.bspline_to_bezier_int(P * golden.BSPLINE_SCALE)
    got = _bs2bz_py(P)
    assert np.array_equal(got, expected)


def test_case_sources():
    for name, top, default_n in (("view_xform", "tb_view_xform", 50000),
                                 ("bs2bz", "tb_bs2bz", 0)):
        case = CASES[name]
        assert case.name == name
        assert case.top == top
        assert case.default_n == default_n
        for src in case.sources:
            assert (REPO / src).is_file(), f"缺少源文件 {src}"


def test_view_xform_export():
    """n = 3000：条数、字段顺序、来源正确；半到偶的输入点不少于 20 个且奇偶都有。"""
    ins, exps = CASES["view_xform"].export({"n": 3000, "seed": 1})
    assert len(ins) == 2 and len(exps) == 1
    view_s, in_s = ins
    out_s = exps[0]
    assert (view_s.arg, in_s.arg, out_s.arg) == ("view", "in", "out")

    assert [f.name for f in view_s.fields] == [
        f"m_{i}_{j}" for i in range(3) for j in range(4)]
    assert [f.name for f in in_s.fields] == ["tag", "cx", "cy", "cz"]
    assert [f.name for f in out_s.fields] == ["tag", "vx", "vy", "vz"]

    assert len(view_s.columns["m_0_0"]) == 1
    n = len(in_s.columns["tag"])

    view = np.array([[int(view_s.columns[f"m_{i}_{j}"][0]) for j in range(4)]
                     for i in range(3)], dtype=np.int64)
    # n 条场景/随机点之后再追加半到偶用例点。
    assert n == 3000 + _half_even_points(view).shape[0]
    assert len(out_s.columns["tag"]) == n
    assert np.array_equal(in_s.columns["tag"], np.arange(n))
    assert np.array_equal(out_s.columns["tag"], np.arange(n))

    c = np.stack([in_s.columns["cx"], in_s.columns["cy"], in_s.columns["cz"]],
                 axis=1).astype(np.int64)
    hit = _half_even_rows(c, view)
    assert int(hit.sum()) >= 20

    par = set()
    for i in range(3):
        acc = c[:, 0] * view[i, 0] + c[:, 1] * view[i, 1] + c[:, 2] * view[i, 2]
        q = acc >> 12
        r = acc - (q << 12)
        for val in q[r == 2048]:
            par.add(int(val) & 1)
    assert par == {0, 1}

    assert out_s.mode == "ordered"
    assert out_s.source == "sru.core.golden.view_transform"
    assert in_s.source and view_s.source


def test_bs2bz_export():
    """n = 300：条数与字段顺序正确，B 样条与 Bézier 的标志都在输入里。"""
    ins, exps = CASES["bs2bz"].export({"n": 300, "seed": 1})
    assert len(ins) == 1 and len(exps) == 1
    in_s, out_s = ins[0], exps[0]
    assert [f.name for f in in_s.fields] == ["tag", "bspline"] + [
        f"p_{a}_{b}_{c}" for a in range(4) for b in range(4) for c in range(3)]
    assert [f.name for f in out_s.fields] == ["tag"] + [
        f"q_{a}_{b}_{c}" for a in range(4) for b in range(4) for c in range(3)]
    n = len(in_s.columns["tag"])
    assert n == 300
    assert len(out_s.columns["tag"]) == n
    assert np.array_equal(in_s.columns["tag"], np.arange(n))
    assert out_s.mode == "ordered"
    assert out_s.source == "sru.core.patch.bspline_to_bezier_int"


# --------------------------------------------------------------------------- 需要 Questa

@pytest.fixture(scope="module")
def ctrl_runs(rtl_sim_level):
    if rtl_sim_level != "all":
        pytest.skip("RTL 全量仿真：设置 SRU_RTL_SIM=all")
    if QUESTA is None:
        pytest.skip("没有 Questa")
    try:
        with Q.questa_session(wait_s=0):
            pass
    except Q.QuestaBusy:
        pytest.skip("Questa 正忙")
    rc_view = rtl_sim.run_case("view_xform", n=3000, seed=1, bp=50, wait_s=0)
    rc_bs2bz = rtl_sim.run_case("bs2bz", n=300, seed=1, bp=50, wait_s=0)
    return rc_view, rc_bs2bz


def test_view_xform_sim(ctrl_runs):
    assert ctrl_runs[0] == 0


def test_bs2bz_sim(ctrl_runs):
    assert ctrl_runs[1] == 0
