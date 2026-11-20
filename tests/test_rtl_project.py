"""透视投影单元：金模型 `project` 与 RTL `sru_project` 的测试。

纯 Python 部分始终跑；需要 Questa 的部分在没有仿真器或仿真器正忙时跳过，
整个文件只在 module 级夹具里启动一次仿真。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sru.core import golden
from tools import rtl_sim
from tools.rtl import questa as Q
from tools.rtl.cases import CASES, _project_boundary

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()

M64 = 1 << 64
SIGN = 1 << 63


# --------------------------------------------------------------------------- 纯 Python

def _wrap(v: int) -> int:
    """按 2^64 回绕成有符号 64 位整数（二进制补码）。"""
    v &= M64 - 1
    return v - M64 if v & SIGN else v


def _project_scalar(x: int, y: int, d: int, width: int, height: int,
                    focal: int, near16: int) -> tuple[int, int, bool, bool]:
    """用 Python 大整数重算一条记录：每一步都对 2^64 回绕，其余照 `golden.project`。"""
    r, s = golden.reciprocal(int(d))
    dvalid = (d > 0) and (d < (1 << golden.RECIP_INPUT_MAX_BITS)) and (d > near16)
    half = 1 << (s - 1)

    # term = floor((focal * x * 16 * r + 2^(s-1)) / 2^s)；floor 除法 = 算术右移。
    ax = _wrap(_wrap(focal * int(x)) * 16)
    ay = _wrap(_wrap(focal * int(y)) * 16)
    term_x = _wrap(_wrap(ax * int(r)) + half) >> s
    term_y = _wrap(_wrap(ay * int(r)) + half) >> s

    px_sub = _wrap((width // 2) * 16 + term_x)
    py_sub = _wrap((height // 2) * 16 - term_y)
    px = px_sub >> 4
    py = py_sub >> 4
    valid = dvalid and 0 <= px < width and 0 <= py < height
    return px_sub, py_sub, valid, dvalid


def test_project_case_sources():
    case = CASES["project"]
    assert case.top == "tb_project"
    assert case.default_n == 100000
    for src in case.sources:
        assert (REPO / src).is_file(), f"缺少源文件 {src}"


def test_project_export():
    """n = 500：三路输入流（lut / cam / in）与一路期望输出，条数与取值都对得上。"""
    ins, exps = CASES["project"].export({"n": 500, "seed": 1})
    assert [s.arg for s in ins] == ["lut", "cam", "in"]
    assert [s.arg for s in exps] == ["out"]
    lut, cam, stream_in = ins
    stream_out = exps[0]

    assert len(lut.columns["addr"]) == 1 << golden.RECIP_LUT_INDEX_BITS
    assert np.array_equal(lut.columns["addr"], np.arange(1 << golden.RECIP_LUT_INDEX_BITS))
    assert np.array_equal(lut.columns["data"], golden.RECIP_LUT)

    assert len(cam.columns["focal"]) == 1
    focal = int(cam.columns["focal"][0])
    near16 = int(cam.columns["near16"][0])
    width = int(cam.columns["width"][0])
    height = int(cam.columns["height"][0])
    assert (width, height) == (800, 600)
    assert 0 < focal < (1 << 16)
    assert 0 < near16 < (1 << 32)
    assert near16 == 205 * golden.BSPLINE_SCALE * 16      # near_q = 205，圆环 scale = 36

    d = stream_in.columns["d"]
    total = len(d)
    boundary = _project_boundary(near16)[0].size
    assert total > boundary + 500
    assert len(stream_in.columns["x"]) == total
    assert len(stream_in.columns["y"]) == total
    assert np.array_equal(stream_in.columns["tag"], np.arange(total))
    assert np.array_equal(stream_out.columns["tag"], np.arange(total))

    # 边界值那一段的 d 都在（全组合里 d 每个值出现 81 次）。
    bstart = total - 500 - boundary
    bd = d[bstart:bstart + boundary]
    for want in (0, -1, 1, (1 << golden.RECIP_INPUT_MAX_BITS) - 1,
                 1 << golden.RECIP_INPUT_MAX_BITS,
                 (1 << golden.RECIP_INPUT_MAX_BITS) + 1,
                 near16 - 1, near16, near16 + 1, -(1 << 40), 1 << 40):
        assert int((bd == want).sum()) == 81, f"边界 d = {want}"

    valid = stream_out.columns["valid"].astype(bool)
    dvalid = stream_out.columns["dvalid"].astype(bool)
    assert 0 < int(valid.sum()) < total
    assert int((dvalid & ~valid).sum()) > 0
    # 深度超出倒数范围或深于近平面时一定无效。
    assert not valid[d == 0].any()
    assert not valid[d >= (1 << golden.RECIP_INPUT_MAX_BITS)].any()
    assert not valid[d <= near16].any()


def test_project_wraparound_scalar():
    """300 条（前 200 条 + 边界值前 100 条）用 Python 大整数逐步回绕重算，逐位相同。"""
    ins, exps = CASES["project"].export({"n": 500, "seed": 1})
    cam = ins[1].columns
    x = ins[2].columns["x"]
    y = ins[2].columns["y"]
    d = ins[2].columns["d"]
    out = exps[0].columns
    focal = int(cam["focal"][0])
    near16 = int(cam["near16"][0])
    width = int(cam["width"][0])
    height = int(cam["height"][0])

    boundary = _project_boundary(near16)[0].size
    bstart = len(d) - 500 - boundary
    idx = list(range(200)) + list(range(bstart, bstart + 100))
    assert len(idx) == 300

    for i in idx:
        px, py, valid, dvalid = _project_scalar(
            int(x[i]), int(y[i]), int(d[i]), width, height, focal, near16)
        assert px == int(out["px_sub"][i]), f"第 {i} 条 x={int(x[i])} y={int(y[i])} d={int(d[i])} 的 px_sub"
        assert py == int(out["py_sub"][i]), f"第 {i} 条 x={int(x[i])} y={int(y[i])} d={int(d[i])} 的 py_sub"
        assert bool(valid) == bool(out["valid"][i]), f"第 {i} 条的 valid"
        assert bool(dvalid) == bool(out["dvalid"][i]), f"第 {i} 条的 dvalid"


# --------------------------------------------------------------------------- 需要 Questa

@pytest.fixture(scope="module")
def project_run(rtl_sim_level):
    if rtl_sim_level != "all":
        pytest.skip("RTL 全量仿真：设置 SRU_RTL_SIM=all")
    if QUESTA is None:
        pytest.skip("没有 Questa")
    try:
        with Q.questa_session(wait_s=0):
            pass
    except Q.QuestaBusy:
        pytest.skip("Questa 正忙")
    rc = rtl_sim.run_case("project", n=2000, seed=1, bp=50, wait_s=0)
    assert rc == 0
    return rc


def test_project_sim(project_run):
    assert project_run == 0
