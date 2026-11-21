"""沿法线位移单元（`sru_displace` / `sru.core.displace`）的测试。

三部分：

1. 纯 Python：`displace_q16` 对手算的例子（含负数恰好一半、`code = 128`），
   以及与「原来 `fill.prepare` 里那三行」的逐字重写比对随机数据。不启动仿真。
2. 纯 Python：两个用例的登记与随机向量导出（`en = 0` 原样通过、边界值覆盖）。
3. 需要 Questa（没有设置 `SRU_RTL_SIM=all`、没有仿真器或仿真器正忙就跳过）：
   `displace_random` 用小 n 跑一次，返回 0。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from sru.core import displace, golden
from tools import rtl_sim
from tools.rtl import questa as Q
from tools.rtl.cases import CASES

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()
RTL_SIM_LEVEL = os.environ.get("SRU_RTL_SIM", "")

SHIFT = 14
ZERO = 128


# --------------------------------------------------------------------------- 纯 Python：算法

def _ref_three_lines(x, y, d, nx, ny, nz, code, step, zero=ZERO):
    """原来 `fill.prepare` 里那三行的逐字重写（含 `dq` 那一行）。"""
    dq = (code - zero) * step
    x2 = x + golden.round_div(dq * nx, 1 << SHIFT)
    y2 = y + golden.round_div(dq * ny, 1 << SHIFT)
    d2 = d - golden.round_div(dq * nz, 1 << SHIFT)
    return x2, y2, d2


def test_hand_examples():
    """手算：零位移、半远离零（正负）、d 取负号、大数值。"""
    x = np.array([1000, 1000, 1000, 0, 0, 0, 100, 100, 100], dtype=np.int64)
    y = np.array([-2000, -2000, -2000, 0, 0, 0, -100, -100, -100], dtype=np.int64)
    d = np.array([3000, 3000, 3000, 50, 50, 50, 100, 100, 100], dtype=np.int64)
    nx = np.array([8192, 8192, 8192, 8192, 8192, 16384, 8192, 8192, 8192],
                  dtype=np.int64)
    ny = np.array([-8192, -8192, -8192, 8192, -8192, 0, -8192, -8192, -8192],
                  dtype=np.int64)
    nz = np.array([16384, 16384, 16384, 0, 0, 16384, 0, 0, 0], dtype=np.int64)
    # 第 1 条：code = 128，零位移。
    # 第 2/3 条：dq = ±1，±8192 落在恰好一半（正负都远离零）。
    # 第 4/5 条：dq = ±3，±3*8192 也是恰好一半。
    # 第 6 条：nz = 16384（1.0），d 减 1。
    # 第 7-9 条：step = 2、code = 131 / 125 / 130，dq = 6 / -6 / 4，
    # n = ±8192 → ±3 / ±3 / ±2。
    code = np.array([128, 129, 127, 131, 125, 129, 131, 125, 130],
                    dtype=np.int64)
    step = np.array([5, 1, 1, 2, 2, 1, 2, 2, 2], dtype=np.int64)

    gx, gy, gd = displace.displace_q16(x, y, d, nx, ny, nz, code, step)

    assert gx[0] == 1000 and gy[0] == -2000 and gd[0] == 3000
    assert gx[1] == 1001 and gy[1] == -2001 and gd[1] == 2999
    assert gx[2] == 999 and gy[2] == -1999 and gd[2] == 3001
    assert gx[3] == 3 and gy[3] == 3 and gd[3] == 50
    assert gx[4] == -3 and gy[4] == 3 and gd[4] == 50
    assert gx[5] == 1 and gd[5] == 49
    assert gx[6] == 103 and gy[6] == -103 and gd[6] == 100
    assert gx[7] == 97 and gy[7] == -97 and gd[7] == 100
    assert gx[8] == 102 and gy[8] == -102 and gd[8] == 100

    # 与逐字重写一致。
    rx, ry, rd = _ref_three_lines(x, y, d, nx, ny, nz, code, step)
    assert np.array_equal(gx, rx) and np.array_equal(gy, ry)
    assert np.array_equal(gd, rd)


def test_matches_original_three_lines():
    """随机数据（含两万个点与恰好一半）与原来那三行逐位相同。"""
    rng = np.random.default_rng(11)
    n = 20000
    x = rng.integers(-(1 << 38), 1 << 38, n, dtype=np.int64)
    y = rng.integers(-(1 << 38), 1 << 38, n, dtype=np.int64)
    d = rng.integers(-(1 << 38), 1 << 38, n, dtype=np.int64)
    nx = rng.integers(-16384, 16385, n, dtype=np.int64)
    ny = rng.integers(-16384, 16385, n, dtype=np.int64)
    nz = rng.integers(-16384, 16385, n, dtype=np.int64)
    code = rng.integers(0, 256, n, dtype=np.int64)
    step = rng.integers(-128, 128, n, dtype=np.int64)

    # 每 64 条放一个 code = 128；另外放恰好一半的所有奇数倍（正负）。
    code[0::64] = ZERO
    k = np.arange(n // 6, dtype=np.int64)
    odd = 2 * (k % 63) + 1
    code[:k.size * 6:6] = ZERO + odd[:k.size]
    step[:k.size * 6:6] = 1
    code[1:k.size * 6:6] = ZERO - odd[:k.size]
    step[1:k.size * 6:6] = 1
    for arr in (nx, ny, nz):
        arr[0::6] = 0
        arr[1::6] = 8192
        arr[2::6] = -8192

    gx, gy, gd = displace.displace_q16(x, y, d, nx, ny, nz, code, step)
    rx, ry, rd = _ref_three_lines(x, y, d, nx, ny, nz, code, step)
    assert np.array_equal(gx, rx)
    assert np.array_equal(gy, ry)
    assert np.array_equal(gd, rd)

    # code = 128 的条目确实原样返回。
    zero = code == ZERO
    assert int(zero.sum()) > 0
    assert np.array_equal(gx[zero], x[zero])
    assert np.array_equal(gy[zero], y[zero])
    assert np.array_equal(gd[zero], d[zero])


# --------------------------------------------------------------------------- 纯 Python：用例登记与导出

def test_case_registration():
    for name, default_n in (("displace_random", 30000), ("displace_asset", 20000)):
        assert name in CASES
        case = CASES[name]
        assert case.top == "tb_displace"
        assert case.default_n == default_n
        for src in case.sources:
            assert (REPO / src).is_file(), f"{name} 缺少源文件 {src}"
    assert (REPO / "rtl/src/tex/sru_displace.sv").is_file()
    assert (REPO / "rtl/tb/tex/tb_displace.sv").is_file()


def test_random_export_matches_and_covers_boundaries():
    """小规模导出：期望 = 金模型按 en 选择；特殊输入确实都出现了。"""
    ins, exps = CASES["displace_random"].export({"n": 400, "seed": 3})
    assert [s.arg for s in ins] == ["in"]
    assert [s.arg for s in exps] == ["out"]
    assert exps[0].mode == "ordered"
    assert [f.name for f in ins[0].fields] == [
        "x", "y", "d", "nx", "ny", "nz", "code", "step", "en", "user"]
    assert [f.name for f in exps[0].fields] == ["x", "y", "d", "user"]

    cols = ins[0].columns
    out = exps[0].columns
    n = int(cols["x"].size)
    assert n == 400
    assert np.array_equal(out["user"], cols["user"])

    gx, gy, gd = displace.displace_q16(
        cols["x"], cols["y"], cols["d"], cols["nx"], cols["ny"], cols["nz"],
        cols["code"], cols["step"])
    use = cols["en"] != 0
    assert np.array_equal(out["x"], np.where(use, gx, cols["x"]))
    assert np.array_equal(out["y"], np.where(use, gy, cols["y"]))
    assert np.array_equal(out["d"], np.where(use, gd, cols["d"]))

    # 边界覆盖：code = 0 / 255 / 128、法线 ±1.0 / 0、en = 0、恰好一半。
    assert np.any(cols["code"] == 0)
    assert np.any(cols["code"] == 255)
    assert np.any((cols["code"] == ZERO) & (cols["en"] != 0))
    assert np.any(cols["nx"] == 16384) and np.any(cols["nx"] == -16384)
    assert np.any(cols["nx"] == 0)
    assert np.any(cols["en"] == 0)
    dq = (cols["code"] - ZERO) * cols["step"]
    for comp in ("nx", "ny", "nz"):
        p = dq * cols[comp]
        assert np.any(np.abs(p) % (1 << SHIFT) == (1 << (SHIFT - 1)))

    # 位移后仍在 40 位有符号范围内。
    for key in ("x", "y", "d"):
        assert int(out[key].min()) >= -(1 << 39)
        assert int(out[key].max()) <= (1 << 39) - 1


def test_asset_export_requires_asset():
    """没有正式资产时报清楚的错，而不是悄悄生成空向量。"""
    asset = REPO / "tmp" / "m41_shade.sru"
    if asset.is_file():
        pytest.skip("正式资产存在，跳过缺资产检查")
    with pytest.raises(ValueError, match="m41_shade.sru"):
        CASES["displace_asset"].export({"n": 10, "seed": 1})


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


def test_displace_sim_small():
    _require_questa()
    rc = rtl_sim.run_case("displace_random", n=500, seed=1, bp=50, wait_s=0)
    assert rc == 0
