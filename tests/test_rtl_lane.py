"""屏幕分块到「路」的地址映射（`sru_lane_map`）与 z-buffer 随机读口（`zbuf_rd`）的测试。

三部分：

1. 纯 Python（numpy 整批）：对 LANES = 1、2、4（800x600、TLOG=4）和小尺寸参数，
   `(x, y) -> (lane, addr)` 在整个画面上是单射、`addr < LANE_NPIX`，每一路分到的
   像素数之差不超过总数的 3%；`LANES = 1` 时 `lane` 恒为 0。同时钉住两个几何数
   （LANE_NPIX / LAW）的期望值。
2. 用例登记：`lane_map_1/2/4/small` 与 `zbuf_rd` 的顶层、默认条数、源文件都在。
3. 需要 Questa（没有设置 `SRU_RTL_SIM=all`、没有仿真器或仿真器正忙就跳过）：
   `lane_map_4`（n 取小）、`lane_map_small`、`zbuf_rd` 返回 0。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from tools import rtl_sim
from tools.rtl import questa as Q
from tools.rtl.cases import CASES
from tools.rtl.cases_lane import lane_geometry, lane_law, lane_map, lane_npix

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()
RTL_SIM_LEVEL = os.environ.get("SRU_RTL_SIM", "")

# (W, H, TLOG, LANES, LANE_NPIX, LAW)
GEOMETRY_CASES = [
    (800, 600, 4, 1, 486400, 19),
    (800, 600, 4, 2, 243200, 18),
    (800, 600, 4, 4, 126464, 17),
    (40, 24, 2, 1, 960, 10),
    (40, 24, 2, 2, 480, 9),
    (40, 24, 2, 4, 288, 9),
]


def _grid_xy(W: int, H: int) -> tuple[np.ndarray, np.ndarray]:
    """整个画面的 (x, y)，按行扫描（y 外层、x 内层）。"""
    y, x = np.divmod(np.arange(W * H, dtype=np.int64), W)
    return x, y


def _check_bijection(W: int, H: int, TLOG: int, LANES: int):
    """单射 + 地址上界 + 每路像素数，返回 (每路像素数, LANE_NPIX, LAW, 极差)。"""
    x, y = _grid_xy(W, H)
    lane, addr = lane_map(x, y, W, H, TLOG, LANES)
    npix = lane_npix(W, H, TLOG, LANES)
    law = lane_law(W, H, TLOG, LANES)

    assert lane.shape == addr.shape == x.shape
    assert int(lane.min()) >= 0 and int(lane.max()) < LANES
    assert int(addr.min()) >= 0 and int(addr.max()) < npix
    # 每一路一块存储器：把 lane 拼进键，等价于逐路检查地址不重复。
    # 键的范围是 LANES * LANE_NPIX（默认 4 * 126464 = 505856），用计数数组
    # 检查每个键最多出现一次，比排序快。
    key = lane.astype(np.int64) * npix + addr.astype(np.int64)
    hit = np.bincount(key.astype(np.int64))
    assert int(hit.max()) <= 1, f"{W}x{H} TLOG={TLOG} LANES={LANES} 不是单射"

    counts = np.bincount(lane.astype(np.int64), minlength=LANES)
    spread = int(counts.max() - counts.min())
    total = W * H
    assert spread <= 0.03 * total, (
        f"{W}x{H} TLOG={TLOG} LANES={LANES}：每路像素数 {counts.tolist()}，"
        f"极差 {spread} 超过总数的 3%（{0.03 * total:.1f}）")
    if LANES == 1:
        assert np.all(lane == 0)
    return counts, npix, law, spread


@pytest.mark.parametrize("W,H,TLOG,LANES,npix,law", GEOMETRY_CASES)
def test_lane_map_bijection_and_balance(W, H, TLOG, LANES, npix, law):
    counts, got_npix, got_law, spread = _check_bijection(W, H, TLOG, LANES)
    total = W * H
    print(f"{W}x{H} TLOG={TLOG} LANES={LANES}: LANE_NPIX={got_npix} LAW={got_law} "
          f"每路像素 {counts.tolist()} 极差 {spread} "
          f"（{100.0 * spread / total:.3f}%）")
    assert got_npix == npix
    assert got_law == law


def test_lane_map_geometry_matches_package_values():
    """Python 侧的几何数就是 sru_pkg 两个函数该给的数（同时钉住 LAW）。"""
    for W, H, TLOG, LANES, npix, law in GEOMETRY_CASES:
        txn, tyn, kw, got_npix, got_law = lane_geometry(W, H, TLOG, LANES)
        assert txn == (W + (1 << TLOG) - 1) // (1 << TLOG)
        assert tyn == (H + (1 << TLOG) - 1) // (1 << TLOG)
        assert kw == (txn + LANES - 1) // LANES
        assert got_npix == tyn * kw * (1 << (2 * TLOG)) == npix
        assert got_law == law


def test_lane_map_lanes_one_is_zero():
    """LANES = 1：lane 恒为 0，地址在每一路存储器范围内且不重复。"""
    W, H, TLOG = 800, 600, 4
    x, y = _grid_xy(W, H)
    lane, addr = lane_map(x, y, W, H, TLOG, 1)
    assert np.all(lane == 0)
    assert int(addr.max()) < lane_npix(W, H, TLOG, 1)
    assert int(np.bincount(addr).max()) <= 1


# --------------------------------------------------------------------------- 用例登记

def test_lane_case_registration():
    expected = {
        "lane_map_1": ("tb_lane_map_1", 20000),
        "lane_map_2": ("tb_lane_map_2", 20000),
        "lane_map_4": ("tb_lane_map_4", 20000),
        "lane_map_small": ("tb_lane_map_small", 0),
        "zbuf_rd": ("tb_zbuf_rd", 20000),
    }
    for name, (top, default_n) in expected.items():
        assert name in CASES
        assert CASES[name].top == top
        assert CASES[name].default_n == default_n
        for src in CASES[name].sources:
            assert (REPO / src).is_file(), f"{name} 缺少源文件 {src}"
    _ins, zbuf_exps = CASES["zbuf_rd"].export({"n": 64, "seed": 1})
    assert zbuf_exps[0].mode == "sorted"
    assert zbuf_exps[0].key == ["addr"]


def test_lane_map_small_export_shape():
    """小尺寸用例：全部 960 个像素，输出按输入顺序，地址与 Python 模型一致。"""
    ins, exps = CASES["lane_map_small"].export({"n": 0, "seed": 1})
    assert [s.arg for s in ins] == ["in"]
    assert [s.arg for s in exps] == ["out"]
    x = ins[0].columns["x"]
    y = ins[0].columns["y"]
    assert x.size == y.size == 40 * 24
    assert exps[0].mode == "ordered"
    assert [f.name for f in exps[0].fields] == ["lane", "addr"]
    law = lane_law(40, 24, 2, 4)
    assert exps[0].fields[1].bits == law == 9
    lane_ref, addr_ref = lane_map(x, y, 40, 24, 2, 4)
    assert np.array_equal(exps[0].columns["lane"], lane_ref)
    assert np.array_equal(exps[0].columns["addr"], addr_ref)
    assert int(addr_ref.max()) < lane_npix(40, 24, 2, 4)


def test_lane_map_default_export_coverage():
    """默认用例的输入确实覆盖四角、块边界两侧，并且随机条数由 n 控制。"""
    ins, exps = CASES["lane_map_4"].export({"n": 500, "seed": 3})
    x = ins[0].columns["x"]
    y = ins[0].columns["y"]
    assert x.size == y.size
    # 每隔 7 个像素 + 四角 + 块边界两侧 + 500 个随机
    txn = (800 + 15) // 16
    tyn = (600 + 15) // 16
    expect = (800 * 600 + 6) // 7 + 4 + 2 * (txn - 1) * 600 + 2 * (tyn - 1) * 800 + 500
    assert x.size == expect, f"输入条数 {x.size} != {expect}"
    key = set((x.astype(np.int64) * 600 + y).tolist())
    for cx, cy in ((0, 0), (799, 0), (0, 599), (799, 599)):
        assert cx * 600 + cy in key
    for bx in (16 * i for i in range(1, txn)):
        assert (bx - 1) * 600 in key
        assert bx * 600 in key
    for by in (16 * i for i in range(1, tyn)):
        assert (by - 1) in key
        assert by in key
    law = lane_law(800, 600, 4, 4)
    assert exps[0].fields[1].bits == law == 17
    assert exps[0].columns["lane"].size == x.size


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


def test_lane_map_4_sim():
    _require_questa()
    rc = rtl_sim.run_case("lane_map_4", n=500, seed=1, bp=50, wait_s=0)
    assert rc == 0


def test_lane_map_small_sim():
    _require_questa()
    rc = rtl_sim.run_case("lane_map_small", n=0, seed=1, bp=50, wait_s=0)
    assert rc == 0


def test_zbuf_rd_sim():
    _require_questa()
    rc = rtl_sim.run_case("zbuf_rd", n=20000, seed=1, bp=50, wait_s=0)
    assert rc == 0
