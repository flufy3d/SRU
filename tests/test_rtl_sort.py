"""深度分桶排序单元（`sru_depth_sort`）的测试。

四部分：

1. 用例登记：三个用例的顶层、默认条数、源文件都在。
2. 纯 Python：桶号取值范围与负桶号的办法。负桶号的取值个数没有比 32 位有符号
   更小的上界，所以 RTL 把负桶号的面片单独作为一类、类内按 (b, n) 排；这里用
   2000 组随机与极端 `dmin` 验证这个办法与 `np.lexsort((arange, b))` 逐元素相同。
3. 纯 Python：`depth_sort_scenes` 的两帧条数是 1152 + 32，期望顺序每帧都是一个排列，
   `last` 落在帧尾。
4. 需要 Questa：跑一次 `depth_sort_random` 仿真（没有设置 `SRU_RTL_SIM=all`、没有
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
from tools.rtl.cases_sort import (
    NB_DEFAULT, bucket_sort_integer, order_from_dmin,
)

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()
RTL_SIM_LEVEL = os.environ.get("SRU_RTL_SIM", "")

TORUS_PATCHES = 1152
TEAPOT_PATCHES = 32


def _export(name: str, n: int = 0, seed: int = 1):
    ins, exps = CASES[name].export({"n": n, "seed": seed})
    assert [s.arg for s in ins] == ["in"]
    assert [s.arg for s in exps] == ["out"]
    return ins[0], exps[0]


def _buckets(dmin, nb=NB_DEFAULT):
    """金模型的 lo / hi / step / b（与 depth_bucket_order 相同）。"""
    dmin = np.asarray(dmin, dtype=np.int64)
    lo = max(int(dmin.min()), 1)
    hi = max(int(dmin.max()), lo + 1)
    step = max((hi - lo + nb - 1) // nb, 1)
    return (dmin - lo) // step, lo, hi, step


# --------------------------------------------------------------------------- 用例与导出

def test_depth_sort_case_registration():
    assert {"depth_sort_scenes", "depth_sort_asset", "depth_sort_random"} <= set(CASES)
    for name in ("depth_sort_scenes", "depth_sort_asset"):
        assert CASES[name].top == "tb_depth_sort"
        assert CASES[name].default_n == 0
    assert CASES["depth_sort_random"].top == "tb_depth_sort"
    assert CASES["depth_sort_random"].default_n == 3000
    for name in ("depth_sort_scenes", "depth_sort_asset", "depth_sort_random"):
        for src in CASES[name].sources:
            assert (REPO / src).is_file(), f"{name} 缺少源文件 {src}"
    assert (REPO / "rtl/src/dice/sru_depth_sort.sv").is_file()
    assert (REPO / "rtl/tb/dice/tb_depth_sort.sv").is_file()


# --------------------------------------------------------------------------- 桶号范围

def test_bucket_range_and_negative_key():
    """非负桶号落在 [0, NB]（NB + 1 个桶），负桶号的键 b + 2^32 装进 32 位。"""
    # 跨度正好 NB：step 退化成 1，b 能取到 NB —— 所以直方图要 NB + 1 个桶
    b, lo, hi, step = _buckets(np.arange(1, NB_DEFAULT + 2))
    assert (lo, hi, step) == (1, NB_DEFAULT + 1, 1)
    assert int(b.min()) == 0 and int(b.max()) == NB_DEFAULT

    # 最小 dmin >= 1 时 b 不会超过 NB（随机抽查）
    rng = np.random.default_rng(7)
    for _ in range(200):
        dmin = rng.integers(1, 1 << 20, int(rng.integers(1, 50)), dtype=np.int64)
        b, *_ = _buckets(dmin)
        assert int(b.min()) >= 0 and int(b.max()) <= NB_DEFAULT

    # 负桶号：最小能到 -2^31 - 1（lo 夹到 1、step = 1），键 = 2^31 - 1 仍在 32 位内
    b, lo, hi, step = _buckets(np.array([-(2 ** 31), 2], dtype=np.int64))
    assert (lo, hi, step) == (1, 2, 1)
    assert int(b.min()) == -(2 ** 31) - 1
    key = b[b < 0] + (1 << 32)
    assert int(key.min()) == (1 << 31) - 1
    assert int(key.max()) < (1 << 32)

    # 负桶号与 dmin <= 0 完全重合（正桶号 <=> dmin >= 1）
    rng = np.random.default_rng(11)
    for _ in range(200):
        dmin = rng.integers(-(1 << 20), 1 << 20, int(rng.integers(1, 50)),
                            dtype=np.int64)
        b, *_ = _buckets(dmin)
        assert np.array_equal(b < 0, dmin <= 0)


def test_bucket_sort_integer_matches_lexsort():
    """负桶号单独一类 + 非负桶号计数排序的办法，与 lexsort((arange, b)) 相同。"""
    rng = np.random.default_rng(20261120)
    cases = []

    # 极端用例先钉死
    cases.append(np.array([0], dtype=np.int64))
    cases.append(np.array([-(2 ** 31)], dtype=np.int64))
    cases.append(np.array([2 ** 31 - 1], dtype=np.int64))
    cases.append(np.array([-(2 ** 31), 2 ** 31 - 1], dtype=np.int64))
    cases.append(np.array([-(2 ** 31), 2], dtype=np.int64))          # b = -2^31-1
    cases.append(np.full(64, -12345, dtype=np.int64))                # 全相同（负）
    cases.append(np.full(64, 12345, dtype=np.int64))                 # 全相同（正）
    cases.append(np.zeros(64, dtype=np.int64))                       # 全 0
    cases.append(np.ones(64, dtype=np.int64))                        # 全 1
    cases.append(np.arange(1, NB_DEFAULT + 2, dtype=np.int64))       # b 顶到 NB
    cases.append(np.arange(1, NB_DEFAULT + 1, dtype=np.int64))       # b 顶到 NB-1
    cases.append(np.array(list(range(-40, 0)) + list(range(1, 41)),
                          dtype=np.int64))                           # 跨 0
    cases.append(np.arange(-5, 5, dtype=np.int64))                   # 小跨度含 0
    cases.append(np.array([-1, 0, 1], dtype=np.int64))

    # 随机：各种分布凑 2000 组
    spans = (2, 3, 17, NB_DEFAULT, NB_DEFAULT + 1, 1000, 1 << 20, 1 << 31)
    while len(cases) < 2000:
        n = int(rng.integers(1, 200))
        kind = int(rng.integers(0, 6))
        if kind == 0:       # 非负、跨度随机
            span = int(spans[int(rng.integers(0, len(spans)))])
            base = int(rng.integers(0, 1 << 20))
            dmin = rng.integers(base, base + span + 1, n, dtype=np.int64)
        elif kind == 1:     # 跨 0，跨度随机
            span = int(spans[int(rng.integers(0, len(spans)))])
            dmin = rng.integers(-span, span + 1, n, dtype=np.int64)
        elif kind == 2:     # 全负
            dmin = rng.integers(-(1 << 20), 1, n, dtype=np.int64)
        elif kind == 3:     # 大量重复值
            vals = rng.integers(-20, 21, int(rng.integers(1, 5)), dtype=np.int64)
            dmin = vals[rng.integers(0, vals.size, n)]
        elif kind == 4:     # 极值附近
            vals = np.array([-(2 ** 31), -(2 ** 31) + 1, -1, 0, 1, 2,
                             2 ** 31 - 2, 2 ** 31 - 1], dtype=np.int64)
            dmin = vals[rng.integers(0, vals.size, n)]
        else:               # 全相同
            dmin = np.full(n, int(rng.integers(-(1 << 20), 1 << 20)),
                           dtype=np.int64)
        cases.append(dmin.astype(np.int64))

    for i, dmin in enumerate(cases):
        b, *_ = _buckets(dmin)
        want = np.lexsort((np.arange(dmin.size, dtype=np.int64), b))
        got = bucket_sort_integer(dmin, NB_DEFAULT)
        if not np.array_equal(got, want):
            raise AssertionError(
                f"第 {i} 组（n={dmin.size}）：排序结果与 lexsort 不同\n"
                f"  dmin={dmin[:10].tolist()} b={b[:10].tolist()}\n"
                f"  want={want[:10].tolist()} got={got[:10].tolist()}")


# --------------------------------------------------------------------------- 导出

def test_depth_sort_scenes_export():
    stream_in, stream_out = _export("depth_sort_scenes")
    assert [f.name for f in stream_in.fields] == ["dmin", "last"]
    assert [f.name for f in stream_out.fields] == ["pid", "last"]
    assert stream_out.source == "sru.core.golden.depth_bucket_order"
    assert stream_in.mode == "ordered"
    assert stream_out.mode == "ordered"

    dmin = stream_in.columns["dmin"]
    in_last = stream_in.columns["last"]
    pid = stream_out.columns["pid"]
    out_last = stream_out.columns["last"]

    total = TORUS_PATCHES + TEAPOT_PATCHES
    assert dmin.size == in_last.size == pid.size == out_last.size == total
    assert dmin.min() >= -(1 << 31) and dmin.max() < (1 << 31)

    # 两帧：第 1 帧 1152 条、第 2 帧 32 条；last 落在帧尾
    assert int(in_last.sum()) == 2
    assert list(np.flatnonzero(in_last)) == [TORUS_PATCHES - 1, total - 1]
    assert np.array_equal(in_last, out_last)

    # 每帧的期望顺序都是一个排列（每个面片号恰好出现一次）
    starts = [0, TORUS_PATCHES]
    sizes = [TORUS_PATCHES, TEAPOT_PATCHES]
    for start, size in zip(starts, sizes):
        seg = np.asarray(pid[start:start + size], dtype=np.int64)
        assert np.array_equal(np.sort(seg), np.arange(size))

    # 期望顺序与「从 dmin 直接算」一致（金模型在导出里已断言过一次，这里再钉一遍）
    for start, size in zip(starts, sizes):
        want = order_from_dmin(dmin[start:start + size])
        assert np.array_equal(np.asarray(pid[start:start + size], dtype=np.int64),
                              want)


# --------------------------------------------------------------------------- 需要 Questa

@pytest.fixture(scope="module")
def depth_sort_run():
    if RTL_SIM_LEVEL != "all":
        pytest.skip("RTL 全量仿真：设置 SRU_RTL_SIM=all")
    if QUESTA is None:
        pytest.skip("没有 Questa")
    try:
        with Q.questa_session(wait_s=0):
            pass
    except Q.QuestaBusy:
        pytest.skip("Questa 正忙")
    rc = rtl_sim.run_case("depth_sort_random", n=500, seed=1, bp=50, wait_s=0)
    assert rc == 0
    return rc


def test_depth_sort_random_sim(depth_sort_run):
    assert depth_sort_run == 0
