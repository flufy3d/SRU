#!/usr/bin/env python
"""倒数平方根单元 `sru_rsqrt` 的仿真用例。

lut 流是 256 项查找表（`sru.core.normal._RSQRT_LUT`，表项 < 2^19）；in 流是 63 位无符号 x，
0 表示无效；期望输出 y、s 整批走金模型 `sru.core.normal._rsqrt_unit`。

in 流分三部分（合起来 `n` 条，边界排在最前）：

  1. 边界：0、1、2、3、2^62-1、2^62、2^63-1；每个 k = 1..62 的 2^k-1、2^k、2^k+1；
     每个查找表区间（m ∈ [2^24, 2^25)，步长 2^16）的两端的 m，直接当 x，再各左移 1 位
     （e 为奇数）、右移 4 / 12 / 16 位（e 为负、归一化后落进别的查找表区间）各一份。
  2. 一半随机：按位长均匀（1..63 位）。
  3. 其余：三个 ±2^30 以内整数的平方和，贴近真实的 |n|²。

跑法：

    python -m tools.rtl_sim rsqrt
    python -m tools.rtl_sim rsqrt --n 20000 --bp 80 --seed 3
"""

from __future__ import annotations

import numpy as np

from tools.rtl.cases import CASES, Case, Stream
from tools.rtl.vec import Field

RSQRT_LUT_FIELDS = [
    Field("addr", 8, False),
    Field("data", 20, False),
]

RSQRT_IN_FIELDS = [
    Field("tag", 32, False),
    Field("x", 63, False),
]

RSQRT_OUT_FIELDS = [
    Field("tag", 32, False),
    Field("y", 20, False),
    Field("s", 6, False),
]

RSQRT_LUT_SOURCE = "sru.core.normal._RSQRT_LUT"
RSQRT_IN_SOURCE = "tools.rtl.cases_normal（固定边界值 + 按位长随机 + 三个平方和）"
RSQRT_OUT_SOURCE = "sru.core.normal._rsqrt_unit"

# 金模型里奇数指数时的常数 C = round(2^19 / sqrt(2))；RTL 里写死同一个数。
RSQRT_ODD_C = 370728
# x 的有效范围：63 位无符号正整数，0 表示无效。
RSQRT_MAX_X = (1 << 63) - 1


def _rsqrt_boundary() -> np.ndarray:
    """固定的边界输入：0..3、2^62 附近、每个位长、每个查找表区间的两端及其移位版本。"""
    vals = [0, 1, 2, 3, (1 << 62) - 1, 1 << 62, RSQRT_MAX_X]
    for k in range(1, 63):
        vals += [(1 << k) - 1, 1 << k, (1 << k) + 1]
    base = 1 << 24          # 归一化尾数 m 的下界
    span = 1 << 16          # 一个查找表区间（索引取 m[23:16]）
    for i in range(1 << 8):
        for m in (base + i * span, base + i * span + span - 1):
            vals += [m, m << 1, m >> 4, m >> 12, m >> 16]
    return np.array(vals, dtype=np.int64)


def _bitlen_uniform(rng, count: int, max_bits: int = 63) -> np.ndarray:
    """按位长均匀：位长在 [1, max_bits] 上均匀，位长内均匀（最高位固定为 1）。"""
    bl = rng.integers(1, max_bits + 1, count, dtype=np.int64)
    top = np.left_shift(np.int64(1), bl - 1)
    raw = rng.integers(0, np.int64(1) << (max_bits - 1), count, dtype=np.int64)
    return top | (raw & (top - 1))


def _sum_of_squares(rng, count: int) -> np.ndarray:
    """三个 ±2^30 以内整数的平方和：|n|² 的量级，最大 3 * 2^60 < 2^63。"""
    comps = rng.integers(-(1 << 30), (1 << 30) + 1, (3, count), dtype=np.int64)
    return (comps * comps).sum(axis=0)


def _rsqrt_export(params: dict) -> tuple[list[Stream], list[Stream]]:
    """倒数平方根向量：lut 流是 256 项查找表，in 流是边界值加随机 x，期望输出整批走金模型。"""
    from sru.core import normal

    n = int(params["n"])
    seed = int(params["seed"])
    if n < 0:
        raise ValueError(f"n 不能为负：{n}")
    rng = np.random.default_rng(seed)

    odd_c = int(round((1 << 19) / np.sqrt(2)))
    assert odd_c == RSQRT_ODD_C, f"奇数指数的常数变了：{odd_c} != {RSQRT_ODD_C}"

    fixed = _rsqrt_boundary()
    if n <= fixed.size:
        x = fixed[:n].copy()
        n_fixed, n_bl, n_sq = n, 0, 0
    else:
        extra = n - fixed.size
        half = extra // 2
        n_fixed, n_bl, n_sq = fixed.size, half, extra - half
        x = np.concatenate([fixed, _bitlen_uniform(rng, half),
                            _sum_of_squares(rng, n_sq)])
        if x.size != n:
            raise ValueError(f"向量条数 {x.size} 与 n = {n} 不符")

    if int(x.min()) < 0 or int(x.max()) > RSQRT_MAX_X:
        raise ValueError(f"x 越界：[{int(x.min())}, {int(x.max())}]")

    tag = np.arange(x.size, dtype=np.int64)
    y, s = normal._rsqrt_unit(x)
    print(f"rsqrt 向量：{x.size} 条（固定边界 {n_fixed}、按位长随机 {n_bl}、"
          f"三个平方和 {n_sq}，seed={seed}）", flush=True)

    lut_stream = Stream(
        arg="lut",
        fields=list(RSQRT_LUT_FIELDS),
        columns={
            "addr": np.arange(1 << 8, dtype=np.int64),
            "data": np.asarray(normal._RSQRT_LUT, dtype=np.int64),
        },
        source=RSQRT_LUT_SOURCE,
    )
    in_stream = Stream(
        arg="in",
        fields=list(RSQRT_IN_FIELDS),
        columns={"tag": tag, "x": x},
        source=RSQRT_IN_SOURCE,
    )
    out_stream = Stream(
        arg="out",
        fields=list(RSQRT_OUT_FIELDS),
        columns={"tag": tag.copy(), "y": np.asarray(y, dtype=np.int64),
                 "s": np.asarray(s, dtype=np.int64)},
        source=RSQRT_OUT_SOURCE,
        mode="ordered",
    )
    return [lut_stream, in_stream], [out_stream]


CASES["rsqrt"] = Case(
    name="rsqrt",
    top="tb_rsqrt",
    sources=[
        "rtl/tb/tb_clkrst.sv",
        "rtl/tb/vec_source.sv",
        "rtl/tb/vec_sink.sv",
        "rtl/src/sru_rsqrt.sv",
        "rtl/tb/tb_rsqrt.sv",
    ],
    export=_rsqrt_export,
    default_n=200000,
)
