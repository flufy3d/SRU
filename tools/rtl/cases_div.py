#!/usr/bin/env python
"""精确向下取整除法器 `sru_div_floor` 的仿真用例。

一条输入记录 = 一次 `floor(num / den)`：`num` 64 位有符号、`den` 32 位无符号（> 0）。
期望输出是 `numpy.floor_divide(num, den)`——就是金模型 `sru.core.fill._fill_quads` 里
interp 那两个 `// den1` 的语义（Python / numpy 的向下取整，不是向零取整）。

输入分三部分（合起来 `n` 条，边界排在最前）：

  1. 边界：`num` ∈ {0, ±1, ±2, 2^63-1, -2^63, -2^63+1} × `den` ∈ {1, 2, 3, 7, 2^16, 2^31,
     2^32-1} 的全组合；再加若干组随机 `(k, den)` 的 ±(k*den) 与 ±(k*den)±1
     （恰好整除及其两侧）。
  2. 贴近真实用法的一半：`den` 在 [1, 2^28]，`num = den*q + r`，`q` 在 ±2^28 上均匀、
     `r` 在 [0, den) 上均匀，再随机取负。
  3. 其余：`num` 按位长均匀（1..63 位，随机符号），`den` 按位长均匀（1..32 位）。

跑法：

    python -m tools.rtl_sim div_floor
    python -m tools.rtl_sim div_floor --n 20000 --bp 80 --seed 3
"""

from __future__ import annotations

import numpy as np

from tools.rtl.cases import CASES, Case, Stream
from tools.rtl.vec import Field

DIV_IN_FIELDS = [
    Field("tag", 32, False),
    Field("num", 64, True),
    Field("den", 32, False),
]

DIV_OUT_FIELDS = [
    Field("tag", 32, False),
    Field("quo", 64, True),
]

DIV_SOURCE_IN = ("tools.rtl.cases_div（边界全组合 + 随机 (k, den) 的整除边界 + "
                 "den ≤ 2^28 的 interp 量级 + 按位长随机）")
DIV_SOURCE_OUT = "numpy.floor_divide（同 sru.core.fill._fill_quads 的 interp）"

# 边界值：0、±1、±2、int64 的两端与 -2^63+1。
_BOUNDARY_NUMS = (0, 1, -1, 2, -2, (1 << 63) - 1, -(1 << 63), -(1 << 63) + 1)
# 除数边界：1、小素数、2 的幂、32 位全 1。
_BOUNDARY_DENS = (1, 2, 3, 7, 1 << 16, 1 << 31, (1 << 32) - 1)


def _bitlen_uniform(rng, count: int, max_bits: int) -> np.ndarray:
    """按位长均匀：位长在 [1, max_bits] 上均匀，位长内均匀（最高位固定为 1）。"""
    bl = rng.integers(1, max_bits + 1, count, dtype=np.int64)
    top = np.left_shift(np.int64(1), bl - 1)
    raw = rng.integers(0, np.int64(1) << (max_bits - 1), count, dtype=np.int64)
    return top | (raw & (top - 1))


def _boundary_records(rng, n_extra: int = 6) -> tuple:
    """边界记录：全组合在前，然后 n_extra 组随机 (k, den) 的 ±(k*den)、±(k*den)±1。"""
    nums: list = []
    dens: list = []
    for num in _BOUNDARY_NUMS:
        for den in _BOUNDARY_DENS:
            nums.append(num)
            dens.append(den)

    for _ in range(n_extra):
        # den 按位长随机（1..32 位）；k 的上界保证 k*den + 1 仍在 int64 内。
        den = int(_bitlen_uniform(rng, 1, 32)[0])
        k_hi = min(1 << 28, ((1 << 63) - 2) // den)
        k = int(rng.integers(1, k_hi + 1))
        kd = k * den
        for num in (kd, -kd, kd + 1, kd - 1, -kd + 1, -kd - 1):
            nums.append(num)
            dens.append(den)

    return (np.array(nums, dtype=np.int64), np.array(dens, dtype=np.int64))


def _realistic_records(rng, count: int) -> tuple:
    """贴近真实用法：den 在 [1, 2^28]，num = den*q + r（q 在 ±2^28 上均匀、r 在 [0, den)）。"""
    den = rng.integers(1, (1 << 28) + 1, count, dtype=np.int64)
    q = rng.integers(-(1 << 28), (1 << 28) + 1, count, dtype=np.int64)
    r = rng.integers(0, den, dtype=np.int64)
    num = den * q + r                                   # |num| <= 2^56，不会溢出
    num = np.where(rng.integers(0, 2, count, dtype=np.int64) == 1, -num, num)
    return num.astype(np.int64), den


def _random_records(rng, count: int) -> tuple:
    """其余：num 按位长均匀（1..63 位，随机符号），den 按位长均匀（1..32 位）。"""
    mag = _bitlen_uniform(rng, count, 63)
    num = np.where(rng.integers(0, 2, count, dtype=np.int64) == 1, -mag, mag)
    den = _bitlen_uniform(rng, count, 32)
    return num.astype(np.int64), den


def _div_export(params: dict) -> tuple[list[Stream], list[Stream]]:
    """除法器向量：一条输入 = (num, den)，一条期望输出 = floor(num / den)。"""
    n = int(params["n"])
    seed = int(params["seed"])
    if n < 0:
        raise ValueError(f"n 不能为负：{n}")
    rng = np.random.default_rng(seed)

    b_num, b_den = _boundary_records(rng)
    n_boundary = int(b_num.size)
    if n <= n_boundary:
        # n 很小时只取边界的前 n 条（边界仍然排在最前）。
        num, den = b_num[:n].copy(), b_den[:n].copy()
        n_boundary, n_real, n_rand = n, 0, 0
    else:
        rest = n - n_boundary
        n_real = rest // 2
        n_rand = rest - n_real
        r_num, r_den = _realistic_records(rng, n_real)
        x_num, x_den = _random_records(rng, n_rand)
        num = np.concatenate([b_num, r_num, x_num])
        den = np.concatenate([b_den, r_den, x_den])

    if num.size != n or den.size != n:
        raise ValueError(f"向量条数 {num.size} / {den.size} 与 n = {n} 不符")

    # 期望：整批走 numpy 的向下取整（num = -2^63、den = 1 这类也不溢出）。
    quo = np.floor_divide(num, den)

    print(f"div_floor 向量：{n} 条（边界 {n_boundary}、interp 量级 {n_real}、"
          f"按位长随机 {n_rand}，seed={seed}）", flush=True)

    tag = np.arange(n, dtype=np.int64)
    stream_in = Stream(
        arg="in",
        fields=list(DIV_IN_FIELDS),
        columns={"tag": tag, "num": num, "den": den},
        source=DIV_SOURCE_IN,
    )
    stream_out = Stream(
        arg="out",
        fields=list(DIV_OUT_FIELDS),
        columns={"tag": tag.copy(), "quo": np.asarray(quo, dtype=np.int64)},
        source=DIV_SOURCE_OUT,
        mode="ordered",
    )
    return [stream_in], [stream_out]


CASES["div_floor"] = Case(
    name="div_floor",
    top="tb_div_floor",
    sources=[
        "rtl/tb/common/tb_clkrst.sv",
        "rtl/tb/common/vec_source.sv",
        "rtl/tb/common/vec_sink.sv",
        "rtl/src/common/sru_div_floor.sv",
        "rtl/tb/common/tb_div_floor.sv",
    ],
    export=_div_export,
    default_n=100000,
)
