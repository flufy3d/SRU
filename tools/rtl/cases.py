#!/usr/bin/env python
"""RTL 仿真用例登记表。

一个用例 = 测试平台顶层 + 要编译的源文件 + 一个导出函数。导出函数拿到
`{"n": 条数, "seed": 种子}`，返回 (输入流列表, 期望输出流列表)。流的数据用
`tools.rtl.vec.Field` 描述字段，列是 numpy 数组；`mode` / `key` 只对期望输出有意义
（`ordered` 逐条比，`sorted` 先按 `key` 排序再比）。
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from tools.rtl.vec import Field  # noqa: E402

__all__ = ["Stream", "Case", "CASES"]


@dataclass
class Stream:
    arg: str                 # plusarg 名，也是文件名前缀，如 "in"、"out"
    fields: list             # tools.rtl.vec.Field 列表
    columns: dict            # {字段名: 数组}
    source: str              # 这份数据来自哪个函数（写进 JSON 头）
    mode: str = "ordered"    # 只对期望输出有意义："ordered" 或 "sorted"
    key: list | None = None  # sorted 模式的排序键


@dataclass
class Case:
    name: str
    top: str                 # 测试平台顶层模块名
    sources: list[str]       # 要编译的 .sv，相对仓库根目录，按编译顺序
    export: Callable[[dict], tuple[list[Stream], list[Stream]]]
    default_n: int = 2000


# --------------------------------------------------------------------------- stream_reg

STREAM_REG_FIELDS = [
    Field("a", 48, True),
    Field("b", 17, False),
    Field("c", 60, True),
    Field("d", 1, False),
]

STREAM_REG_SOURCE = "tools.rtl.cases.stream_reg（随机数据，直通：期望 = 输入）"


def _stream_reg_export(params: dict) -> tuple[list[Stream], list[Stream]]:
    """直通用例：全范围随机数据，前 4 条钉住各符号字段的最小/最大值。"""
    n = int(params["n"])
    seed = int(params["seed"])
    if n < 0:
        raise ValueError(f"n 不能为负：{n}")
    rng = np.random.default_rng(seed)

    a = rng.integers(-(1 << 47), 1 << 47, n, dtype=np.int64)
    b = rng.integers(0, 1 << 17, n, dtype=np.int64)
    c = rng.integers(-(1 << 59), 1 << 59, n, dtype=np.int64)
    d = rng.integers(0, 2, n, dtype=np.int64)

    if n >= 1:
        a[0] = -(1 << 47)
        b[0] = 0
    if n >= 2:
        a[1] = (1 << 47) - 1
        b[1] = (1 << 17) - 1
    if n >= 3:
        c[2] = -(1 << 59)
        d[2] = 0
    if n >= 4:
        c[3] = (1 << 59) - 1
        d[3] = 1

    cols = {"a": a, "b": b, "c": c, "d": d}
    stream_in = Stream(arg="in", fields=list(STREAM_REG_FIELDS),
                       columns=cols, source=STREAM_REG_SOURCE)
    stream_out = Stream(arg="out", fields=list(STREAM_REG_FIELDS),
                        columns={k: v.copy() for k, v in cols.items()},
                        source=STREAM_REG_SOURCE, mode="ordered")
    return [stream_in], [stream_out]


CASES: dict[str, Case] = {
    "stream_reg": Case(
        name="stream_reg",
        top="tb_stream_reg",
        sources=[
            "rtl/tb/tb_clkrst.sv",
            "rtl/tb/vec_source.sv",
            "rtl/tb/vec_sink.sv",
            "rtl/src/sru_stream_reg.sv",
            "rtl/tb/tb_stream_reg.sv",
        ],
        export=_stream_reg_export,
        default_n=2000,
    ),
}
