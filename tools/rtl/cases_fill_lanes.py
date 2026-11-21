#!/usr/bin/env python
"""多路填充的整帧用例：`tb_fill_lanes` 里一个前端 + LANES 路并排填充。

每个微四边形同时广播给所有路（所有路都 ready 才握手），不做按块分发，也不接 Hi-Z。
期望值与 `gbuf_pipe_*` 完全相同（同一场景、同一机位、不缝合的 depth + gbuffer），
所以导出函数直接从 `tools.rtl.cases_gbuf_pipe` 的用例表里取，不复制。

读出由测试平台完成：按行扫描顺序走每个像素，用 `sru_lane_map` 算出 (lane, addr)，
从对应那一路的随机读口读，输出 (addr, filled, depth, word)。测试平台另外打印每一路的
`stat_frags` 与它们的和（各路片段数之和应等于单路时的片段数）。

跑法：

    python -m tools.rtl_sim fill_lanes4_teapot
    python -m tools.rtl_sim fill_lanes4_torus_inside --bp 0
"""

from __future__ import annotations

from tools.rtl.cases import CASES, Case
from tools.rtl.cases_gbuf_pipe import _SOURCES

# 复用 gbuf_pipe 的源文件表（`_SOURCES` 里已经加上前端与填充路的文件），只把测试平台
# 换成 tb_fill_lanes.sv。
_SOURCES_FILL = [src for src in _SOURCES if not src.endswith("tb_gbuf_pipe.sv")]
_SOURCES_FILL.append("rtl/tb/fill/tb_fill_lanes.sv")

# (用例名, 测试平台顶层, 期望值来自哪个 gbuf_pipe 用例)
_CASES = [
    ("fill_lanes2_teapot", "tb_fill_lanes2", "gbuf_pipe_teapot"),
    ("fill_lanes4_teapot", "tb_fill_lanes4", "gbuf_pipe_teapot"),
    ("fill_lanes4_torus_inside", "tb_fill_lanes4", "gbuf_pipe_torus_inside"),
]


for _name, _top, _ref in _CASES:
    CASES[_name] = Case(
        name=_name,
        top=_top,
        sources=list(_SOURCES_FILL),
        export=CASES[_ref].export,
        default_n=0,
    )
