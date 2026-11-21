#!/usr/bin/env python
"""多路填充顶层 `sru_gbuf_lanes` 的整帧用例。

一个用例 = 一个场景 + 一个相机机位 + 路数 N（1 / 2 / 4）+ Hi-Z 开关。数据流与
`gbuf_hiz_*` 相同：根面片按 `golden.depth_bucket_order` 的顺序提交，期望值就是不缝合的
`fill.render_prepared` 的 depth + 64 位 G-buffer。所以导出函数直接从
`tools.rtl.cases_gbuf_hiz` 的用例表里取（同场景、同 Hi-Z 开关），不复制、不重算。

`*_on` 打开 `cfg_hiz_en`，`*_off` 关掉；两者走同一条 RTL 路径（Hi-Z 级照样经过，
只是不丢四边形），整帧逐位相同，只有拍数不同。

跑法：

    python -m tools.rtl_sim gbuf_lanes4_teapot_on
    python -m tools.rtl_sim gbuf_lanes4_torus_inside_on --bp 0
    python -m tools.rtl_sim gbuf_lanes1_teapot_off

`n` 是根面片数上限（<= 0 为全部），默认 0。
"""

from __future__ import annotations

from tools.rtl.cases import CASES, Case
from tools.rtl.cases_gbuf_pipe import _SOURCES
from tools.rtl.cases_gbuf_hiz import CASES as _HIZ_CASES  # noqa: F401  确保已登记

# 源文件表与 gbuf_pipe_* 相同，只把顶层与测试平台换成多路的版本。
_SOURCES_LANES = []
for _src in _SOURCES:
    if _src.endswith("tb_gbuf_pipe.sv"):
        continue
    if _src.endswith("sru_gbuf_pipe.sv"):
        _SOURCES_LANES.append("rtl/src/top/sru_gbuf_lanes.sv")
        continue
    _SOURCES_LANES.append(_src)
_SOURCES_LANES.append("rtl/tb/top/tb_gbuf_lanes.sv")

_SCENES = ("teapot", "torus", "teapot_close", "torus_inside")
_LANES = (1, 2, 4)

_TOP = {
    (1, "off"): "tb_gbuf_lanes_1",
    (1, "on"):  "tb_gbuf_lanes_1_hiz",
    (2, "off"): "tb_gbuf_lanes_2",
    (2, "on"):  "tb_gbuf_lanes_2_hiz",
    (4, "off"): "tb_gbuf_lanes_4",
    (4, "on"):  "tb_gbuf_lanes_4_hiz",
}

for _lanes in _LANES:
    for _scene in _SCENES:
        for _mode in ("on", "off"):
            _name = f"gbuf_lanes{_lanes}_{_scene}_{_mode}"
            _ref = f"gbuf_hiz_{_scene}_{_mode}"
            CASES[_name] = Case(
                name=_name,
                top=_TOP[(_lanes, _mode)],
                sources=list(_SOURCES_LANES),
                export=CASES[_ref].export,
                default_n=0,
            )
