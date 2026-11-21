#!/usr/bin/env python
"""多路填充顶层打开顶点位移、属主复制与片段颜色的整帧用例。

一个用例 = 路数 N（1 / 2 / 4）× 机位（upper / face / full）× Hi-Z 开关。顶层是
`tb_gbuf_lanes<N>_disp`（Hi-Z 关）/ `_disp_hiz`（Hi-Z 开）：LANES = N、STITCH_EN = 1、
DISP_EN = 1，DDR 读口由 `sru_rd_arb` 分给前端的位移级与各路的颜色级。

期望帧、cfg / img / in 向量直接复用 `gbuf_color_<机位>` 的导出函数
（`cases_gbuf_disp._gbuf_disp_export`，owner = 1、color = 1），所以与单路颜色用例
逐位相同。Hi-Z 只剔除看不见的四边形，`_on` 与 `_off` 的期望帧一样。

跑法：

    python -m tools.rtl_sim gbuf_lanes1_color_upper_off --n 600
    python -m tools.rtl_sim gbuf_lanes2_color_upper_off --n 600
    python -m tools.rtl_sim gbuf_lanes4_color_upper_on --n 600
    python -m tools.rtl_sim gbuf_lanes4_color_upper_off

`n` 是根面片数上限（<= 0 为全部 16128 片），默认 0。金模型的周期模型
（`golden.frame_cycles`）不带路数：导出时按同样的统计打印，路数只记在标签里。
"""

from __future__ import annotations

from tools.rtl.cases import CASES, Case
from tools.rtl.cases_gbuf_disp import _gbuf_disp_export
from tools.rtl.cases_gbuf_lanes import _SOURCES_LANES

_LANES = (1, 2, 4)
_CAMERAS = ("upper", "face", "full")
_MODES = ("on", "off")

_TOP = {
    (1, "off"): "tb_gbuf_lanes_1_disp",
    (1, "on"):  "tb_gbuf_lanes_1_disp_hiz",
    (2, "off"): "tb_gbuf_lanes_2_disp",
    (2, "on"):  "tb_gbuf_lanes_2_disp_hiz",
    (4, "off"): "tb_gbuf_lanes_4_disp",
    (4, "on"):  "tb_gbuf_lanes_4_disp_hiz",
}


def _export_for(label: str, camera_name: str, lanes: int):
    def _run(params: dict):
        return _gbuf_disp_export(params, label, camera_name, True, True, lanes)
    return _run


for _lanes in _LANES:
    for _camera in _CAMERAS:
        for _mode in _MODES:
            _name = f"gbuf_lanes{_lanes}_color_{_camera}_{_mode}"
            CASES[_name] = Case(
                name=_name,
                top=_TOP[(_lanes, _mode)],
                sources=list(_SOURCES_LANES),
                export=_export_for(_name, _camera, _lanes),
                default_n=0,
            )
