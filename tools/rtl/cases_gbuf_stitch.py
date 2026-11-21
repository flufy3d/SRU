#!/usr/bin/env python
"""带缝合的 G-buffer 通路用例：`sru_gbuf_pipe` 的 cfg_stitch_en = 1。

输入与 `gbuf_hiz_*` 一样按 `golden.depth_bucket_order` 提交，另外每个根面片多带
邻接表的三个字段（eid0..3 / flip / count0..3，来自 `stitch_stream.edge_table`）。
期望是**做了缝合的**金模型整帧：

    prep = fill.prepare(..., order=order)
    fill.stitch_prepared(prep)
    frame = fill.render_prepared(prep, "exact_interp", "interp")

的 `depth + gbuffer`。导出时打印缝合三角形数与「缝合前后不同的像素数」
（`depth` 或 64 位字不同）——后者为 0 的场景验证不了缝合。

四个机位（缝合开、Hi-Z 关）与一个 Hi-Z 也开的茶壶机位：

    gbuf_stitch_teapot        tb_gbuf_pipe_stitch
    gbuf_stitch_torus         tb_gbuf_pipe_stitch
    gbuf_stitch_teapot_close  tb_gbuf_pipe_stitch
    gbuf_stitch_torus_inside  tb_gbuf_pipe_stitch
    gbuf_stitch_teapot_hiz    tb_gbuf_pipe_stitch_hiz

跑法：

    python -m tools.rtl_sim gbuf_stitch_teapot
    python -m tools.rtl_sim gbuf_stitch_teapot --bp 0
    python -m tools.rtl_sim gbuf_stitch_teapot --bp 80 --seed 3

`n` 是根面片数上限（<= 0 为全部），默认 0。
"""

from __future__ import annotations

from tools.rtl.cases import CASES, Case
from tools.rtl.cases_gbuf_pipe import _SOURCES, _gbuf_pipe_export


def _export_for(label: str, scene_name: str, eye, target, hiz_on: bool):
    def _run(params: dict):
        return _gbuf_pipe_export(params, label, scene_name, eye, target,
                                 stitch=True)
    return _run


# (用例名, 场景, 相机眼点, 看向的点, 是否开 Hi-Z)：机位同 gbuf_pipe_* / gbuf_hiz_*。
_CAMERAS = [
    ("gbuf_stitch_teapot", "teapot", (0.0, 2.2, 4.0), (0.0, 0.0, 0.0), False),
    ("gbuf_stitch_torus", "torus", (0.0, 2.2, 4.0), (0.0, 0.0, 0.0), False),
    ("gbuf_stitch_teapot_close", "teapot", (0.0, 1.2, 2.0), (0.0, 0.0, 0.0), False),
    ("gbuf_stitch_torus_inside", "torus", (1.0, 0.15, 0.0), (0.0, 0.0, 1.0), False),
    ("gbuf_stitch_teapot_hiz", "teapot", (0.0, 2.2, 4.0), (0.0, 0.0, 0.0), True),
]


for _name, _scene_name, _eye, _target, _hiz in _CAMERAS:
    CASES[_name] = Case(
        name=_name,
        top="tb_gbuf_pipe_stitch_hiz" if _hiz else "tb_gbuf_pipe_stitch",
        sources=list(_SOURCES),
        export=_export_for(_name, _scene_name, _eye, _target, _hiz),
        default_n=0,
    )
