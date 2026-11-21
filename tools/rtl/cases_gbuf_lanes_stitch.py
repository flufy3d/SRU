#!/usr/bin/env python
"""多路填充顶层 `sru_gbuf_lanes` 打开缝合的整帧用例。

一个用例 = 一个场景 + 一个相机机位 + 路数 N（1 / 2 / 4）+ Hi-Z 开关。数据流与
`gbuf_stitch_*` 相同：根面片按 `golden.depth_bucket_order` 的顺序提交，每个根面片
多带邻接表的三个字段（eid0..3 / flip / count0..3），RTL 补出的缝合三角形与普通
微四边形一起进填充。期望值是**做了缝合的**金模型整帧：

    prep = fill.prepare(..., order=order)
    fill.stitch_prepared(prep)
    frame = fill.render_prepared(prep, "exact_interp", "interp")

的 `depth + gbuffer`。向量直接复用对应的单路 `gbuf_stitch_*` 用例的导出函数
（同一份输入、同一份期望），只是顶层换成多路的测试平台；1 / 2 / 4 路的结果必须
与单路逐位相同。

七个用例：

    gbuf_lanes1_stitch_teapot        tb_gbuf_lanes_1_stitch
    gbuf_lanes2_stitch_teapot        tb_gbuf_lanes_2_stitch
    gbuf_lanes4_stitch_teapot        tb_gbuf_lanes_4_stitch
    gbuf_lanes4_stitch_teapot_close  tb_gbuf_lanes_4_stitch
    gbuf_lanes4_stitch_torus         tb_gbuf_lanes_4_stitch
    gbuf_lanes4_stitch_torus_inside  tb_gbuf_lanes_4_stitch
    gbuf_lanes4_stitch_teapot_hiz    tb_gbuf_lanes_4_stitch_hiz

跑法：

    python -m tools.rtl_sim gbuf_lanes4_stitch_teapot
    python -m tools.rtl_sim gbuf_lanes4_stitch_teapot_close --bp 0
    python -m tools.rtl_sim gbuf_lanes4_stitch_teapot_close --bp 80 --seed 3

`n` 是根面片数上限（<= 0 为全部），默认 0。
"""

from __future__ import annotations

from tools.rtl.cases import CASES, Case
from tools.rtl.cases_gbuf_lanes import _SOURCES_LANES
from tools.rtl.cases_gbuf_stitch import CASES as _STITCH_CASES  # noqa: F401  确保已登记


def _export_for(ref_name: str):
    """直接复用单路缝合用例的导出函数（同一份输入与期望）。"""
    return CASES[ref_name].export


# (用例名, 路数, 单路缝合参考用例, 是否开 Hi-Z)
_CASES = [
    ("gbuf_lanes1_stitch_teapot", 1, "gbuf_stitch_teapot", False),
    ("gbuf_lanes2_stitch_teapot", 2, "gbuf_stitch_teapot", False),
    ("gbuf_lanes4_stitch_teapot", 4, "gbuf_stitch_teapot", False),
    ("gbuf_lanes4_stitch_teapot_close", 4, "gbuf_stitch_teapot_close", False),
    ("gbuf_lanes4_stitch_torus", 4, "gbuf_stitch_torus", False),
    ("gbuf_lanes4_stitch_torus_inside", 4, "gbuf_stitch_torus_inside", False),
    ("gbuf_lanes4_stitch_teapot_hiz", 4, "gbuf_stitch_teapot_hiz", True),
]

_TOP = {
    (1, False): "tb_gbuf_lanes_1_stitch",
    (2, False): "tb_gbuf_lanes_2_stitch",
    (4, False): "tb_gbuf_lanes_4_stitch",
    (4, True):  "tb_gbuf_lanes_4_stitch_hiz",
}


for _name, _lanes, _ref, _hiz in _CASES:
    CASES[_name] = Case(
        name=_name,
        top=_TOP[(_lanes, _hiz)],
        sources=list(_SOURCES_LANES),
        export=_export_for(_ref),
        default_n=0,
    )
