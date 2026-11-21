#!/usr/bin/env python
"""深度通路顶层 `sru_depth_pipe` 的仿真用例：根面片 → 800x600 深度图。

一个用例 = 一个场景 + 一个相机机位（与 `dice_front_*` 的对应机位相同）。输入是每个
根面片一条：片号 + 16 个视图空间控制点（32 位有符号）；相机多两路 near：

    near16      = near * 16            （投影采样点、判深度有效）
    near16_ctrl = near * scale * 16    （选幂次时投影控制点，scale = 36 或 1）

期望是 `sru.core.fill.prepare` + `render_prepared` 的深度图，**不做缝合**
（不调用 `stitch_prepared`；缝合扇形的硬件结构还在等确认）。每个像素一条记录：
地址 = py * 800 + px，`filled = frame.depth != -1`，空像素的深度写 0。

跑法：

    python -m tools.rtl_sim depth_pipe_teapot
    python -m tools.rtl_sim depth_pipe_torus --bp 0
    python -m tools.rtl_sim depth_pipe_torus --bp 80 --seed 3

`n` 是根面片数上限（<= 0 为全部），默认 0。
"""

from __future__ import annotations

import numpy as np

from tools.rtl.cases import (CASES, Case, Stream, RECIP_LUT_FIELDS,
                             RECIP_LUT_SOURCE)
from tools.rtl.cases_dice_front import _scene
from tools.rtl.vec import Field

G_Q4 = 64
WIDTH, HEIGHT = 800, 600
NPIX = WIDTH * HEIGHT

_SOURCE_IN = "sru.core.golden.view_transform（视图空间控制点）"
_SOURCE_CAM = "sru.core.quantize.quantize_camera（near × scale × 16 与 near × 16）"
_SOURCE_OUT = "sru.core.fill.render_prepared（不缝合的深度图）"

CAM_FIELDS = [
    Field("focal", 16, False),
    Field("near16_ctrl", 32, False),
    Field("near16", 32, False),
    Field("width", 12, False),
    Field("height", 12, False),
    Field("g_q4", 8, False),
    Field("bspline", 1, False),
]

IN_FIELDS = [Field("pid", 14, False)] + [
    Field(f"p_{a}_{b}_{c}", 32, True)
    for a in range(4) for b in range(4) for c in range(3)
]

OUT_FIELDS = [
    Field("addr", 32, False),
    Field("filled", 1, False),
    Field("depth", 28, False),
]


def _depth_pipe_export(params: dict, label: str, scene_name: str, eye, target):
    """一个机位的向量：in = 全部根面片，out = 每像素的 (filled, depth)。"""
    from sru.core import fill, golden, quantize
    from sru.scene.raster import Camera, look_at

    n = int(params["n"])
    seed = int(params["seed"])
    if n < 0:
        raise ValueError(f"n 不能为负：{n}")

    cam = Camera(width=WIDTH, height=HEIGHT, view=look_at(eye, target))
    ctrl_q, index, basis = quantize.quantize_scene(_scene(scene_name))
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    ctrl_view = golden.view_transform(ctrl_q, np.asarray(cam_q.view))
    if ctrl_view.min() < -(1 << 31) or ctrl_view.max() > (1 << 31) - 1:
        raise ValueError(f"{scene_name}：视图空间控制点超出 32 位有符号范围")

    total_roots = len(index)
    count = total_roots if n <= 0 else min(n, total_roots)
    patch_index = np.asarray(index[:count])
    pcs_in = np.ascontiguousarray(ctrl_view[patch_index], dtype=np.int64)

    # 期望：金模型的深度图，不追加缝合扇形。
    prep = fill.prepare(ctrl_q, patch_index, basis, cam_q,
                        fill.density_from_g(G_Q4))
    frame = fill.render_prepared(prep, "exact_interp", "interp")
    fdepth = np.asarray(frame.depth, dtype=np.int64).reshape(-1)
    if fdepth.size != NPIX:
        raise ValueError(f"{scene_name}：帧大小 {fdepth.size} 与 {NPIX} 不符")
    filled = fdepth != -1
    depth = np.where(filled, fdepth, 0)
    if depth.size and int(depth.max()) >= (1 << 28):
        raise ValueError(f"{scene_name}：深度 {int(depth.max())} 超出 28 位")

    width, height = int(cam_q.width), int(cam_q.height)
    focal = int(cam_q.focal)
    scale = int(golden.BSPLINE_SCALE) if basis == "bspline" else 1
    near16 = int(cam_q.near) * 16
    near16_ctrl = int(cam_q.near) * scale * 16
    if focal >= (1 << 16):
        raise ValueError(f"focal = {focal} 超出 16 位")
    if near16_ctrl >= (1 << 32) or near16 >= (1 << 32):
        raise ValueError(f"near16 = {near16} / near16_ctrl = {near16_ctrl} 超出 32 位")

    n_sub = len(prep.subs)
    stats = prep.stats
    print(f"{label} 向量：根面片 {count}（场景共 {total_roots}，"
          f"basis={basis}，g_q4={G_Q4}，机位 {tuple(eye)} -> {tuple(target)}），"
          f"子片 {n_sub}，覆盖像素 {int(filled.sum())} / {NPIX}（seed={seed}）",
          flush=True)
    print(f"  stats：discarded={stats['discarded']} "
          f"bitwidth_splits={stats['bitwidth_splits']} dicer_bits={stats['dicer_bits']}",
          flush=True)

    lut_stream = Stream(
        arg="lut",
        fields=list(RECIP_LUT_FIELDS),
        columns={
            "addr": np.arange(1 << golden.RECIP_LUT_INDEX_BITS, dtype=np.int64),
            "data": np.asarray(golden.RECIP_LUT, dtype=np.int64),
        },
        source=RECIP_LUT_SOURCE,
    )
    cam_stream = Stream(
        arg="cam",
        fields=list(CAM_FIELDS),
        columns={
            "focal": np.array([focal], dtype=np.int64),
            "near16_ctrl": np.array([near16_ctrl], dtype=np.int64),
            "near16": np.array([near16], dtype=np.int64),
            "width": np.array([width], dtype=np.int64),
            "height": np.array([height], dtype=np.int64),
            "g_q4": np.array([G_Q4], dtype=np.int64),
            "bspline": np.array([1 if basis == "bspline" else 0], dtype=np.int64),
        },
        source=_SOURCE_CAM,
    )

    in_cols = {"pid": np.arange(count, dtype=np.int64)}
    for a in range(4):
        for b in range(4):
            for c in range(3):
                in_cols[f"p_{a}_{b}_{c}"] = pcs_in[:, a, b, c]
    in_stream = Stream(arg="in", fields=list(IN_FIELDS),
                       columns=in_cols, source=_SOURCE_IN)

    out_stream = Stream(
        arg="out",
        fields=list(OUT_FIELDS),
        columns={
            "addr": np.arange(NPIX, dtype=np.int64),
            "filled": np.asarray(filled, dtype=np.int64),
            "depth": depth,
        },
        source=_SOURCE_OUT,
        mode="ordered",
    )
    return [lut_stream, cam_stream, in_stream], [out_stream]


_SOURCES = [
    "rtl/src/common/sru_pkg.sv",
    "rtl/tb/common/vec_source.sv",
    "rtl/tb/common/vec_sink.sv",
    "rtl/src/common/sru_recip.sv",
    "rtl/src/dice/sru_project.sv",
    "rtl/src/dice/sru_k_select.sv",
    "rtl/src/dice/sru_bezier_split.sv",
    "rtl/src/dice/sru_patch_split.sv",
    "rtl/src/dice/sru_bs2bz.sv",
    "rtl/src/common/sru_stream_reg.sv",
    "rtl/src/dice/sru_patch_setup.sv",
    "rtl/src/dice/sru_fd_dicer.sv",
    "rtl/src/dice/sru_dice_front.sv",
    "rtl/src/dice/sru_vertex_q16.sv",
    "rtl/src/dice/sru_quad_assemble.sv",
    "rtl/src/fill/sru_quad_raster.sv",
    "rtl/src/common/sru_div_floor.sv",
    "rtl/src/fill/sru_quad_interp.sv",
    "rtl/src/fill/sru_zbuf.sv",
    "rtl/src/top/sru_depth_pipe.sv",
    "rtl/tb/top/tb_depth_pipe.sv",
]

# (用例名, 场景, 相机眼点, 看向的点)：场景与机位同 dice_front_* 的对应用例。
_CAMERAS = [
    ("depth_pipe_teapot", "teapot", (0.0, 2.2, 4.0), (0.0, 0.0, 0.0)),
    ("depth_pipe_torus", "torus", (0.0, 2.2, 4.0), (0.0, 0.0, 0.0)),
    ("depth_pipe_teapot_close", "teapot", (0.0, 1.2, 2.0), (0.0, 0.0, 0.0)),
    ("depth_pipe_torus_inside", "torus", (1.0, 0.15, 0.0), (0.0, 0.0, 1.0)),
]


def _export_for(label: str, scene_name: str, eye, target):
    def _run(params: dict):
        return _depth_pipe_export(params, label, scene_name, eye, target)
    return _run


for _name, _scene_name, _eye, _target in _CAMERAS:
    CASES[_name] = Case(
        name=_name,
        top="tb_depth_pipe",
        sources=list(_SOURCES),
        export=_export_for(_name, _scene_name, _eye, _target),
        default_n=0,
    )
