#!/usr/bin/env python
"""G-buffer 通路顶层 `sru_gbuf_pipe` 的仿真用例：根面片 → 800x600 的深度 + 64 位 G-buffer。

一个用例 = 一个场景 + 一个相机机位（与 `depth_pipe_*` 的对应机位相同）。输入与深度通路
一样：每个根面片一条（片号 + 16 个视图空间控制点）；相机多两路 near；另有两组查找表
（倒数表 `lut` 给投影与 G-buffer 打包，rsqrt 表 `rlut` 给顶点法线与片段法线归一化）。

期望：`sru.core.fill.prepare` + `render_prepared(prep, "exact_interp", "interp")`，
**不做缝合**（不调用 `stitch_prepared`）。每个像素一条记录：

    addr   = py * 800 + px
    filled = frame.depth != -1
    depth  = frame.depth（空像素为 0）
    word   = frame.gbuffer（空像素为 0，参数模式：低 16 位 = (u8 << 8) | v8）

导出时打印被覆盖像素数，以及「同一像素上深度并列最小的写入不止一条」的像素数
（用 `fill._fill_quads` 的写入流统计；这些像素正是在验证深度相等时按 64 位字裁决）。

跑法：

    python -m tools.rtl_sim gbuf_pipe_teapot
    python -m tools.rtl_sim gbuf_pipe_torus --bp 0
    python -m tools.rtl_sim gbuf_pipe_torus --bp 80 --seed 3

`n` 是根面片数上限（<= 0 为全部），默认 0。
"""

from __future__ import annotations

import numpy as np

from tools.rtl.cases import (CASES, Case, Stream, RECIP_LUT_FIELDS,
                             RECIP_LUT_SOURCE)
from tools.rtl.cases_depth import (CAM_FIELDS, G_Q4, HEIGHT, IN_FIELDS, NPIX,
                                   WIDTH, _SOURCE_CAM, _SOURCE_IN)
from tools.rtl.cases_dice_front import _scene
from tools.rtl.cases_normal import RSQRT_LUT_FIELDS, RSQRT_LUT_SOURCE
from tools.rtl.vec import Field

_SOURCE_OUT = "sru.core.fill.render_prepared（不缝合的 depth + gbuffer）"
_SOURCE_OUT_STITCH = ("sru.core.fill.stitch_prepared + render_prepared"
                      "（缝合后的 depth + gbuffer）")
_SOURCE_IN_STITCH = ("tools.rtl.cases_gbuf_stitch（stitch_stream.edge_table 的边号 / "
                     "方向位 / 使用计数，按 depth_bucket_order 提交）")

# 根面片记录：pid + 48 个视图空间控制点。不缝合的用例保持这个格式不变。
GBUF_IN_FIELDS = ([Field("pid", 14, False)] +
                  [f for f in IN_FIELDS if f.name != "pid"])

# 缝合用例的根面片记录：pid + 邻接表（eid0..3 / flip / count0..3）+ 控制点。
# 邻接表字段插在 pid 后面，TB 用相对 IN_PID_LSB 的偏移读（旧格式没有这些字段，
# 偏移为负，只在 cfg_stitch_en = 1 时使用）。
GBUF_IN_FIELDS_STITCH = ([Field("pid", 14, False)] +
                         [Field(f"eid{s}", 16, False) for s in range(4)] +
                         [Field("flip", 4, False)] +
                         [Field(f"count{s}", 3, False) for s in range(4)] +
                         [f for f in IN_FIELDS if f.name != "pid"])

OUT_FIELDS = [
    Field("addr", 32, False),
    Field("filled", 1, False),
    Field("depth", 28, False),
    Field("word", 64, False),
]


def _tie_pixels(prep) -> int:
    """同一像素上「深度并列最小」的写入不止一条的像素数（用填充写入流统计）。"""
    from sru.core import fill

    writes = fill._fill_quads(prep, "exact_interp", 0, "interp")
    if writes is None or not writes["pixel"]:
        return 0
    pix = np.concatenate(writes["pixel"]).astype(np.int64)
    dep = np.concatenate(writes["depth"]).astype(np.int64)
    dmin = np.full(NPIX, np.int64(1 << 62), dtype=np.int64)
    np.minimum.at(dmin, pix, dep)
    is_min = dep == dmin[pix]
    cnt = np.bincount(pix[is_min], minlength=NPIX)
    return int((cnt >= 2).sum())


def _frame_columns(label: str, frame,
                   allow_empty: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """金模型帧 → 每像素的 (filled, depth, word)，顺带做范围与形状检查。

    空像素的深度与字都是 0；被覆盖像素的字必须非零（参数模式下低 16 位是
    (u8 << 8) | v8）。`allow_empty` 允许整帧没有覆盖像素（位移用例的
    `--n` 截取可能落在机位外），这时 G-buffer 全是 0。
    """
    fdepth = np.asarray(frame.depth, dtype=np.int64).reshape(-1)
    if fdepth.size != NPIX:
        raise ValueError(f"{label}：帧大小 {fdepth.size} 与 {NPIX} 不符")
    filled = fdepth != -1
    fgbuf = frame.gbuffer
    if fgbuf is None:
        if filled.any() or not allow_empty:
            raise ValueError(f"{label}：没有任何填充写入")
        fgbuf = np.zeros(NPIX, dtype=np.uint64)
    else:
        fgbuf = np.asarray(fgbuf, dtype=np.uint64).reshape(-1)
        if fgbuf.size != NPIX:
            raise ValueError(f"{label}：G-buffer 大小 {fgbuf.size} 与 {NPIX} 不符")

    depth = np.where(filled, fdepth, 0)
    word = np.zeros(NPIX, dtype=np.uint64)
    word[filled] = fgbuf[filled]
    if depth.size and int(depth.max()) >= (1 << 28):
        raise ValueError(f"{label}：深度 {int(depth.max())} 超出 28 位")
    if int((word != 0).sum()) != int(filled.sum()):
        raise ValueError(f"{label}：字非零的像素数与被覆盖像素数不符")
    if int(filled.sum()) == 0 and not allow_empty:
        raise ValueError(f"{label}：没有覆盖任何像素")
    return filled, depth, word


def _gbuf_streams(label: str, cam_q, basis: str, pids_in, pcs_in, in_extra: dict,
                  in_fields, in_source: str, filled, depth, word,
                  out_source: str):
    """五路流：lut / rlut / cam / in / out（不缝合与位移用例共用）。

    `pids_in` 是每条根面片记录里的片号，`pcs_in` 是对应的视图空间控制点
    (N,4,4,3)，`in_extra` 是记录里 pid 与 p_{a}_{b}_{c} 之间的邻接表字段
    （不缝合时为空）。
    """
    from sru.core import golden, normal

    width, height = int(cam_q.width), int(cam_q.height)
    focal = int(cam_q.focal)
    scale = int(golden.BSPLINE_SCALE) if basis == "bspline" else 1
    near16 = int(cam_q.near) * 16
    near16_ctrl = int(cam_q.near) * scale * 16
    if focal >= (1 << 16):
        raise ValueError(f"{label}：focal = {focal} 超出 16 位")
    if near16_ctrl >= (1 << 32) or near16 >= (1 << 32):
        raise ValueError(f"{label}：near16 = {near16} / near16_ctrl = {near16_ctrl} 超出 32 位")

    lut_stream = Stream(
        arg="lut",
        fields=list(RECIP_LUT_FIELDS),
        columns={
            "addr": np.arange(1 << golden.RECIP_LUT_INDEX_BITS, dtype=np.int64),
            "data": np.asarray(golden.RECIP_LUT, dtype=np.int64),
        },
        source=RECIP_LUT_SOURCE,
    )
    rlut_stream = Stream(
        arg="rlut",
        fields=list(RSQRT_LUT_FIELDS),
        columns={
            "addr": np.arange(1 << 8, dtype=np.int64),
            "data": np.asarray(normal._RSQRT_LUT, dtype=np.int64),
        },
        source=RSQRT_LUT_SOURCE,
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

    in_cols = {"pid": pids_in.copy()}
    in_cols.update(in_extra)
    for a in range(4):
        for b in range(4):
            for c in range(3):
                in_cols[f"p_{a}_{b}_{c}"] = pcs_in[:, a, b, c]
    in_stream = Stream(arg="in", fields=list(in_fields),
                       columns=in_cols, source=in_source)

    out_stream = Stream(
        arg="out",
        fields=list(OUT_FIELDS),
        columns={
            "addr": np.arange(NPIX, dtype=np.int64),
            "filled": np.asarray(filled, dtype=np.int64),
            "depth": depth,
            "word": word,
        },
        source=out_source,
        mode="ordered",
    )
    return [lut_stream, rlut_stream, cam_stream, in_stream], [out_stream]


def _gbuf_pipe_export(params: dict, label: str, scene_name: str, eye, target,
                      stitch: bool = False):
    """一个机位的向量：in = 全部根面片，out = 每像素的 (filled, depth, word)。

    stitch = True 时面片按 `golden.depth_bucket_order` 提交，金模型先补缝合扇形
    （`fill.stitch_prepared`）再填充；邻接表字段（eid / flip / count）随面片一起导出。
    stitch = False 时按自然顺序提交，邻接表字段全 0。
    """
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

    n_seam = 0
    n_diff = 0
    if stitch:
        # 提交顺序：与金模型 `golden.depth_bucket_order` 逐位相同（同桶按面片号升序）。
        order = np.asarray(golden.depth_bucket_order(ctrl_q, patch_index, cam_q),
                           dtype=np.int64)
        if order.size != count or np.unique(order).size != count:
            raise ValueError(f"{scene_name}：depth_bucket_order 不是 {count} 个面片的排列")
        pids_in = order.copy()
        pcs_in = np.ascontiguousarray(ctrl_view[patch_index[order]], dtype=np.int64)
        prep = fill.prepare(ctrl_q, patch_index, basis, cam_q,
                            fill.density_from_g(G_Q4), order=order)
        # 缝合前后的对照：同一份 prep 先渲染一次（render_prepared 不改 prep 的数组），
        # 再补扇形、再渲染。差值就是这一帧里缝合真正改变了的像素。
        frame0 = fill.render_prepared(prep, "exact_interp", "interp")
        st = fill.stitch_prepared(prep)
        n_seam = int(st["triangles"])
        frame = fill.render_prepared(prep, "exact_interp", "interp")
        d0 = np.asarray(frame0.depth, dtype=np.int64).reshape(-1)
        d1 = np.asarray(frame.depth, dtype=np.int64).reshape(-1)
        w0 = (np.zeros(NPIX, dtype=np.uint64) if frame0.gbuffer is None
              else np.asarray(frame0.gbuffer, dtype=np.uint64).reshape(-1))
        w1 = (np.zeros(NPIX, dtype=np.uint64) if frame.gbuffer is None
              else np.asarray(frame.gbuffer, dtype=np.uint64).reshape(-1))
        n_diff = int(((d0 != d1) | (w0 != w1)).sum())
        if int((d1 != -1).sum()) != int((d0 != -1).sum()) and n_diff == 0:
            raise ValueError(f"{scene_name}：缝合前后覆盖不同但深度差为 0")
    else:
        pids_in = np.arange(count, dtype=np.int64)
        pcs_in = np.ascontiguousarray(ctrl_view[patch_index], dtype=np.int64)
        # 期望：金模型的整帧，不追加缝合扇形。
        prep = fill.prepare(ctrl_q, patch_index, basis, cam_q,
                            fill.density_from_g(G_Q4))
        frame = fill.render_prepared(prep, "exact_interp", "interp")

    where = f"{scene_name} 机位 {tuple(eye)}"
    filled, depth, word = _frame_columns(where, frame)

    n_tie = _tie_pixels(prep)

    n_sub = len(prep.subs)
    stats = prep.stats
    print(f"{label} 向量：根面片 {count}（场景共 {total_roots}，"
          f"basis={basis}，g_q4={G_Q4}，机位 {tuple(eye)} -> {tuple(target)}），"
          f"子片 {n_sub}，覆盖像素 {int(filled.sum())} / {NPIX}，"
          f"深度并列最小的像素 {n_tie}（seed={seed}）", flush=True)
    print(f"  stats：discarded={stats['discarded']} "
          f"bitwidth_splits={stats['bitwidth_splits']} dicer_bits={stats['dicer_bits']}",
          flush=True)
    if stitch:
        print(f"  缝合：三角形 {n_seam}，缝合前后不同的像素 {n_diff} / {NPIX}"
              f"（覆盖 {int((np.asarray(frame0.depth) != -1).sum())} -> "
              f"{int(filled.sum())}）", flush=True)

    in_extra = {}
    if stitch:
        from sru.core import stitch_stream

        table = stitch_stream.edge_table(prep.pc_all)
        ecnt = np.asarray(table["edge_count"], dtype=np.int64)
        eids = np.asarray(table["edge_id"], dtype=np.int64)
        eflip = np.asarray(table["edge_flip"], dtype=bool)
        for s in range(4):
            e = eids[pids_in, s]
            in_extra[f"eid{s}"] = e
            in_extra[f"count{s}"] = np.minimum(ecnt[e], 7)
        in_extra["flip"] = np.sum(eflip[pids_in].astype(np.int64)
                                  << np.arange(4, dtype=np.int64), axis=1)
        in_source = _SOURCE_IN_STITCH
        in_fields = GBUF_IN_FIELDS_STITCH
    else:
        in_source = _SOURCE_IN
        in_fields = GBUF_IN_FIELDS

    return _gbuf_streams(where, cam_q, basis, pids_in, pcs_in, in_extra,
                         in_fields, in_source, filled, depth, word,
                         _SOURCE_OUT_STITCH if stitch else _SOURCE_OUT)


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
    "rtl/src/common/sru_block_float.sv",
    "rtl/src/common/sru_rsqrt.sv",
    "rtl/src/common/sru_normalize_core.sv",
    "rtl/src/dice/sru_normal_tan.sv",
    "rtl/src/common/sru_normalize_q14.sv",
    "rtl/src/fill/sru_gbuf_pack.sv",
    "rtl/src/dice/sru_quad_assemble.sv",
    "rtl/src/fill/sru_quad_raster.sv",
    "rtl/src/common/sru_div_floor.sv",
    "rtl/src/fill/sru_quad_interp.sv",
    "rtl/src/fill/sru_zbuf.sv",
    "rtl/src/fill/sru_zbuf_split.sv",
    "rtl/src/tex/sru_ddr_arb.sv",
    "rtl/src/fill/sru_hiz.sv",
    "rtl/src/fill/sru_lane_map.sv",
    "rtl/src/tex/sru_tex_loader.sv",
    "rtl/src/tex/sru_tex_sample.sv",
    "rtl/src/tex/sru_disp_select.sv",
    "rtl/src/tex/sru_displace.sv",
    "rtl/src/tex/sru_vertex_disp.sv",
    "rtl/src/stitch/sru_owner_buf.sv",
    "rtl/src/tex/sru_frag_color.sv",
    "rtl/src/tex/sru_rd_arb.sv",
    "rtl/src/dice/sru_quad_front.sv",
    "rtl/src/fill/sru_fill_lane.sv",
    "rtl/src/stitch/sru_edge_capture.sv",
    "rtl/src/stitch/sru_stitch_dir.sv",
    "rtl/src/stitch/sru_stitch_pair.sv",
    "rtl/src/stitch/sru_stitch.sv",
    "rtl/src/top/sru_gbuf_pipe.sv",
    "rtl/tb/fill/tb_zbuf_split_ddr.sv",
    "rtl/tb/top/tb_gbuf_pipe_ddr.sv",
    "rtl/tb/top/tb_gbuf_prof.sv",
    "rtl/tb/top/tb_gbuf_pipe.sv",
]

# (用例名, 场景, 相机眼点, 看向的点)：场景与机位同 depth_pipe_*。
_CAMERAS = [
    ("gbuf_pipe_teapot", "teapot", (0.0, 2.2, 4.0), (0.0, 0.0, 0.0)),
    ("gbuf_pipe_torus", "torus", (0.0, 2.2, 4.0), (0.0, 0.0, 0.0)),
    ("gbuf_pipe_teapot_close", "teapot", (0.0, 1.2, 2.0), (0.0, 0.0, 0.0)),
    ("gbuf_pipe_torus_inside", "torus", (1.0, 0.15, 0.0), (0.0, 0.0, 1.0)),
]


def _export_for(label: str, scene_name: str, eye, target):
    def _run(params: dict):
        return _gbuf_pipe_export(params, label, scene_name, eye, target)
    return _run


for _name, _scene_name, _eye, _target in _CAMERAS:
    CASES[_name] = Case(
        name=_name,
        top="tb_gbuf_pipe",
        sources=list(_SOURCES),
        export=_export_for(_name, _scene_name, _eye, _target),
        default_n=0,
    )
