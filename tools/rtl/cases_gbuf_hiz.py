#!/usr/bin/env python
"""带四边形级 Hi-Z 的 G-buffer 通路用例：`sru_gbuf_pipe` 里接上 `sru_hiz`。

与 `gbuf_pipe_*` 只有两点不同：

1. 根面片按 `golden.depth_bucket_order(...)` 的顺序提交（由近到远），Hi-Z 的块表才
   有东西可剔；`pid` 仍然是 `patch_index` 里的原序号，所以 G-buffer 字与自然顺序
   完全相同。
2. `*_on` 打开 `cfg_hiz_en`，`*_off` 关掉。两者走同一条 RTL 路径（Hi-Z 级照样
   经过，只是不丢四边形），期望值都是不缝合的 `fill.render_prepared` 的
   `depth + gbuffer`。

Hi-Z 只省工、不改画面：同一帧、同一提交顺序，开与关的整帧（是否覆盖、深度、
64 位字）逐位相同。导出时另外用 Python 粗估一次可剔的四边形数：按提交顺序，每个
面片内的四边形逐条查 `tools.rtl.cases_hiz.HizModel`（硬件定义的块表），面片处理完
把它的写入（每个像素取这片里的最小深度；`first` = 当时还是空像素）各更新一次。
RTL 的块表是一个四边形一个四边形地边写边更新（同一个面片内也更新），而且查询与
更新都在流水线上、会读到稍旧的表，所以这个估计只是同一量级的参考值，不是严格的
上界：实测两侧最多差 2% 左右。

跑法：

    python -m tools.rtl_sim gbuf_hiz_teapot_on
    python -m tools.rtl_sim gbuf_hiz_torus_inside_on --bp 0
    python -m tools.rtl_sim gbuf_hiz_teapot_off

`n` 是根面片数上限（<= 0 为全部），默认 0。
"""

from __future__ import annotations

import numpy as np

from tools.rtl.cases import (CASES, RECIP_LUT_FIELDS, RECIP_LUT_SOURCE, Case,
                             Stream)
from tools.rtl.cases_depth import (CAM_FIELDS, G_Q4, HEIGHT, IN_FIELDS, NPIX,
                                   WIDTH, _SOURCE_CAM, _SOURCE_IN)
from tools.rtl.cases_dice_front import _scene
from tools.rtl.cases_gbuf_pipe import OUT_FIELDS, _SOURCE_OUT, _SOURCES
from tools.rtl.cases_hiz import HizModel
from tools.rtl.cases_normal import RSQRT_LUT_FIELDS, RSQRT_LUT_SOURCE

# `sru_hiz` 是这一组用例比 gbuf_pipe_* 多编译的唯一一个源文件。
_SOURCES_HIZ = list(_SOURCES[:-1]) + ["rtl/src/sru_hiz.sv"] + list(_SOURCES[-1:])


def _estimate_hiz_cull(prep, submit_pids: np.ndarray, width: int, height: int):
    """按提交顺序粗估 Hi-Z 能剔掉多少四边形，返回 (剔除数, 四边形数)。

    每个面片内的四边形都用「这个面片开始处理时」的块表判；一个面片查完才把它的
    写入更新进模型。RTL 是逐四边形更新的，所以实测值会略有出入。
    """
    from sru.core import fill

    vx = np.asarray(prep.vx, dtype=np.int64)
    vy = np.asarray(prep.vy, dtype=np.int64)
    vd = np.asarray(prep.vd, dtype=np.int64)
    q0 = np.asarray(prep.q0)
    q1 = np.asarray(prep.q1)
    q2 = np.asarray(prep.q2)
    q3 = np.asarray(prep.q3)
    qpatch = np.asarray(prep.qpatch, dtype=np.int64)
    n_patch = int(np.asarray(submit_pids).size)

    # 每个四边形的屏幕包围盒（Q4 // 16，与 fill._quad_cull_mask 同式）与 dmin。
    xs = np.stack([vx[q0] // 16, vx[q1] // 16, vx[q2] // 16, vx[q3] // 16], axis=1)
    ys = np.stack([vy[q0] // 16, vy[q1] // 16, vy[q2] // 16, vy[q3] // 16], axis=1)
    ds = np.stack([vd[q0], vd[q1], vd[q2], vd[q3]], axis=1)
    xmin = xs.min(1).tolist()
    xmax = xs.max(1).tolist()
    ymin = ys.min(1).tolist()
    ymax = ys.max(1).tolist()
    dmin = ds.min(1).tolist()

    # 四边形按面片分组（组内保持 prep 里的先后）。
    qorder = np.argsort(qpatch, kind="stable")
    qcnt = np.bincount(qpatch, minlength=n_patch)
    qoff = np.concatenate(([0], np.cumsum(qcnt))).astype(np.int64)

    # 写入按面片分组（组内保持片段顺序）。
    writes = fill._fill_quads(prep, "exact_interp", 0, "interp")
    if writes is None or not writes["pixel"]:
        wpat = np.zeros(0, dtype=np.int64)
        wpix = np.zeros(0, dtype=np.int64)
        wdep = np.zeros(0, dtype=np.int64)
    else:
        wpat = np.concatenate(writes["patch"]).astype(np.int64)
        wpix = np.concatenate(writes["pixel"]).astype(np.int64)
        wdep = np.concatenate(writes["depth"]).astype(np.int64)
    worder = np.argsort(wpat, kind="stable")
    wcnt = np.bincount(wpat, minlength=n_patch)
    woff = np.concatenate(([0], np.cumsum(wcnt))).astype(np.int64)

    model = HizModel(width, height)
    zcur = np.full(width * height, -1, dtype=np.int64)
    n_cull = 0
    n_quad = 0

    for pid in np.asarray(submit_pids, dtype=np.int64).tolist():
        lo, hi = int(qoff[pid]), int(qoff[pid + 1])
        for qi in qorder[lo:hi].tolist():
            n_quad += 1
            if model.query(xmin[qi], xmax[qi], ymin[qi], ymax[qi], dmin[qi]):
                n_cull += 1

        lo, hi = int(woff[pid]), int(woff[pid + 1])
        if hi <= lo:
            continue
        sel = worder[lo:hi]
        pix = wpix[sel]
        dep = wdep[sel]
        uniq, inv = np.unique(pix, return_inverse=True)
        pmin = np.full(uniq.size, np.iinfo(np.int64).max, dtype=np.int64)
        np.minimum.at(pmin, inv, dep)
        cur = zcur[uniq]
        ok = (cur < 0) | (pmin < cur)
        for p, d, c in zip(uniq[ok].tolist(), pmin[ok].tolist(), cur[ok].tolist()):
            model.update(p % width, p // width, d, c < 0)
            zcur[p] = d

    return n_cull, n_quad


def _gbuf_hiz_export(params: dict, label: str, scene_name: str, eye, target,
                     hiz_on: bool):
    """一个机位的向量：面片按深度桶顺序提交，期望 = 不缝合的 depth + gbuffer。"""
    from sru.core import fill, golden, normal, quantize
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

    # 提交顺序：与金模型 `golden.depth_bucket_order` 逐位相同（同桶按面片号升序）。
    order = np.asarray(golden.depth_bucket_order(ctrl_q, patch_index, cam_q),
                       dtype=np.int64)
    if order.size != count or np.unique(order).size != count:
        raise ValueError(f"{scene_name}：depth_bucket_order 不是 {count} 个面片的排列")

    pcs_in = np.ascontiguousarray(ctrl_view[patch_index[order]], dtype=np.int64)

    # 期望：金模型的整帧，面片按同一顺序处理，不追加缝合扇形。
    prep = fill.prepare(ctrl_q, patch_index, basis, cam_q,
                        fill.density_from_g(G_Q4), order=order)
    frame = fill.render_prepared(prep, "exact_interp", "interp")
    fdepth = np.asarray(frame.depth, dtype=np.int64).reshape(-1)
    fgbuf = frame.gbuffer
    if fdepth.size != NPIX:
        raise ValueError(f"{scene_name}：帧大小 {fdepth.size} 与 {NPIX} 不符")
    if fgbuf is None:
        raise ValueError(f"{scene_name}：机位 {tuple(eye)} 没有任何填充写入")
    fgbuf = np.asarray(fgbuf, dtype=np.uint64).reshape(-1)
    if fgbuf.size != NPIX:
        raise ValueError(f"{scene_name}：G-buffer 大小 {fgbuf.size} 与 {NPIX} 不符")

    filled = fdepth != -1
    depth = np.where(filled, fdepth, 0)
    word = np.zeros(NPIX, dtype=np.uint64)
    word[filled] = fgbuf[filled]
    if depth.size and int(depth.max()) >= (1 << 28):
        raise ValueError(f"{scene_name}：深度 {int(depth.max())} 超出 28 位")
    if int((word != 0).sum()) != int(filled.sum()):
        raise ValueError(f"{scene_name}：字非零的像素数与被覆盖像素数不符")
    if int(filled.sum()) == 0:
        raise ValueError(f"{scene_name}：机位 {tuple(eye)} 没有覆盖任何像素")

    width, height = int(cam_q.width), int(cam_q.height)
    focal = int(cam_q.focal)
    scale = int(golden.BSPLINE_SCALE) if basis == "bspline" else 1
    near16 = int(cam_q.near) * 16
    near16_ctrl = int(cam_q.near) * scale * 16
    if focal >= (1 << 16):
        raise ValueError(f"focal = {focal} 超出 16 位")
    if near16_ctrl >= (1 << 32) or near16 >= (1 << 32):
        raise ValueError(f"near16 = {near16} / near16_ctrl = {near16_ctrl} 超出 32 位")

    n_cull, n_quad = _estimate_hiz_cull(prep, order, width, height)
    ratio = 100.0 * n_cull / max(1, n_quad)

    stats = prep.stats
    print(f"{label} 向量：根面片 {count}（场景共 {total_roots}，"
          f"basis={basis}，g_q4={G_Q4}，机位 {tuple(eye)} -> {tuple(target)}），"
          f"Hi-Z {'开' if hiz_on else '关'}，按 depth_bucket_order 提交"
          f"（首片 {int(order[0])}），子片 {len(prep.subs)}，"
          f"覆盖像素 {int(filled.sum())} / {NPIX}（seed={seed}）", flush=True)
    print(f"  stats：discarded={stats['discarded']} "
          f"bitwidth_splits={stats['bitwidth_splits']} dicer_bits={stats['dicer_bits']}",
          flush=True)
    print(f"  Hi-Z 粗估（每面片处理完更新一次 HizModel）：四边形 {n_quad}，"
          f"可剔 {n_cull}（{ratio:.1f}%）", flush=True)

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

    in_cols = {"pid": order.copy()}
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
            "word": word,
        },
        source=_SOURCE_OUT,
        mode="ordered",
    )
    return [lut_stream, rlut_stream, cam_stream, in_stream], [out_stream]


# (场景名, 实际场景, 相机眼点, 看向的点)：机位同 gbuf_pipe_*。
_CAMERAS = [
    ("teapot", "teapot", (0.0, 2.2, 4.0), (0.0, 0.0, 0.0)),
    ("torus", "torus", (0.0, 2.2, 4.0), (0.0, 0.0, 0.0)),
    ("teapot_close", "teapot", (0.0, 1.2, 2.0), (0.0, 0.0, 0.0)),
    ("torus_inside", "torus", (1.0, 0.15, 0.0), (0.0, 0.0, 1.0)),
]


def _export_for(label: str, scene_name: str, eye, target, hiz_on: bool):
    def _run(params: dict):
        return _gbuf_hiz_export(params, label, scene_name, eye, target, hiz_on)
    return _run


for _scene_name, _real_scene, _eye, _target in _CAMERAS:
    for _on in (True, False):
        _suffix = "on" if _on else "off"
        _name = f"gbuf_hiz_{_scene_name}_{_suffix}"
        CASES[_name] = Case(
            name=_name,
            top="tb_gbuf_pipe_hiz" if _on else "tb_gbuf_pipe",
            sources=list(_SOURCES_HIZ),
            export=_export_for(_name, _real_scene, _eye, _target, _on),
            default_n=0,
        )

# `sru_gbuf_pipe` 现在实例化 `sru_hiz`；原有的 gbuf_pipe_* 用例的源文件表里还没有
# 这一项（它们登记在 cases_gbuf_pipe.py，本任务不改那个文件），所以在这里给它们
# 补上，vlog 才能解析到 u_hiz。
for _name in ("gbuf_pipe_teapot", "gbuf_pipe_torus",
              "gbuf_pipe_teapot_close", "gbuf_pipe_torus_inside"):
    _case = CASES.get(_name)
    if _case is not None and "rtl/src/sru_hiz.sv" not in _case.sources:
        _case.sources.insert(len(_case.sources) - 1, "rtl/src/sru_hiz.sv")
