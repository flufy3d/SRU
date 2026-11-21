#!/usr/bin/env python
"""自适应拆分控制器 `sru_patch_split` 的仿真用例。

两个场景：茶壶（Bézier，拆得多）与圆环（B 样条）。输入是每个根面片一条记录：片号 + 48 个
Bézier 控制点；期望输出是金模型 `fill.prepare` 最终接受的全部子片，按顺序比较
（金模型的片内子片顺序就是 RTL 出栈的深度优先顺序）。

跑法：

    python -m tools.rtl_sim patch_split_teapot
    python -m tools.rtl_sim patch_split_torus
    python -m tools.rtl_sim patch_split_teapot --n 8 --bp 80 --seed 3
"""

from __future__ import annotations

import numpy as np

from tools.rtl.cases import (CASES, Case, Field, Stream, _project_scene_pc,
                             K_SELECT_CAM_FIELDS, RECIP_LUT_FIELDS, RECIP_LUT_SOURCE)

G_Q4 = 64                       # 目标间距 4 像素（Q4），与 k_select 用例相同
_SOURCE_IN = "sru.core.fill.prepare（开头算的 pc_all）"
_SOURCE_OUT = "sru.core.fill.prepare（subs + sub_pc）"

PATCH_SPLIT_IN_FIELDS = [Field("pid", 14, False)] + [
    Field(f"p_{a}_{b}_{c}", 48, True) for a in range(4) for b in range(4) for c in range(3)
]

PATCH_SPLIT_OUT_FIELDS = [
    Field("pid", 14, False),
    Field("su", 4, False), Field("sv", 4, False),
    Field("iu", 8, False), Field("iv", 8, False),
    Field("ku", 3, False), Field("kv", 3, False),
    Field("ox", 48, True), Field("oy", 48, True), Field("oz", 48, True),
] + [Field(f"r_{a}_{b}_{c}", 48, True) for a in range(4) for b in range(4) for c in range(3)]

_SCENE_FN = {}


def _scene(scene_name: str):
    """场景构造函数（延迟导入，导出时才需要 sru 的模块）。"""
    if not _SCENE_FN:
        from sru.scene.scenes import teapot, torus
        _SCENE_FN.update({"teapot": teapot, "torus": torus})
    return _SCENE_FN[scene_name]()


def _patch_split_export(params: dict, scene_name: str, eye=(0.0, 2.2, 4.0),
                        target=(0.0, 0.0, 0.0)):
    """一个场景的向量：in = 根面片，out = 金模型接受的子片。

    相机、量化与 `fd_dicer` 用例相同（`tools.rtl.cases._project_scene_pc`）；根面片的控制点
    就是 `prepare` 开头算的 `pc_all[pid]`（Bézier，已按 basis 带 scale）。
    """
    from sru.core import fill, golden, patch, quantize
    from sru.scene.raster import Camera, look_at

    cam = Camera(width=800, height=600, view=look_at(eye, target))
    ctrl_q, index, basis = quantize.quantize_scene(_scene(scene_name))
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    ctrl_view = golden.view_transform(ctrl_q, np.asarray(cam_q.view))
    if basis == "bspline":
        pc_all = patch.bspline_to_bezier_int(ctrl_view[index] * golden.BSPLINE_SCALE)
    else:
        pc_all = np.ascontiguousarray(ctrl_view[index], dtype=np.int64)
    scale = golden.BSPLINE_SCALE if basis == "bspline" else 1
    if len(index) != pc_all.shape[0]:
        raise ValueError(f"{scene_name}：根面片数 {pc_all.shape[0]} 与索引 {len(index)} 不符")

    n = int(params["n"])
    if n < 0:
        raise ValueError(f"n 不能为负：{n}")
    count = pc_all.shape[0] if n <= 0 or n > pc_all.shape[0] else n
    pcs = np.ascontiguousarray(pc_all[:count])
    patch_index = np.asarray(index[:count])

    # 期望：整批走金模型（默认路径：force_ks/max_k/chord_q4/cull_backface/order 都是默认）。
    prep = fill.prepare(ctrl_q, patch_index, basis, cam_q, fill.density_from_g(G_Q4))
    if not np.array_equal(np.asarray(prep.pc_all), pcs):
        raise ValueError("prepare 的 pc_all 与用例里的根面片控制点不一致")

    subs = prep.subs
    n_sub = len(subs)
    if n_sub != int(prep.sub_pc.shape[0]):
        raise ValueError(f"prep.subs {n_sub} 条与 prep.sub_pc 的 {prep.sub_pc.shape[0]} 条不符")
    if n_sub == 0:
        raise ValueError(f"{scene_name} 前 {count} 个根面片没有被接受的子片，用例无法对拍")

    pc_sub = np.asarray(prep.sub_pc, dtype=np.int64)          # (n,4,4,3)，未减局部原点
    # 照抄 `sru/core/fill.py::prepare` 里位宽判据那两行：
    #   pc2 = pcs.reshape(B, -1, 3); origin_l = ((pc2.min(axis=1) + pc2.max(axis=1)) // 2)
    flat = pc_sub.reshape(n_sub, -1, 3)
    origin = (flat.min(axis=1) + flat.max(axis=1)) // 2
    rel = pc_sub - origin[:, None, None, :]
    if int(np.abs(rel).max()) >= (1 << 47):
        raise ValueError(f"{scene_name}：rel 超出 48 位有符号")

    pid = np.array([s["orig"] for s in subs], dtype=np.int64)
    su = np.array([s["su"] for s in subs], dtype=np.int64)
    sv = np.array([s["sv"] for s in subs], dtype=np.int64)
    iu = np.array([s["iu"] for s in subs], dtype=np.int64)
    iv = np.array([s["iv"] for s in subs], dtype=np.int64)
    ku = np.array([s["ku"] for s in subs], dtype=np.int64)
    kv = np.array([s["kv"] for s in subs], dtype=np.int64)

    # sorted 模式要求排序键唯一，否则两边排序后的配对可能错位。
    keys = np.stack([pid, su, sv, iu, iv], axis=1)
    if np.unique(keys, axis=0).shape[0] != n_sub:
        raise ValueError(f"{scene_name}：排序键 (pid,su,sv,iu,iv) 有重复")

    stats = prep.stats
    print(f"patch_split_{scene_name} 向量：根面片 {count}（场景共 {pc_all.shape[0]}，"
          f"basis={basis}，g_q4={G_Q4}），被接受的子片 {n_sub}", flush=True)
    print(f"  stats：discarded={stats['discarded']} "
          f"undersampled_patches={stats['undersampled_patches']} "
          f"bitwidth_splits={stats['bitwidth_splits']}", flush=True)
    print(f"  (ku,kv) 直方图 {stats['k_histogram']}；su 最大 {int(su.max())}，"
          f"sv 最大 {int(sv.max())}", flush=True)
    if int(stats["undersampled_patches"]) > 0:
        print("  注意：undersampled_patches > 0（拆到最深仍不够密，金模型照常接受）", flush=True)

    width, height = int(cam_q.width), int(cam_q.height)
    focal = int(cam_q.focal)
    near16 = int(cam_q.near) * int(scale) * 16
    if focal >= (1 << 16):
        raise ValueError(f"focal = {focal} 超出 16 位")
    if near16 >= (1 << 32):
        raise ValueError(f"near16 = {near16} 超出 32 位")

    lut_stream = Stream(
        arg="lut",
        fields=list(RECIP_LUT_FIELDS),
        columns={
            "addr": np.arange(256, dtype=np.int64),
            "data": np.asarray(golden.RECIP_LUT, dtype=np.int64),
        },
        source=RECIP_LUT_SOURCE,
    )
    cam_stream = Stream(
        arg="cam",
        fields=list(K_SELECT_CAM_FIELDS),
        columns={
            "focal": np.array([focal], dtype=np.int64),
            "near16": np.array([near16], dtype=np.int64),
            "width": np.array([width], dtype=np.int64),
            "height": np.array([height], dtype=np.int64),
            "g_q4": np.array([G_Q4], dtype=np.int64),
        },
        source="tools.rtl.cases_patch_split（fd_dicer 用例的相机；near 乘 scale）",
    )

    in_cols = {"pid": np.arange(count, dtype=np.int64)}
    for a in range(4):
        for b in range(4):
            for c in range(3):
                in_cols[f"p_{a}_{b}_{c}"] = pcs[:, a, b, c]
    in_stream = Stream(arg="in", fields=list(PATCH_SPLIT_IN_FIELDS),
                       columns=in_cols, source=_SOURCE_IN)

    out_cols = {
        "pid": pid, "su": su, "sv": sv, "iu": iu, "iv": iv, "ku": ku, "kv": kv,
        "ox": origin[:, 0], "oy": origin[:, 1], "oz": origin[:, 2],
    }
    for a in range(4):
        for b in range(4):
            for c in range(3):
                out_cols[f"r_{a}_{b}_{c}"] = rel[:, a, b, c]
    out_stream = Stream(arg="out", fields=list(PATCH_SPLIT_OUT_FIELDS),
                        columns=out_cols, source=_SOURCE_OUT,
                        mode="ordered")
    return [lut_stream, cam_stream, in_stream], [out_stream]


_PATCH_SPLIT_SOURCES = [
    "rtl/tb/common/tb_clkrst.sv",
    "rtl/tb/common/vec_source.sv",
    "rtl/tb/common/vec_sink.sv",
    "rtl/src/common/sru_recip.sv",
    "rtl/src/dice/sru_project.sv",
    "rtl/src/dice/sru_k_select.sv",
    "rtl/src/dice/sru_bezier_split.sv",
    "rtl/src/dice/sru_patch_split.sv",
    "rtl/tb/dice/tb_patch_split.sv",
]


def _export_for(scene_name: str, eye=(0.0, 2.2, 4.0), target=(0.0, 0.0, 0.0)):
    def _run(params: dict):
        return _patch_split_export(params, scene_name, eye, target)
    return _run


for _name, _scn, _eye in (("teapot", "teapot", (0.0, 2.2, 4.0)),
                            ("torus", "torus", (0.0, 2.2, 4.0)),
                            ("teapot_close", "teapot", (0.0, 1.2, 2.0))):
    CASES[f"patch_split_{_name}"] = Case(
        name=f"patch_split_{_name}",
        top="tb_patch_split",
        sources=list(_PATCH_SPLIT_SOURCES),
        export=_export_for(_scn, _eye),
        default_n=0,
    )
