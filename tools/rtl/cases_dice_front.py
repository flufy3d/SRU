#!/usr/bin/env python
"""切分前端顶层 `sru_dice_front` 的仿真用例。

一个用例 = 一个场景 + 一个相机机位。输入是每个根面片一条：片号 + 16 个视图空间控制点
（32 位有符号）；期望输出是 `sru.core.fill.prepare` 接受的每个子片切出来的**全部**采样点，
逐点给出位置与两个切向量（`sru.core.patch.dice_with_tangents`）。

跑法：

    python -m tools.rtl_sim dice_front_teapot
    python -m tools.rtl_sim dice_front_torus --bp 0
    python -m tools.rtl_sim dice_front_teapot --n 6 --bp 80 --seed 3

`n` 是根面片数上限（<= 0 为全部）。期望输出按 (pid, su, sv, iu, iv, jv, ju) 排序后比较：
子片的先后与金模型相同（见 `patch_split_*` 用例，那里按顺序比较）；这里仍排序后比较，
因为一个子片内采样点的先后不是契约。
"""

from __future__ import annotations

import numpy as np

from tools.rtl.cases import (CASES, Case, Stream, RECIP_LUT_FIELDS,
                             RECIP_LUT_SOURCE)
from tools.rtl.vec import Field

G_Q4 = 64                       # 目标间距 4 像素（Q4）
WIDTH, HEIGHT = 800, 600

_SOURCE_IN = "sru.core.golden.view_transform（视图空间控制点）"
_SOURCE_CAM = "sru.core.quantize.quantize_camera（fd_dicer 用例的相机，rate = 1.0）"
_SOURCE_OUT = "sru.core.fill.prepare + sru.core.patch.dice_with_tangents"

CAM_FIELDS = [
    Field("focal", 16, False),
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
    Field("pid", 14, False),
    Field("su", 4, False), Field("sv", 4, False),
    Field("iu", 8, False), Field("iv", 8, False),
    Field("ku", 3, False), Field("kv", 3, False),
    Field("ju", 5, False), Field("jv", 5, False),
    Field("last", 1, False),
    Field("ox", 48, True), Field("oy", 48, True), Field("oz", 48, True),
    Field("px", 48, True), Field("py", 48, True), Field("pz", 48, True),
] + [Field(name, 52, True) for name in
     ("dux", "duy", "duz", "dvx", "dvy", "dvz")]

_SCENE_FN = {}


def _scene(scene_name: str):
    """场景构造函数（延迟导入，导出时才需要 sru 的模块）。"""
    if not _SCENE_FN:
        from sru.scene.scenes import teapot, torus
        _SCENE_FN.update({"teapot": teapot, "torus": torus})
    return _SCENE_FN[scene_name]()


def _dice_front_export(params: dict, scene_name: str, eye, target):
    """一个机位的向量：in = 全部根面片，out = 金模型接受的子片的全部采样点。

    期望值整批走金模型：根面片与相机量化同 `tools.rtl.cases` 的 fd_dicer 用例，
    拆分与切分用 `fill.prepare` 与 `patch.dice_with_tangents`。相机机位由调用方给出
    （eye -> target，800x600），g_q4 = 64。
    """
    from sru.core import fill, golden, patch, quantize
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

    # 期望：整批走金模型（默认路径：force_ks/max_k/chord_q4/cull_backface/order 都是默认）。
    prep = fill.prepare(ctrl_q, patch_index, basis, cam_q, fill.density_from_g(G_Q4))
    subs = prep.subs
    n_sub = len(subs)
    if n_sub != int(prep.sub_pc.shape[0]):
        raise ValueError(f"prep.subs {n_sub} 条与 prep.sub_pc 的 {prep.sub_pc.shape[0]} 条不符")
    if n_sub == 0:
        raise ValueError(f"{scene_name} 机位 {tuple(eye)} -> {tuple(target)}："
                         f"前 {count} 个根面片没有被接受的子片，用例无法对拍")

    # 照抄 `sru/core/fill.py::prepare` 里位宽判据那两行（第 770-771 行）：
    #   origin_l = ((pc2.min(axis=1) + pc2.max(axis=1)) // 2)
    pc_sub = np.asarray(prep.sub_pc, dtype=np.int64)          # (n,4,4,3)，未减局部原点
    flat = pc_sub.reshape(n_sub, -1, 3)
    origin = (flat.min(axis=1) + flat.max(axis=1)) // 2
    rel = pc_sub - origin[:, None, None, :]
    if int(np.abs(rel).max()) >= (1 << 47):
        raise ValueError(f"{scene_name}：相对局部原点的控制点超出 48 位有符号")

    pid = np.array([s["orig"] for s in subs], dtype=np.int64)
    su = np.array([s["su"] for s in subs], dtype=np.int64)
    sv = np.array([s["sv"] for s in subs], dtype=np.int64)
    iu = np.array([s["iu"] for s in subs], dtype=np.int64)
    iv = np.array([s["iv"] for s in subs], dtype=np.int64)
    ku = np.array([s["ku"] for s in subs], dtype=np.int64)
    kv = np.array([s["kv"] for s in subs], dtype=np.int64)

    # 切分：按 (ku, kv) 分组整批调用金模型，再按片号排回去。每个子片的采样点按
    # (jv, ju) 展开，jv 是行（外层）、ju 是列（内层），与 sru_fd_dicer 的发射顺序相同。
    pos_parts: list = [None] * n_sub
    du_parts: list = [None] * n_sub
    dv_parts: list = [None] * n_sub
    groups: dict = {}
    for slot, key in enumerate(zip(ku.tolist(), kv.tolist())):
        groups.setdefault(key, []).append(slot)
    for (ku_g, kv_g), slots in sorted(groups.items()):
        slots = np.asarray(slots, dtype=np.int64)
        pos, du, dv = patch.dice_with_tangents(rel[slots], ku_g, kv_g, basis="bezier")
        for m, slot in enumerate(slots.tolist()):
            pos_parts[slot] = np.asarray(pos[m]).reshape(-1, 3)
            du_parts[slot] = np.asarray(du[m]).reshape(-1, 3)
            dv_parts[slot] = np.asarray(dv[m]).reshape(-1, 3)

    ju_parts, jv_parts, last_parts, spp = [], [], [], []
    for slot in range(n_sub):
        nu, nv = 1 << int(ku[slot]), 1 << int(kv[slot])
        spp.append((nv + 1) * (nu + 1))
        ju_parts.append(np.tile(np.arange(nu + 1, dtype=np.int64), nv + 1))
        jv_parts.append(np.repeat(np.arange(nv + 1, dtype=np.int64), nu + 1))
        last = np.zeros((nv + 1) * (nu + 1), dtype=np.int64)
        last[-1] = 1
        last_parts.append(last)

    spp_arr = np.asarray(spp, dtype=np.int64)
    pos_all = np.concatenate(pos_parts, axis=0)
    du_all = np.concatenate(du_parts, axis=0)
    dv_all = np.concatenate(dv_parts, axis=0)

    stats = prep.stats
    print(f"dice_front_{scene_name} 向量：根面片 {count}（场景共 {total_roots}，basis={basis}，"
          f"g_q4={G_Q4}），子片 {n_sub}，采样点 {int(spp_arr.sum())}（seed={seed}）", flush=True)
    print(f"  stats：discarded={stats['discarded']} "
          f"undersampled_patches={stats['undersampled_patches']} "
          f"bitwidth_splits={stats['bitwidth_splits']} dicer_bits={stats['dicer_bits']}",
          flush=True)
    print(f"  (ku,kv) 直方图 {stats['k_histogram']}；su 最大 {int(su.max())}，"
          f"sv 最大 {int(sv.max())}", flush=True)
    if int(stats["undersampled_patches"]) > 0:
        print("  注意：undersampled_patches > 0（拆到最深仍不够密，金模型照常接受）", flush=True)

    width, height = int(cam_q.width), int(cam_q.height)
    focal = int(cam_q.focal)
    scale = int(golden.BSPLINE_SCALE) if basis == "bspline" else 1
    near16 = int(cam_q.near) * scale * 16
    if focal >= (1 << 16):
        raise ValueError(f"focal = {focal} 超出 16 位")
    if near16 >= (1 << 32):
        raise ValueError(f"near16 = {near16} 超出 32 位")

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

    out_cols = {
        "pid": np.repeat(pid, spp_arr),
        "su": np.repeat(su, spp_arr),
        "sv": np.repeat(sv, spp_arr),
        "iu": np.repeat(iu, spp_arr),
        "iv": np.repeat(iv, spp_arr),
        "ku": np.repeat(ku, spp_arr),
        "kv": np.repeat(kv, spp_arr),
        "ju": np.concatenate(ju_parts),
        "jv": np.concatenate(jv_parts),
        "last": np.concatenate(last_parts),
        "ox": np.repeat(origin[:, 0], spp_arr),
        "oy": np.repeat(origin[:, 1], spp_arr),
        "oz": np.repeat(origin[:, 2], spp_arr),
        "px": pos_all[:, 0], "py": pos_all[:, 1], "pz": pos_all[:, 2],
        "dux": du_all[:, 0], "duy": du_all[:, 1], "duz": du_all[:, 2],
        "dvx": dv_all[:, 0], "dvy": dv_all[:, 1], "dvz": dv_all[:, 2],
    }
    out_stream = Stream(arg="out", fields=list(OUT_FIELDS),
                        columns=out_cols, source=_SOURCE_OUT,
                        mode="sorted",
                        key=["pid", "su", "sv", "iu", "iv", "jv", "ju"])
    return [lut_stream, cam_stream, in_stream], [out_stream]


_SOURCES = [
    "rtl/src/common/sru_pkg.sv",
    "rtl/tb/common/tb_clkrst.sv",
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
    "rtl/tb/dice/tb_dice_front.sv",
]

# (用例名, 场景, 相机眼点, 看向的点)，视场 800x600，g_q4 = 64。
_CAMERAS = [
    ("dice_front_teapot", "teapot", (0.0, 2.2, 4.0), (0.0, 0.0, 0.0)),
    ("dice_front_torus", "torus", (0.0, 2.2, 4.0), (0.0, 0.0, 0.0)),
    ("dice_front_teapot_close", "teapot", (0.0, 1.2, 2.0), (0.0, 0.0, 0.0)),
    ("dice_front_torus_close", "torus", (1.0, 1.0, 1.6), (0.0, 0.0, 0.0)),
    ("dice_front_torus_inside", "torus", (1.0, 0.15, 0.0), (0.0, 0.0, 1.0)),
]


def _export_for(scene_name: str, eye, target):
    def _run(params: dict):
        return _dice_front_export(params, scene_name, eye, target)
    return _run


for _name, _scene_name, _eye, _target in _CAMERAS:
    CASES[_name] = Case(
        name=_name,
        top="tb_dice_front",
        sources=list(_SOURCES),
        export=_export_for(_scene_name, _eye, _target),
        default_n=0,
    )
