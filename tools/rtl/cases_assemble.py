#!/usr/bin/env python
"""微四边形组装单元的仿真用例：顶点流 → 四边形流（`sru_quad_assemble`）。

输入：`sru.core.fill.prepare` 的每个子片按「行 j 外层、列 i 内层」展开的全部顶点
（子片顺序 = `prep.subs` 的顺序，顶点号 `vbase + j*nu1 + i`），字段里带子片号、幂次、
子片号在面片内的位置，以及屏幕坐标 / 深度 / 深度有效标志。**不做缝合**（不调
`stitch_prepared`）：缝合扇形是另一条路径，这个单元只处理切分网格上的普通四边形。

期望：`prep` 的全部微四边形（`q0..q3` 与 `vu` / `vv`）里属于这些子片的那些，按
`(qsub, qlocal)` 排序（`prepare` 按 `(ku, kv)` 分组做切分，四边形的发射顺序是
「组 → 子片 → 行 → 列」，与子片顺序不一致，所以排序后再比）。`keep` 照抄
`sru/core/fill.py::_fill_quads` 的 `depth_ok`（四个角点都 `dnear < d < 2^28`），
`keep == 0` 的四边形把坐标 / 深度 / u / v 写 0。

导出函数里另有一条断言：这份期望与 `quad_fill_*` 用例输入流里 `seam == 0` 的部分
（同样按 `(sub, local)` 排序后）逐字段相同——两个用例说的是同一批四边形。

跑法：

    python -m tools.rtl_sim quad_assemble_teapot
    python -m tools.rtl_sim quad_assemble_torus --bp 0
    python -m tools.rtl_sim quad_assemble_teapot --n 40 --bp 80 --seed 3

`n` 是子片数上限（<= 0 为全部），默认 0。
"""

from __future__ import annotations

import numpy as np

from tools.rtl.cases import CASES, Case, Stream
from tools.rtl.cases_fill import G_Q4, HEIGHT, WIDTH, _scene
from tools.rtl.vec import Field

_SOURCE_IN = "sru.core.fill.prepare（vx / vy / vd 与子片的 ku / kv / su / sv / iu / iv）"
_SOURCE_OUT = "sru.core.fill.prepare（q0..q3 / vu / vv）"

IN_FIELDS = [
    Field("sub", 20, False),
    Field("ku", 3, False), Field("kv", 3, False),
    Field("su", 4, False), Field("sv", 4, False),
    Field("iu", 8, False), Field("iv", 8, False),
    Field("ju", 5, False), Field("jv", 5, False),
    Field("dvalid", 1, False),
    Field("px_sub", 64, True), Field("py_sub", 64, True), Field("d_q", 40, True),
]

OUT_FIELDS = [
    Field("sub", 20, False), Field("local", 12, False), Field("keep", 1, False),
] + [Field(f"x{k}", 20, True) for k in range(4)] \
    + [Field(f"y{k}", 20, True) for k in range(4)] \
    + [Field(f"d{k}", 32, True) for k in range(4)] \
    + [Field(f"u{k}", 32, True) for k in range(4)] \
    + [Field(f"v{k}", 32, True) for k in range(4)]

_IN_COLS = [f.name for f in IN_FIELDS]
_OUT_COLS = [f.name for f in OUT_FIELDS]


def _prep_no_stitch(scene_name: str, eye, target):
    """一个机位的 `Prepared`，不追加缝合扇形（与 `cases_fill._prep_for` 同场景同相机）。"""
    from sru.core import fill, quantize
    from sru.scene.raster import Camera, look_at

    cam = Camera(width=WIDTH, height=HEIGHT, view=look_at(eye, target))
    ctrl_q, index, basis = quantize.quantize_scene(_scene(scene_name))
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    prep = fill.prepare(ctrl_q, index, basis, cam_q, fill.density_from_g(G_Q4))
    return cam_q, prep


def _vertex_stream(prep, subs) -> dict:
    """按子片顺序把子片的全部顶点展开成列（行 j 外层、列 i 内层）。"""
    px = np.asarray(prep.vx, dtype=np.int64)
    py = np.asarray(prep.vy, dtype=np.int64)
    vd = np.asarray(prep.vd, dtype=np.int64)

    parts = {name: [] for name in _IN_COLS if name != "dvalid"}
    for s in subs:
        nu, nv = 1 << s["ku"], 1 << s["kv"]
        nu1 = s["nu1"]
        j = np.repeat(np.arange(nv + 1, dtype=np.int64), nu + 1)
        i = np.tile(np.arange(nu + 1, dtype=np.int64), nv + 1)
        vidx = s["vbase"] + j * nu1 + i
        parts["sub"].append(np.full(vidx.size, s["rank"], dtype=np.int64))
        parts["ku"].append(np.full(vidx.size, s["ku"], dtype=np.int64))
        parts["kv"].append(np.full(vidx.size, s["kv"], dtype=np.int64))
        parts["su"].append(np.full(vidx.size, s["su"], dtype=np.int64))
        parts["sv"].append(np.full(vidx.size, s["sv"], dtype=np.int64))
        parts["iu"].append(np.full(vidx.size, s["iu"], dtype=np.int64))
        parts["iv"].append(np.full(vidx.size, s["iv"], dtype=np.int64))
        parts["ju"].append(i)
        parts["jv"].append(j)
        parts["px_sub"].append(px[vidx])
        parts["py_sub"].append(py[vidx])
        parts["d_q"].append(vd[vidx])

    cols = {name: np.concatenate(v) for name, v in parts.items()}
    # 照抄 `sru/core/fill.py::_fill_quads` 的 depth_ok（第 1398-1401 行）：
    #   dmax = 1 << golden.RECIP_INPUT_MAX_BITS；dnear = int(prep.cam.near) << 4
    #   depth_ok = (d0..d3 > dnear) & (d0..d3 < dmax)
    # 顶点级只有 d_q 这一路，所以 dvalid = dnear < d_q < dmax。
    from sru.core import golden

    dnear = int(prep.cam.near) << 4
    dmax = 1 << golden.RECIP_INPUT_MAX_BITS
    cols["dvalid"] = ((cols["d_q"] > dnear) & (cols["d_q"] < dmax)).astype(np.int64)

    d = cols["d_q"]
    lo40, hi40 = -(1 << 39), (1 << 39) - 1
    if d.size and (int(d.min()) < lo40 or int(d.max()) > hi40):
        raise ValueError(
            f"顶点深度超出 40 位有符号 [{lo40}, {hi40}]："
            f"最小 {int(d.min())}，最大 {int(d.max())}")
    return cols


def _quad_expected(prep, count: int) -> dict:
    """属于前 `count` 个子片的全部四边形，按 (qsub, qlocal) 排序后的期望值。"""
    from sru.core import golden

    qsub = np.asarray(prep.qsub, dtype=np.int64)
    qlocal = np.asarray(prep.qlocal, dtype=np.int64)
    sel = np.flatnonzero(qsub < count)
    order = np.lexsort((qlocal[sel], qsub[sel]))
    qidx = sel[order]

    qv = [np.asarray(prep.q0), np.asarray(prep.q1),
          np.asarray(prep.q2), np.asarray(prep.q3)]
    xs = [np.asarray(prep.vx, dtype=np.int64)[q[qidx]] for q in qv]
    ys = [np.asarray(prep.vy, dtype=np.int64)[q[qidx]] for q in qv]
    ds = [np.asarray(prep.vd, dtype=np.int64)[q[qidx]] for q in qv]
    us = [np.asarray(prep.vu, dtype=np.int64)[q[qidx]] for q in qv]
    vs = [np.asarray(prep.vv, dtype=np.int64)[q[qidx]] for q in qv]

    # 同一套 depth_ok，逐角点：四个都成立才保留
    dnear = int(prep.cam.near) << 4
    dmax = 1 << golden.RECIP_INPUT_MAX_BITS
    keep = np.ones(qidx.size, dtype=bool)
    for d in ds:
        keep &= (d > dnear) & (d < dmax)

    # keep == 0 的四边形把坐标 / 深度 / u / v 写 0（下游会丢弃它们）。
    xs = [np.where(keep, v, 0) for v in xs]
    ys = [np.where(keep, v, 0) for v in ys]
    attr = [np.where(keep, v, 0) for v in ds + us + vs]

    lo20, hi20 = -(1 << 19), (1 << 19) - 1
    for name, cols in (("x", xs), ("y", ys)):
        for k, col in enumerate(cols):
            sel_k = col[keep]
            if sel_k.size and (int(sel_k.min()) < lo20 or int(sel_k.max()) > hi20):
                raise ValueError(
                    f"keep==1 的 {name}{k} 超出 20 位有符号 [{lo20}, {hi20}]："
                    f"最小 {int(sel_k.min())}，最大 {int(sel_k.max())}")
    lo32, hi32 = -(1 << 31), (1 << 31) - 1
    for n32, col in zip([f"{ch}{k}" for ch in "duv" for k in range(4)], attr):
        sel_k = col[keep]
        if sel_k.size and (int(sel_k.min()) < lo32 or int(sel_k.max()) > hi32):
            raise ValueError(
                f"keep==1 的 {n32} 超出 32 位有符号 [{lo32}, {hi32}]："
                f"最小 {int(sel_k.min())}，最大 {int(sel_k.max())}")

    cols = {"sub": qsub[qidx], "local": qlocal[qidx], "keep": keep.astype(np.int64)}
    for k in range(4):
        cols[f"x{k}"] = xs[k]
        cols[f"y{k}"] = ys[k]
    for ch, vals in (("d", ds), ("u", us), ("v", vs)):
        for k in range(4):
            cols[f"{ch}{k}"] = np.where(keep, vals[k], 0)
    return cols


def _check_against_quad_fill(fill_case: str, count: int, cols: dict) -> None:
    """同一批四边形：与 `quad_fill_*` 用例输入流里 `seam == 0` 的部分逐字段比较。

    `quad_fill_*` 的输入流就是本单元要产生的东西（`prepare` 的全部四边形 + 缝合扇形），
    `seam == 0` 的那部分按 (sub, local) 排序后应当与本用例的期望逐字段相同。
    """
    ins, _ = CASES[fill_case].export({"n": 0, "seed": 1})
    ref = {name: np.asarray(v) for name, v in ins[1].columns.items()}
    seam = ref["seam"].astype(bool)
    sel = np.flatnonzero(~seam & (ref["sub"] < count))
    order = np.lexsort((ref["local"][sel], ref["sub"][sel]))
    sel = sel[order]
    for name in _OUT_COLS:
        mine = np.asarray(cols[name])
        theirs = ref[name][sel]
        if mine.size != theirs.size:
            raise AssertionError(
                f"{fill_case}：字段 {name} 条数 {theirs.size} 与本用例的 {mine.size} 不符")
        if not np.array_equal(mine, theirs):
            bad = np.flatnonzero(mine != theirs)[:5]
            raise AssertionError(
                f"{fill_case}：字段 {name} 与本用例的期望不同，前几处 "
                f"{[(int(i), int(mine[i]), int(theirs[i])) for i in bad]}")


def _assemble_export(params: dict, scene_name: str, eye, target,
                     fill_case: str, label: str):
    """一个机位的向量：in = 全部顶点，out = 全部微四边形（不缝合）。"""
    n = int(params["n"])
    if n < 0:
        raise ValueError(f"n 不能为负：{n}")

    _cam_q, prep = _prep_no_stitch(scene_name, eye, target)
    total = len(prep.subs)
    count = total if n <= 0 else min(n, total)
    if count == 0:
        raise ValueError(f"{scene_name} 机位 {tuple(eye)} 没有被接受的子片，用例无法对拍")

    subs = prep.subs[:count]
    in_cols = _vertex_stream(prep, subs)
    out_cols = _quad_expected(prep, count)

    n_vert = int(in_cols["sub"].size)
    n_quad = int(out_cols["sub"].size)
    n_keep0 = int(np.count_nonzero(out_cols["keep"] == 0))
    n_dbad = int(np.count_nonzero(in_cols["dvalid"] == 0))
    print(f"{label} 向量：子片 {count}/{total}，顶点 {n_vert}"
          f"（dvalid=0 {n_dbad}），四边形 {n_quad}（keep=0 {n_keep0}，"
          f"seed={params['seed']}）", flush=True)

    if fill_case is not None:
        _check_against_quad_fill(fill_case, count, out_cols)

    in_stream = Stream(arg="in", fields=list(IN_FIELDS), columns=in_cols,
                       source=_SOURCE_IN)
    out_stream = Stream(arg="out", fields=list(OUT_FIELDS), columns=out_cols,
                        source=_SOURCE_OUT, mode="ordered")
    return [in_stream], [out_stream]


_SOURCES = [
    "rtl/tb/common/tb_clkrst.sv",
    "rtl/tb/common/vec_source.sv",
    "rtl/tb/common/vec_sink.sv",
    "rtl/src/dice/sru_quad_assemble.sv",
    "rtl/tb/dice/tb_quad_assemble.sv",
]

# (用例名, 场景, 相机眼点, 看向的点, 对应的 quad_fill 用例)：场景与机位同 quad_fill_*。
_CAMERAS = [
    ("quad_assemble_teapot", "teapot", (0.0, 2.2, 4.0), (0.0, 0.0, 0.0), "quad_fill_teapot"),
    ("quad_assemble_torus", "torus", (0.0, 2.2, 4.0), (0.0, 0.0, 0.0), "quad_fill_torus"),
    ("quad_assemble_teapot_close", "teapot", (0.0, 1.2, 2.0), (0.0, 0.0, 0.0),
     "quad_fill_teapot_close"),
    # 相机在圆环内部（与 dice_front_torus_inside 同一机位）。
    ("quad_assemble_torus_inside", "torus", (1.0, 0.15, 0.0), (0.0, 0.0, 1.0), None),
]


def _export_for(scene_name: str, eye, target, fill_case, label: str):
    def _run(params: dict):
        return _assemble_export(params, scene_name, eye, target, fill_case, label)
    return _run


for _name, _scene_name, _eye, _target, _fill_case in _CAMERAS:
    CASES[_name] = Case(
        name=_name,
        top="tb_quad_assemble",
        sources=list(_SOURCES),
        export=_export_for(_scene_name, _eye, _target, _fill_case, _name),
        default_n=0,
    )
