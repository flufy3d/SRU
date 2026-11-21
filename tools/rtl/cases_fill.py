#!/usr/bin/env python
"""微四边形填充的仿真用例：覆盖单元 `sru_quad_raster`，以及覆盖 + 属性插值串联
（`sru_quad_raster` → `sru_quad_interp`）。

`quad_raster_*` 输入：`sru.core.fill.prepare` + `fill.stitch_prepared` 之后的每个微四边形
一条（四个角点屏幕坐标 Q4、深度有效标志、Q4 外扩量、缝合标记、子片号与子片内局部序号）。
期望输出：金模型 `fill._fill_quads` 默认路径（rule="exact_interp"、dilate_q4=0、
grazing_q4=0、silhouette_q4=0、clip=False）的覆盖结果，按金模型的发射顺序
（四边形顺序 -> 像素先 py 后 px）。

`quad_fill_*` 在同样的四边形流上再加四个角点的深度、u、v（Q16，32 位有符号），期望输出
再加每个被覆盖像素的深度 / u / v（同一函数、同一 rule 的 exact_interp 属性段）。

跑法：

    python -m tools.rtl_sim quad_raster_teapot
    python -m tools.rtl_sim quad_raster_torus --bp 0
    python -m tools.rtl_sim quad_fill_teapot --n 1500 --bp 80 --seed 3

`n` 是四边形条数上限（`quad_raster_*` 里 0 为全部、不能为负；`quad_fill_*` 里 <= 0 为全部）。
"""

from __future__ import annotations

import numpy as np

from tools.rtl.cases import CASES, Case, Field, Stream

G_Q4 = 64                       # 目标间距 4 像素（Q4），与其它填充相关用例相同
WIDTH, HEIGHT = 800, 600

_SOURCE_CAM = "tools.rtl.cases_fill（800x600 相机，g_q4 = 64）"
_SOURCE_IN = "sru.core.fill.prepare + sru.core.fill.stitch_prepared（每个微四边形一条）"
_SOURCE_OUT = "sru.core.fill._fill_quads（覆盖）"

CAM_FIELDS = [
    Field("width", 12, False),
    Field("height", 12, False),
]

IN_FIELDS = [
    Field("seam", 1, False),
    Field("sub", 20, False),
    Field("local", 12, False),
    Field("keep", 1, False),
    Field("pad", 4, False),
] + [Field(f"x{i}", 20, True) for i in range(4)] + \
    [Field(f"y{i}", 20, True) for i in range(4)]

# t1 金模型没有导出（它只影响下一个任务的属性插值），所以期望流与测试平台输出里
# 都没有 t1。
OUT_FIELDS = [
    Field("seam", 1, False),
    Field("sub", 20, False),
    Field("local", 12, False),
    Field("py", 12, False),
    Field("px", 12, False),
]

_SCENE_FN = {}


def _scene(scene_name: str):
    """场景构造函数（延迟导入，只在导出时用）。"""
    if not _SCENE_FN:
        from sru.scene.scenes import teapot, torus
        _SCENE_FN.update({"teapot": teapot, "torus": torus})
    return _SCENE_FN[scene_name]()


def _prep_for(scene_name: str, eye=(0.0, 2.2, 4.0), target=(0.0, 0.0, 0.0)):
    """一个机位的 `Prepared`（已追加缝合扇形）。导出与纯 Python 参考测试共用。"""
    from sru.core import fill, quantize
    from sru.scene.raster import Camera, look_at

    cam = Camera(width=WIDTH, height=HEIGHT, view=look_at(eye, target))
    ctrl_q, index, basis = quantize.quantize_scene(_scene(scene_name))
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    prep = fill.prepare(ctrl_q, index, basis, cam_q, fill.density_from_g(G_Q4))
    fill.stitch_prepared(prep)
    return cam_q, prep


def _bbox_counts(xs, ys, pad, keep, width, height):
    """逐四边形的候选像素数（与 `fill._expand_pixels` 同一公式），单位 int64。"""
    padpx = np.where(pad > 0, (pad + 8) // 16 + 1, 0)
    minx = np.minimum(np.minimum(xs[0], xs[1]), np.minimum(xs[2], xs[3]))
    maxx = np.maximum(np.maximum(xs[0], xs[1]), np.maximum(xs[2], xs[3]))
    miny = np.minimum(np.minimum(ys[0], ys[1]), np.minimum(ys[2], ys[3]))
    maxy = np.maximum(np.maximum(ys[0], ys[1]), np.maximum(ys[2], ys[3]))
    # ceil((min-8)/16) = -((-a)//16)，a = min-8
    pxlo = np.maximum(-((8 - minx) // 16) - padpx, 0)
    pxhi = np.minimum((maxx - 8) // 16 + padpx, width - 1)
    pylo = np.maximum(-((8 - miny) // 16) - padpx, 0)
    pyhi = np.minimum((maxy - 8) // 16 + padpx, height - 1)
    wq = np.maximum(pxhi - pxlo + 1, 0)
    hq = np.maximum(pyhi - pylo + 1, 0)
    return np.where(keep, wq * hq, 0).astype(np.int64)


def _quad_raster_export(params: dict, scene_name: str, eye, target):
    """一个机位的向量：in = 全部微四边形（含缝合扇形），out = 金模型覆盖的像素。"""
    from sru.core import fill, golden

    n = int(params["n"])
    if n < 0:
        raise ValueError(f"n 不能为负：{n}")

    cam_q, prep = _prep_for(scene_name, eye, target)
    total = int(prep.n_quads)
    count = total if n <= 0 else min(n, total)
    if count < total:
        # 只取前 count 个四边形：切 q* 与 qpad/qseam，再改 n_quads。
        # 顶点数组不动（q* 里的序号仍然有效），金模型代码不改。
        for name in ("q0", "q1", "q2", "q3", "qsub", "qlocal", "qpatch",
                     "qseam", "qpad"):
            setattr(prep, name, np.asarray(getattr(prep, name))[:count])
        prep.n_quads = count
    if count == 0:
        raise ValueError(f"{scene_name} 没有微四边形，用例无法对拍")

    qv = [np.asarray(prep.q0), np.asarray(prep.q1),
          np.asarray(prep.q2), np.asarray(prep.q3)]
    xs = [np.asarray(prep.vx[q], dtype=np.int64) for q in qv]
    ys = [np.asarray(prep.vy[q], dtype=np.int64) for q in qv]
    ds = [np.asarray(prep.vd[q], dtype=np.int64) for q in qv]

    # 照抄 `sru/core/fill.py::_fill_quads` 的 depth_ok 那几行：
    #   dmax = 1 << golden.RECIP_INPUT_MAX_BITS；dnear = int(prep.cam.near) << 4
    #   depth_ok = (d0..d3 > dnear) & (d0..d3 < dmax)
    dnear = int(prep.cam.near) << 4
    dmax = 1 << golden.RECIP_INPUT_MAX_BITS
    keep = np.ones(count, dtype=bool)
    for d in ds:
        keep &= (d > dnear) & (d < dmax)

    # 深度无效的四边形坐标可能是任意大的数，写 0（它们不会被光栅化）。
    xs = [np.where(keep, v, 0) for v in xs]
    ys = [np.where(keep, v, 0) for v in ys]

    lo, hi = -(1 << 19), (1 << 19) - 1
    for name, v in [("x", xs), ("y", ys)]:
        for i, col in enumerate(v):
            sel = col[keep]
            if sel.size and (int(sel.min()) < lo or int(sel.max()) > hi):
                raise ValueError(
                    f"{scene_name}：keep==1 的 {name}{i} 超出 20 位有符号 "
                    f"[{lo}, {hi}]：最小 {int(sel.min())}，最大 {int(sel.max())}")

    pad = np.asarray(prep.qpad, dtype=np.int64)
    seam = np.asarray(prep.qseam, dtype=bool)
    sub = np.asarray(prep.qsub, dtype=np.int64)
    local = np.asarray(prep.qlocal, dtype=np.int64)

    # 期望：整批走金模型（默认路径）。
    w = fill._fill_quads(prep, "exact_interp", 0, "interp")

    def cat(key, dtype=np.int64):
        parts = w[key]
        if isinstance(parts, list):
            if not parts:
                return np.zeros(0, dtype=dtype)
            return np.concatenate(parts).astype(dtype, copy=False)
        return np.asarray(parts).astype(dtype, copy=False)

    out_seam = cat("seam", bool)
    out_sub = cat("sub")
    out_local = cat("local")
    out_py = cat("py")
    out_px = cat("px")
    if not (out_seam.size == out_sub.size == out_local.size
            == out_py.size == out_px.size):
        raise ValueError("金模型输出的各列长度不一致")

    # 统计：候选像素数（包围盒）与覆盖像素数。
    cand = _bbox_counts(xs, ys, pad, keep, WIDTH, HEIGHT)
    s1 = np.sign((xs[1] - xs[0]) * (ys[2] - ys[0]) - (ys[1] - ys[0]) * (xs[2] - xs[0]))
    s2 = np.sign((xs[2] - xs[0]) * (ys[3] - ys[0]) - (ys[2] - ys[0]) * (xs[3] - xs[0]))
    alive = keep & ((s1 != 0) | (s2 != 0))
    cand = np.where(alive, cand, 0)
    n_cand = int(cand.sum())
    n_write = int(out_px.size)
    n_seam = int(np.count_nonzero(seam))
    n_keep0 = int(np.count_nonzero(~keep))
    n_empty = int(np.count_nonzero(alive & (cand == 0)))
    nz = cand[cand > 0]
    avg = float(cand.mean()) if cand.size else 0.0
    avg_nz = float(nz.mean()) if nz.size else 0.0

    print(f"quad_raster_{scene_name} 向量：四边形 {count}（缝合扇形 {n_seam}，"
          f"keep=0 {n_keep0}，退化/空包围盒 {n_empty}）", flush=True)
    print(f"  写入 {n_write}；包围盒像素数 平均 {avg:.2f}（非空 {avg_nz:.2f}）"
          f"最大 {int(cand.max()) if cand.size else 0}；"
          f"覆盖/候选 {n_write}/{n_cand} = "
          f"{(n_write / n_cand) if n_cand else 0.0:.4f}", flush=True)

    cam_stream = Stream(
        arg="cam",
        fields=list(CAM_FIELDS),
        columns={"width": np.array([WIDTH], dtype=np.int64),
                 "height": np.array([HEIGHT], dtype=np.int64)},
        source=_SOURCE_CAM,
    )

    in_cols = {
        "seam": seam.astype(np.int64),
        "sub": sub,
        "local": local,
        "keep": keep.astype(np.int64),
        "pad": pad,
    }
    for i in range(4):
        in_cols[f"x{i}"] = xs[i]
        in_cols[f"y{i}"] = ys[i]
    in_stream = Stream(arg="in", fields=list(IN_FIELDS),
                       columns=in_cols, source=_SOURCE_IN)

    out_stream = Stream(
        arg="out",
        fields=list(OUT_FIELDS),
        columns={"seam": out_seam.astype(np.int64), "sub": out_sub,
                 "local": out_local, "py": out_py, "px": out_px},
        source=_SOURCE_OUT,
        mode="ordered",
    )
    return [cam_stream, in_stream], [out_stream]


_SOURCES = [
    "rtl/tb/common/vec_source.sv",
    "rtl/tb/common/vec_sink.sv",
    "rtl/src/fill/sru_quad_raster.sv",
    "rtl/tb/fill/tb_quad_raster.sv",
]


# --------------------------------------------------------------------------- quad_fill_*
# 覆盖 + 属性插值串联：同一个四边形流，输入在覆盖用例的字段之外再加四个角点的深度、
# u、v（Q16，32 位有符号），期望输出是金模型覆盖 + 插值的逐条结果。

FILL_IN_FIELDS = IN_FIELDS + \
    [Field(f"d{i}", 32, True) for i in range(4)] + \
    [Field(f"u{i}", 32, True) for i in range(4)] + \
    [Field(f"v{i}", 32, True) for i in range(4)]

FILL_OUT_FIELDS = [
    Field("seam", 1, False),
    Field("sub", 20, False),
    Field("local", 12, False),
    Field("py", 12, False),
    Field("px", 12, False),
    Field("depth", 32, True),
    Field("u", 32, True),
    Field("v", 32, True),
]

_SOURCE_OUT_FILL = "sru.core.fill._fill_quads（覆盖 + 深度 / u / v 插值）"


def _cat(w: dict, key: str, dtype=np.int64) -> np.ndarray:
    """把金模型按块返回的一列拼起来。"""
    parts = w[key]
    if isinstance(parts, list):
        if not parts:
            return np.zeros(0, dtype=dtype)
        return np.concatenate(parts).astype(dtype, copy=False)
    return np.asarray(parts).astype(dtype, copy=False)


def _quad_fill_export(params: dict, scene_name: str, eye, target):
    """一个机位的向量：in = 微四边形（含四角点属性），out = 覆盖像素 + 插值结果。"""
    from sru.core import fill, golden

    n = int(params["n"])

    cam_q, prep = _prep_for(scene_name, eye, target)
    total = int(prep.n_quads)
    count = total if n <= 0 else min(n, total)
    if count <= 0:
        raise ValueError(f"{scene_name} 没有微四边形，用例无法对拍")
    if count < total:
        # 只取前 count 个四边形：切 q* 与 qpad/qseam，再改 n_quads（顶点数组不动）。
        for name in ("q0", "q1", "q2", "q3", "qsub", "qlocal", "qpatch",
                     "qseam", "qpad"):
            setattr(prep, name, np.asarray(getattr(prep, name))[:count])
        prep.n_quads = count

    qv = [np.asarray(prep.q0), np.asarray(prep.q1),
          np.asarray(prep.q2), np.asarray(prep.q3)]
    xs = [np.asarray(prep.vx[q], dtype=np.int64) for q in qv]
    ys = [np.asarray(prep.vy[q], dtype=np.int64) for q in qv]
    ds = [np.asarray(prep.vd[q], dtype=np.int64) for q in qv]

    # 与覆盖用例同一套 depth_ok（照抄 `sru/core/fill.py::_fill_quads` 的那几行）。
    dnear = int(prep.cam.near) << 4
    dmax = 1 << golden.RECIP_INPUT_MAX_BITS
    keep = np.ones(count, dtype=bool)
    for d in ds:
        keep &= (d > dnear) & (d < dmax)

    xs = [np.where(keep, v, 0) for v in xs]
    ys = [np.where(keep, v, 0) for v in ys]

    lo, hi = -(1 << 19), (1 << 19) - 1
    for name, v in [("x", xs), ("y", ys)]:
        for i, col in enumerate(v):
            sel = col[keep]
            if sel.size and (int(sel.min()) < lo or int(sel.max()) > hi):
                raise ValueError(
                    f"{scene_name}：keep==1 的 {name}{i} 超出 20 位有符号 "
                    f"[{lo}, {hi}]：最小 {int(sel.min())}，最大 {int(sel.max())}")

    # 三个通道的属性：0 = 深度、1 = u、2 = v；每个角点一列。keep==0 的四边形写 0。
    attr_cols = []
    for arr in (prep.vd, prep.vu, prep.vv):
        cols = [np.asarray(arr[q], dtype=np.int64) for q in qv]
        attr_cols.append([np.where(keep, c, 0) for c in cols])

    lo32, hi32 = -(1 << 31), (1 << 31) - 1
    for ch, ch_name in enumerate(("d", "u", "v")):
        for i, col in enumerate(attr_cols[ch]):
            sel = col[keep]
            if sel.size and (int(sel.min()) < lo32 or int(sel.max()) > hi32):
                raise ValueError(
                    f"{scene_name}：keep==1 的 {ch_name}{i} 超出 32 位有符号 "
                    f"[{lo32}, {hi32}]：最小 {int(sel.min())}，最大 {int(sel.max())}")

    pad = np.asarray(prep.qpad, dtype=np.int64)
    seam = np.asarray(prep.qseam, dtype=bool)
    sub = np.asarray(prep.qsub, dtype=np.int64)
    local = np.asarray(prep.qlocal, dtype=np.int64)

    # 期望：整批走金模型的覆盖 + 插值（默认路径）。
    w = fill._fill_quads(prep, "exact_interp", 0, "interp")
    out = {
        "seam": _cat(w, "seam", bool),
        "sub": _cat(w, "sub"),
        "local": _cat(w, "local"),
        "py": _cat(w, "py"),
        "px": _cat(w, "px"),
        "depth": _cat(w, "depth"),
        "u": _cat(w, "u"),
        "v": _cat(w, "v"),
    }
    sizes = {k: v.size for k, v in out.items()}
    if len(set(sizes.values())) != 1:
        raise ValueError(f"金模型输出的各列长度不一致：{sizes}")

    n_write = int(out["px"].size)
    n_seam = int(np.count_nonzero(seam))
    n_keep0 = int(np.count_nonzero(~keep))
    print(f"quad_fill_{scene_name} 向量：四边形 {count}（缝合扇形 {n_seam}，"
          f"keep=0 {n_keep0}）", flush=True)
    print(f"  写入 {n_write}", flush=True)

    cam_stream = Stream(
        arg="cam",
        fields=list(CAM_FIELDS),
        columns={"width": np.array([WIDTH], dtype=np.int64),
                 "height": np.array([HEIGHT], dtype=np.int64)},
        source=_SOURCE_CAM,
    )

    in_cols = {
        "seam": seam.astype(np.int64),
        "sub": sub,
        "local": local,
        "keep": keep.astype(np.int64),
        "pad": pad,
    }
    for i in range(4):
        in_cols[f"x{i}"] = xs[i]
        in_cols[f"y{i}"] = ys[i]
    for ch, ch_name in enumerate(("d", "u", "v")):
        for i in range(4):
            in_cols[f"{ch_name}{i}"] = attr_cols[ch][i]
    in_stream = Stream(arg="in", fields=list(FILL_IN_FIELDS),
                       columns=in_cols, source=_SOURCE_IN)

    out_stream = Stream(
        arg="out",
        fields=list(FILL_OUT_FIELDS),
        columns={"seam": out["seam"].astype(np.int64), "sub": out["sub"],
                 "local": out["local"], "py": out["py"], "px": out["px"],
                 "depth": out["depth"], "u": out["u"], "v": out["v"]},
        source=_SOURCE_OUT_FILL,
        mode="ordered",
    )
    return [cam_stream, in_stream], [out_stream]


_FILL_SOURCES = [
    "rtl/tb/common/vec_source.sv",
    "rtl/tb/common/vec_sink.sv",
    "rtl/src/common/sru_div_floor.sv",
    "rtl/src/fill/sru_quad_raster.sv",
    "rtl/src/fill/sru_quad_interp.sv",
    "rtl/tb/fill/tb_quad_fill.sv",
]

# (用例名, 场景, 相机眼点)：与对应的 quad_raster_* 完全相同。
_FILL_CAMERAS = [
    ("quad_fill_teapot", "teapot", (0.0, 2.2, 4.0)),
    ("quad_fill_torus", "torus", (0.0, 2.2, 4.0)),
    ("quad_fill_teapot_close", "teapot", (0.0, 1.2, 2.0)),
]


def _fill_export_for(scene_name: str, eye):
    def _run(params: dict):
        return _quad_fill_export(params, scene_name, eye, (0.0, 0.0, 0.0))
    return _run


for _name, _scene_name, _eye in _FILL_CAMERAS:
    CASES[_name] = Case(
        name=_name,
        top="tb_quad_fill",
        sources=list(_FILL_SOURCES),
        export=_fill_export_for(_scene_name, _eye),
        default_n=0,
    )

# (用例名, 场景, 相机眼点)，看向原点，800x600，g_q4 = 64。
_CAMERAS = [
    ("quad_raster_teapot", "teapot", (0.0, 2.2, 4.0)),
    ("quad_raster_torus", "torus", (0.0, 2.2, 4.0)),
    ("quad_raster_teapot_close", "teapot", (0.0, 1.2, 2.0)),
]


def _export_for(scene_name: str, eye):
    def _run(params: dict):
        return _quad_raster_export(params, scene_name, eye, (0.0, 0.0, 0.0))
    return _run


for _name, _scene_name, _eye in _CAMERAS:
    CASES[_name] = Case(
        name=_name,
        top="tb_quad_raster",
        sources=list(_SOURCES),
        export=_export_for(_scene_name, _eye),
        default_n=0,
    )
