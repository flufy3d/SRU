#!/usr/bin/env python
"""控制点前端（视图变换、B 样条 -> Bézier 基变换）的 RTL 仿真用例。

两个用例都整批走金模型算期望值（导出脚本不自己算期望值）：

- `view_xform`：世界空间控制点乘视图矩阵，`sru.core.golden.view_transform`。
- `bs2bz`：视图空间控制点做基变换，`sru.core.patch.bspline_to_bezier_int`。

场景与相机取法与 `tools.rtl.cases` 的 `fd_dicer` 用例相同。
"""

from __future__ import annotations

import numpy as np

from tools.rtl.cases import CASES, Case, Stream
from tools.rtl.vec import Field

# --------------------------------------------------------------------------- 公共

# fd_dicer / project / k_select 用例共用的一组场景数据。
_VIEW_XFORM_ROT_BITS = 16    # RTL 的旋转部分只用低 16 位有符号
_VIEW_XFORM_TR_BITS = 32     # 平移部分用全部 32 位

VIEW_XFORM_VIEW_FIELDS = [Field(f"m_{i}_{j}", 32, True)
                          for i in range(3) for j in range(4)]
VIEW_XFORM_IN_FIELDS = [
    Field("tag", 32, False),
    Field("cx", 20, True),
    Field("cy", 20, True),
    Field("cz", 20, True),
]
VIEW_XFORM_OUT_FIELDS = [
    Field("tag", 32, False),
    Field("vx", 32, True),
    Field("vy", 32, True),
    Field("vz", 32, True),
]

BS2BZ_IN_FIELDS = [
    Field("tag", 32, False),
    Field("bspline", 1, False),
] + [Field(f"p_{a}_{b}_{c}", 32, True)
     for a in range(4) for b in range(4) for c in range(3)]

BS2BZ_OUT_FIELDS = [
    Field("tag", 32, False),
] + [Field(f"q_{a}_{b}_{c}", 48, True)
     for a in range(4) for b in range(4) for c in range(3)]


def _scene_data():
    """圆环与茶壶的整数场景数据。

    返回 (cam_q, view, scenes)。scenes 每项是 dict：
    name / ctrl_q（世界空间）/ index / basis / ctrl_view（视图空间）。
    相机与 `tools.rtl.cases._fd_dicer_pieces` 相同：800x600，look_at((0,2.2,4))，
    rate = 1.0。
    """
    from sru.core import golden, quantize
    from sru.scene.raster import Camera, look_at
    from sru.scene.scenes import teapot, torus

    cam = Camera(width=800, height=600,
                 view=look_at((0.0, 2.2, 4.0), (0, 0, 0)))
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    view = np.asarray(cam_q.view, dtype=np.int64)

    scenes = []
    for name, scene in (("torus", torus()), ("teapot", teapot())):
        ctrl_q, index, basis = quantize.quantize_scene(scene)
        ctrl_view = golden.view_transform(ctrl_q, view)
        scenes.append({
            "name": name,
            "ctrl_q": np.ascontiguousarray(ctrl_q, dtype=np.int64),
            "index": np.asarray(index),
            "basis": basis,
            "ctrl_view": np.ascontiguousarray(ctrl_view, dtype=np.int64),
        })
    return cam_q, view, scenes


def _half_even_points(view: np.ndarray, count: int = 24) -> np.ndarray:
    """构造使某一行 acc 的低 12 位恰为 2048 的控制点，奇数、偶数的 q 各一半。

    每行对系数非零的分量解同余（在 [-2048, 2048) 上向量化枚举），另外两个分量
    只在 [-4, 4] 上枚举。返回 (K, 3) 的 20 位有符号整数，按奇/偶交替排列。
    数量不足时如实返回找到的部分；两个奇偶性都必须有。
    """
    rows = np.asarray(view, dtype=np.int64)[:3, :3]
    need = max(1, int(count) // 2)
    odd: list = []
    even: list = []
    seen: set = set()
    xs = np.arange(-2048, 2048, dtype=np.int64)

    for i in range(3):
        v = [int(x) for x in rows[i]]
        for p in range(3):
            if v[p] == 0:
                continue
            others = [k for k in range(3) if k != p]
            prod = (xs * v[p]) & 0xFFF
            for a in range(-4, 5):
                for b in range(-4, 5):
                    co = [0, 0, 0]
                    co[others[0]] = a
                    co[others[1]] = b
                    base = co[0] * v[0] + co[1] * v[1] + co[2] * v[2]
                    resid = (2048 - base) & 0xFFF
                    hits = np.flatnonzero(prod == resid)
                    for h in hits[:1]:
                        c = list(co)
                        c[p] = int(xs[int(h)])
                        key = tuple(c)
                        if key in seen:
                            continue
                        seen.add(key)
                        acc = c[0] * v[0] + c[1] * v[1] + c[2] * v[2]
                        if (acc >> 12) & 1:
                            if len(odd) < need:
                                odd.append(key)
                        else:
                            if len(even) < need:
                                even.append(key)
                if len(odd) >= need and len(even) >= need:
                    break
            if len(odd) >= need and len(even) >= need:
                break
        if len(odd) >= need and len(even) >= need:
            break

    out: list = []
    for a, b in zip(odd, even):
        out.append(a)
        out.append(b)
    out += odd[len(even):] + even[len(odd):]
    return np.array(out, dtype=np.int64).reshape(-1, 3)


def _half_even_rows(c: np.ndarray, view: np.ndarray) -> np.ndarray:
    """每个控制点是否有某一行 acc 的低 12 位恰为 2048（纯 Python/numpy 整数）。"""
    c = np.asarray(c, dtype=np.int64)
    v = np.asarray(view, dtype=np.int64)[:3, :3]
    hit = np.zeros(c.shape[0], dtype=bool)
    for i in range(3):
        acc = c[:, 0] * v[i, 0] + c[:, 1] * v[i, 1] + c[:, 2] * v[i, 2]
        q = acc >> 12
        r = acc - (q << 12)
        hit |= (r == 2048)
    return hit


# --------------------------------------------------------------------------- view_xform

VIEW_XFORM_SOURCE_IN = ("tools.rtl.cases_ctrl.view_xform（圆环 + 茶壶世界控制点、"
                        "半到偶用例点、随机点）")
VIEW_XFORM_SOURCE_OUT = "sru.core.golden.view_transform"


def _view_xform_export(params: dict) -> tuple[list[Stream], list[Stream]]:
    """视图变换向量：一条输入 = 一个世界空间控制点，一条期望输出 = 视图空间控制点。"""
    from sru.core import golden

    n = int(params["n"])
    seed = int(params["seed"])
    if n < 0:
        raise ValueError(f"n 不能为负：{n}")
    rng = np.random.default_rng(seed)

    cam_q, view, scenes = _scene_data()

    # 导出的矩阵必须落在 RTL 的位宽内：旋转低 16 位有符号，平移全部 32 位。
    rot = view[:3, :3]
    tr = view[:3, 3]
    rot_lo, rot_hi = -(1 << (_VIEW_XFORM_ROT_BITS - 1)), (1 << (_VIEW_XFORM_ROT_BITS - 1)) - 1
    tr_lo, tr_hi = -(1 << (_VIEW_XFORM_TR_BITS - 1)), (1 << (_VIEW_XFORM_TR_BITS - 1)) - 1
    if rot.min() < rot_lo or rot.max() > rot_hi:
        raise ValueError(f"视图矩阵旋转部分超出 {_VIEW_XFORM_ROT_BITS} 位有符号范围")
    if tr.min() < tr_lo or tr.max() > tr_hi:
        raise ValueError(f"视图矩阵平移部分超出 {_VIEW_XFORM_TR_BITS} 位有符号范围")

    scene_ctrl = np.concatenate([s["ctrl_q"] for s in scenes], axis=0)
    half = _half_even_points(view)
    if half.shape[0] < 20:
        raise ValueError(f"只找到 {half.shape[0]} 个半到偶用例点（需要至少 20 个）")
    par = set()
    for i in range(3):
        acc = half[:, 0] * view[i, 0] + half[:, 1] * view[i, 1] + half[:, 2] * view[i, 2]
        q = acc >> 12
        r = acc - (q << 12)
        for val in q[r == 2048]:
            par.add(int(val) & 1)
    if par != {0, 1}:
        raise ValueError(f"半到偶用例点的 q 奇偶性不全：{sorted(par)}")

    # 先按 n 条铺场景点加随机点，再把半到偶用例点追加在后面（n 很小时半到偶点也保留）。
    if n >= scene_ctrl.shape[0]:
        n_rand = n - scene_ctrl.shape[0]
        rnd = rng.integers(-(1 << 19) + 1, 1 << 19, (n_rand, 3), dtype=np.int64)
        c = np.concatenate([scene_ctrl, rnd, half], axis=0)
    else:
        n_rand = 0
        c = np.concatenate([scene_ctrl[:n], half], axis=0)

    if c.min() < -(1 << 19) or c.max() > (1 << 19) - 1:
        raise ValueError("控制点超出 20 位有符号范围")

    expected = golden.view_transform(c, view)
    if expected.min() < -(1 << 31) or expected.max() > (1 << 31) - 1:
        raise ValueError("视图空间控制点超出 32 位有符号范围")

    print(f"view_xform 向量：{c.shape[0]} 条（场景 + 随机 {n}、半到偶 "
          f"{half.shape[0]}；场景点 {min(n, scene_ctrl.shape[0])}、随机 {n_rand}，"
          f"seed={seed}）", flush=True)

    view_cols = {f"m_{i}_{j}": np.array([view[i, j]], dtype=np.int64)
                 for i in range(3) for j in range(4)}
    tag = np.arange(c.shape[0], dtype=np.int64)
    in_cols = {
        "tag": tag,
        "cx": c[:, 0],
        "cy": c[:, 1],
        "cz": c[:, 2],
    }
    out_cols = {
        "tag": tag.copy(),
        "vx": expected[:, 0],
        "vy": expected[:, 1],
        "vz": expected[:, 2],
    }

    view_stream = Stream(arg="view", fields=list(VIEW_XFORM_VIEW_FIELDS),
                         columns=view_cols, source=VIEW_XFORM_SOURCE_IN)
    in_stream = Stream(arg="in", fields=list(VIEW_XFORM_IN_FIELDS),
                       columns=in_cols, source=VIEW_XFORM_SOURCE_IN)
    out_stream = Stream(arg="out", fields=list(VIEW_XFORM_OUT_FIELDS),
                        columns=out_cols, source=VIEW_XFORM_SOURCE_OUT,
                        mode="ordered")
    return [view_stream, in_stream], [out_stream]


CASES["view_xform"] = Case(
    name="view_xform",
    top="tb_view_xform",
    sources=[
        "rtl/tb/common/tb_clkrst.sv",
        "rtl/tb/common/vec_source.sv",
        "rtl/tb/common/vec_sink.sv",
        "rtl/src/dice/sru_view_xform.sv",
        "rtl/tb/dice/tb_view_xform.sv",
    ],
    export=_view_xform_export,
    default_n=50000,
)


# --------------------------------------------------------------------------- bs2bz

BS2BZ_SOURCE_IN = ("tools.rtl.cases_ctrl.bs2bz（圆环 B 样条片、茶壶 Bézier 片、"
                   "随机控制点）")
BS2BZ_SOURCE_OUT = "sru.core.patch.bspline_to_bezier_int"


def _bs2bz_export(params: dict) -> tuple[list[Stream], list[Stream]]:
    """基变换向量：一条输入 = 一片 4x4x3 控制点，一条期望输出 = 变换后的控制点。

    B 样条片走 `patch.bspline_to_bezier_int(P * 36)`；Bézier 片原样输出。
    """
    from sru.core import golden, patch

    n = int(params["n"])
    seed = int(params["seed"])
    if n < 0:
        raise ValueError(f"n 不能为负：{n}")
    rng = np.random.default_rng(seed)

    _, _, scenes = _scene_data()

    blocks = []
    flags = []
    for s in scenes:
        P = np.ascontiguousarray(s["ctrl_view"][s["index"]], dtype=np.int64)
        blocks.append(P)
        is_bs = 1 if s["basis"] == "bspline" else 0
        flags.append(np.full(P.shape[0], is_bs, dtype=np.int64))

    rand_p = rng.integers(-(1 << 30), 1 << 30, (2000, 4, 4, 3), dtype=np.int64)
    rand_bs = rng.integers(0, 2, 2000, dtype=np.int64)
    blocks.append(rand_p)
    flags.append(rand_bs)

    P = np.concatenate(blocks, axis=0)
    bs = np.concatenate(flags, axis=0)
    if 0 < n < P.shape[0]:
        P = P[:n]
        bs = bs[:n]

    expected = np.ascontiguousarray(P, dtype=np.int64).copy()
    sel = bs == 1
    if bool(sel.any()):
        expected[sel] = patch.bspline_to_bezier_int(P[sel] * golden.BSPLINE_SCALE)
    if expected.min() < -(1 << 47) or expected.max() > (1 << 47) - 1:
        raise ValueError("基变换结果超出 48 位有符号范围")

    max_abs = int(max(abs(int(expected.min())), abs(int(expected.max()))))
    print(f"bs2bz 向量：{P.shape[0]} 条（B 样条 {int(sel.sum())}、"
          f"Bézier {int((~sel).sum())}，seed={seed}）；输出最大绝对值 {max_abs}"
          f"（{max_abs.bit_length() + 1} 位含符号）", flush=True)

    tag = np.arange(P.shape[0], dtype=np.int64)
    in_cols = {"tag": tag, "bspline": bs}
    for a in range(4):
        for b in range(4):
            for c in range(3):
                in_cols[f"p_{a}_{b}_{c}"] = P[:, a, b, c]

    out_cols = {"tag": tag.copy()}
    for a in range(4):
        for b in range(4):
            for c in range(3):
                out_cols[f"q_{a}_{b}_{c}"] = expected[:, a, b, c]

    in_stream = Stream(arg="in", fields=list(BS2BZ_IN_FIELDS),
                       columns=in_cols, source=BS2BZ_SOURCE_IN)
    out_stream = Stream(arg="out", fields=list(BS2BZ_OUT_FIELDS),
                        columns=out_cols, source=BS2BZ_SOURCE_OUT,
                        mode="ordered")
    return [in_stream], [out_stream]


CASES["bs2bz"] = Case(
    name="bs2bz",
    top="tb_bs2bz",
    sources=[
        "rtl/tb/common/tb_clkrst.sv",
        "rtl/tb/common/vec_sink.sv",
        "rtl/tb/common/vec_source.sv",
        "rtl/src/dice/sru_bs2bz.sv",
        "rtl/tb/dice/tb_bs2bz.sv",
    ],
    export=_bs2bz_export,
    default_n=0,
)
