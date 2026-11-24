#!/usr/bin/env python
"""RTL 仿真用例登记表。

一个用例 = 测试平台顶层 + 要编译的源文件 + 一个导出函数。导出函数拿到
`{"n": 条数, "seed": 种子}`，返回 (输入流列表, 期望输出流列表)。流的数据用
`tools.rtl.vec.Field` 描述字段，列是 numpy 数组；`mode` / `key` 只对期望输出有意义
（`ordered` 逐条比，`sorted` 先按 `key` 排序再比）。
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from tools.rtl.vec import Field  # noqa: E402

__all__ = ["Stream", "Case", "CASES"]


@dataclass
class Stream:
    arg: str                 # plusarg 名，也是文件名前缀，如 "in"、"out"
    fields: list             # tools.rtl.vec.Field 列表
    columns: dict            # {字段名: 数组}
    source: str              # 这份数据来自哪个函数（写进 JSON 头）
    mode: str = "ordered"    # 只对期望输出有意义："ordered" 或 "sorted"
    key: list | None = None  # sorted 模式的排序键


@dataclass
class Case:
    name: str
    top: str                 # 测试平台顶层模块名
    sources: list[str]       # 要编译的 .sv，相对仓库根目录，按编译顺序
    export: Callable[[dict], tuple[list[Stream], list[Stream]]]
    default_n: int = 2000
    plusargs: list[str] = field(default_factory=list)   # 额外传给 vsim 的 plusarg


# --------------------------------------------------------------------------- stream_reg

STREAM_REG_FIELDS = [
    Field("a", 48, True),
    Field("b", 17, False),
    Field("c", 60, True),
    Field("d", 1, False),
]

STREAM_REG_SOURCE = "tools.rtl.cases.stream_reg（随机数据，直通：期望 = 输入）"


def _stream_reg_export(params: dict) -> tuple[list[Stream], list[Stream]]:
    """直通用例：全范围随机数据，前 4 条钉住各符号字段的最小/最大值。"""
    n = int(params["n"])
    seed = int(params["seed"])
    if n < 0:
        raise ValueError(f"n 不能为负：{n}")
    rng = np.random.default_rng(seed)

    a = rng.integers(-(1 << 47), 1 << 47, n, dtype=np.int64)
    b = rng.integers(0, 1 << 17, n, dtype=np.int64)
    c = rng.integers(-(1 << 59), 1 << 59, n, dtype=np.int64)
    d = rng.integers(0, 2, n, dtype=np.int64)

    if n >= 1:
        a[0] = -(1 << 47)
        b[0] = 0
    if n >= 2:
        a[1] = (1 << 47) - 1
        b[1] = (1 << 17) - 1
    if n >= 3:
        c[2] = -(1 << 59)
        d[2] = 0
    if n >= 4:
        c[3] = (1 << 59) - 1
        d[3] = 1

    cols = {"a": a, "b": b, "c": c, "d": d}
    stream_in = Stream(arg="in", fields=list(STREAM_REG_FIELDS),
                       columns=cols, source=STREAM_REG_SOURCE)
    stream_out = Stream(arg="out", fields=list(STREAM_REG_FIELDS),
                        columns={k: v.copy() for k, v in cols.items()},
                        source=STREAM_REG_SOURCE, mode="ordered")
    return [stream_in], [stream_out]


# --------------------------------------------------------------------------- fd_dicer

_FD_DICER_REG_BITS = 48
_FD_DICER_TAN_BITS = 52

FD_DICER_IN_FIELDS = [
    Field("tag", 32, False),
    Field("ku", 3, False),
    Field("kv", 3, False),
] + [Field(f"d_{i}_{j}_{c}", _FD_DICER_REG_BITS, True)
     for i in range(4) for j in range(4) for c in range(3)]

FD_DICER_OUT_FIELDS = [
    Field("tag", 32, False),
    Field("iu", 5, False),
    Field("iv", 5, False),
    Field("last", 1, False),
] + [Field(name, _FD_DICER_REG_BITS, True) for name in ("px", "py", "pz")] + [
    Field(name, _FD_DICER_TAN_BITS, True) for name in
    ("dux", "duy", "duz", "dvx", "dvy", "dvz")
]

FD_DICER_SOURCE_IN = "sru.core.patch.fd_init_state"
FD_DICER_SOURCE_OUT = "sru.core.patch.dice_with_tangents"


def _fd_dicer_pieces():
    """两个场景的全部子片：局部原点、相对控制点、每片的 (ku, kv)。

    返回 (rel (P,4,4,3) int64, ks 列表，元素是 (ku,kv) 或 None（位宽不够、跳过）)。
    """
    from sru.core import golden, patch, quantize
    from sru.scene.raster import Camera, look_at
    from sru.scene.scenes import teapot, torus

    cam = Camera(width=800, height=600,
                 view=look_at((0.0, 2.2, 4.0), (0, 0, 0)))
    blocks = []
    for scene in (teapot(), torus()):
        ctrl_q, index, basis = quantize.quantize_scene(scene)
        cam_q = quantize.quantize_camera(cam, rate=1.0)
        ctrl_view = golden.view_transform(ctrl_q, np.asarray(cam_q.view))
        if basis == "bspline":
            blocks.append(patch.bspline_to_bezier_int(ctrl_view[index] * golden.BSPLINE_SCALE))
        else:
            blocks.append(np.ascontiguousarray(ctrl_view[index], dtype=np.int64))
    pc = np.concatenate(blocks, axis=0)
    count = pc.shape[0]
    flat = pc.reshape(count, -1, 3)
    origin = (flat.min(axis=1) + flat.max(axis=1)) // 2
    rel = pc - origin[:, None, None, :]
    max_abs = np.abs(rel).reshape(count, -1).max(axis=1)

    ks: list = []
    for pos in range(count):
        combo = pos % 16
        ku, kv = 1 + combo % 4, 1 + combo // 4
        bits = int(max_abs[pos])
        while patch.required_bits(bits, ku, kv, "bezier") > _FD_DICER_REG_BITS and (ku > 1 or kv > 1):
            if ku >= kv:
                ku -= 1
            else:
                kv -= 1
        if patch.required_bits(bits, ku, kv, "bezier") > _FD_DICER_REG_BITS:
            ks.append(None)
        else:
            ks.append((ku, kv))
    return rel, ks


def _fd_dicer_plan(n_max: int, label: str) -> dict:
    """选出要跑的子片，用金模型算出每片的控制点、差分初值和切分结果。

    返回 dict，所有数组都按片号（tag）顺序排好：
      tags/ku/kv (count,)、ctrl (count,4,4,3) 相对控制点、d (count,4,4,3) 差分初值、
      tag_out/iu/iv/last、pos/du/dv (total,3) 逐点位置与两个切向量。
    输出顺序按片、再按 (iv, iu) 展开，与 sru_fd_dicer 的输出顺序一致。
    """
    from sru.core import patch

    rel, ks = _fd_dicer_pieces()
    total = rel.shape[0]
    sel = list(range(total)) if n_max <= 0 else list(range(min(n_max, total)))
    pieces = [(pos, ks[pos]) for pos in sel if ks[pos] is not None]
    skipped = len(sel) - len(pieces)
    print(f"{label} 向量：片数 {len(pieces)}，跳过（位宽 > {_FD_DICER_REG_BITS}）{skipped}"
          f"（候选 {len(sel)}，场景共 {total} 片）", flush=True)
    if not pieces:
        raise ValueError(
            f"没有可切分的片：候选 {len(sel)} 片的切分寄存器都超过 {_FD_DICER_REG_BITS} 位")

    # 按 (ku, kv) 分组整批调用金模型函数，再按片号顺序排回去。
    groups: dict = {}
    for slot, (pos, ks_pos) in enumerate(pieces):
        groups.setdefault(ks_pos, []).append(slot)

    count = len(pieces)
    tags = np.array([pieces[slot][0] for slot in range(count)], dtype=np.int64)
    ku_col = np.array([pieces[slot][1][0] for slot in range(count)], dtype=np.int64)
    kv_col = np.array([pieces[slot][1][1] for slot in range(count)], dtype=np.int64)
    ctrl_all = rel[tags]

    d_all = np.zeros((count, 4, 4, 3), dtype=np.int64)
    pos_parts: list = [None] * count
    du_parts: list = [None] * count
    dv_parts: list = [None] * count
    for (ku, kv), slots in groups.items():
        idxs = [pieces[slot][0] for slot in slots]
        ctrl = rel[idxs]
        d_all[slots] = patch.fd_init_state(ctrl, ku, kv, basis="bezier")
        pos, du, dv = patch.dice_with_tangents(ctrl, ku, kv, basis="bezier")
        for m, slot in enumerate(slots):
            pos_parts[slot] = np.asarray(pos[m]).reshape(-1, 3)
            du_parts[slot] = np.asarray(du[m]).reshape(-1, 3)
            dv_parts[slot] = np.asarray(dv[m]).reshape(-1, 3)

    pos_all = np.concatenate(pos_parts, axis=0)
    du_all = np.concatenate(du_parts, axis=0)
    dv_all = np.concatenate(dv_parts, axis=0)

    iu_parts, iv_parts, last_parts = [], [], []
    spp = []
    for slot in range(count):
        ku, kv = pieces[slot][1]
        nu, nv = 1 << ku, 1 << kv
        spp.append((nv + 1) * (nu + 1))
        iu_parts.append(np.tile(np.arange(nu + 1, dtype=np.int64), nv + 1))
        iv_parts.append(np.repeat(np.arange(nv + 1, dtype=np.int64), nu + 1))
        last = np.zeros((nv + 1) * (nu + 1), dtype=np.int64)
        last[-1] = 1
        last_parts.append(last)

    return {
        "tags": tags,
        "ku": ku_col,
        "kv": kv_col,
        "ctrl": ctrl_all,
        "d": d_all,
        "tag_out": np.repeat(tags, np.array(spp, dtype=np.int64)),
        "iu": np.concatenate(iu_parts),
        "iv": np.concatenate(iv_parts),
        "last": np.concatenate(last_parts),
        "pos": pos_all,
        "du": du_all,
        "dv": dv_all,
    }


def _fd_dicer_export(params: dict) -> tuple[list[Stream], list[Stream]]:
    """切分器向量：每片一条输入（差分初值），每个采样点一条期望输出（位置 + 两个切向量）。

    输入输出都必须走金模型函数，期望值不在导出脚本里重算。
    """
    plan = _fd_dicer_plan(int(params["n"]), "fd_dicer")

    in_cols = {"tag": plan["tags"], "ku": plan["ku"], "kv": plan["kv"]}
    for i in range(4):
        for j in range(4):
            for c in range(3):
                in_cols[f"d_{i}_{j}_{c}"] = plan["d"][:, i, j, c]

    pos_all, du_all, dv_all = plan["pos"], plan["du"], plan["dv"]
    out_cols = {
        "tag": plan["tag_out"],
        "iu": plan["iu"],
        "iv": plan["iv"],
        "last": plan["last"],
        "px": pos_all[:, 0], "py": pos_all[:, 1], "pz": pos_all[:, 2],
        "dux": du_all[:, 0], "duy": du_all[:, 1], "duz": du_all[:, 2],
        "dvx": dv_all[:, 0], "dvy": dv_all[:, 1], "dvz": dv_all[:, 2],
    }

    stream_in = Stream(arg="in", fields=list(FD_DICER_IN_FIELDS),
                       columns=in_cols, source=FD_DICER_SOURCE_IN)
    stream_out = Stream(arg="out", fields=list(FD_DICER_OUT_FIELDS),
                        columns=out_cols, source=FD_DICER_SOURCE_OUT, mode="ordered")
    return [stream_in], [stream_out]


# --------------------------------------------------------------------------- patch_setup / dicer_chain

PATCH_SETUP_IN_FIELDS = [
    Field("tag", 32, False),
    Field("ku", 3, False),
    Field("kv", 3, False),
] + [Field(f"p_{a}_{b}_{c}", _FD_DICER_REG_BITS, True)
     for a in range(4) for b in range(4) for c in range(3)]

PATCH_SETUP_SOURCE_IN = "sru.core.fill.prepare（局部原点）"
PATCH_SETUP_SOURCE_OUT = FD_DICER_SOURCE_IN


def _patch_setup_export(params: dict) -> tuple[list[Stream], list[Stream]]:
    """面片设置向量：每片一条（控制点 + ku/kv）输入，每片一条差分初值期望输出。

    期望输出就是 `fd_dicer` 用例的输入流（同字段、同内容），由金模型
    `patch.fd_init_state(..., basis="bezier")` 给出。
    """
    plan = _fd_dicer_plan(int(params["n"]), "patch_setup")

    in_cols = {"tag": plan["tags"], "ku": plan["ku"], "kv": plan["kv"]}
    for a in range(4):
        for b in range(4):
            for c in range(3):
                in_cols[f"p_{a}_{b}_{c}"] = plan["ctrl"][:, a, b, c]

    out_cols = {"tag": plan["tags"], "ku": plan["ku"], "kv": plan["kv"]}
    for i in range(4):
        for j in range(4):
            for c in range(3):
                out_cols[f"d_{i}_{j}_{c}"] = plan["d"][:, i, j, c]

    stream_in = Stream(arg="in", fields=list(PATCH_SETUP_IN_FIELDS),
                       columns=in_cols, source=PATCH_SETUP_SOURCE_IN)
    stream_out = Stream(arg="out", fields=list(FD_DICER_IN_FIELDS),
                        columns=out_cols, source=PATCH_SETUP_SOURCE_OUT, mode="ordered")
    return [stream_in], [stream_out]


def _dicer_chain_export(params: dict) -> tuple[list[Stream], list[Stream]]:
    """面片设置 + 切分器串联向量：输入同 `patch_setup`，期望输出同 `fd_dicer`。"""
    plan = _fd_dicer_plan(int(params["n"]), "dicer_chain")

    in_cols = {"tag": plan["tags"], "ku": plan["ku"], "kv": plan["kv"]}
    for a in range(4):
        for b in range(4):
            for c in range(3):
                in_cols[f"p_{a}_{b}_{c}"] = plan["ctrl"][:, a, b, c]

    pos_all, du_all, dv_all = plan["pos"], plan["du"], plan["dv"]
    out_cols = {
        "tag": plan["tag_out"],
        "iu": plan["iu"],
        "iv": plan["iv"],
        "last": plan["last"],
        "px": pos_all[:, 0], "py": pos_all[:, 1], "pz": pos_all[:, 2],
        "dux": du_all[:, 0], "duy": du_all[:, 1], "duz": du_all[:, 2],
        "dvx": dv_all[:, 0], "dvy": dv_all[:, 1], "dvz": dv_all[:, 2],
    }

    stream_in = Stream(arg="in", fields=list(PATCH_SETUP_IN_FIELDS),
                       columns=in_cols, source=PATCH_SETUP_SOURCE_IN)
    stream_out = Stream(arg="out", fields=list(FD_DICER_OUT_FIELDS),
                        columns=out_cols, source=FD_DICER_SOURCE_OUT, mode="ordered")
    return [stream_in], [stream_out]


CASES: dict[str, Case] = {
    "stream_reg": Case(
        name="stream_reg",
        top="tb_stream_reg",
        sources=[
            "rtl/tb/common/tb_clkrst.sv",
            "rtl/tb/common/vec_source.sv",
            "rtl/tb/common/vec_sink.sv",
            "rtl/src/common/sru_stream_reg.sv",
            "rtl/tb/common/tb_stream_reg.sv",
        ],
        export=_stream_reg_export,
        default_n=2000,
    ),
    "fd_dicer": Case(
        name="fd_dicer",
        top="tb_fd_dicer",
        sources=[
            "rtl/src/common/sru_pkg.sv",
            "rtl/tb/common/tb_clkrst.sv",
            "rtl/tb/common/vec_source.sv",
            "rtl/tb/common/vec_sink.sv",
            "rtl/src/dice/sru_fd_dicer.sv",
            "rtl/tb/dice/tb_fd_dicer.sv",
        ],
        export=_fd_dicer_export,
        default_n=0,
    ),
    "patch_setup": Case(
        name="patch_setup",
        top="tb_patch_setup",
        sources=[
            "rtl/src/common/sru_pkg.sv",
            "rtl/tb/common/tb_clkrst.sv",
            "rtl/tb/common/vec_source.sv",
            "rtl/tb/common/vec_sink.sv",
            "rtl/src/dice/sru_patch_setup.sv",
            "rtl/tb/dice/tb_patch_setup.sv",
        ],
        export=_patch_setup_export,
        default_n=0,
    ),
    "dicer_chain": Case(
        name="dicer_chain",
        top="tb_dicer_chain",
        sources=[
            "rtl/src/common/sru_pkg.sv",
            "rtl/tb/common/tb_clkrst.sv",
            "rtl/tb/common/vec_source.sv",
            "rtl/tb/common/vec_sink.sv",
            "rtl/src/dice/sru_patch_setup.sv",
            "rtl/src/dice/sru_fd_dicer.sv",
            "rtl/tb/dice/tb_dicer_chain.sv",
        ],
        export=_dicer_chain_export,
        default_n=0,
    ),
}


# --------------------------------------------------------------------------- recip

RECIP_LUT_FIELDS = [
    Field("addr", 8, False),
    Field("data", 10, False),
]

RECIP_IN_FIELDS = [
    Field("tag", 32, False),
    Field("d", 28, False),
]

RECIP_OUT_FIELDS = [
    Field("tag", 32, False),
    Field("r", 25, False),
    Field("s", 6, False),
]

RECIP_LUT_SOURCE = "sru.core.golden.RECIP_LUT"
RECIP_IN_SOURCE = "tools.rtl.cases.recip（固定边界值 + 随机 d）"
RECIP_OUT_SOURCE = "sru.core.golden.reciprocal"


def _recip_boundary() -> np.ndarray:
    """固定的边界输入：0、1..3、2^28-1、每个位长的 2^k-1/2^k/2^k+1，以及每个查找表区间的两端。"""
    from sru.core import golden

    vals = [0, 1, 2, 3, (1 << golden.RECIP_INPUT_MAX_BITS) - 1]
    for k in range(1, golden.RECIP_INPUT_MAX_BITS):
        vals += [(1 << k) - 1, 1 << k, (1 << k) + 1]
    span = 1 << (golden.RECIP_MANTISSA_BITS - golden.RECIP_LUT_INDEX_BITS - 1)   # 2^15
    base = 1 << (golden.RECIP_MANTISSA_BITS - 1)                                # 2^23
    for i in range(1 << golden.RECIP_LUT_INDEX_BITS):
        vals += [base + i * span, base + i * span + span - 1]
    return np.array(vals, dtype=np.int64)


def _recip_export(params: dict) -> tuple[list[Stream], list[Stream]]:
    """倒数单元向量：lut 流是 256 项查找表，in 流是边界值加随机 d，期望输出整批走金模型。"""
    from sru.core import golden

    n = int(params["n"])
    seed = int(params["seed"])
    if n < 0:
        raise ValueError(f"n 不能为负：{n}")
    rng = np.random.default_rng(seed)

    fixed = _recip_boundary()
    if n <= fixed.size:
        d = fixed[:n].copy()
    else:
        extra = n - fixed.size
        half = extra // 2
        # 一半：位长在 [1, 28] 上均匀，位长内均匀（取 28 位随机数的低位当尾数）。
        bl = rng.integers(1, golden.RECIP_INPUT_MAX_BITS + 1, half, dtype=np.int64)
        top = np.int64(1) << (bl - 1)
        raw = rng.integers(0, 1 << golden.RECIP_INPUT_MAX_BITS, half, dtype=np.int64)
        v_in_bl = top | (raw & (top - 1))
        # 另一半：[1, 2^28) 上均匀。
        v_flat = rng.integers(1, 1 << golden.RECIP_INPUT_MAX_BITS, extra - half,
                              dtype=np.int64)
        d = np.concatenate([fixed, v_in_bl, v_flat])
        if d.size != n:
            raise ValueError(f"向量条数 {d.size} 与 n = {n} 不符")

    tag = np.arange(d.size, dtype=np.int64)
    r, s = golden.reciprocal(d)
    print(f"recip 向量：{d.size} 条（固定边界 {min(fixed.size, n)} 条，seed={seed}）", flush=True)

    lut_stream = Stream(
        arg="lut",
        fields=list(RECIP_LUT_FIELDS),
        columns={
            "addr": np.arange(1 << golden.RECIP_LUT_INDEX_BITS, dtype=np.int64),
            "data": np.asarray(golden.RECIP_LUT, dtype=np.int64),
        },
        source=RECIP_LUT_SOURCE,
    )
    in_stream = Stream(
        arg="in",
        fields=list(RECIP_IN_FIELDS),
        columns={"tag": tag, "d": d},
        source=RECIP_IN_SOURCE,
    )
    out_stream = Stream(
        arg="out",
        fields=list(RECIP_OUT_FIELDS),
        columns={"tag": tag.copy(), "r": np.asarray(r, dtype=np.int64),
                 "s": np.asarray(s, dtype=np.int64)},
        source=RECIP_OUT_SOURCE,
        mode="ordered",
    )
    return [lut_stream, in_stream], [out_stream]


CASES["recip"] = Case(
    name="recip",
    top="tb_recip",
    sources=[
        "rtl/tb/common/tb_clkrst.sv",
        "rtl/tb/common/vec_source.sv",
        "rtl/tb/common/vec_sink.sv",
        "rtl/src/common/sru_recip.sv",
        "rtl/tb/common/tb_recip.sv",
    ],
    export=_recip_export,
    default_n=200000,
)


# --------------------------------------------------------------------------- project

PROJECT_CAM_FIELDS = [
    Field("focal", 16, False),
    Field("near16", 32, False),
    Field("width", 12, False),
    Field("height", 12, False),
]

PROJECT_IN_FIELDS = [
    Field("tag", 32, False),
    Field("x", 64, True),
    Field("y", 64, True),
    Field("d", 64, True),
]

PROJECT_OUT_FIELDS = [
    Field("tag", 32, False),
    Field("px_sub", 64, True),
    Field("py_sub", 64, True),
    Field("valid", 1, False),
    Field("dvalid", 1, False),
]

PROJECT_CAM_SOURCE = "tools.rtl.cases.project（fd_dicer 用例的相机，rate = 1.0）"
PROJECT_IN_SOURCE = ("tools.rtl.cases.project（圆环 + 茶壶控制点、边界值、随机 x/y/d）")
PROJECT_OUT_SOURCE = "sru.core.golden.project"


def _project_scene_pc() -> tuple:
    """圆环与茶壶的绝对 Bézier 控制点（Q12）与各自的 scale。

    场景、相机、`ctrl_view`、`pc` 的取法与 `_fd_dicer_pieces` 相同；那个函数只返回
    相对局部原点的坐标，这里要绝对控制点，所以照同样步骤重算一遍。
    圆环是 B 样条，pc 已按 36 倍放大再除回来（scale = BSPLINE_SCALE）；茶壶是 Bézier（scale = 1）。
    """
    from sru.core import golden, patch, quantize
    from sru.scene.raster import Camera, look_at
    from sru.scene.scenes import teapot, torus

    cam = Camera(width=800, height=600,
                 view=look_at((0.0, 2.2, 4.0), (0, 0, 0)))
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    out = {}
    for name, scene in (("torus", torus()), ("teapot", teapot())):
        ctrl_q, index, basis = quantize.quantize_scene(scene)
        ctrl_view = golden.view_transform(ctrl_q, np.asarray(cam_q.view))
        if basis == "bspline":
            pc = patch.bspline_to_bezier_int(ctrl_view[index] * golden.BSPLINE_SCALE)
            scale = golden.BSPLINE_SCALE
        else:
            pc = np.ascontiguousarray(ctrl_view[index], dtype=np.int64)
            scale = 1
        out[name] = (pc, scale)
    return cam_q, out


def _project_xyzd(pc: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """控制点 → (x, y, d)：与 `golden._project_ctrl_points` 的取法一致，展平成一条流。"""
    xs = (pc[..., 0].reshape(-1) << 4).astype(np.int64)
    ys = (pc[..., 1].reshape(-1) << 4).astype(np.int64)
    ds = ((-pc[..., 2]).reshape(-1) << 4).astype(np.int64)
    return xs, ys, ds


def _project_boundary(near16: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """边界值：11 个 d × 9 个 x × 9 个 y 的全组合（d、x、y 依次展开）。"""
    from sru.core import golden

    dmax = 1 << golden.RECIP_INPUT_MAX_BITS
    ds = np.array([0, -1, 1, dmax - 1, dmax, dmax + 1,
                   near16 - 1, near16, near16 + 1,
                   -(1 << 40), 1 << 40], dtype=np.int64)
    mags = np.array([0, 1, -1, 1 << 20, -(1 << 20), 1 << 40, -(1 << 40),
                     1 << 62, -(1 << 62)], dtype=np.int64)
    d_b = np.repeat(ds, mags.size * mags.size)
    x_b = np.tile(np.repeat(mags, mags.size), ds.size)
    y_b = np.tile(mags, ds.size * mags.size)
    return x_b, y_b, d_b


def _project_export(params: dict) -> tuple[list[Stream], list[Stream]]:
    """投影单元向量：三路输入（lut / cam / in），期望输出整批走金模型 `golden.project`。

    in 流 = 圆环控制点（全部）+ 茶壶控制点（全部）+ 边界值全组合 + 随机。
    圆环与茶壶的 scale 不同，一次仿真只有一组相机参数，所以相机用圆环的 near（B 样条，36 倍）；
    茶壶的控制点按同一组 near 跑，数值上只是另一组输入。
    """
    from sru.core import golden

    n = int(params["n"])
    seed = int(params["seed"])
    if n < 0:
        raise ValueError(f"n 不能为负：{n}")
    rng = np.random.default_rng(seed)

    cam_q, scenes = _project_scene_pc()
    torus_pc, torus_scale = scenes["torus"]
    teapot_pc, _ = scenes["teapot"]

    width, height = int(cam_q.width), int(cam_q.height)
    focal = int(cam_q.focal)
    rate = int(cam_q.rate)
    near = int(cam_q.near) * int(torus_scale)      # 圆环的 scale 是 BSPLINE_SCALE
    near16 = near << 4
    if focal >= (1 << 16):
        raise ValueError(f"focal = {focal} 超出 16 位")
    if near16 >= (1 << 32):
        raise ValueError(f"near16 = {near16} 超出 32 位")

    # 1) 圆环控制点（全部）
    tx, ty, td = _project_xyzd(torus_pc)
    # 2) 茶壶控制点（全部），同一组 near
    ex, ey, ed = _project_xyzd(teapot_pc)
    # 3) 边界值全组合
    bx, by, bd = _project_boundary(near16)

    # 4) 随机：d 一半在 [near16 - 1000, 2^28 + 1000] 上按位长均匀，一半在 [1, 2^24] 均匀；
    #    x、y 一半取 d * U(-1, 1) 量级（U 用 Q16 整数表示），一半在 ±2^40 上均匀。
    dmax = 1 << golden.RECIP_INPUT_MAX_BITS
    half = n // 2
    lo_bl = max(1, near16 - 1000)
    hi_bl = dmax + 1000
    bl = rng.integers(int(lo_bl).bit_length(), int(hi_bl).bit_length() + 1, half,
                      dtype=np.int64)
    base = np.left_shift(np.int64(1), bl - 1)
    vlo = np.maximum(base, np.int64(lo_bl))
    vhi = np.minimum((base << 1) - 1, np.int64(hi_bl))
    d_bl = rng.integers(0, vhi - vlo + 1, half, dtype=np.int64) + vlo
    d_flat = rng.integers(1, (1 << 24) + 1, n - half, dtype=np.int64)
    rd = np.concatenate([d_bl, d_flat])

    ux = rng.integers(-(1 << 16), 1 << 16, half, dtype=np.int64)
    uy = rng.integers(-(1 << 16), 1 << 16, half, dtype=np.int64)
    rx = np.concatenate([(d_bl * ux) >> 16,
                         rng.integers(-(1 << 40), 1 << 40, n - half, dtype=np.int64)])
    ry = np.concatenate([(d_bl * uy) >> 16,
                         rng.integers(-(1 << 40), 1 << 40, n - half, dtype=np.int64)])

    x = np.concatenate([tx, ex, bx, rx]).astype(np.int64)
    y = np.concatenate([ty, ey, by, ry]).astype(np.int64)
    d = np.concatenate([td, ed, bd, rd]).astype(np.int64)
    if not (x.size == y.size == d.size):
        raise ValueError(f"x/y/d 条数不等：{x.size}/{y.size}/{d.size}")
    tag = np.arange(x.size, dtype=np.int64)

    # 期望：整批调用金模型。int64 溢出按 2^64 回绕，numpy 的溢出警告在这里屏蔽
    # （金模型不改）。
    cam = golden.CameraI(width=width, height=height, view=np.asarray(cam_q.view),
                         focal=focal, near=near, rate=rate)
    with np.errstate(over="ignore"):
        px_sub, py_sub, valid = golden.project(x, y, d, cam)
        # dvalid 照抄 golden._project_ctrl_points 里 depth_valid 那一行。
        dvalid = ((d > 0) & (d < (1 << golden.RECIP_INPUT_MAX_BITS))
                  & (d > (near << 4)))

    print(f"project 向量：{x.size} 条（圆环 {tx.size}、茶壶 {ex.size}、边界 {bx.size}、"
          f"随机 {n}，seed={seed}，focal={focal} near={near} near16={near16}）", flush=True)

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
        fields=list(PROJECT_CAM_FIELDS),
        columns={
            "focal": np.array([focal], dtype=np.int64),
            "near16": np.array([near16], dtype=np.int64),
            "width": np.array([width], dtype=np.int64),
            "height": np.array([height], dtype=np.int64),
        },
        source=PROJECT_CAM_SOURCE,
    )
    in_stream = Stream(
        arg="in",
        fields=list(PROJECT_IN_FIELDS),
        columns={"tag": tag, "x": x, "y": y, "d": d},
        source=PROJECT_IN_SOURCE,
    )
    out_stream = Stream(
        arg="out",
        fields=list(PROJECT_OUT_FIELDS),
        columns={"tag": tag.copy(), "px_sub": np.asarray(px_sub, dtype=np.int64),
                 "py_sub": np.asarray(py_sub, dtype=np.int64),
                 "valid": np.asarray(valid, dtype=np.int64),
                 "dvalid": np.asarray(dvalid, dtype=np.int64)},
        source=PROJECT_OUT_SOURCE,
        mode="ordered",
    )
    return [lut_stream, cam_stream, in_stream], [out_stream]


CASES["project"] = Case(
    name="project",
    top="tb_project",
    sources=[
        "rtl/tb/common/tb_clkrst.sv",
        "rtl/tb/common/vec_source.sv",
        "rtl/tb/common/vec_sink.sv",
        "rtl/src/common/sru_recip.sv",
        "rtl/src/dice/sru_project.sv",
        "rtl/tb/dice/tb_project.sv",
    ],
    export=_project_export,
    default_n=100000,
)


# --------------------------------------------------------------------------- bezier_split

# 拆分单元一次处理一片：控制点 4x4x3 个 48 位有符号整数，axis 选拆分方向。
BEZIER_SPLIT_IN_FIELDS = [
    Field("tag", 32, False),
    Field("axis", 1, False),
] + [Field(f"p_{a}_{b}_{c}", _FD_DICER_REG_BITS, True)
     for a in range(4) for b in range(4) for c in range(3)]

BEZIER_SPLIT_OUT_FIELDS = [
    Field("tag", 32, False),
] + [Field(f"l_{a}_{b}_{c}", _FD_DICER_REG_BITS, True)
     for a in range(4) for b in range(4) for c in range(3)] + [
    Field(f"r_{a}_{b}_{c}", _FD_DICER_REG_BITS, True)
    for a in range(4) for b in range(4) for c in range(3)]

BEZIER_SPLIT_SOURCE_IN = "tools.rtl.cases.bezier_split（真实子片 3 层拆分 + 舍入用例 + 随机控制点）"
BEZIER_SPLIT_SOURCE_OUT = "sru.core.patch.split_bezier_ctrl"

# 专门测舍入的固定控制点取值：半数正好落在 .5 上的最小组合。
_BEZIER_SPLIT_ROUND_VALS = (-3, -2, -1, 0, 1, 2, 3)


def _bezier_split_roots() -> np.ndarray:
    """茶壶与圆环每片的整数 Bézier 控制点 pc（没有减局部原点）。

    取法与 `_fd_dicer_pieces` 的前半段相同——那个函数只返回减了局部原点的 rel，
    这里要的是原始的 pc，所以按同样的调用重新取一遍。
    """
    from sru.core import golden, patch, quantize
    from sru.scene.raster import Camera, look_at
    from sru.scene.scenes import teapot, torus

    cam = Camera(width=800, height=600,
                 view=look_at((0.0, 2.2, 4.0), (0, 0, 0)))
    blocks = []
    for scene in (teapot(), torus()):
        ctrl_q, index, basis = quantize.quantize_scene(scene)
        cam_q = quantize.quantize_camera(cam, rate=1.0)
        ctrl_view = golden.view_transform(ctrl_q, np.asarray(cam_q.view))
        if basis == "bspline":
            blocks.append(patch.bspline_to_bezier_int(ctrl_view[index] * golden.BSPLINE_SCALE))
        else:
            blocks.append(np.ascontiguousarray(ctrl_view[index], dtype=np.int64))
    return np.concatenate(blocks, axis=0)


def _bezier_split_layers() -> tuple[np.ndarray, np.ndarray]:
    """从每个根片做 3 层拆分的输入记录：每片 7 条（第 1 层 1 条、第 2 层 2 条、第 3 层 4 条）。

    第 1 层每片沿 u 拆；第 2 层把上一层的 left / right 各沿 v 拆；第 3 层再各沿 u 拆。
    拆分一律整批调用金模型 `patch.split_bezier_ctrl`。返回 (ctrl (N,4,4,3), axis (N,))。
    """
    from sru.core import patch

    pc = _bezier_split_roots()
    root = pc.shape[0]

    l1, r1 = patch.split_bezier_ctrl(pc, 0)
    in2 = np.concatenate([l1, r1], axis=0)
    l2, r2 = patch.split_bezier_ctrl(in2, 1)
    in3 = np.concatenate([l2, r2], axis=0)   # 第 3 层的输入；它的输出不再往下一层用

    ctrl = np.concatenate([pc, in2, in3], axis=0)
    axis = np.concatenate([np.zeros(root, dtype=np.int64),
                           np.ones(2 * root, dtype=np.int64),
                           np.zeros(4 * root, dtype=np.int64)])
    return ctrl, axis


def _bezier_split_export(params: dict) -> tuple[list[Stream], list[Stream]]:
    """拆分向量：一条输入 = 一片控制点 + axis，一条期望输出 = 拆出的 left 和 right。

    三部分输入（合起来 n 条）：
      1. 真实子片：茶壶与圆环的根片做 3 层拆分，每个根片 7 条；
      2. 固定舍入用例：所有控制点取 _BEZIER_SPLIT_ROUND_VALS 里的同一个值各一条，
         再加 20 条每个控制点独立取自这 7 个值；
      3. 随机：控制点在 ±2^40 上均匀，axis 随机，补足到 n。
    期望输出按 axis 分两组整批调用 `patch.split_bezier_ctrl`，再按原顺序排回。
    """
    from sru.core import patch

    n = int(params["n"])
    seed = int(params["seed"])
    if n < 0:
        raise ValueError(f"n 不能为负：{n}")
    rng = np.random.default_rng(seed)

    round_vals = np.array(_BEZIER_SPLIT_ROUND_VALS, dtype=np.int64)
    n_fixed_total = round_vals.size + 20
    fixed = np.empty((n_fixed_total, 4, 4, 3), dtype=np.int64)
    fixed[:round_vals.size] = round_vals[:, None, None, None]
    fixed[round_vals.size:] = round_vals[rng.integers(0, round_vals.size,
                                                      (20, 4, 4, 3))]
    fixed_axis = (np.arange(n_fixed_total, dtype=np.int64) % 2)

    real_ctrl, real_axis = _bezier_split_layers()
    root = real_ctrl.shape[0] // 7

    # 固定舍入用例优先保留（n 很小时也不会被截掉），然后是真实子片，最后是随机。
    n_fixed = min(n_fixed_total, n)
    n_real = min(real_ctrl.shape[0], n - n_fixed)
    n_rand = n - n_fixed - n_real

    rand_ctrl = rng.integers(-(1 << 40), 1 << 40, (n_rand, 4, 4, 3), dtype=np.int64)
    rand_axis = rng.integers(0, 2, n_rand, dtype=np.int64)

    ctrl = np.concatenate([real_ctrl[:n_real], fixed[:n_fixed], rand_ctrl], axis=0)
    axis = np.concatenate([real_axis[:n_real], fixed_axis[:n_fixed], rand_axis])

    left = np.zeros((n, 4, 4, 3), dtype=np.int64)
    right = np.zeros((n, 4, 4, 3), dtype=np.int64)
    for ax in (0, 1):
        sel = np.flatnonzero(axis == ax)
        if sel.size:
            l, r = patch.split_bezier_ctrl(ctrl[sel], ax)
            left[sel] = l
            right[sel] = r

    print(f"bezier_split 向量：{n} 条（真实子片 {n_real} 条 / 根片 {root}；"
          f"固定舍入 {n_fixed} 条；随机 {n_rand} 条，seed={seed}）", flush=True)

    tag = np.arange(n, dtype=np.int64)
    in_cols = {"tag": tag, "axis": axis}
    for a in range(4):
        for b in range(4):
            for c in range(3):
                in_cols[f"p_{a}_{b}_{c}"] = ctrl[:, a, b, c]

    out_cols = {"tag": tag.copy()}
    for a in range(4):
        for b in range(4):
            for c in range(3):
                out_cols[f"l_{a}_{b}_{c}"] = left[:, a, b, c]
    for a in range(4):
        for b in range(4):
            for c in range(3):
                out_cols[f"r_{a}_{b}_{c}"] = right[:, a, b, c]

    stream_in = Stream(arg="in", fields=list(BEZIER_SPLIT_IN_FIELDS),
                       columns=in_cols, source=BEZIER_SPLIT_SOURCE_IN)
    stream_out = Stream(arg="out", fields=list(BEZIER_SPLIT_OUT_FIELDS),
                        columns=out_cols, source=BEZIER_SPLIT_SOURCE_OUT,
                        mode="ordered")
    return [stream_in], [stream_out]


CASES["bezier_split"] = Case(
    name="bezier_split",
    top="tb_bezier_split",
    sources=[
        "rtl/tb/common/tb_clkrst.sv",
        "rtl/tb/common/vec_source.sv",
        "rtl/tb/common/vec_sink.sv",
        "rtl/src/dice/sru_bezier_split.sv",
        "rtl/tb/dice/tb_bezier_split.sv",
    ],
    export=_bezier_split_export,
    default_n=20000,
)


# --------------------------------------------------------------------------- k_select

K_SELECT_G_Q4 = 64          # 目标间距 4 像素（Q4）

K_SELECT_CAM_FIELDS = [
    Field("focal", 16, False),
    Field("near16", 32, False),
    Field("width", 12, False),
    Field("height", 12, False),
    Field("g_q4", 8, False),
]

K_SELECT_IN_FIELDS = [Field("tag", 32, False)] + [
    Field(f"p_{a}_{b}_{c}", 48, True)
    for a in range(4) for b in range(4) for c in range(3)
]

K_SELECT_OUT_FIELDS = [
    Field("tag", 32, False),
    Field("maxdu", 13, False),
    Field("maxdv", 13, False),
    Field("visible", 1, False),
    Field("crossing", 1, False),
    Field("ku_need", 5, False),
    Field("kv_need", 5, False),
]

K_SELECT_CAM_SOURCE = "tools.rtl.cases.k_select（fd_dicer 用例的相机；near 乘圆环 scale）"
K_SELECT_IN_SOURCE = ("tools.rtl.cases.k_select（圆环根片、拆 2 层子片、四组整体平移）")
K_SELECT_OUT_SOURCE = "sru.core.fill._estimate_lengths + _ks_from_lengths"


def _k_select_groups() -> tuple:
    """圆环的几组子片控制点，返回 (pc 拼接, scale, 各组条数)。

    1) 全部 1152 个根片；
    2) 每个根片沿 u 拆一次、两半各沿 v 拆一次，最后一层的 4 个（共 4608）；
    3) 把第 1 组整体平移：z += 6/3/4 个世界单位、x += 8 个世界单位（各 1152）。
    平移对已经在视图空间的整数控制点直接做加法，只用于造「相机后面 / 跨近平面 /
    画面外」的输入。缩放：pc 是 Q12 再乘了 BSPLINE_SCALE，所以 1 个世界单位 =
    4096 * scale。
    """
    from sru.core import patch

    cam_q, scenes = _project_scene_pc()
    pc, scale = scenes["torus"]

    u_left, u_right = patch.split_bezier_ctrl(pc, axis=0)
    v_ll, v_lr = patch.split_bezier_ctrl(u_left, axis=1)
    v_rl, v_rr = patch.split_bezier_ctrl(u_right, axis=1)
    sub = np.concatenate([v_ll, v_lr, v_rl, v_rr], axis=0)

    step = 4096 * int(scale)
    shifts = (
        np.array([0, 0, 6 * step], dtype=np.int64),      # 整片到相机后面
        np.array([0, 0, 3 * step], dtype=np.int64),      # 部分点靠近近平面
        np.array([0, 0, 4 * step], dtype=np.int64),      # 更多点越过近平面
        np.array([8 * step, 0, 0], dtype=np.int64),      # 整片到画面右侧外
    )
    moved = [pc + s[None, None, None, :] for s in shifts]
    pcs = np.concatenate([pc, sub] + moved, axis=0)
    counts = [pc.shape[0], sub.shape[0]] + [pc.shape[0]] * len(shifts)
    return pcs, scale, counts


def _k_select_export(params: dict) -> tuple[list[Stream], list[Stream]]:
    """选切分幂次向量：每片一条输入（48 个控制点），每片一条期望输出。

    期望值整批走金模型：`fill._estimate_lengths` 给出 maxdu/maxdv/visible/crossing，
    `fill._ks_from_lengths` 再按 g_q4 给出 ku_need/kv_need。一次仿真只有一组相机参数，
    所以只用圆环（B 样条，scale = BSPLINE_SCALE）。
    """
    from sru.core import fill, golden

    n = int(params["n"])
    if n < 0:
        raise ValueError(f"n 不能为负：{n}")

    cam_q, _ = _project_scene_pc()
    pcs, scale, counts = _k_select_groups()
    if n > 0:
        pcs = pcs[:n]
    total = int(pcs.shape[0])
    g_q4 = K_SELECT_G_Q4

    width, height = int(cam_q.width), int(cam_q.height)
    focal = int(cam_q.focal)
    near16 = int(cam_q.near) * int(scale) * 16
    if focal >= (1 << 16):
        raise ValueError(f"focal = {focal} 超出 16 位")
    if near16 >= (1 << 32):
        raise ValueError(f"near16 = {near16} 超出 32 位")

    maxdu, maxdv, visible, crossing = fill._estimate_lengths(pcs, scale, cam_q)
    ku_need, kv_need = fill._ks_from_lengths(
        maxdu, maxdv, fill.density_from_g(g_q4))

    inv = int((~visible).sum())
    cro = int(crossing.sum())
    both_false = int(((~visible) & (~crossing)).sum())
    print(f"k_select 向量：{total} 条（根片 {counts[0]}、拆 2 层 {counts[1]}、"
          f"平移 4 组 {sum(counts[2:])}，seed={params['seed']}，focal={focal} "
          f"near16={near16} g_q4={g_q4}）", flush=True)
    print(f"  期望分布：visible 假 {inv} 条，crossing 真 {cro} 条，两者都为假 "
          f"{both_false} 条；ku_need 范围 {int(ku_need.min())}..{int(ku_need.max())}，"
          f"kv_need 范围 {int(kv_need.min())}..{int(kv_need.max())}", flush=True)
    if n <= 0:
        # 全量导出必须同时覆盖「不可见」「跨近平面」「画面外但可投影」三类。
        assert inv > 0, "没有 visible 为假的输入"
        assert cro > 0, "没有 crossing 为真的输入"
        assert both_false > 0, "没有 visible 假且 crossing 假的输入"

    tag = np.arange(total, dtype=np.int64)
    in_cols = {"tag": tag}
    for a in range(4):
        for b in range(4):
            for c in range(3):
                in_cols[f"p_{a}_{b}_{c}"] = pcs[:, a, b, c]

    out_cols = {
        "tag": tag.copy(),
        "maxdu": np.asarray(maxdu, dtype=np.int64),
        "maxdv": np.asarray(maxdv, dtype=np.int64),
        "visible": np.asarray(visible, dtype=np.int64),
        "crossing": np.asarray(crossing, dtype=np.int64),
        "ku_need": np.asarray(ku_need, dtype=np.int64),
        "kv_need": np.asarray(kv_need, dtype=np.int64),
    }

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
        fields=list(K_SELECT_CAM_FIELDS),
        columns={
            "focal": np.array([focal], dtype=np.int64),
            "near16": np.array([near16], dtype=np.int64),
            "width": np.array([width], dtype=np.int64),
            "height": np.array([height], dtype=np.int64),
            "g_q4": np.array([g_q4], dtype=np.int64),
        },
        source=K_SELECT_CAM_SOURCE,
    )
    in_stream = Stream(arg="in", fields=list(K_SELECT_IN_FIELDS),
                       columns=in_cols, source=K_SELECT_IN_SOURCE)
    out_stream = Stream(arg="out", fields=list(K_SELECT_OUT_FIELDS),
                        columns=out_cols, source=K_SELECT_OUT_SOURCE,
                        mode="ordered")
    return [lut_stream, cam_stream, in_stream], [out_stream]


CASES["k_select"] = Case(
    name="k_select",
    top="tb_k_select",
    sources=[
        "rtl/tb/common/tb_clkrst.sv",
        "rtl/tb/common/vec_source.sv",
        "rtl/tb/common/vec_sink.sv",
        "rtl/src/common/sru_recip.sv",
        "rtl/src/dice/sru_project.sv",
        "rtl/src/dice/sru_k_select.sv",
        "rtl/tb/dice/tb_k_select.sv",
    ],
    export=_k_select_export,
    default_n=0,
)


# --------------------------------------------------------------------------- 分文件登记的用例
# 新用例写在 tools/rtl/cases_<名字>.py 里（一个模块或一组相关模块一个文件），文件里往 CASES 里登记；
# 这里按文件名顺序自动导入。这样并行开发的用例不会都往本文件末尾追加而互相冲突。
def _load_case_modules() -> None:
    import importlib
    for path in sorted(Path(__file__).resolve().parent.glob("cases_*.py")):
        importlib.import_module(f"tools.rtl.{path.stem}")


_load_case_modules()
