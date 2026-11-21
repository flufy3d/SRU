#!/usr/bin/env python
"""法线通路的仿真用例：倒数平方根单元 `sru_rsqrt`、顶点法线 `sru_normal_tan`、
片段法线归一化 `sru_normalize_q14`。

`rsqrt`：lut 流是 256 项查找表（`sru.core.normal._RSQRT_LUT`，表项 < 2^19）；in 流是
63 位无符号 x，0 表示无效；期望输出 y、s 整批走金模型 `sru.core.normal._rsqrt_unit`。

in 流分三部分（合起来 `n` 条，边界排在最前）：

  1. 边界：0、1、2、3、2^62-1、2^62、2^63-1；每个 k = 1..62 的 2^k-1、2^k、2^k+1；
     每个查找表区间（m ∈ [2^24, 2^25)，步长 2^16）的两端的 m，直接当 x，再各左移 1 位
     （e 为奇数）、右移 4 / 12 / 16 位（e 为负、归一化后落进别的查找表区间）各一份。
  2. 一半随机：按位长均匀（1..63 位）。
  3. 其余：三个 ±2^30 以内整数的平方和，贴近真实的 |n|²。

`normal_tan`：lut 流同上；in 流是 tag + 两个切向量（各 {z, y, x}，52 位有符号，就是
`tools.rtl.cases_dice_front` 默认机位下全部子片的全部采样点），期望输出是金模型
`normal.normal_from_tangents(du, dv)` 的整批结果。in 流 = 固定边界 + 全部真实切向量 +
`n` 条随机（随机部分是 `n`，`default_n = 50000`）。

`normalize_q14`：in 流是 tag + 三个 32 位有符号分量（插值后的法线），期望输出整批走
`fill._normalize_q14`。in 流 = 固定边界 + 真实插值（相邻两条真实法线的加权和）+
`n` 条随机。

跑法：

    python -m tools.rtl_sim rsqrt
    python -m tools.rtl_sim normal_tan
    python -m tools.rtl_sim normal_tan --n 20000 --bp 80 --seed 3
    python -m tools.rtl_sim normalize_q14 --bp 0
"""

from __future__ import annotations

import numpy as np

from tools.rtl.cases import CASES, Case, Stream
from tools.rtl.vec import Field

RSQRT_LUT_FIELDS = [
    Field("addr", 8, False),
    Field("data", 20, False),
]

RSQRT_IN_FIELDS = [
    Field("tag", 32, False),
    Field("x", 63, False),
]

RSQRT_OUT_FIELDS = [
    Field("tag", 32, False),
    Field("y", 20, False),
    Field("s", 6, False),
]

RSQRT_LUT_SOURCE = "sru.core.normal._RSQRT_LUT"
RSQRT_IN_SOURCE = "tools.rtl.cases_normal（固定边界值 + 按位长随机 + 三个平方和）"
RSQRT_OUT_SOURCE = "sru.core.normal._rsqrt_unit"

# 金模型里奇数指数时的常数 C = round(2^19 / sqrt(2))；RTL 里写死同一个数。
RSQRT_ODD_C = 370728
# x 的有效范围：63 位无符号正整数，0 表示无效。
RSQRT_MAX_X = (1 << 63) - 1


def _rsqrt_boundary() -> np.ndarray:
    """固定的边界输入：0..3、2^62 附近、每个位长、每个查找表区间的两端及其移位版本。"""
    vals = [0, 1, 2, 3, (1 << 62) - 1, 1 << 62, RSQRT_MAX_X]
    for k in range(1, 63):
        vals += [(1 << k) - 1, 1 << k, (1 << k) + 1]
    base = 1 << 24          # 归一化尾数 m 的下界
    span = 1 << 16          # 一个查找表区间（索引取 m[23:16]）
    for i in range(1 << 8):
        for m in (base + i * span, base + i * span + span - 1):
            vals += [m, m << 1, m >> 4, m >> 12, m >> 16]
    return np.array(vals, dtype=np.int64)


def _bitlen_uniform(rng, count: int, max_bits: int = 63) -> np.ndarray:
    """按位长均匀：位长在 [1, max_bits] 上均匀，位长内均匀（最高位固定为 1）。"""
    bl = rng.integers(1, max_bits + 1, count, dtype=np.int64)
    top = np.left_shift(np.int64(1), bl - 1)
    raw = rng.integers(0, np.int64(1) << (max_bits - 1), count, dtype=np.int64)
    return top | (raw & (top - 1))


def _sum_of_squares(rng, count: int) -> np.ndarray:
    """三个 ±2^30 以内整数的平方和：|n|² 的量级，最大 3 * 2^60 < 2^63。"""
    comps = rng.integers(-(1 << 30), (1 << 30) + 1, (3, count), dtype=np.int64)
    return (comps * comps).sum(axis=0)


def _rsqrt_export(params: dict) -> tuple[list[Stream], list[Stream]]:
    """倒数平方根向量：lut 流是 256 项查找表，in 流是边界值加随机 x，期望输出整批走金模型。"""
    from sru.core import normal

    n = int(params["n"])
    seed = int(params["seed"])
    if n < 0:
        raise ValueError(f"n 不能为负：{n}")
    rng = np.random.default_rng(seed)

    odd_c = int(round((1 << 19) / np.sqrt(2)))
    assert odd_c == RSQRT_ODD_C, f"奇数指数的常数变了：{odd_c} != {RSQRT_ODD_C}"

    fixed = _rsqrt_boundary()
    if n <= fixed.size:
        x = fixed[:n].copy()
        n_fixed, n_bl, n_sq = n, 0, 0
    else:
        extra = n - fixed.size
        half = extra // 2
        n_fixed, n_bl, n_sq = fixed.size, half, extra - half
        x = np.concatenate([fixed, _bitlen_uniform(rng, half),
                            _sum_of_squares(rng, n_sq)])
        if x.size != n:
            raise ValueError(f"向量条数 {x.size} 与 n = {n} 不符")

    if int(x.min()) < 0 or int(x.max()) > RSQRT_MAX_X:
        raise ValueError(f"x 越界：[{int(x.min())}, {int(x.max())}]")

    tag = np.arange(x.size, dtype=np.int64)
    y, s = normal._rsqrt_unit(x)
    print(f"rsqrt 向量：{x.size} 条（固定边界 {n_fixed}、按位长随机 {n_bl}、"
          f"三个平方和 {n_sq}，seed={seed}）", flush=True)

    lut_stream = Stream(
        arg="lut",
        fields=list(RSQRT_LUT_FIELDS),
        columns={
            "addr": np.arange(1 << 8, dtype=np.int64),
            "data": np.asarray(normal._RSQRT_LUT, dtype=np.int64),
        },
        source=RSQRT_LUT_SOURCE,
    )
    in_stream = Stream(
        arg="in",
        fields=list(RSQRT_IN_FIELDS),
        columns={"tag": tag, "x": x},
        source=RSQRT_IN_SOURCE,
    )
    out_stream = Stream(
        arg="out",
        fields=list(RSQRT_OUT_FIELDS),
        columns={"tag": tag.copy(), "y": np.asarray(y, dtype=np.int64),
                 "s": np.asarray(s, dtype=np.int64)},
        source=RSQRT_OUT_SOURCE,
        mode="ordered",
    )
    return [lut_stream, in_stream], [out_stream]


CASES["rsqrt"] = Case(
    name="rsqrt",
    top="tb_rsqrt",
    sources=[
        "rtl/tb/common/tb_clkrst.sv",
        "rtl/tb/common/vec_source.sv",
        "rtl/tb/common/vec_sink.sv",
        "rtl/src/common/sru_rsqrt.sv",
        "rtl/tb/common/tb_rsqrt.sv",
    ],
    export=_rsqrt_export,
    default_n=200000,
)


# --------------------------------------------------------------------------- normal_tan

_REAL_CACHE: dict = {}

NORMAL_TAN_IN_FIELDS = [Field("tag", 32, False)] + [
    Field(name, 52, True) for name in ("dux", "duy", "duz", "dvx", "dvy", "dvz")
]

NORMAL_TAN_OUT_FIELDS = [
    Field("tag", 32, False),
    Field("nx", 16, True),
    Field("ny", 16, True),
    Field("nz", 16, True),
]

NORMAL_TAN_IN_SOURCE = ("tools.rtl.cases_normal（固定边界 + 茶壶 / 圆环默认机位的全部切向量 + "
                        "按位长随机）")
NORMAL_TAN_OUT_SOURCE = "sru.core.normal.normal_from_tangents"


def _signed_bitlen_uniform(rng, count: int, max_bits: int) -> np.ndarray:
    """按位长均匀（1..max_bits 位）、符号随机。"""
    mag = _bitlen_uniform(rng, count, max_bits)
    neg = rng.integers(0, 2, count, dtype=np.int64) == 1
    return np.where(neg, -mag, mag)


def _real_tangents() -> tuple[np.ndarray, np.ndarray]:
    """茶壶与圆环默认机位下全部子片的全部采样点的 (du, dv)，各 (M, 3)。

    取法与 `tools.rtl.cases_dice_front` 的 `dice_front_*` 导出完全相同：同一个相机
    （800x600，eye (0, 2.2, 4) -> 原点，rate 1.0，g_q4 = 64）、同一个 `fill.prepare`，
    子片按 (ku, kv) 分组整批走 `patch.dice_with_tangents`。这里只要两个切向量，
    算一次缓存起来（两个用例共用）。
    """
    if "du" in _REAL_CACHE:
        return _REAL_CACHE["du"], _REAL_CACHE["dv"]

    from sru.core import fill, patch, quantize
    from sru.scene.raster import Camera, look_at
    from tools.rtl.cases_dice_front import G_Q4, HEIGHT, WIDTH, _scene

    cam = Camera(width=WIDTH, height=HEIGHT,
                 view=look_at((0.0, 2.2, 4.0), (0.0, 0.0, 0.0)))
    cam_q = quantize.quantize_camera(cam, rate=1.0)

    du_parts: list = []
    dv_parts: list = []
    for name in ("teapot", "torus"):
        ctrl_q, index, basis = quantize.quantize_scene(_scene(name))
        prep = fill.prepare(ctrl_q, index, basis, cam_q, fill.density_from_g(G_Q4))
        subs = prep.subs
        n_sub = len(subs)
        if n_sub == 0 or n_sub != int(prep.sub_pc.shape[0]):
            raise ValueError(f"{name}：子片数 {n_sub} 与 sub_pc 的 "
                             f"{prep.sub_pc.shape[0]} 不符")
        pc_sub = np.asarray(prep.sub_pc, dtype=np.int64)
        flat = pc_sub.reshape(n_sub, -1, 3)
        origin = (flat.min(axis=1) + flat.max(axis=1)) // 2
        rel = pc_sub - origin[:, None, None, :]
        ku = np.array([s["ku"] for s in subs], dtype=np.int64)
        kv = np.array([s["kv"] for s in subs], dtype=np.int64)

        groups: dict = {}
        for slot, key in enumerate(zip(ku.tolist(), kv.tolist())):
            groups.setdefault(key, []).append(slot)
        for (ku_g, kv_g), slots in sorted(groups.items()):
            slots = np.asarray(slots, dtype=np.int64)
            _pos, du, dv = patch.dice_with_tangents(rel[slots], ku_g, kv_g,
                                                    basis="bezier")
            du_parts.append(np.asarray(du, dtype=np.int64).reshape(-1, 3))
            dv_parts.append(np.asarray(dv, dtype=np.int64).reshape(-1, 3))

    du_all = np.concatenate(du_parts, axis=0)
    dv_all = np.concatenate(dv_parts, axis=0)
    if du_all.shape[0] == 0 or du_all.shape != dv_all.shape:
        raise ValueError(f"默认机位下切向量形状不对：du {du_all.shape}、dv {dv_all.shape}")
    _REAL_CACHE["du"] = du_all
    _REAL_CACHE["dv"] = dv_all
    return du_all, dv_all


def _normal_tan_boundary() -> tuple[np.ndarray, np.ndarray]:
    """固定边界输入 (du, dv)：全零、平行 / 反平行（叉乘为零）、只有一个分量非零，
    以及 maxabs 恰为 2^14-1、2^14、2^15-1、2^15（块浮点的移位分界）与它们的负值。"""
    pairs = [
        ((0, 0, 0), (0, 0, 0)),
        ((0, 0, 0), (1, 2, 3)),
        ((1, 2, 3), (0, 0, 0)),
        ((1, 2, 3), (2, 4, 6)),                 # 平行，叉乘为零
        ((1, 2, 3), (-2, -4, -6)),              # 反平行
        ((5, 0, 0), (0, 7, 0)),                 # 只有一个分量非零
        ((0, 5, 0), (0, 0, 7)),
        ((0, 0, 5), (7, 0, 0)),
        ((-5, 0, 0), (0, -7, 0)),
        ((1, 0, 0), (1, 0, 0)),                 # 同一个方向
    ]
    for m in ((1 << 14) - 1, 1 << 14, (1 << 15) - 1, 1 << 15,
              -((1 << 14) - 1), -(1 << 14), -((1 << 15) - 1), -(1 << 15)):
        pairs += [
            ((m, 0, 0), (0, m, 0)),
            ((m, 1, -1), (-1, m, 1)),           # 三个分量量级不同
            ((0, m, 0), (m, 0, 0)),             # 平行，叉乘为零
            ((m, m, m), (m, -m, m)),
            ((m, 1, 0), (0, m, 1)),
        ]
    du = np.array([p[0] for p in pairs], dtype=np.int64)
    dv = np.array([p[1] for p in pairs], dtype=np.int64)
    return du, dv


def _normal_tan_export(params: dict) -> tuple[list[Stream], list[Stream]]:
    """顶点法线向量：lut + in（tag 与两个切向量），期望输出整批走金模型。

    in 流 = 固定边界 + 两个场景默认机位的全部真实切向量 + n 条随机（分量按位长均匀
    1..51 位、符号随机）。
    """
    from sru.core import normal

    n = int(params["n"])
    seed = int(params["seed"])
    if n < 0:
        raise ValueError(f"n 不能为负：{n}")
    rng = np.random.default_rng(seed)

    du_fix, dv_fix = _normal_tan_boundary()
    du_real, dv_real = _real_tangents()
    du_rand = np.stack([_signed_bitlen_uniform(rng, n, 51) for _ in range(3)], axis=1)
    dv_rand = np.stack([_signed_bitlen_uniform(rng, n, 51) for _ in range(3)], axis=1)

    du = np.concatenate([du_fix, du_real, du_rand], axis=0).astype(np.int64)
    dv = np.concatenate([dv_fix, dv_real, dv_rand], axis=0).astype(np.int64)
    total = int(du.shape[0])
    if du.shape != dv.shape or total != du_fix.shape[0] + du_real.shape[0] + n:
        raise ValueError(f"切向量形状不对：du {du.shape}、dv {dv.shape}")

    if int(np.abs(du).max()) > (1 << 51) - 1 or int(np.abs(dv).max()) > (1 << 51) - 1:
        raise ValueError("切向量超出 52 位有符号范围")
    if int(np.abs(du_real).max()) >= (1 << 51):
        raise ValueError("真实切向量超出 52 位有符号范围（用例字段放不下）")

    tag = np.arange(total, dtype=np.int64)
    n_out = np.asarray(normal.normal_from_tangents(du, dv), dtype=np.int64)
    print(f"normal_tan 向量：{total} 条（固定边界 {du_fix.shape[0]}、真实切向量 "
          f"{du_real.shape[0]}、随机 {n}，seed={seed}）", flush=True)

    lut_stream = Stream(
        arg="lut",
        fields=list(RSQRT_LUT_FIELDS),
        columns={
            "addr": np.arange(1 << 8, dtype=np.int64),
            "data": np.asarray(normal._RSQRT_LUT, dtype=np.int64),
        },
        source=RSQRT_LUT_SOURCE,
    )
    in_cols = {"tag": tag}
    for k, name in enumerate(("dux", "duy", "duz")):
        in_cols[name] = du[:, k]
    for k, name in enumerate(("dvx", "dvy", "dvz")):
        in_cols[name] = dv[:, k]
    in_stream = Stream(arg="in", fields=list(NORMAL_TAN_IN_FIELDS),
                       columns=in_cols, source=NORMAL_TAN_IN_SOURCE)
    out_stream = Stream(
        arg="out",
        fields=list(NORMAL_TAN_OUT_FIELDS),
        columns={"tag": tag.copy(), "nx": n_out[:, 0], "ny": n_out[:, 1],
                 "nz": n_out[:, 2]},
        source=NORMAL_TAN_OUT_SOURCE,
        mode="ordered",
    )
    return [lut_stream, in_stream], [out_stream]


CASES["normal_tan"] = Case(
    name="normal_tan",
    top="tb_normal_tan",
    sources=[
        "rtl/tb/common/tb_clkrst.sv",
        "rtl/tb/common/vec_source.sv",
        "rtl/tb/common/vec_sink.sv",
        "rtl/src/common/sru_block_float.sv",
        "rtl/src/common/sru_rsqrt.sv",
        "rtl/src/common/sru_normalize_core.sv",
        "rtl/src/dice/sru_normal_tan.sv",
        "rtl/tb/dice/tb_normal_tan.sv",
    ],
    export=_normal_tan_export,
    default_n=50000,
)


# --------------------------------------------------------------------------- normalize_q14

NORMALIZE_Q14_IN_FIELDS = [
    Field("tag", 32, False),
    Field("vx", 32, True),
    Field("vy", 32, True),
    Field("vz", 32, True),
]

NORMALIZE_Q14_OUT_FIELDS = [
    Field("tag", 32, False),
    Field("nx", 16, True),
    Field("ny", 16, True),
    Field("nz", 16, True),
]

NORMALIZE_Q14_IN_SOURCE = ("tools.rtl.cases_normal（固定边界 + 相邻真实法线的加权插值 + "
                           "±2^15 均匀、按位长随机）")
NORMALIZE_Q14_OUT_SOURCE = "sru.core.fill._normalize_q14"


def _normalize_q14_boundary() -> np.ndarray:
    """固定边界输入：全零、单分量（含 ±2^31 附近），以及很短的向量：
    三个分量在 {-3, -1, 0, 1, 3} 上穷举（5^3 = 125 条，含全部符号组合）。"""
    vals = [np.zeros(3, dtype=np.int64)]
    for k in (1, 2, 3, -1, -3, 1 << 14, -(1 << 14), 1 << 15, -(1 << 15),
              (1 << 30), -(1 << 30), (1 << 31) - 1, -(1 << 31)):
        vals += [np.array([k, 0, 0], dtype=np.int64),
                 np.array([0, k, 0], dtype=np.int64),
                 np.array([0, 0, k], dtype=np.int64)]
    short = np.array([-3, -1, 0, 1, 3], dtype=np.int64)
    grid = np.array(np.meshgrid(short, short, short, indexing="ij"))
    vals += [row for row in grid.reshape(3, -1).T]
    return np.array(vals, dtype=np.int64)


def _normalize_q14_export(params: dict) -> tuple[list[Stream], list[Stream]]:
    """片段法线归一化向量：lut + in（tag 与插值后的法线），期望输出整批走金模型。

    真实部分 = 相邻两条真实法线的加权和（权重是 0..65535 的随机整数）：
    v = (w * n0 + (65536 - w) * n1) >> 16，模拟填充单元插值出来的法线。
    随机部分 = n 条：一半分量在 ±2^15 上均匀，一半按位长均匀（1..31 位）。
    """
    from sru.core import fill, normal

    n = int(params["n"])
    seed = int(params["seed"])
    if n < 0:
        raise ValueError(f"n 不能为负：{n}")
    rng = np.random.default_rng(seed)

    du_real, dv_real = _real_tangents()
    n_real = np.asarray(normal.normal_from_tangents(du_real, dv_real), dtype=np.int64)
    w = rng.integers(0, 65536, (n_real.shape[0], 1), dtype=np.int64)
    n_next = np.roll(n_real, -1, axis=0)
    vec_real = (w * n_real + (65536 - w) * n_next) >> 16

    half = n // 2
    vec_flat = rng.integers(-(1 << 15), 1 << 15, (n - half, 3), dtype=np.int64)
    vec_bits = np.stack([_signed_bitlen_uniform(rng, half, 31) for _ in range(3)],
                        axis=1)
    vec_fix = _normalize_q14_boundary()

    vec = np.concatenate([vec_fix, vec_real, vec_bits, vec_flat], axis=0).astype(np.int64)
    total = int(vec.shape[0])
    if total != vec_fix.shape[0] + n_real.shape[0] + n:
        raise ValueError(f"向量条数 {total} 与 n = {n} 不符")
    if int(vec.max()) > (1 << 31) - 1 or int(vec.min()) < -(1 << 31):
        raise ValueError("输入分量超出 32 位有符号范围")

    tag = np.arange(total, dtype=np.int64)
    n_out = np.asarray(fill._normalize_q14(vec), dtype=np.int64)
    print(f"normalize_q14 向量：{total} 条（固定边界 {vec_fix.shape[0]}、真实插值 "
          f"{n_real.shape[0]}、随机 {n}，seed={seed}）", flush=True)

    lut_stream = Stream(
        arg="lut",
        fields=list(RSQRT_LUT_FIELDS),
        columns={
            "addr": np.arange(1 << 8, dtype=np.int64),
            "data": np.asarray(normal._RSQRT_LUT, dtype=np.int64),
        },
        source=RSQRT_LUT_SOURCE,
    )
    in_stream = Stream(
        arg="in",
        fields=list(NORMALIZE_Q14_IN_FIELDS),
        columns={"tag": tag, "vx": vec[:, 0], "vy": vec[:, 1], "vz": vec[:, 2]},
        source=NORMALIZE_Q14_IN_SOURCE,
    )
    out_stream = Stream(
        arg="out",
        fields=list(NORMALIZE_Q14_OUT_FIELDS),
        columns={"tag": tag.copy(), "nx": n_out[:, 0], "ny": n_out[:, 1],
                 "nz": n_out[:, 2]},
        source=NORMALIZE_Q14_OUT_SOURCE,
        mode="ordered",
    )
    return [lut_stream, in_stream], [out_stream]


CASES["normalize_q14"] = Case(
    name="normalize_q14",
    top="tb_normalize_q14",
    sources=[
        "rtl/tb/common/tb_clkrst.sv",
        "rtl/tb/common/vec_source.sv",
        "rtl/tb/common/vec_sink.sv",
        "rtl/src/common/sru_block_float.sv",
        "rtl/src/common/sru_rsqrt.sv",
        "rtl/src/common/sru_normalize_core.sv",
        "rtl/src/common/sru_normalize_q14.sv",
        "rtl/tb/common/tb_normalize_q14.sv",
    ],
    export=_normalize_q14_export,
    default_n=50000,
)
