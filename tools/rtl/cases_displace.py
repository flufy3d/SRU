#!/usr/bin/env python
"""沿法线位移单元 `sru_displace` 的仿真用例。

两个用例：

- `displace_random`：默认 30000 条随机顶点。除了均匀随机，还专门放进
  `code = 128`（零位移）、`code = 0 / 255`、法线分量 0 / ±16384、`step` 的 0 / 最大值 /
  负值、`en = 0`（原样通过），以及一整段让 `dq * n` 恰好落在 2^13 的奇数倍上的记录
  （正负都有，验证「恰好一半远离零」）。期望值整批调
  `sru.core.displace.displace_q16`，再按 `en` 选择原值或位移值。
- `displace_asset`：正式资产 `tmp/m41_shade.sru` 存在时才能导出。用
  `lighting.render_lit` 渲 200×150 的脸部机位，打补丁截获 `displace_q16` 的全部
  输入与输出（不改 `sru/`），取前 n 个顶点作向量。没有资产时报清楚的错。

跑法：

    python -m tools.rtl_sim displace_random
    python -m tools.rtl_sim displace_random --seed 7 --bp 60
    python -m tools.rtl_sim displace_asset
    python -m tools.rtl_sim displace_random --corrupt --no-sim
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tools.rtl.cases import CASES, Case, Stream
from tools.rtl.vec import Field

REPO = Path(__file__).resolve().parents[2]
ASSET = REPO / "tmp" / "m41_shade.sru"

XW = 40                 # x / y / d 位宽（sru_vertex_q16 的输出）
SW = 8                  # step 位宽：正式资产实测 1..8（5 位），留 16 倍余量
UW = 8                  # user 位宽
NORMAL_Q14 = 16384      # Q1.14 的 1.0

IN_FIELDS = [
    Field("x", XW, True),
    Field("y", XW, True),
    Field("d", XW, True),
    Field("nx", 16, True),
    Field("ny", 16, True),
    Field("nz", 16, True),
    Field("code", 8, False),
    Field("step", SW, True),
    Field("en", 1, False),
    Field("user", UW, False),
]

OUT_FIELDS = [
    Field("x", XW, True),
    Field("y", XW, True),
    Field("d", XW, True),
    Field("user", UW, False),
]

RANDOM_SOURCE_IN = ("tools.rtl.cases_displace._random_records（随机 + code 边界 + 法线边界"
                    " + 恰好一半 + en 边界）")
RANDOM_SOURCE_OUT = "sru.core.displace.displace_q16（en = 0 时取原值）"
ASSET_SOURCE_IN = ("tools.rtl.cases_displace._asset_records（正式资产脸部机位 200x150，"
                   "截获 displace_q16 的输入）")
ASSET_SOURCE_OUT = "sru.core.displace.displace_q16（截获的输出）"

_SOURCES = [
    "rtl/src/tex/sru_displace.sv",
    "rtl/tb/common/tb_clkrst.sv",
    "rtl/tb/common/vec_source.sv",
    "rtl/tb/common/vec_sink.sv",
    "rtl/tb/tex/tb_displace.sv",
]

HALF_ROWS = 6 * 63       # 六个符号×三个分量的「恰好一半」段，每段 63 条


# --------------------------------------------------------------------------- 随机向量

def _random_records(n: int, seed: int):
    """随机顶点 + 指定边界；返回输入列与期望输出列。"""
    from sru.core.displace import displace_q16

    if n < 0:
        raise ValueError(f"n 不能为负：{n}")
    rng = np.random.default_rng(seed)

    # x/y/d 取 ±2^38：留出位移量的余量，位移后仍在 40 位内（正式资产实测 19 位）。
    x = rng.integers(-(1 << 38), 1 << 38, n, dtype=np.int64)
    y = rng.integers(-(1 << 38), 1 << 38, n, dtype=np.int64)
    d = rng.integers(-(1 << 38), 1 << 38, n, dtype=np.int64)
    nx = rng.integers(-NORMAL_Q14, NORMAL_Q14 + 1, n, dtype=np.int64)
    ny = rng.integers(-NORMAL_Q14, NORMAL_Q14 + 1, n, dtype=np.int64)
    nz = rng.integers(-NORMAL_Q14, NORMAL_Q14 + 1, n, dtype=np.int64)
    code = rng.integers(0, 256, n, dtype=np.int64)
    step = rng.integers(-(1 << (SW - 1)), 1 << (SW - 1), n, dtype=np.int64)
    en = rng.integers(0, 2, n, dtype=np.int64)
    user = rng.integers(0, 1 << UW, n, dtype=np.int64)

    # 每个分量都取 0 / +1.0 / -1.0（不同步长，避免三条同步）。
    for arr, stride in ((nx, 37), (ny, 41), (nz, 43)):
        arr[0::stride] = 0
        arr[1::stride] = NORMAL_Q14
        arr[2::stride] = -NORMAL_Q14

    # code 的四个特殊值；en = 0 额外强制每五条一条（其余随机）。
    code[0::64] = 128
    code[16::64] = 0
    code[32::64] = 255
    code[48::64] = 129
    step[3::97] = 0
    step[4::97] = (1 << (SW - 1)) - 1
    step[5::97] = -(1 << (SW - 1))
    en[0::5] = 0

    # 恰好一半：step = 1、一个法线分量 = ±8192、code - 128 取 ±(2k+1)，
    # dq*n = ±(2k+1)*2^13。六段轮流覆盖 x/y/d 三个分量与两个符号。
    m = min(n, HALF_ROWS)
    if m:
        rows = np.arange(m, dtype=np.int64)
        seg = rows // 63
        k = rows % 63
        neg = (seg % 2) == 1
        odd = 2 * k + 1
        code[:m] = 128 + np.where(neg, -odd, odd)
        step[:m] = 1
        nx[:m] = 0
        ny[:m] = 0
        nz[:m] = 0
        comp = seg // 2
        val = np.where(neg, -8192, 8192)
        nx[:m] = np.where(comp == 0, val, 0)
        ny[:m] = np.where(comp == 1, val, 0)
        nz[:m] = np.where(comp == 2, val, 0)
        en[:m] = 1

    # 边界组合：code = 0 / 255、法线 ±1.0、step = 8 / 0、en = 1。
    tail = [
        (0, 8, NORMAL_Q14, 0),
        (255, 8, -NORMAL_Q14, 0),
        (0, 8, NORMAL_Q14, 1),
        (255, 8, -NORMAL_Q14, 1),
        (0, 8, NORMAL_Q14, 2),
        (255, 8, -NORMAL_Q14, 2),
        (128, 8, NORMAL_Q14, 0),
        (129, 0, NORMAL_Q14, 0),
    ]
    base = m
    for t, (cv, sv, nv, cp) in enumerate(tail):
        i = base + t
        if i >= n:
            break
        code[i] = cv
        step[i] = sv
        nx[i] = nv if cp == 0 else 0
        ny[i] = nv if cp == 1 else 0
        nz[i] = nv if cp == 2 else 0
        en[i] = 1

    xg, yg, dg = displace_q16(x, y, d, nx, ny, nz, code, step)
    use = en != 0
    out_x = np.where(use, xg, x)
    out_y = np.where(use, yg, y)
    out_d = np.where(use, dg, d)

    cols = {"x": x, "y": y, "d": d, "nx": nx, "ny": ny, "nz": nz,
            "code": code, "step": step, "en": en, "user": user}
    out_cols = {"x": out_x, "y": out_y, "d": out_d, "user": user.copy()}

    n_zero = int(np.count_nonzero((code == 128) & (en != 0)))
    n_off = int(np.count_nonzero(en == 0))
    print(f"displace_random 向量：{n} 条（code=128 且 en=1 的 {n_zero} 条、"
          f"en=0 的 {n_off} 条、恰好一半 {m} 条、step 范围 "
          f"{int(step.min())}..{int(step.max())}，seed={seed}）", flush=True)
    return cols, out_cols


def _random_export(params: dict):
    n = int(params["n"])
    seed = int(params["seed"])
    cols, out_cols = _random_records(n, seed)
    stream_in = Stream(arg="in", fields=list(IN_FIELDS), columns=cols,
                       source=RANDOM_SOURCE_IN)
    stream_out = Stream(arg="out", fields=list(OUT_FIELDS), columns=out_cols,
                        source=RANDOM_SOURCE_OUT, mode="ordered")
    return [stream_in], [stream_out]


# --------------------------------------------------------------------------- 正式资产

def _asset_records(n: int):
    """渲一帧脸部机位，截获 `displace_q16` 的输入与输出，取前 n 个顶点。"""
    if n < 1:
        raise ValueError(f"n 必须 >= 1：{n}")
    if not ASSET.is_file():
        raise ValueError(
            f"displace_asset 需要正式资产 {ASSET.as_posix()}（仓库根的 tmp/m41_shade.sru）；"
            "没有这个文件就无法导出该用例")

    from sru.core import displace, xp
    from sru.asset.format import read_sru
    from sru.asset.textures import dense_maps
    from sru.shading import lighting, shade
    from tools import evaluate_bake as E

    xp.set_backend("cpu")
    asset = read_sru(ASSET)
    table = shade.table_from_asset(asset)
    disp_map, color_map, alpha_map = dense_maps(asset)
    cam = E.make_camera("face", 200, 150)

    captured: list[tuple[np.ndarray, ...]] = []
    total = [0]
    orig = displace.displace_q16

    def wrapper(x_q, y_q, d_q, nx, ny, nz, code, step_q16, zero=128):
        out = orig(x_q, y_q, d_q, nx, ny, nz, code, step_q16, zero=zero)
        if total[0] < n:
            captured.append(tuple(
                np.array(a, dtype=np.int64, copy=True)
                for a in (x_q, y_q, d_q, nx, ny, nz, code, step_q16) + tuple(out)))
            total[0] += int(np.asarray(x_q).size)
        return out

    displace.displace_q16 = wrapper
    try:
        lighting.render_lit(asset, asset.control_points, cam,
                            disp_map=disp_map, color_map=color_map,
                            alpha_map=alpha_map, table=table, shadow=None)
    finally:
        displace.displace_q16 = orig

    if not captured:
        raise ValueError("displace_asset：这一帧没有调用 displace_q16，导不出向量")
    cat = [np.concatenate([c[i] for c in captured]) for i in range(11)]
    x, y, d, nx, ny, nz, code, step, ox, oy, od = [a[:n] for a in cat]
    used = int(x.size)
    user = np.arange(used, dtype=np.int64) & ((1 << UW) - 1)
    cols = {"x": x, "y": y, "d": d, "nx": nx, "ny": ny, "nz": nz,
            "code": code, "step": step, "en": np.ones(used, dtype=np.int64),
            "user": user}
    out_cols = {"x": ox, "y": oy, "d": od, "user": user.copy()}
    print(f"displace_asset 向量：{used} 条（截获共 {total[0]} 个顶点，"
          f"step 范围 {int(step.min())}..{int(step.max())}，"
          f"code 范围 {int(code.min())}..{int(code.max())}）", flush=True)
    return cols, out_cols


def _asset_export(params: dict):
    n = int(params["n"])
    cols, out_cols = _asset_records(n)
    stream_in = Stream(arg="in", fields=list(IN_FIELDS), columns=cols,
                       source=ASSET_SOURCE_IN)
    stream_out = Stream(arg="out", fields=list(OUT_FIELDS), columns=out_cols,
                        source=ASSET_SOURCE_OUT, mode="ordered")
    return [stream_in], [stream_out]


# --------------------------------------------------------------------------- 登记

CASES["displace_random"] = Case(
    name="displace_random",
    top="tb_displace",
    sources=list(_SOURCES),
    export=_random_export,
    default_n=30000,
)

CASES["displace_asset"] = Case(
    name="displace_asset",
    top="tb_displace",
    sources=list(_SOURCES),
    export=_asset_export,
    default_n=20000,
)
