#!/usr/bin/env python
"""屏幕分块到「路」的地址映射 `sru_lane_map` 的整数模型与仿真用例。

定义（与 `rtl/src/fill/sru_lane_map.sv` 的 localparam 逐式相同）：

    tx = x >> TLOG          ty = y >> TLOG
    xin = x & (2^TLOG - 1)  yin = y & (2^TLOG - 1)
    TXN = ceil(W / 2^TLOG)  TYN = ceil(H / 2^TLOG)
    S = LANES / 2           KW = ceil(TXN / LANES)
    lane = (tx + S * ty) mod LANES
    k = tx >> log2(LANES)
    addr = ((ty * KW + k) << (2*TLOG)) | (yin << TLOG) | xin

每一路存储器的项数 LANE_NPIX = TYN * KW * 2^(2*TLOG)，地址位宽 LAW = 能放下
LANE_NPIX - 1 的最小位宽（至少 1 位）。同名的两个 `sru_pkg` 函数给 RTL 用，
这里的 `lane_npix` / `lane_law` 给向量导出和 pytest 用。

四个用例：

- `lane_map_1` / `lane_map_2` / `lane_map_4`（800x600、TLOG=4）：输入是整个画面
  按行扫描每隔 7 个像素取一个，加画面四角、每个块边界两侧的全部像素，再加
  `default_n`（20000）个随机像素。期望逐条来自 `lane_map`。
- `lane_map_small`（W=40、H=24、TLOG=2）：全部 960 个像素。

输出流按输入顺序（`mode="ordered"`）：`lane` 2 位、`addr` LAW 位。

跑法：

    python -m tools.rtl_sim lane_map_1
    python -m tools.rtl_sim lane_map_4 --n 2000 --bp 80 --seed 3
    python -m tools.rtl_sim lane_map_small
"""

from __future__ import annotations

import numpy as np

from tools.rtl.cases import CASES, Case, Stream
from tools.rtl.vec import Field

# --------------------------------------------------------------------------- 字段

LANE_IN_FIELDS = [
    Field("x", 10, False),
    Field("y", 10, False),
]

LANE_SOURCE_IN = ("tools.rtl.cases_lane._pixel_set（每隔 7 个像素 + 四角 + "
                  "块边界两侧 + 随机）")
LANE_SOURCE_OUT = "tools.rtl.cases_lane.lane_map（与 rtl/src/fill/sru_lane_map.sv 逐式相同）"

_SOURCES = [
    "rtl/src/common/sru_pkg.sv",
    "rtl/tb/common/vec_source.sv",
    "rtl/tb/common/vec_sink.sv",
    "rtl/src/fill/sru_lane_map.sv",
    "rtl/tb/fill/tb_lane_map.sv",
]


# --------------------------------------------------------------------------- 整数模型

def lane_geometry(W: int, H: int, TLOG: int, LANES: int) -> tuple[int, int, int, int, int]:
    """返回 (TXN, TYN, KW, LANE_NPIX, LAW)，与 sru_pkg 的两个函数同式。"""
    W, H, TLOG, LANES = int(W), int(H), int(TLOG), int(LANES)
    if TLOG < 0:
        raise ValueError(f"TLOG 不能为负：{TLOG}")
    if LANES not in (1, 2, 4):
        raise ValueError(f"LANES 只能是 1、2、4：{LANES}")
    if W <= 0 or H <= 0:
        raise ValueError(f"画面尺寸必须为正：{W}x{H}")
    t = 1 << TLOG
    txn = (W + t - 1) // t
    tyn = (H + t - 1) // t
    kw = (txn + LANES - 1) // LANES
    npix = tyn * kw * t * t
    law = 1 if npix <= 1 else int(npix - 1).bit_length()
    return txn, tyn, kw, npix, law


def lane_npix(W: int, H: int, TLOG: int, LANES: int) -> int:
    """每一路存储器的项数。"""
    return lane_geometry(W, H, TLOG, LANES)[3]


def lane_law(W: int, H: int, TLOG: int, LANES: int) -> int:
    """每一路地址的位宽（能放下 LANE_NPIX - 1 的最小位宽，至少 1 位）。"""
    return lane_geometry(W, H, TLOG, LANES)[4]


def lane_map(x, y, W: int = 800, H: int = 600, TLOG: int = 4, LANES: int = 4):
    """整批计算 (x, y) → (lane, addr)。numpy 数组进、numpy 数组出。"""
    xa = np.asarray(x, dtype=np.int64)
    ya = np.asarray(y, dtype=np.int64)
    if xa.shape != ya.shape:
        raise ValueError(f"x / y 形状不同：{xa.shape} / {ya.shape}")
    _txn, _tyn, kw, _npix, _law = lane_geometry(W, H, TLOG, LANES)
    t = 1 << TLOG
    tx = xa >> TLOG
    ty = ya >> TLOG
    xin = xa & (t - 1)
    yin = ya & (t - 1)
    s = LANES // 2
    lane = (tx + s * ty) % LANES
    k = tx >> (int(LANES).bit_length() - 1)
    addr = ((ty * kw + k) << (2 * TLOG)) | (yin << TLOG) | xin
    return lane, addr


# --------------------------------------------------------------------------- 输入像素

def _pixel_set(W: int, H: int, TLOG: int, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """按用例要求拼输入像素：行扫描每 7 个、四角、块边界两侧、n 个随机。

    返回 (x, y) 两个 int64 数组，顺序就是输入流顺序。
    """
    if n < 0:
        raise ValueError(f"n 不能为负：{n}")
    t = 1 << int(TLOG)
    txn = (W + t - 1) // t
    tyn = (H + t - 1) // t
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []

    # 1) 整个画面按行扫描，每隔 7 个像素取一个（线性像素下标 0, 7, 14, ...）
    lin = np.arange(0, W * H, 7, dtype=np.int64)
    xs.append(lin % W)
    ys.append(lin // W)

    # 2) 画面四角
    xs.append(np.array([0, W - 1, 0, W - 1], dtype=np.int64))
    ys.append(np.array([0, 0, H - 1, H - 1], dtype=np.int64))

    # 3) 每个块边界两侧的像素：竖直边界取 x = t*i - 1 与 x = t*i（所有 y），
    #    水平边界同理（所有 x）。最后一块不足 t 像素时边界只取画面内的。
    bx = np.arange(1, txn, dtype=np.int64) * t
    bx = bx[bx < W]
    if bx.size:
        bx2 = np.concatenate([bx - 1, bx])
        xs.append(np.repeat(bx2, H))
        ys.append(np.tile(np.arange(H, dtype=np.int64), bx2.size))
    by = np.arange(1, tyn, dtype=np.int64) * t
    by = by[by < H]
    if by.size:
        by2 = np.concatenate([by - 1, by])
        xs.append(np.tile(np.arange(W, dtype=np.int64), by2.size))
        ys.append(np.repeat(by2, W))

    # 4) 随机像素（可以有重复）
    if n:
        rng = np.random.default_rng(seed)
        xs.append(rng.integers(0, W, n, dtype=np.int64))
        ys.append(rng.integers(0, H, n, dtype=np.int64))

    x = np.concatenate(xs)
    y = np.concatenate(ys)
    if x.size and (x.min() < 0 or x.max() >= W or y.min() < 0 or y.max() >= H):
        raise ValueError("输入像素越界")
    return x, y


def _export(W: int, H: int, TLOG: int, LANES: int, params: dict,
            all_pixels: bool = False) -> tuple[list[Stream], list[Stream]]:
    n = int(params["n"])
    seed = int(params["seed"])
    if all_pixels:
        if n != 0:
            raise ValueError(f"全部像素的用例不使用 n（0 = 全部）：{n}")
        y, x = np.divmod(np.arange(W * H, dtype=np.int64), W)
    else:
        x, y = _pixel_set(W, H, TLOG, n, seed)

    lane, addr = lane_map(x, y, W, H, TLOG, LANES)
    _txn, _tyn, kw, npix, law = lane_geometry(W, H, TLOG, LANES)
    if int(addr.max()) >= npix:
        raise AssertionError(f"地址 {int(addr.max())} 超出 LANE_NPIX={npix}")
    counts = np.bincount(lane.astype(np.int64), minlength=LANES)
    print(f"lane_map_{LANES if not all_pixels else 'small'} 向量：{x.size} 条"
          f"（W={W} H={H} TLOG={TLOG} LANES={LANES}，TXN={_txn} TYN={_tyn} "
          f"KW={kw} LANE_NPIX={npix} LAW={law}）；每路像素 "
          f"{[int(c) for c in counts]}", flush=True)

    in_stream = Stream(
        arg="in",
        fields=list(LANE_IN_FIELDS),
        columns={"x": x, "y": y},
        source=LANE_SOURCE_IN,
    )
    out_stream = Stream(
        arg="out",
        fields=[Field("lane", 2, False), Field("addr", law, False)],
        columns={"lane": lane, "addr": addr},
        source=LANE_SOURCE_OUT,
        mode="ordered",
    )
    return [in_stream], [out_stream]


# --------------------------------------------------------------------------- 登记

def _export_default(W: int, H: int, TLOG: int, LANES: int):
    def _run(params: dict):
        return _export(W, H, TLOG, LANES, params)
    return _run


for _name, _lanes in (("lane_map_1", 1), ("lane_map_2", 2), ("lane_map_4", 4)):
    CASES[_name] = Case(
        name=_name,
        top=f"tb_{_name}",
        sources=list(_SOURCES),
        export=_export_default(800, 600, 4, _lanes),
        default_n=20000,
    )

CASES["lane_map_small"] = Case(
    name="lane_map_small",
    top="tb_lane_map_small",
    sources=list(_SOURCES),
    export=lambda params: _export(40, 24, 2, 4, params, all_pixels=True),
    default_n=0,
)
