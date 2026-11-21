#!/usr/bin/env python
"""深度分桶排序单元 `sru_depth_sort` 的仿真用例。

每个用例都是「多帧」：一条 in 流里靠 `last` 分帧，输出流是各帧排好序的面片号首尾相接。
帧数、每帧的面片数各用例不同，测试平台按 `last` 分帧、逐帧核对帧尾。

三个场景：

- `depth_sort_scenes`：第 1 帧圆环（1152 片）、第 2 帧茶壶（32 片），都是默认机位
  （800×600，眼点 (0, 2.2, 4)）。`dmin` 与期望顺序都走金模型
  `sru.core.golden.depth_bucket_order`；导出时另外断言「从 dmin 往后照抄金模型那几行」
  算出来的顺序与它相同。
- `depth_sort_asset`：正式资产 `tmp/mingyue_5000.sru` 的 16 128 片，两帧分别是
  `tools.evaluate_bake.make_camera("upper")` 与 `make_camera("face")` 两个机位。
  每片 16 个 Bézier 控制点的取法照 `sru/core/golden.py::render_stencil` 开头：
  `build_stencil_terms` + `apply_stencils`，再把 `(P*16, 3)` 的控制点表和
  `(P, 4, 4)` 的索引喂给 `depth_bucket_order`。资产不在时抛出明确的异常。
- `depth_sort_random`：4 帧随机 / 极端 `dmin`（随机正数、含负数与 0、单面片、全相同），
  期望顺序用金模型从 `dmin` 往后的那几行原样算（`lo / hi / step / b / lexsort`），
  因为这里没有控制点表和相机。

跑法：

    python -m tools.rtl_sim depth_sort_random
    python -m tools.rtl_sim depth_sort_random --bp 0 --seed 2
    python -m tools.rtl_sim depth_sort_scenes
    python -m tools.rtl_sim depth_sort_asset
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tools.rtl.cases import CASES, Case, Stream
from tools.rtl.vec import Field

REPO = Path(__file__).resolve().parents[2]
ASSET = REPO / "tmp" / "mingyue_5000.sru"

# --------------------------------------------------------------------------- 字段

SORT_IN_FIELDS = [
    Field("dmin", 32, True),
    Field("last", 1, False),
]

SORT_OUT_FIELDS = [
    Field("pid", 14, False),
    Field("last", 1, False),
]

NB_DEFAULT = 64
WIDTH, HEIGHT = 800, 600
DEFAULT_EYE = (0.0, 2.2, 4.0)
DEFAULT_TARGET = (0.0, 0.0, 0.0)

_SOURCE_OUT = "sru.core.golden.depth_bucket_order"
_SOURCE_SCENES_IN = ("sru.core.golden.view_transform（圆环 / 茶壶，默认机位 "
                     "(0, 2.2, 4) → (0, 0, 0)）")
_SOURCE_ASSET_IN = ("sru.core.golden.apply_stencils + view_transform"
                    "（tmp/mingyue_5000.sru，upper / face 机位）")
_SOURCE_RANDOM_IN = "tools.rtl.cases_sort（随机与极端 dmin）"
_SOURCE_RANDOM_OUT = ("sru.core.golden.depth_bucket_order 的 dmin 段"
                      "（lo / hi / step / b / lexsort）")

_SOURCES = [
    "rtl/src/common/sru_div_floor.sv",
    "rtl/src/dice/sru_depth_sort.sv",
    "rtl/tb/common/vec_source.sv",
    "rtl/tb/common/vec_sink.sv",
    "rtl/tb/dice/tb_depth_sort.sv",
]


# --------------------------------------------------------------------------- 金模型 / 参考算法

def order_from_dmin(dmin, buckets: int = NB_DEFAULT):
    """金模型 `depth_bucket_order` 从 `dmin` 往后的那几行，原样搬过来。

    `sru/core/golden.py::depth_bucket_order` 在 dmin = z.max(axis=1) 之后是：
        lo = max(int(dmin.min()), 1)
        hi = max(int(dmin.max()), lo + 1)
        nb = max(int(buckets), 1)
        step = max((hi - lo + nb - 1) // nb, 1)
        b = (dmin - lo) // step
        return np.lexsort((np.arange(n), b))
    """
    dmin = np.asarray(dmin, dtype=np.int64)
    n = int(dmin.shape[0])
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    lo = max(int(dmin.min()), 1)
    hi = max(int(dmin.max()), lo + 1)
    nb = max(int(buckets), 1)
    step = max((hi - lo + nb - 1) // nb, 1)
    b = (dmin - lo) // step
    return np.lexsort((np.arange(n, dtype=np.int64), b)).astype(np.int64)


def bucket_sort_integer(dmin, buckets: int = NB_DEFAULT):
    """`sru_depth_sort` 用的排序办法的 Python 模型（与 RTL 同一套步骤）。

    1. lo / hi / step / b 与金模型相同（见 `order_from_dmin`）。
    2. 桶号 < 0 的面片单独一类：键 key = b + 2^32（32 位无符号，类内保序），
       做 4 趟 8 位**稳定**基数排序（等价于 RTL 每趟的稳定计数排序；
       numpy 对整数数组的 kind="stable" 就是基数排序）。
    3. 桶号 >= 0 的面片：NB + 1 个桶的稳定计数排序，按 n 升序扫描。
    4. 负类整体在前（负 b 全小于非负 b），非负类在后。

    结果必须与 `np.lexsort((np.arange(n), b))` 相同——`tests/test_rtl_sort.py`
    在 2000 组随机与极端输入上验证这一点。
    """
    dmin = np.asarray(dmin, dtype=np.int64)
    n = int(dmin.shape[0])
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    lo = max(int(dmin.min()), 1)
    hi = max(int(dmin.max()), lo + 1)
    nb = max(int(buckets), 1)
    step = max((hi - lo + nb - 1) // nb, 1)
    b = (dmin - lo) // step

    neg_mask = b < 0
    pos_mask = ~neg_mask
    if pos_mask.any():
        bmax = int(b[pos_mask].max())
        if bmax > nb:
            raise AssertionError(
                f"非负桶号 {bmax} 超出 [0, {nb}]：桶数假设不成立"
                f"（NB + 1 个桶的直方图装不下）")
    if neg_mask.any():
        kmin = int((b[neg_mask] + (1 << 32)).min())
        kmax = int((b[neg_mask] + (1 << 32)).max())
        if kmin < 0 or kmax >= (1 << 32):
            raise AssertionError(
                f"负桶号键超出 32 位：[{kmin}, {kmax}]")

    # 1) 负类：4 趟 8 位稳定基数排序
    perm = np.flatnonzero(neg_mask).astype(np.int64)
    if perm.size:
        for k in range(4):
            keys = b[perm] + (1 << 32)
            digit = (keys >> (8 * k)) & 0xFF
            perm = perm[np.argsort(digit, kind="stable")]

    # 2) 非负类：NB + 1 个桶的稳定计数排序（按 n 升序扫描）
    pos_idx = np.flatnonzero(pos_mask)
    order_pos = np.empty(pos_idx.size, dtype=np.int64)
    hist = np.bincount(b[pos_idx], minlength=nb + 1) if pos_idx.size else np.zeros(nb + 1)
    nxt = np.concatenate(([0], np.cumsum(hist)[:-1])).astype(np.int64)
    for n_i in pos_idx:
        d = int(b[n_i])
        order_pos[nxt[d]] = int(n_i)
        nxt[d] += 1

    return np.concatenate([perm, order_pos]).astype(np.int64)


# --------------------------------------------------------------------------- 流的拼装

def _frames_to_streams(frames, *, source_in: str, source_out: str):
    """若干帧 (dmin, 期望顺序) → 一条 in 流 + 一条 out 流，帧之间靠 last 分。"""
    dmins, in_last, pids, out_last = [], [], [], []
    for dmin, order in frames:
        dmin = np.asarray(dmin, dtype=np.int64)
        order = np.asarray(order, dtype=np.int64)
        n = int(dmin.shape[0])
        if n < 1:
            raise ValueError("每帧至少要有一个面片（帧靠 last 分界）")
        if order.shape[0] != n:
            raise ValueError(f"帧内面片数 {n} 与期望顺序 {order.shape[0]} 不符")
        dmins.append(dmin)
        pids.append(order)
        l = np.zeros(n, dtype=np.int64)
        l[-1] = 1
        in_last.append(l)
        out_last.append(l.copy())

    dmin_all = np.concatenate(dmins)
    pid_all = np.concatenate(pids)
    if pid_all.size and (int(pid_all.min()) < 0 or int(pid_all.max()) >= (1 << 14)):
        raise ValueError("面片号超出 14 位")

    stream_in = Stream(
        arg="in",
        fields=list(SORT_IN_FIELDS),
        columns={"dmin": dmin_all, "last": np.concatenate(in_last)},
        source=source_in,
    )
    stream_out = Stream(
        arg="out",
        fields=list(SORT_OUT_FIELDS),
        columns={"pid": pid_all, "last": np.concatenate(out_last)},
        source=source_out,
        mode="ordered",
    )
    return [stream_in], [stream_out]


# --------------------------------------------------------------------------- scenes

_SCENES = {}


def _scene(name: str):
    if not _SCENES:
        from sru.scene.scenes import teapot, torus
        _SCENES.update({"teapot": teapot, "torus": torus})
    return _SCENES[name]()


def _scene_frame(name: str):
    """一个场景在默认机位下的 (dmin, 期望顺序)。"""
    from sru.core import golden, quantize
    from sru.scene.raster import Camera, look_at

    cam = Camera(width=WIDTH, height=HEIGHT,
                 view=look_at(DEFAULT_EYE, DEFAULT_TARGET))
    ctrl_q, index, basis = quantize.quantize_scene(_scene(name))
    cam_q = quantize.quantize_camera(cam, rate=1.0)

    # dmin 的算法照抄 depth_bucket_order 前几行
    view = golden.view_transform(ctrl_q, np.asarray(cam_q.view))
    z = -view[index].reshape(index.shape[0], -1, 3)[..., 2]
    dmin = z.max(axis=1)

    order = golden.depth_bucket_order(ctrl_q, index, cam_q, NB_DEFAULT)
    # 「从 dmin 往后照抄那几行」必须与金模型一致
    direct = order_from_dmin(dmin)
    if not np.array_equal(order, direct):
        raise AssertionError(f"{name}：从 dmin 直接算的顺序与 depth_bucket_order 不同")
    return dmin, direct


def _scenes_export(params: dict):
    frames = [_scene_frame("torus"), _scene_frame("teapot")]
    print(f"depth_sort_scenes 向量：圆环 {frames[0][0].size} 片 + "
          f"茶壶 {frames[1][0].size} 片（默认机位，seed={params['seed']}）", flush=True)
    return _frames_to_streams(frames, source_in=_SOURCE_SCENES_IN,
                              source_out=_SOURCE_OUT)


# --------------------------------------------------------------------------- asset

def _asset_frames():
    """正式资产两个机位下的 (dmin, 期望顺序)。"""
    from sru.core import golden, quantize
    from sru.asset.format import read_sru
    from tools.evaluate_bake import make_camera

    if not ASSET.is_file():
        raise FileNotFoundError(
            f"缺少正式资产 {ASSET.as_posix()}：先按 docs/setup.md 第 3 节生成 "
            f"tmp/mingyue_5000.sru（资产不进仓库）")

    asset = read_sru(ASSET)
    # 照 render_stencil 开头的做法：模板 → 每片 16 个 Bézier 控制点
    term_idx, term_w, _ = golden.build_stencil_terms(
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights)
    ctrl = golden.apply_stencils(
        np.asarray(asset.control_points, dtype=np.int64), term_idx, term_w,
        frac_bits=int(asset.stencil_frac_bits))
    n_patch = int(ctrl.shape[0])
    if n_patch > 16384:
        raise ValueError(f"资产有 {n_patch} 片，超过 PMAX = 16384")
    index = np.arange(n_patch * 16, dtype=np.int64).reshape(n_patch, 4, 4)
    table = ctrl.reshape(n_patch * 16, 3)

    frames = []
    for preset in ("upper", "face"):
        cam = make_camera(preset, WIDTH, HEIGHT)
        cam_q = quantize.quantize_camera(cam, rate=1.0)
        view = golden.view_transform(table, np.asarray(cam_q.view))
        z = -view[index].reshape(n_patch, -1, 3)[..., 2]
        dmin = z.max(axis=1)
        order = golden.depth_bucket_order(table, index, cam_q, NB_DEFAULT)
        if not np.array_equal(order, order_from_dmin(dmin)):
            raise AssertionError(f"资产 {preset}：直接算的顺序与 depth_bucket_order 不同")
        frames.append((dmin, order))
    return frames, n_patch


def _asset_export(params: dict):
    frames, n_patch = _asset_frames()
    neg = [int((f[0] <= 0).sum()) for f in frames]
    print(f"depth_sort_asset 向量：两帧各 {n_patch} 片（upper / face 机位，"
          f"dmin <= 0 的面片 {neg[0]} / {neg[1]} 个，seed={params['seed']}）", flush=True)
    return _frames_to_streams(frames, source_in=_SOURCE_ASSET_IN,
                              source_out=_SOURCE_OUT)


# --------------------------------------------------------------------------- random

def _random_frames(n: int, seed: int):
    """4 帧：随机正数、含负数与 0、单面片、全相同。"""
    if n < 1:
        raise ValueError(f"每帧面片数必须 >= 1：{n}")
    rng = np.random.default_rng(seed)

    f_pos = rng.integers(2000, 40001, n, dtype=np.int64)

    f_neg = rng.integers(-5000, 20001, n, dtype=np.int64)
    # 保证有若干个值相同的面片（含 0 与两端）
    dups = np.array([-5000, -1, 0, 1, 777, 19999], dtype=np.int64)
    k = min(n, 24)
    f_neg[:k] = dups[np.arange(k) % dups.size]

    f_one = np.array([-4096], dtype=np.int64)

    f_same = np.full(n, 12345, dtype=np.int64)

    return [(f_pos, order_from_dmin(f_pos)),
            (f_neg, order_from_dmin(f_neg)),
            (f_one, order_from_dmin(f_one)),
            (f_same, order_from_dmin(f_same))]


def _random_export(params: dict):
    n = int(params["n"])
    seed = int(params["seed"])
    frames = _random_frames(n, seed)
    print(f"depth_sort_random 向量：{len(frames)} 帧 "
          f"({n} + {n} + 1 + {n} 片，seed={seed}；"
          f"第 2 帧含负数、第 3 帧单面片、第 4 帧全相同)", flush=True)
    return _frames_to_streams(frames, source_in=_SOURCE_RANDOM_IN,
                              source_out=_SOURCE_RANDOM_OUT)


# --------------------------------------------------------------------------- 登记

CASES["depth_sort_scenes"] = Case(
    name="depth_sort_scenes",
    top="tb_depth_sort",
    sources=list(_SOURCES),
    export=_scenes_export,
    default_n=0,
)

CASES["depth_sort_asset"] = Case(
    name="depth_sort_asset",
    top="tb_depth_sort",
    sources=list(_SOURCES),
    export=_asset_export,
    default_n=0,
)

CASES["depth_sort_random"] = Case(
    name="depth_sort_random",
    top="tb_depth_sort",
    sources=list(_SOURCES),
    export=_random_export,
    default_n=3000,
)
