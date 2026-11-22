#!/usr/bin/env python
"""z-buffer 拆分单元 `sru_zbuf_split` 的仿真用例。

四个场景：

- `zbuf_split_small`（顶层 `tb_zbuf_split_small`，NPIX = 64、AW = 6）：随机片段流，
  但按「同像素、同深度、同并列键」成组地造，满足拆分单元的前提
  （载荷 [63:48] = clip(depth >> 4, 0, 65535)）：
    * 一半以上的片段与同像素的另一个片段深度相同；
    * 其中一半以上键也相同、只有低 40 位不同（多数会走并列回读）；
    * 少量整个载荷相同（并列相等，不写）。
  还有专门压前递与并列的尾巴：连续几拍写同一像素、中间夹着输的并列、赢的并列、
  并列后紧跟一个要重放的片段、以及隔两拍靠影子前递的序列。期望值整批走金模型
  `sru.core.zbuffer.run_zbuffer`（read_latency=2、pipeline_stages=2、
  forward_depth=4），导出时再断言它等于「每个地址取 (depth, payload) 字典序
  最小」的直接计算。
- `zbuf_split_teapot` / `zbuf_split_torus`（顶层 `tb_zbuf_split_frame`，
  NPIX = 480000、AW = 19）：与 `zbuf_teapot` / `zbuf_torus` **相同的片段流与
  期望**（同一个 `_frame_export`，同一个种子）。导出时核对前提，不满足就报错。
- `zbuf_split_rd`（顶层 `tb_zbuf_split_rd`）：写入同 `zbuf_split_small`，收完后
  用握手随机读口按打乱的顺序把 0..63 全部读一遍，比较时按 addr 排序。

跑法：

    python -m tools.rtl_sim zbuf_split_small
    python -m tools.rtl_sim zbuf_split_small --n 5000 --bp 0 --seed 2
    python -m tools.rtl_sim zbuf_split_teapot --bp 0
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from tools.rtl.cases import CASES, Case
from tools.rtl.cases_zbuf import (
    NPIX_SMALL,
    _SMALL_DEPTHS,
    _SMALL_WRITABLE,
    _check_key_premise,
    _check_order_free,
    _export_for_split,
    _in_stream,
    _out_stream,
)

# --------------------------------------------------------------------------- 公共

_FILL_KEY = 0xF0                    # 填充段的键：比尾巴的 k0/k1/kbig 都大
_M40 = 1 << 40

_SOURCE_SMALL_IN = ("tools.rtl.cases_zbuf_split._split_samples（同像素同深度/同键"
                    "成组 + 连续段落）")
_SOURCE_SMALL_OUT = "sru.core.zbuffer.run_zbuffer"

_SOURCES = [
    "rtl/tb/common/vec_source.sv",
    "rtl/tb/common/vec_sink.sv",
    "rtl/src/fill/sru_zbuf_split.sv",
    "rtl/tb/fill/tb_zbuf_split_ddr.sv",
    "rtl/tb/fill/tb_zbuf_split.sv",
]


def _payload(depth: int, key: int, low40: int) -> int:
    """按拆分单元的前提造 64 位字：[63:48] = clip(depth >> 4), [47:40] = key。"""
    gd = min(max(int(depth) >> 4, 0), 0xFFFF)
    return (gd << 48) | ((int(key) & 0xFF) << 40) | (int(low40) & (_M40 - 1))


def _r40(rng) -> int:
    return int(rng.integers(0, _M40, dtype=np.uint64))


def _big_low(rng) -> int:
    """[2^39, 2^39 + 2^38) 的 40 位值，给「要输的并列」留出更大的值。"""
    return (1 << 39) + _r40(rng) % (1 << 38)


def _tie_stats(addr, depth, payload) -> dict:
    """统计并列比例：同深度、同深度且同键、同深度同键但低 40 位不同、整个载荷相同。"""
    a = np.asarray(addr, dtype=np.int64).tolist()
    d = np.asarray(depth, dtype=np.int64).tolist()
    p = np.asarray(payload, dtype=np.uint64).tolist()
    k = [int(x >> 40) & 0xFF for x in p]
    n = len(a)
    c_depth = Counter(zip(a, d))
    c_key = Counter(zip(a, d, k))
    c_word = Counter(zip(a, d, p))
    same_depth = 0
    same_key = 0
    same_key_diff = 0
    identical = 0
    for i in range(n):
        if c_depth[(a[i], d[i])] >= 2:
            same_depth += 1
            if c_key[(a[i], d[i], k[i])] >= 2:
                same_key += 1
                if c_word[(a[i], d[i], p[i])] == 1:
                    same_key_diff += 1
        if c_word[(a[i], d[i], p[i])] >= 2:
            identical += 1
    return {
        "n": n,
        "same_depth": same_depth,
        "same_key": same_key,
        "same_key_diff": same_key_diff,
        "identical": identical,
    }


def _split_samples(n: int, seed: int):
    """n 条写入：尾巴（并列 / 前递 / 重放）+ 主体（同像素同深度同键的 4–5 条一组）。

    深度只取 `_SMALL_DEPTHS` 的 5 档。每个地址的**最低档** lo = addr % 4 只给尾巴
    用，主体用 lo+1..4 档，这样尾巴的初值（同深度、键更小）一定赢过主体。
    8 个地址永远不写，留作空像素。
    """
    rng = np.random.default_rng(seed)
    if n < 0:
        raise ValueError(f"n 不能为负：{n}")

    writable = [int(x) for x in _SMALL_WRITABLE]
    order = [int(x) for x in rng.permutation(_SMALL_WRITABLE)]

    # ---- 尾巴：每个可写像素一组，组内连续 ----
    tail: list[tuple[int, int, int]] = []
    for idx, a in enumerate(order):
        lo = a % 4
        d = int(_SMALL_DEPTHS[lo + 1])          # 本像素留给尾巴的深度
        d_low = int(_SMALL_DEPTHS[lo])          # 重放组的更小深度
        k0 = 0x10 + (a % 16)                    # 小键
        k1 = k0 + 0x10                          # 比 k0 大、仍 < _FILL_KEY
        kbig = 0xE0 + (a % 16)                  # 比 k0 / k1 都大
        l0 = _r40(rng)
        l1 = _big_low(rng)
        kind = idx % 5
        if kind == 0:
            # 最后一拍是「应该输」的并列：正确结果是 l1；不回读直接当新片段赢、
            # 或者回读时没等前一条写被 DDR 收下（读到更老的 l0 那一版），都会
            # 得到 l2（l2 > l1）。
            l2 = l1 + 1 + (_r40(rng) % 1000)
            tail += [
                (a, d, _payload(d, kbig, l0)),
                (a, d, _payload(d, k0, l1)),
                (a, d, _payload(d, k0, l2)),
            ]
        elif kind == 1:
            # 赢的并列后面紧跟一个深度更小的片段：它必须在并列解决后重放。
            l2 = int(rng.integers(0, l1, dtype=np.uint64))
            l3 = _r40(rng)
            tail += [
                (a, d, _payload(d, kbig, l0)),
                (a, d, _payload(d, k0, l1)),
                (a, d, _payload(d, k0, l2)),
                (a, d_low, _payload(d_low, k0, l3)),
            ]
        elif kind == 2:
            # 两拍连续：后一拍同深度、键更大，只能靠最近一级前递输掉。
            tail += [
                (a, d, _payload(d, k0, l0)),
                (a, d, _payload(d, k1, l1)),
            ]
        elif kind == 3:
            # 两拍之间隔一个别的地址：后一拍要靠影子（第 2 级前递）才输得对。
            b = order[(idx + 1) % len(order)]
            if b == a:
                b = order[(idx + 2) % len(order)]
            lb = _r40(rng)
            tail += [
                (a, d, _payload(d, k0, l0)),
                (b, int(_SMALL_DEPTHS[4]), _payload(int(_SMALL_DEPTHS[4]), _FILL_KEY, lb)),
                (a, d, _payload(d, k1, l1)),
            ]
        else:
            # 赢的并列就是最终结果：不回读 / 保留旧值会留下 l1。
            l2 = int(rng.integers(0, l1, dtype=np.uint64))
            tail += [
                (a, d, _payload(d, kbig, l0)),
                (a, d, _payload(d, k0, l1)),
                (a, d, _payload(d, k0, l2)),
            ]

    if n <= len(tail):
        picked = tail[:n]
        return (np.array([x[0] for x in picked], dtype=np.int64),
                np.array([x[1] for x in picked], dtype=np.int64),
                np.array([x[2] for x in picked], dtype=np.uint64))

    n_fill = n - len(tail)

    # ---- 主体：4 条（有时 5 条，多一条整个载荷相同的）同像素、同深度、同键 ----
    blocks: list[tuple[int, int, int]] = []
    while len(blocks) < n_fill:
        a = int(rng.choice(_SMALL_WRITABLE))
        lo = a % 4
        di = lo + 1 + int(rng.integers(0, 4 - lo))     # lo+1..4，永不碰 lo
        d = int(_SMALL_DEPTHS[di])
        lows = [_r40(rng) for _ in range(4)]
        block = [(a, d, _payload(d, _FILL_KEY, x)) for x in lows]
        if int(rng.integers(0, 20)) == 0:
            block.append(block[0])                     # 少量整个载荷相同
        blocks.extend(block)
    blocks = blocks[:n_fill]

    addr = np.array([x[0] for x in blocks] + [x[0] for x in tail], dtype=np.int64)
    depth = np.array([x[1] for x in blocks] + [x[1] for x in tail], dtype=np.int64)
    payload = np.array([x[2] for x in blocks] + [x[2] for x in tail],
                       dtype=np.uint64)
    return addr, depth, payload


def _split_vector(params: dict, label: str):
    """small / rd 共用的向量生成与金模型核对。"""
    from sru.core.zbuffer import run_zbuffer

    n = int(params["n"])
    seed = int(params["seed"])
    addr, depth, payload = _split_samples(n, seed)
    _check_key_premise(depth, payload, label)
    stats = _tie_stats(addr, depth, payload)

    samples = list(zip(addr.tolist(), depth.tolist(),
                       [int(x) for x in payload.tolist()]))
    mem_depth, mem_payload = run_zbuffer(
        samples, NPIX_SMALL, read_latency=2, pipeline_stages=2, forward_depth=4)
    _check_order_free(addr, depth, payload, mem_depth, mem_payload)
    mem_payload_num = np.array([0 if x is None else int(x) for x in mem_payload],
                               dtype=np.uint64)
    empty = sum(1 for d in mem_depth if d == -1)
    print(f"{label} 向量：{n} 条写入（seed={seed}）；同深度 {stats['same_depth']}、"
          f"同深度同键 {stats['same_key']}、同深度同键不同低 40 位 "
          f"{stats['same_key_diff']}、整个载荷相同 {stats['identical']}；"
          f"空像素 {empty} 个", flush=True)
    return addr, depth, payload, mem_depth, mem_payload_num


def _zbuf_split_small_export(params: dict):
    addr, depth, payload, mem_depth, mem_payload = _split_vector(
        params, "zbuf_split_small")
    return ([_in_stream(addr, depth, payload, _SOURCE_SMALL_IN)],
            [_out_stream(mem_depth, mem_payload, NPIX_SMALL, _SOURCE_SMALL_OUT)])


def _zbuf_split_rd_export(params: dict):
    addr, depth, payload, mem_depth, mem_payload = _split_vector(
        params, "zbuf_split_rd")
    in_stream = _in_stream(addr, depth, payload,
                           "tools.rtl.cases_zbuf_split._split_samples（与 "
                           "zbuf_split_small 相同的写入）")
    out_stream = _out_stream(
        mem_depth, mem_payload, NPIX_SMALL,
        "sru.core.zbuffer.run_zbuffer（全部 64 个地址；握手随机读口按打乱的顺序"
        "读出，比较时按 addr 排序）")
    out_stream.mode = "sorted"
    out_stream.key = ["addr"]
    return [in_stream], [out_stream]


# --------------------------------------------------------------------------- 登记

CASES["zbuf_split_small"] = Case(
    name="zbuf_split_small",
    top="tb_zbuf_split_small",
    sources=list(_SOURCES),
    export=_zbuf_split_small_export,
    default_n=20000,
)

CASES["zbuf_split_rd"] = Case(
    name="zbuf_split_rd",
    top="tb_zbuf_split_rd",
    sources=list(_SOURCES),
    export=_zbuf_split_rd_export,
    default_n=20000,
)

for _name, _scene_name in (("zbuf_split_teapot", "teapot"),
                           ("zbuf_split_torus", "torus")):
    CASES[_name] = Case(
        name=_name,
        top="tb_zbuf_split_frame",
        sources=list(_SOURCES),
        export=_export_for_split(_scene_name, (0.0, 2.2, 4.0), (0.0, 0.0, 0.0)),
        default_n=0,
    )
