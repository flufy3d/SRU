#!/usr/bin/env python
"""z-buffer 拆分单元 `sru_zbuf_split` 的仿真用例。

五个场景：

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
  用流式读口一次一个请求、按打乱的顺序把 0..63 全部读一遍，比较时按 addr 排序。
- `zbuf_split_stream`（顶层 `tb_zbuf_stream`）：写入同 `zbuf_split_small`，收完后
  按 `seq` 流的地址序列连续发流式读请求（同字连续、跨字、重复地址、空像素），
  多个请求同时在途；结果按请求顺序与金模型逐条比较。`+bp` 同时控制 sink 的
  随机反压与 seq 源的随机空拍，DDR 模型随机反压、读数据 1–8 拍随机延迟。

跑法：

    python -m tools.rtl_sim zbuf_split_small
    python -m tools.rtl_sim zbuf_split_small --n 5000 --bp 0 --seed 2
    python -m tools.rtl_sim zbuf_split_teapot --bp 0
    python -m tools.rtl_sim zbuf_split_stream --seed 7 --bp 50
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from tools.rtl.cases import CASES, Case, Stream
from tools.rtl.cases_zbuf import (
    NPIX_SMALL,
    _SMALL_DEPTHS,
    _SMALL_EMPTY,
    _SMALL_WRITABLE,
    _check_key_premise,
    _check_order_free,
    _export_for_split,
    _in_stream,
    _out_stream,
)
from tools.rtl.vec import Field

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


def _order_stats(addr, depth, payload) -> dict:
    """按输入顺序数：写命令数、并列回读次数、首次写入（空像素第一次赢）的像素数。

    正确实现按输入顺序处理（并列只把后面的片段原地重放，不改变相对顺序），所以这三个
    数由输入顺序唯一确定：写命令 = 每像素 (深度, 载荷) 严格变小的次数；并列回读 =
    深度与键都与当前值相等的次数；首次写入 = 被写过的像素数。
    """
    cur: dict[int, tuple[int, int]] = {}
    writes = ties = firsts = 0
    for a, d, p in zip(np.asarray(addr, dtype=np.int64).tolist(),
                       np.asarray(depth, dtype=np.int64).tolist(),
                       np.asarray(payload, dtype=np.uint64).tolist()):
        if a not in cur:
            cur[a] = (d, p)
            writes += 1
            firsts += 1
            continue
        cd, cp = cur[a]
        if d < cd:
            cur[a] = (d, p)
            writes += 1
        elif d == cd:
            k = (p >> 40) & 0xFF
            ck = (cp >> 40) & 0xFF
            if k < ck:
                cur[a] = (d, p)
                writes += 1
            elif k == ck:
                ties += 1
                if p < cp:
                    cur[a] = (d, p)
                    writes += 1
    return {"writes": writes, "ties": ties, "firsts": firsts}


_STAT_FIELDS = [
    Field("writes", 32, False),
    Field("ties", 32, False),
    Field("firsts", 32, False),
]


def _stat_stream(addr, depth, payload) -> Stream:
    """写命令数 / 并列回读次数 / 首次写入像素数，各一条记录（金模型按输入顺序数）。

    重放队列少放一项、顺序颠倒、写 FIFO 提前判据少留余量，都会让这三个数中的某一个
    变掉；输出帧本身对片段顺序不敏感（z-buffer 是取最小），单靠输出比较抓不到。
    """
    s = _order_stats(addr, depth, payload)
    return Stream(
        arg="stat",
        fields=list(_STAT_FIELDS),
        columns={
            "writes": np.array([s["writes"]], dtype=np.int64),
            "ties": np.array([s["ties"]], dtype=np.int64),
            "firsts": np.array([s["firsts"]], dtype=np.int64),
        },
        source=("tools.rtl.cases_zbuf_split._order_stats（按输入顺序数："
                "(深度, 载荷) 严格变小的次数、深度与键相等的次数、被写过的像素数）"),
        mode="ordered",
    )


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
        kind = idx % 6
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
        elif kind == 4:
            # 赢的并列就是最终结果：不回读 / 保留旧值会留下 l1。
            l2 = int(rng.integers(0, l1, dtype=np.uint64))
            tail += [
                (a, d, _payload(d, kbig, l0)),
                (a, d, _payload(d, k0, l1)),
                (a, d, _payload(d, k0, l2)),
            ]
        else:
            # 赢的并列后面紧跟同一像素的三条深度递减的片段。s_ready 是寄存器，所以
            # 并列那一拍后面的三条正好都在途（P2 / P1 / 刚握手进来的），重放队列三项
            # 全用上：少放一项最终深度会变大（输出不同）；顺序颠倒则赢的次数从 3
            # 变成 1（TB 的写命令数检查抓到）。d-1 / d-2 / d-3 都大于该像素更低的那一档。
            l2 = int(rng.integers(0, l1, dtype=np.uint64))
            tail += [
                (a, d, _payload(d, kbig, l0)),
                (a, d, _payload(d, k0, l1)),
                (a, d, _payload(d, k0, l2)),
                (a, d - 1, _payload(d - 1, k0, _r40(rng))),
                (a, d - 2, _payload(d - 2, k0, _r40(rng))),
                (a, d - 3, _payload(d - 3, k0, _r40(rng))),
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
            [_out_stream(mem_depth, mem_payload, NPIX_SMALL, _SOURCE_SMALL_OUT),
             _stat_stream(addr, depth, payload)])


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
    return [in_stream], [out_stream, _stat_stream(addr, depth, payload)]


# --------------------------------------------------------------------------- 流式随机读口

_SEQ_FIELDS = [Field("addr", 32, False)]
_STREAM_OUT_FIELDS = [
    Field("addr", 32, False),
    Field("filled", 1, False),
    Field("depth", 28, False),
    Field("payload", 64, False),
]


def _stream_seq(n: int, seed: int) -> np.ndarray:
    """地址序列：同字连续、跨字、重复地址、空像素都覆盖。

    前缀钉住 8 个字的正序 8 像素（同一个字最长的连续段），再接反向 / 重复 /
    跨字 / 空像素的边界段；其余按状态机随机生成：重复、同字内换像素、下一个字、
    任意地址、空像素、上一个字。
    """
    rng = np.random.default_rng(seed + 4242)
    seq: list[int] = []
    for w in range(8):
        seq += list(range(w * 8, w * 8 + 8))
    seq += [7, 8, 0, 63, 63, 63, 32, 33, 31, 24, 0, 56, 1, 2, 3,
            11, 19, 27, 35, 43, 51, 59]
    base = seq[-1]
    while len(seq) < n:
        r = int(rng.integers(0, 6))
        if r == 0:
            a = base                                  # 重复地址
        elif r == 1:
            a = (base & ~7) | int(rng.integers(0, 8))  # 同字内换像素
        elif r == 2:
            a = (base + 8) & 63                        # 下一个字
        elif r == 3:
            a = int(rng.integers(0, 64))               # 任意地址
        elif r == 4:
            a = int(rng.choice(_SMALL_EMPTY))          # 空像素
        else:
            a = (base - 8) & 63                        # 上一个字
        seq.append(int(a))
        base = a
    return np.array(seq[:n], dtype=np.int64)


def _zbuf_stream_export(params: dict):
    addr, depth, payload, mem_depth, mem_payload = _split_vector(
        params, "zbuf_split_stream")
    n = int(params["n"])
    seq_n = min(max(n, 1), 4096)
    seq = _stream_seq(seq_n, int(params["seed"]))
    md = np.asarray(mem_depth, dtype=np.int64)
    mp = np.asarray(mem_payload, dtype=np.uint64)
    filled = md[seq] != -1
    out_depth = np.where(filled, md[seq], 0)
    out_payload = np.zeros(seq_n, dtype=np.uint64)
    out_payload[filled] = mp[seq][filled]
    seq_stream = Stream(
        arg="seq", fields=list(_SEQ_FIELDS), columns={"addr": seq},
        source="tools.rtl.cases_zbuf_split._stream_seq（同字连续 / 跨字 / 重复 / 空像素）")
    out_stream = Stream(
        arg="out", fields=list(_STREAM_OUT_FIELDS),
        columns={"addr": seq, "filled": np.asarray(filled, dtype=np.int64),
                 "depth": out_depth, "payload": out_payload},
        source=("sru.core.zbuffer.run_zbuffer + 按 seq 顺序取每像素的 "
                "(filled, depth, payload)"),
        mode="ordered")
    return ([_in_stream(addr, depth, payload,
                        "tools.rtl.cases_zbuf_split._split_samples（与 "
                        "zbuf_split_small 相同的写入）"), seq_stream],
            [out_stream, _stat_stream(addr, depth, payload)])


# --------------------------------------------------------------------------- 登记

def _zbuf_split_frame_export(scene_name: str, eye, target):
    """整帧用例：在原来的 in / out 之后多输出一条 stat（写命令数 / 并列 / 首次写入）。"""
    base = _export_for_split(scene_name, eye, target)

    def _run(params: dict):
        ins, exps = base(params)
        src = ins[0].columns
        return ins, list(exps) + [_stat_stream(src["addr"], src["depth"],
                                               src["payload"])]
    return _run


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

CASES["zbuf_split_stream"] = Case(
    name="zbuf_split_stream",
    top="tb_zbuf_stream",
    sources=list(_SOURCES),
    export=_zbuf_stream_export,
    default_n=20000,
)

for _name, _scene_name in (("zbuf_split_teapot", "teapot"),
                           ("zbuf_split_torus", "torus")):
    CASES[_name] = Case(
        name=_name,
        top="tb_zbuf_split_frame",
        sources=list(_SOURCES),
        export=_zbuf_split_frame_export(_scene_name, (0.0, 2.2, 4.0), (0.0, 0.0, 0.0)),
        default_n=0,
    )
