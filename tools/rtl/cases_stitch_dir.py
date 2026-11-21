#!/usr/bin/env python
"""缝合的边缓冲目录 `sru_stitch_dir` 的整数模型与仿真用例。

目录管的是**边缓冲的槽位**，不碰顶点数据：
- 槽：顶点存储器每槽 17 个顶点（一个接口片最多 `n + 1 = 17` 个），共 `SLOTS` 个，
  第 s 个槽的基地址是 `s * 17`。空闲槽用先进先出的空闲表管理，复位后依次是
  `0, 1, ..., SLOTS-1`；分配取表头，释放追加到表尾。
- 面片边界（`kind = 0`）按离线邻接表的边号找同一条边上的接口片，`orig` 不同的才配对；
  被几个面片用到的计数 `count` 来自邻接表，`count <= 1` 的边不进缓冲。
- 片内拆分线（`kind = 1`）按 `key_l` 去掉 `orig` 之后的低 21 位（`{axis, m, ss}`）
  找同一条线、`hi` 相反的接口片；线目录是 `LINES` 项的相联表。
- `PATCH_DONE` 把 4 条边里不同的边号各计一次完成，达到 `count` 时按链表顺序释放；
  然后释放全部 `kind = 1` 的槽（按线在相联表里的登记顺序、线内按链表顺序）。
- `FRAME_START` 把全部槽按 `0..SLOTS-1` 放回空闲表，清掉边/线状态与错误标志。
- `QUERY`（`ev = 3`）只看 `key` 的低 16 位（边号），**不改任何状态**：这条边在本帧有
  链表时按链表顺序对每一片（不管 orig）输出一条只有 a 侧字段的查询记录，然后输出
  应答（`npairs` = 查询记录条数）；否则只输出应答。

事件与输出记录的字段定义在本文件前面；与 `sru_stitch_pair` 的端口位宽一致
（n 6、num0 13、e 14、flip 1），槽号乘 17 得到顶点地址（15 位）。

两个用例：

- `stitch_dir_scenes`（默认 `n = 0` = 四个 800x600 机位的全部事件；`n > 0` 时只取前
  n 条事件）：茶壶、圆环、近景茶壶、圆环内部，按 `golden.depth_bucket_order` 的
  提交顺序，四帧连在一起，每帧前一条 `FRAME_START`。事件由 `events_from_prep` 从
  真实 `prep`、邻接表与提交顺序生成（不含 QUERY，向量与加 QUERY 之前逐字节相同）。
- `stitch_dir_random`（默认 20000 条事件，之后再掺入约 15% 的 QUERY）：合成的事件流，
  专门覆盖真实场景里少见或没有的情况：一条边上挂 12 片、`count = 3` 的非流形边、
  同一个面片的两条边是同一个边号、`count <= 1`、槽用光（测试平台顶层
  `tb_stitch_dir_small`，`SLOTS = 24`：17 条线同时打开要占 17 个槽，16 不够同时测
  槽用光与线目录满）、线超过 `LINES`、连续多帧、`PATCH_DONE` 时边上没有任何接口片、
  QUERY 打在本帧用过的边上 / 没用过的边上 / 上一帧用过的边上 / 空链上。期望输出就是
  `StitchDirModel` 逐条执行的结果。

`events_from_prep(prep, table, order)`：按提交顺序走每个原始面片，先发它每个子片的
4 条边（子片顺序与 `prep.subs` 相同，边 0..3），再发 `PATCH_DONE`。被剔除的面片
（`prep.accepted[orig] == False`）只发 `PATCH_DONE`。

跑法：

    python -m tools.rtl_sim stitch_dir_scenes
    python -m tools.rtl_sim stitch_dir_random
    python -m tools.rtl_sim stitch_dir_random --bp 0 --seed 2
    python -m tools.rtl_sim stitch_dir_random --bp 80 --seed 3 --n 3000
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from tools.rtl.cases import CASES, Case, Stream
from tools.rtl.vec import Field

# --------------------------------------------------------------------------- 字段

IN_FIELDS = [
    Field("ev", 2, False),          # 0 = PIECE，1 = PATCH_DONE，2 = FRAME_START
    Field("kind", 1, False),        # PIECE：0 = 面片边界，1 = 片内拆分线
    Field("key", 21, False),        # PIECE：kind 0 是边号（低 16 位），kind 1 是线键
    Field("orig", 14, False),
    Field("hi", 1, False),          # 只对 kind 1
    Field("count", 3, False),       # 只对 kind 0：这条边被几个不同面片用到
    Field("n", 6, False),
    Field("num0", 13, False),
    Field("e", 14, False),
    Field("flip", 1, False),
    Field("key0", 16, False),       # PATCH_DONE 的 4 条边
    Field("key1", 16, False),
    Field("key2", 16, False),
    Field("key3", 16, False),
    Field("count0", 3, False),
    Field("count1", 3, False),
    Field("count2", 3, False),
    Field("count3", 3, False),
]

OUT_FIELDS = [
    Field("rec", 1, False),         # 0 = 配对，1 = 应答
    Field("a_base", 15, False),     # 槽号 × 17
    Field("b_base", 15, False),
    Field("a_n", 6, False),
    Field("b_n", 6, False),
    Field("a_num0", 13, False),
    Field("b_num0", 13, False),
    Field("a_e", 14, False),
    Field("b_e", 14, False),
    Field("a_flip", 1, False),
    Field("b_flip", 1, False),
    Field("a_first", 1, False),     # 边目录恒 1（先到）；线目录取 a 的 hi
    Field("a_orig", 14, False),
    Field("b_orig", 14, False),
    Field("ev", 2, False),          # 应答：原事件类型
    Field("stored", 1, False),
    Field("slot", 10, False),       # 应答：PIECE 且 stored = 1 时有效
    Field("npairs", 11, False),     # 这个事件输出了几条配对
    Field("nfree", 11, False),      # 处理完后空闲表里的槽数
    Field("err_full", 1, False),    # 粘滞到下一个 FRAME_START
    Field("err_lines", 1, False),
]

EV_PIECE = 0
EV_PATCH_DONE = 1
EV_FRAME_START = 2
EV_QUERY = 3

KIND_EDGE = 0
KIND_LINE = 1

SLOTS_DEFAULT = 1024
LINES_DEFAULT = 16
EIDW_DEFAULT = 16

_SOURCE_OUT = "tools.rtl.cases_stitch_dir.StitchDirModel"

_SOURCES = [
    "rtl/src/stitch/sru_stitch_dir.sv",
    "rtl/tb/common/vec_source.sv",
    "rtl/tb/common/vec_sink.sv",
    "rtl/tb/stitch/tb_stitch_dir.sv",
]

WIDTH, HEIGHT = 800, 600
G_Q4 = 64

# --------------------------------------------------------------------------- 事件


@dataclass(frozen=True, slots=True)
class Event:
    """一条输入事件（字段与 `IN_FIELDS` 一一对应）。"""

    ev: int
    kind: int = 0
    key: int = 0
    orig: int = 0
    hi: int = 0
    count: int = 0
    n: int = 0
    num0: int = 0
    e: int = 0
    flip: int = 0
    key0: int = 0
    key1: int = 0
    key2: int = 0
    key3: int = 0
    count0: int = 0
    count1: int = 0
    count2: int = 0
    count3: int = 0


def piece(ev_kind, key, orig, hi, count, n, num0, e, flip) -> Event:
    return Event(EV_PIECE, kind=ev_kind, key=int(key), orig=int(orig),
                 hi=int(hi), count=int(count), n=int(n), num0=int(num0),
                 e=int(e), flip=int(flip))


def query(eid) -> Event:
    """QUERY 事件：只看 key 的低 16 位（边号）。"""
    return Event(EV_QUERY, key=int(eid) & 0xFFFF)


def patch_done(orig, keys, counts) -> Event:
    keys = [int(x) for x in keys]
    counts = [int(x) for x in counts]
    return Event(EV_PATCH_DONE, orig=int(orig),
                 key0=keys[0], key1=keys[1], key2=keys[2], key3=keys[3],
                 count0=counts[0], count1=counts[1],
                 count2=counts[2], count3=counts[3])


def frame_start() -> Event:
    return Event(EV_FRAME_START)


# --------------------------------------------------------------------------- 输出记录


class Rec(NamedTuple):
    """一条输出记录（字段与 `OUT_FIELDS` 一一对应）。"""

    rec: int
    a_base: int
    b_base: int
    a_n: int
    b_n: int
    a_num0: int
    b_num0: int
    a_e: int
    b_e: int
    a_flip: int
    b_flip: int
    a_first: int
    a_orig: int
    b_orig: int
    ev: int
    stored: int
    slot: int
    npairs: int
    nfree: int
    err_full: int
    err_lines: int


def _pair_rec(a_base, b_base, a, b, a_first=1) -> Rec:
    return Rec(0, int(a_base), int(b_base),
               a[0], b[0], a[1], b[1], a[2], b[2], a[3], b[3], int(a_first), a[4], b[4],
               0, 0, 0, 0, 0, 0, 0)


def _query_rec(a_base, a) -> Rec:
    """QUERY 的查询记录：只有 a 侧字段，b 侧与 a_first 全 0。"""
    return Rec(0, int(a_base), 0, a[0], 0, a[1], 0, a[2], 0, a[3], 0, 0, a[4], 0,
               0, 0, 0, 0, 0, 0, 0)


def _ack_rec(ev, stored, slot, npairs, nfree, err_full, err_lines) -> Rec:
    return Rec(1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
               int(ev), int(stored), int(slot), int(npairs), int(nfree),
               int(err_full), int(err_lines))


# --------------------------------------------------------------------------- 整数模型


class StitchDirModel:
    """`sru_stitch_dir` 的纯 Python 整数模型（与 RTL 逐条对应）。

    - 空闲表是 FIFO：`free` 的左端是表头，释放的槽按顺序 append 到右端。
    - 边的状态 `{eid: [used, head, tail, done, chain_len]}`；释放或 `FRAME_START`
      时删掉，等价于 RTL 把帧戳写成 0 / 换一帧。RTL 的帧戳回绕全清只影响周期，
      不影响输出，所以模型不需要逐帧模拟位宽。
    - 线目录是 `LINES` 项的固定表，安装时取最小的空闲下标；释放按登记顺序
      （也就是下标顺序）走。
    - 错误标志粘滞到下一个 `FRAME_START`。
    - `QUERY` 只读边目录的链表，不分配、不挂链、不改任何状态。
    - `peak_slots` / `peak_lines` / `peak_chain` 分别是占用的槽数、相联表里有效的
      线数、单条边或线上同时挂的接口片数的最大值。

    `run(events, ranks)` 逐条执行；`ranks` 是每条事件里接口片的身份（`prep.subs`
    的下标），只用于 `pairs` 与 `build_stream` 的截获结果对照，不在输出记录里。
    """

    def __init__(self, slots: int = SLOTS_DEFAULT, lines: int = LINES_DEFAULT,
                 eidw: int = EIDW_DEFAULT, stamp_bits: int = 8):
        if slots < 1 or slots > 1927:
            raise ValueError(f"SLOTS 必须在 1..1927（15 位地址 = 槽号 × 17）：{slots}")
        if lines < 1:
            raise ValueError(f"LINES 必须 >= 1：{lines}")
        if not 1 <= eidw <= 16:
            raise ValueError(f"EIDW 必须在 1..16：{eidw}")
        self.slots = int(slots)
        self.lines = int(lines)
        self.eidw = int(eidw)
        self.stamp_bits = int(stamp_bits)
        self.reset()

    # -- 状态 ---------------------------------------------------------------
    def reset(self) -> None:
        self.free = deque(range(self.slots))
        self.nfree = self.slots
        self.slot_next = [0] * self.slots
        self.slot_info = [(0, 0, 0, 0, 0)] * self.slots   # (n, num0, e, flip, orig)
        self.slot_hi = [0] * self.slots
        self.slot_rank = [0] * self.slots
        self.edge: dict = {}                              # eid -> [used, head, tail, done, len]
        self.line: list = [None] * self.lines              # [key, used, head, tail, len]
        self.err_full = False
        self.err_lines = False
        self.out: list[Rec] = []
        self.pairs: list[tuple[int, int]] = []             # (a 的 rank, b 的 rank)
        self.peak_slots = 0
        self.peak_lines = 0
        self.peak_chain = 0
        self.n_piece = 0
        self.n_pairs = 0

    # -- 小工具 -------------------------------------------------------------
    def _alloc(self) -> int:
        s = self.free.popleft()
        self.nfree -= 1
        used = self.slots - self.nfree
        if used > self.peak_slots:
            self.peak_slots = used
        return s

    def _release(self, s: int) -> None:
        self.free.append(s)
        self.nfree += 1

    def _release_chain(self, head: int) -> None:
        s = head
        while True:
            nxt = self.slot_next[s]
            self._release(s)
            if nxt == -1:
                break
            s = nxt

    # -- 一个事件 -----------------------------------------------------------
    def step(self, ev: Event, rank: int = -1) -> None:
        if ev.ev == EV_FRAME_START:
            self.free = deque(range(self.slots))
            self.nfree = self.slots
            self.edge.clear()
            self.line = [None] * self.lines
            self.err_full = False
            self.err_lines = False
            self.out.append(_ack_rec(EV_FRAME_START, 0, 0, 0, self.nfree, 0, 0))
            return

        if ev.ev == EV_QUERY:
            self._query(ev)
            return

        if ev.ev == EV_PATCH_DONE:
            self._patch_done(ev)
            self.out.append(_ack_rec(EV_PATCH_DONE, 0, 0, 0, self.nfree,
                                     self.err_full, self.err_lines))
            return

        if ev.ev != EV_PIECE:
            raise ValueError(f"未知事件类型：{ev.ev}")
        self.n_piece += 1
        if ev.kind == KIND_EDGE:
            self._piece_edge(ev, rank)
        elif ev.kind == KIND_LINE:
            self._piece_line(ev, rank)
        else:
            raise ValueError(f"未知接口片类型：{ev.kind}")

    # -- PIECE（面片边界） ---------------------------------------------------
    def _piece_edge(self, ev: Event, rank: int) -> None:
        if ev.count <= 1:
            self.out.append(_ack_rec(EV_PIECE, 0, 0, 0, self.nfree,
                                     self.err_full, self.err_lines))
            return
        if self.nfree == 0:
            self.err_full = True
            self.out.append(_ack_rec(EV_PIECE, 0, 0, 0, self.nfree,
                                     self.err_full, self.err_lines))
            return

        eid = int(ev.key) & 0xFFFF
        ent = self.edge.get(eid)
        s = self._alloc()
        a = (int(ev.n), int(ev.num0), int(ev.e), int(ev.flip), int(ev.orig))
        self.slot_info[s] = a
        self.slot_hi[s] = int(ev.hi)
        self.slot_next[s] = -1

        npairs = 0
        n_buf = 0
        if ent is not None and int(ent[0]):
            p = int(ent[1])
            while p != -1:
                n_buf += 1
                if self.slot_info[p][4] != int(ev.orig):
                    pa = self.slot_info[p]
                    self.out.append(_pair_rec(p * 17, s * 17, pa, a, 1))
                    self.pairs.append((self.slot_rank[p], rank))
                    npairs += 1
                p = self.slot_next[p]

        chain_len = n_buf + 1
        if chain_len > self.peak_chain:
            self.peak_chain = chain_len
        if ent is None or int(ent[0]) == 0:
            if ent is None:
                ent = [1, s, s, 0, chain_len]
                self.edge[eid] = ent
            else:
                ent[0] = 1
                ent[1] = s
                ent[2] = s
                ent[4] = chain_len
        else:
            self.slot_next[int(ent[2])] = s
            ent[2] = s
            ent[4] = chain_len
        self.slot_rank[s] = rank
        self.n_pairs += npairs
        self.out.append(_ack_rec(EV_PIECE, 1, s, npairs, self.nfree,
                                 self.err_full, self.err_lines))

    # -- PIECE（片内拆分线） -------------------------------------------------
    def _piece_line(self, ev: Event, rank: int) -> None:
        if self.nfree == 0:
            self.err_full = True
            self.out.append(_ack_rec(EV_PIECE, 0, 0, 0, self.nfree,
                                     self.err_full, self.err_lines))
            return

        key = int(ev.key) & 0x1FFFFF
        idx = None
        for i, ln in enumerate(self.line):
            if ln is not None and int(ln[0]) == key:
                idx = i
                break
        if idx is None:
            for i, ln in enumerate(self.line):
                if ln is None:
                    idx = i
                    break
            if idx is None:
                self.err_lines = True
                self.out.append(_ack_rec(EV_PIECE, 0, 0, 0, self.nfree,
                                         self.err_full, self.err_lines))
                return
            self.line[idx] = [key, 0, -1, -1, 0]
            n_valid = sum(1 for ln in self.line if ln is not None)
            if n_valid > self.peak_lines:
                self.peak_lines = n_valid

        ln = self.line[idx]
        s = self._alloc()
        a = (int(ev.n), int(ev.num0), int(ev.e), int(ev.flip), int(ev.orig))
        self.slot_info[s] = a
        self.slot_hi[s] = int(ev.hi)
        self.slot_next[s] = -1

        npairs = 0
        n_buf = 0
        if int(ln[1]):
            p = int(ln[2])
            while p != -1:
                n_buf += 1
                if self.slot_hi[p] != int(ev.hi):
                    pa = self.slot_info[p]
                    self.out.append(_pair_rec(p * 17, s * 17, pa, a, self.slot_hi[p]))
                    self.pairs.append((self.slot_rank[p], rank))
                    npairs += 1
                p = self.slot_next[p]

        chain_len = n_buf + 1
        if chain_len > self.peak_chain:
            self.peak_chain = chain_len
        if int(ln[1]) == 0:
            ln[1] = 1
            ln[2] = s
            ln[3] = s
        else:
            self.slot_next[int(ln[3])] = s
            ln[3] = s
        ln[4] = chain_len
        self.slot_rank[s] = rank
        self.n_pairs += npairs
        self.out.append(_ack_rec(EV_PIECE, 1, s, npairs, self.nfree,
                                 self.err_full, self.err_lines))

    # -- QUERY（只读，不改状态） ---------------------------------------------
    def _query(self, ev: Event) -> None:
        eid = int(ev.key) & 0xFFFF
        ent = self.edge.get(eid)
        n = 0
        if ent is not None and int(ent[0]):
            p = int(ent[1])
            while p != -1:
                self.out.append(_query_rec(p * 17, self.slot_info[p]))
                n += 1
                p = self.slot_next[p]
        self.out.append(_ack_rec(EV_QUERY, 0, 0, n, self.nfree,
                                 self.err_full, self.err_lines))

    # -- PATCH_DONE ----------------------------------------------------------
    def _patch_done(self, ev: Event) -> None:
        keys = (ev.key0, ev.key1, ev.key2, ev.key3)
        counts = (ev.count0, ev.count1, ev.count2, ev.count3)
        for i in range(4):
            k = int(keys[i])
            if any(k == int(keys[j]) for j in range(i)):
                continue
            c = int(counts[i])
            if c <= 1:
                continue
            ent = self.edge.get(k)
            done = (0 if ent is None else int(ent[3])) + 1
            if done >= c:
                if ent is not None and int(ent[0]):
                    self._release_chain(int(ent[1]))
                self.edge.pop(k, None)
            elif ent is None:
                self.edge[k] = [0, -1, -1, done, 0]
            else:
                ent[3] = done

        for ln in self.line:
            if ln is not None and int(ln[1]):
                self._release_chain(int(ln[2]))
        self.line = [None] * self.lines

    # -- 批量执行 -----------------------------------------------------------
    def run(self, events, ranks=None) -> list[Rec]:
        base = len(self.out)
        for i, ev in enumerate(events):
            r = -1 if ranks is None else int(ranks[i])
            if r < 0 and ev.ev == EV_PIECE:
                r = i
            self.step(ev, r)
        return self.out[base:]


def _model_factory(slots: int, lines: int) -> StitchDirModel:
    return StitchDirModel(slots=slots, lines=lines)


# --------------------------------------------------------------------------- 从 prep 生成事件


def events_from_prep(prep, table, order):
    """按提交顺序把一帧的 `prep` + 邻接表变成事件流。

    `prep.subs` 的顺序：`fill.prepare` 按处理位置（`order` 里的位置）稳定排序，
    同一原始面片的子片连续，片内是与硬件相同的深度优先顺序；所以从 `prep.subs` 里按 `orig`
    依次取就是提交顺序。被剔除的原始面片没有子片（`prep.accepted[orig] == False`），
    按提交顺序只发一条 `PATCH_DONE`。

    返回 `(events, ranks)`；`ranks[k]` 是第 k 条事件对应的子片下标（`prep.subs`
    的下标，`PATCH_DONE` / `FRAME_START` 为 -1）。调用者负责在每帧前加
    `FRAME_START`（本函数只生成面片事件）。
    """
    from sru.core import stitch_stream

    subs = prep.subs
    n_subs = len(subs)
    eid_tab = np.asarray(table["edge_id"], dtype=np.int64)
    ecount = np.asarray(table["edge_count"], dtype=np.int64)
    n_patch = int(eid_tab.shape[0])
    if order is None:
        order = np.arange(n_patch, dtype=np.int64)
    order = [int(x) for x in np.asarray(order, dtype=np.int64).ravel()]
    if len(set(order)) != len(order):
        raise ValueError("order 里有重复的面片号")
    if any(not (0 <= o < n_patch) for o in order):
        raise ValueError("order 里有越界的面片号")
    if len(order) != n_patch:
        raise ValueError(
            f"order 必须包含全部 {n_patch} 个原始面片，实际 {len(order)} 个")

    max_count = int(ecount.max()) if ecount.size else 0
    if max_count > 7:
        raise ValueError(f"边号的使用计数最大 {max_count}，装不进 3 位字段")
    if n_patch > (1 << 14):
        raise ValueError(f"面片数 {n_patch} 装不进 14 位的 orig")

    events: list[Event] = []
    ranks: list[int] = []
    pos = 0
    for o in order:
        while pos < n_subs and int(subs[pos]["orig"]) == o:
            sub = subs[pos]
            for side in range(4):
                p = stitch_stream._sub_edge_piece(sub, pos, side, table)
                if int(p["kind"]) == KIND_EDGE:
                    eid = int(p["edge_id"])
                    if not 0 <= eid < (1 << 16):
                        raise ValueError(f"边号 {eid} 装不进 16 位")
                    cnt = int(ecount[eid])
                    key = eid
                else:
                    cnt = 0
                    key = int(p["key_l"]) & 0x1FFFFF
                if not 0 <= int(p["n"]) < (1 << 6):
                    raise ValueError(f"n = {p['n']} 装不进 6 位")
                if not 0 <= int(p["num0"]) < (1 << 13):
                    raise ValueError(f"num0 = {p['num0']} 装不进 13 位")
                if not 0 <= int(p["E"]) < (1 << 14):
                    raise ValueError(f"e = {p['E']} 装不进 14 位")
                events.append(piece(p["kind"], key, p["orig"], p["hi"], cnt,
                                    p["n"], p["num0"], p["E"], p["flip"]))
                ranks.append(pos)
            pos += 1
        keys = [int(x) for x in eid_tab[o].tolist()]
        counts = [int(ecount[k]) for k in keys]
        events.append(patch_done(o, keys, counts))
        ranks.append(-1)

    if pos != n_subs:
        raise ValueError(
            f"prep.subs 还有 {n_subs - pos} 个子片没被 order 覆盖"
            "（order 与 prep 的提交顺序不一致？）")
    return events, ranks


# --------------------------------------------------------------------------- 流


def _in_stream(events: list[Event], source: str) -> Stream:
    names = [f.name for f in IN_FIELDS]
    cols = {n: np.fromiter((getattr(e, n) for e in events), dtype=np.int64,
                           count=len(events)) for n in names}
    return Stream(arg="in", fields=list(IN_FIELDS), columns=cols, source=source)


def _out_stream(recs: list[Rec], source: str) -> Stream:
    names = [f.name for f in OUT_FIELDS]
    cols = {n: np.fromiter((getattr(r, n) for r in recs), dtype=np.int64,
                           count=len(recs)) for n in names}
    return Stream(arg="out", fields=list(OUT_FIELDS), columns=cols,
                  source=source, mode="ordered")


# --------------------------------------------------------------------------- 场景用例


def _local_scenes():
    """四个 800x600 机位（与 tmp/stitch_stream/full.py 的取法相同）。"""
    from sru.scene.scenes import teapot, torus

    return [
        ("teapot", teapot, (0.0, 2.2, 4.0), (0.0, 0.0, 0.0)),
        ("torus", torus, (0.0, 2.2, 4.0), (0.0, 0.0, 0.0)),
        ("teapot_close", teapot, (0.0, 1.2, 2.0), (0.0, 0.0, 0.0)),
        ("torus_inside", torus, (1.0, 0.15, 0.0), (0.0, 0.0, 1.0)),
    ]


def _scene_prep(scene, eye, target):
    from sru.core import fill, golden, quantize
    from sru.scene.raster import Camera, look_at

    cam = Camera(width=WIDTH, height=HEIGHT, view=look_at(eye, target))
    ctrl_q, index, basis = quantize.quantize_scene(scene())
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    order = golden.depth_bucket_order(ctrl_q, index, cam_q)
    prep = fill.prepare(ctrl_q, index, basis, cam_q,
                        fill.density_from_g(G_Q4), order=order)
    return prep, order


def _scenes_export(params: dict):
    from sru.core import stitch_stream

    limit = int(params["n"])
    if limit < 0:
        raise ValueError(f"n 不能为负：{limit}")

    events: list[Event] = []
    ranks: list[int] = []
    model = _model_factory(SLOTS_DEFAULT, LINES_DEFAULT)
    for name, scene, eye, target in _local_scenes():
        prep, order = _scene_prep(scene, eye, target)
        table = stitch_stream.edge_table(prep.pc_all)
        evs, rk = events_from_prep(prep, table, order)
        evs = [frame_start()] + evs
        rk = [-1] + rk
        base = len(model.out)
        model.run(evs, rk)
        recs = model.out[base:]
        npairs = sum(1 for r in recs if r.rec == 0)
        acks = sum(1 for r in recs if r.rec == 1)
        print(f"stitch_dir_scenes {name}：事件 {len(evs)}，配对 {npairs}，"
              f"应答 {acks}，帧末空闲 {model.nfree}/{model.slots}，"
              f"面片 {int(prep.accepted.sum())}/{len(order)}，子片 {len(prep.subs)}",
              flush=True)
        events.extend(evs)
        ranks.extend(rk)

    if limit:
        events = events[:limit]
        ranks = ranks[:limit]
        model = _model_factory(SLOTS_DEFAULT, LINES_DEFAULT)
        model.run(events, ranks)

    if not any(e.ev == EV_PIECE for e in events):
        raise ValueError("stitch_dir_scenes：一个接口片事件都没有")

    n_piece = sum(1 for e in events if e.ev == EV_PIECE)
    n_done = sum(1 for e in events if e.ev == EV_PATCH_DONE)
    n_frame = sum(1 for e in events if e.ev == EV_FRAME_START)
    print(f"stitch_dir_scenes 向量：事件 {len(events)}（接口片 {n_piece}、"
          f"PATCH_DONE {n_done}、FRAME_START {n_frame}），输出 {len(model.out)} 条"
          f"（配对 {sum(1 for r in model.out if r.rec == 0)}、"
          f"应答 {sum(1 for r in model.out if r.rec == 1)}）；峰值 槽 "
          f"{model.peak_slots}/{model.slots}、线 {model.peak_lines}/{model.lines}、"
          f"单链 {model.peak_chain}；帧末空闲 {model.nfree}", flush=True)
    return ([_in_stream(events, "tools.rtl.cases_stitch_dir.events_from_prep"
                                "（四个 800x600 机位，depth_bucket_order 顺序）")],
            [_out_stream(model.out, _SOURCE_OUT)])


# --------------------------------------------------------------------------- 随机用例


_COUNT_CHOICES = np.array([0, 1, 1, 1, 2, 2, 2, 3, 3, 4], dtype=np.int64)

SLOTS_SMALL = 24           # 随机用例的测试平台顶层（tb_stitch_dir_small）


def _random_events(n: int, seed: int, slots: int) -> list[Event]:
    """合成 n 条事件：先手工覆盖少见情况，再用随机事件填满。"""
    if n < 1:
        raise ValueError(f"n 必须 >= 1：{n}")
    rng = np.random.default_rng(seed)
    evs: list[Event] = []

    def add(e: Event) -> None:
        evs.append(e)

    # ---- 第 1 帧：手工覆盖 ------------------------------------------------
    add(frame_start())

    # 一条边上挂 12 片（count 字段只有 3 位，这里用 4 表示「至少 4 个面片」）
    e_big = 0x1234
    for k in range(12):
        add(piece(KIND_EDGE, e_big, 1000 + k, 0, 4,
                  int(rng.integers(1, 17)), int(rng.integers(0, 256)),
                  int(rng.integers(1, 9)), int(rng.integers(0, 2))))

    # count = 3 的非流形边（3 个不同 orig）
    e_nm = 0x2345
    for k in range(3):
        add(piece(KIND_EDGE, e_nm, 2000 + k, 0, 3, 1, 0, 1, 0))

    # 同一个面片的两条边是同一个边号（PATCH_DONE 里 key0 == key1）
    e_dup = 0x3456
    add(piece(KIND_EDGE, e_dup, 3000, 0, 2, 1, 0, 1, 0))

    # count <= 1：不分配、不配对，只回应答
    add(piece(KIND_EDGE, 0x4001, 4000, 0, 0, 2, 0, 1, 0))
    add(piece(KIND_EDGE, 0x4002, 4001, 0, 1, 2, 0, 1, 0))

    # 去重：这条边在 4 个槽位里出现两次，两次 PATCH_DONE 才该计满 2。
    # 不去重的话第一次就会释放（下面的 ack 里 nfree 立刻变）。
    add(patch_done(3000, [e_dup, e_dup, 0x3457, 0x3458], [2, 2, 2, 1]))
    add(patch_done(3001, [e_dup, e_dup, 0x3457, 0x3458], [2, 2, 2, 1]))

    # PATCH_DONE 时边上没有任何接口片：两条边各计数一次，再来一次释放
    add(patch_done(4100, [0x5001, 0x5002, 0x5003, 0x5004], [2, 2, 1, 0]))
    add(patch_done(4101, [0x5001, 0x5002, 0x5003, 0x5004], [2, 2, 1, 0]))

    # 释放 12 片的链（count = 4，要 4 条 PATCH_DONE）与 3 片的非流形边
    for _ in range(4):
        add(patch_done(1099, [e_big, e_big, e_big, e_big], [4, 4, 4, 4]))
    for _ in range(3):
        add(patch_done(2099, [e_nm, e_nm, e_nm, e_nm], [3, 3, 3, 3]))

    # 槽用光：占满 slots 个槽，再要一个 -> err_full
    fill_edges = [0x6000 + k for k in range(slots)]
    for k, e in enumerate(fill_edges):
        add(piece(KIND_EDGE, e, 5000 + k, 0, 2, 1, 0, 1, 0))
    add(piece(KIND_EDGE, 0x6F00, 5000, 0, 2, 1, 0, 1, 0))     # err_full

    # 全部释放（每条边 count = 2，4 条一组要两条 PATCH_DONE）
    for g in range(0, slots, 4):
        grp = fill_edges[g:g + 4]
        add(patch_done(5900 + g, grp, [2] * len(grp)))
        add(patch_done(5901 + g, grp, [2] * len(grp)))

    # 线目录：先在同一条线上两侧各一片（配对），再开满 16 条，第 17 条 -> err_lines
    l0 = 0x10000
    add(piece(KIND_LINE, l0, 6000, 0, 0, 2, 0, 1, 0))
    add(piece(KIND_LINE, l0, 6001, 1, 0, 2, 0, 1, 0))
    for k in range(1, LINES_DEFAULT):
        add(piece(KIND_LINE, l0 + k, 6100 + k, k & 1, 0, 1, 0, 1, 0))
    add(piece(KIND_LINE, 0x10000 + LINES_DEFAULT, 7000, 0, 0, 1, 0, 1, 0))

    # 同一条线上再挂 4 片（hi 交替）-> 链长到 6，PATCH_DONE 一次释放
    for k in range(4):
        add(piece(KIND_LINE, l0, 6200 + k, k & 1, 0, 1, 0, 1, 0))
    # 帧末留一条**没释放**的边：它占最后几个槽，下一帧开始时上一帧的链
    # 还在目录里（正确的 RTL 靠帧戳把它忘掉；不比较帧戳的实现会把它带进来）。
    e_stale = 0x1500
    for k in range(3):
        add(piece(KIND_EDGE, e_stale, 8200 + k, 0, 3, 1, 0, 1, 0))
    add(patch_done(6000, [0, 0, 0, 0], [0, 0, 0, 0]))

    # ---- 其余帧：随机混合 ------------------------------------------------
    # 边号只在一小组里循环，面片成组地进来、成组地 PATCH_DONE，槽才能反复用；
    # 否则随机的新边号只进不出，几百条以后全是 err_full，配对数就没了。
    n_frames = 6
    frame_len = max(1, (n - len(evs)) // n_frames)
    pool = [0x8000 + i for i in range(16)]
    first_random_frame = True
    for _fi in range(n_frames):
        if len(evs) >= n:
            break
        add(frame_start())
        if first_random_frame:
            # 上一帧末留下的 e_stale 在这一帧再来一片：帧戳正确时必须当作空链
            add(piece(KIND_EDGE, e_stale, 8300, 0, 3, 1, 0, 1, 0))
            first_random_frame = False
        stop = min(n, len(evs) + frame_len)
        while len(evs) < stop:
            roll = int(rng.integers(0, 100))
            if roll < 55:
                # 一个面片组：4 条边被 npatch（2..4）个面片共用
                npatch = int(rng.integers(2, 5))
                keys = [int(x) for x in rng.choice(pool, size=4, replace=False)]
                counts = [npatch] * 4
                if rng.random() < 0.2:
                    counts[int(rng.integers(0, 4))] = int(rng.integers(0, 2))
                for _p in range(npatch):
                    orig = 100 + int(rng.integers(0, 300))
                    for side in range(4):
                        if len(evs) >= stop:
                            break
                        add(piece(KIND_EDGE, keys[side], orig, 0, counts[side],
                                  int(rng.integers(1, 17)),
                                  int(rng.integers(0, 256)),
                                  int(rng.integers(1, 9)),
                                  int(rng.integers(0, 2))))
                    if rng.random() < 0.3:
                        # 同一面片拆成两个子片：同一 orig 再来一轮
                        for side in range(4):
                            if len(evs) >= stop:
                                break
                            add(piece(KIND_EDGE, keys[side], orig, 0, counts[side],
                                      int(rng.integers(1, 17)),
                                      int(rng.integers(0, 256)),
                                      int(rng.integers(1, 9)),
                                      int(rng.integers(0, 2))))
                    add(patch_done(orig, keys, counts))
            elif roll < 75:
                # 片内拆分线：连续几片、两侧交替，然后 PATCH_DONE 一次释放
                nline = int(rng.integers(1, 4))
                keys = [0x10000 + int(rng.integers(0, 8)) for _ in range(nline)]
                for j in range(int(rng.integers(2, 7))):
                    if len(evs) >= stop:
                        break
                    add(piece(KIND_LINE, keys[j % nline],
                              100 + int(rng.integers(0, 300)), j & 1, 0,
                              int(rng.integers(1, 17)),
                              int(rng.integers(0, 256)),
                              int(rng.integers(1, 9)),
                              int(rng.integers(0, 2))))
                add(patch_done(200, [pool[0], pool[1], pool[2], pool[3]],
                               [0, 0, 0, 0]))
            else:
                # 单条边：同一个边号上 c 片、c 个 orig，然后 c 条 PATCH_DONE 释放
                eid = int(pool[int(rng.integers(0, len(pool)))])
                c = int(rng.integers(2, 5))
                for j in range(c):
                    if len(evs) >= stop:
                        break
                    add(piece(KIND_EDGE, eid, 300 + j, 0, c,
                              int(rng.integers(1, 17)),
                              int(rng.integers(0, 256)),
                              int(rng.integers(1, 9)),
                              int(rng.integers(0, 2))))
                for _ in range(c):
                    if len(evs) >= stop:
                        break
                    add(patch_done(300, [eid, eid, eid, eid], [c, c, c, c]))

    if len(evs) < n:
        # 补齐：随机的 count >= 2 边事件（不保证释放，槽可能用光，正是要测的）
        while len(evs) < n:
            eid = int(pool[int(rng.integers(0, len(pool)))])
            add(piece(KIND_EDGE, eid, int(rng.integers(0, 900)), 0,
                      int(rng.integers(2, 5)),
                      int(rng.integers(1, 17)), int(rng.integers(0, 256)),
                      int(rng.integers(1, 9)), int(rng.integers(0, 2))))
    return evs[:n]


def _add_queries(evs: list[Event], rng) -> list[Event]:
    """在随机事件流里掺入 QUERY（约 15% 的事件）。

    每条事件后面以 18% 的概率插一条 QUERY（18% / 118% ≈ 15%）。边号取自：
    本帧到目前为止用过且 count >= 2 的边（70%）、整个随机流里没用过的边（15%）、
    任意 16 位边号（15%）。另外每帧开头以 40% 的概率查一条上一帧用过的边，
    专门测帧戳（正确的目录必须把它当作空链）。
    """
    unused = [0xE000 + i for i in range(24)]
    out: list[Event] = []
    cur_used: set[int] = set()
    prev_used: set[int] = set()
    for ev in evs:
        out.append(ev)
        if ev.ev == EV_FRAME_START:
            prev_used |= cur_used
            cur_used = set()
            if rng.integers(0, 100) < 40:
                pool = sorted(prev_used) if prev_used else unused
                out.append(query(pool[int(rng.integers(0, len(pool)))]))
            continue
        if ev.ev == EV_PIECE and ev.kind == KIND_EDGE and int(ev.count) >= 2:
            cur_used.add(int(ev.key) & 0xFFFF)
        if rng.integers(0, 100) < 18:
            roll = int(rng.integers(0, 100))
            if roll < 70 and cur_used:
                pool = sorted(cur_used)
                eid = pool[int(rng.integers(0, len(pool)))]
            elif roll < 85:
                eid = unused[int(rng.integers(0, len(unused)))]
            else:
                eid = int(rng.integers(0, 1 << 16))
            out.append(query(eid))
    return out


def _random_export(params: dict):
    n = int(params["n"])
    seed = int(params["seed"])
    slots = SLOTS_SMALL
    lines = LINES_DEFAULT
    evs = _random_events(n, seed, slots)
    evs = _add_queries(evs, np.random.default_rng(seed * 31 + 7))
    model = _model_factory(slots, lines)
    model.run(evs)

    n_piece = sum(1 for e in evs if e.ev == EV_PIECE)
    n_done = sum(1 for e in evs if e.ev == EV_PATCH_DONE)
    n_frame = sum(1 for e in evs if e.ev == EV_FRAME_START)
    n_query = sum(1 for e in evs if e.ev == EV_QUERY)
    n_err_full = sum(1 for r in model.out if r.rec == 1 and r.err_full)
    n_err_lines = sum(1 for r in model.out if r.rec == 1 and r.err_lines)
    n_qrec = sum(r.npairs for r in model.out if r.rec == 1 and r.ev == EV_QUERY)
    print(f"stitch_dir_random 向量：事件 {len(evs)}（接口片 {n_piece}、PATCH_DONE "
          f"{n_done}、FRAME_START {n_frame}、QUERY {n_query}，seed={seed}，SLOTS={slots}，"
          f"LINES={lines}）；输出 {len(model.out)} 条（配对 {model.n_pairs}、查询记录 "
          f"{n_qrec}）；峰值 槽 {model.peak_slots}/{slots}、线 {model.peak_lines}/{lines}、"
          f"单链 {model.peak_chain}；err_full 的应答 {n_err_full} 条、err_lines 的应答 "
          f"{n_err_lines} 条；帧末空闲 {model.nfree}", flush=True)
    if model.peak_chain < 12:
        raise ValueError(f"随机用例没造出 12 片的链：峰值 {model.peak_chain}")
    if model.peak_slots < slots:
        raise ValueError(f"随机用例没把槽用光：峰值 {model.peak_slots}/{slots}")
    if model.peak_lines < lines:
        raise ValueError(f"随机用例没把线目录用满：峰值 {model.peak_lines}/{lines}")
    if n_err_full == 0:
        raise ValueError("随机用例没造出 err_full")
    if n_err_lines == 0:
        raise ValueError("随机用例没造出 err_lines")
    if model.n_pairs == 0:
        raise ValueError("随机用例一对都没配")
    if n_query == 0 or n_qrec == 0:
        raise ValueError("随机用例没造出有查询记录的 QUERY")

    return ([_in_stream(evs, "tools.rtl.cases_stitch_dir._random_events"
                             "（合成事件流，覆盖少见情况 + 掺入 QUERY）")],
            [_out_stream(model.out, _SOURCE_OUT)])


# --------------------------------------------------------------------------- 登记

CASES["stitch_dir_scenes"] = Case(
    name="stitch_dir_scenes",
    top="tb_stitch_dir",
    sources=list(_SOURCES),
    export=_scenes_export,
    default_n=0,
)

CASES["stitch_dir_random"] = Case(
    name="stitch_dir_random",
    top="tb_stitch_dir_small",
    sources=list(_SOURCES),
    export=_random_export,
    default_n=20000,
)
