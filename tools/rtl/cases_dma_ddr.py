#!/usr/bin/env python
"""DMA ↔ DDR 桥 `sru_dma_ddr` 的仿真用例与 Python 存储模型。

一条记录是一次突发（或一个同步点），字段见 `BURST_FIELDS`：

- `sync = 1`：同步记录，`sync_wr / sync_rd / sync_beats` 是从向量开头累计的期望值
  （发给下游的写命令数、读命令数、已经输出的读数据拍数）。测试平台看到它就等两个方向
  都空闲、下游命令都被收下再继续，所以它之前的写对之后的读一定可见。
- `sync = 0, write = 1`：写突发（`rdm_*`）。`addr`、`n` 是起始字节地址和拍数，`d_i` /
  `be_i` 是第 i 拍的数据和 byteenable。
- `sync = 0, write = 0`：读突发（`wrm_*`）。只用到 `addr`、`n`；期望读数据由本文件的
  `Model` 在向量生成时算出（假定此前的写都已完成），写成 `rd` 期望流（256 位一拍）。

地址：`addr[30:0]` 是路内字节地址，`addr[31]` 选路（0 = A，1 = B）；高 32 位故意填
非零值，验证 DUT 忽略它们。字地址 = `addr[30:6]`，`addr[5]` 选低半 / 高半。

四个用例：

- `dma_ddr_write`：只写。长度 1–16、起点低 / 高半各 1–16 的固定边界突发，再加随机
  突发（全 1 掩码为主，掺整拍 0 和稀疏掩码），地址覆盖 A、B 两路，随机部分按 8 个
  一组洗牌，有意制造乱序到达。
- `dma_ddr_read`：先写一片区域、sync，再读：长度与起点随机，A、B 交替，掺少量读
  未写过的区域（地址图案）。
- `dma_ddr_mixed`：先写读区域、sync，然后读写交错：读只读 sync 之前写好的区域，
  交错期间写的是另一片区域。
- `dma_ddr_rate`：下游不反压、延迟固定 12 拍的速率用例。连续 256 条 16 拍写突发
  （A 路、低半起、全掩码），sync，再连续 256 条 16 拍读突发读同一片。

跑法：

    python -m tools.rtl_sim dma_ddr_write
    python -m tools.rtl_sim dma_ddr_read  --seed 7 --bp 50
    python -m tools.rtl_sim dma_ddr_mixed --seed 23 --bp 80
    python -m tools.rtl_sim dma_ddr_rate  --seed 1 --bp 0
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from tools.rtl.cases import CASES, Case, Stream
from tools.rtl.vec import Field

M25 = (1 << 25) - 1
M32 = (1 << 32) - 1
M64 = (1 << 64) - 1
M256 = (1 << 256) - 1
M512 = (1 << 512) - 1

# 地址高 32 位故意非零：DUT 必须忽略 addr[63:32]。
ADDR_HI = 0x0000_0003_0000_0000

# 25 位字地址的起始区（互不重叠；都远离 2 GiB 边界，正常突发不会跨路）。
WR_BASE = 0x0000_1000        # dma_ddr_write 的字区
RD_BASE = 0x0000_2000        # dma_ddr_read 先写的字区
MIX_R_BASE = 0x0000_3000     # mixed 的读区域（更早的 sync 之前写好）
MIX_W_BASE = 0x0000_3800     # mixed 交错期间写的区域
RATE_BASE = 0x0000_4000      # dma_ddr_rate 的字区

WR_WORDS = 64                # dma_ddr_write 的字区大小
RD_WORDS = 256               # dma_ddr_read 先写多少字
RD_EXTRA = 64                # 读用例里故意读的未写区域
MIX_R_WORDS = 192
MIX_W_WORDS = 192
RATE_BURSTS = 256

BURST_FIELDS = [
    Field("seq", 16, False),
    Field("sync", 1, False),
    Field("write", 1, False),
    Field("addr", 64, False),
    Field("n", 5, False),
] + [Field(f"d_{i}", 256, False) for i in range(16)] + [
    Field(f"be_{i}", 32, False) for i in range(16)
] + [
    Field("sync_wr", 32, False),
    Field("sync_rd", 32, False),
    Field("sync_beats", 32, False),
]

RD_FIELDS = [Field("data", 256, False)]

MEM_FIELDS = [
    Field("addr", 25, False),
    Field("data", 512, False),
]

BURST_SOURCE = ("tools.rtl.cases_dma_ddr（突发序列；写数据与掩码按用例随机）")
RD_SOURCE = ("tools.rtl.cases_dma_ddr.Model（按字节存储模型；未写的字是由地址算出的图案）")
MEM_SOURCE = "tools.rtl.cases_dma_ddr.Model（测试结束时被写过的字）"

M64_MASK = (1 << 64) - 1


# --------------------------------------------------------------------------- 存储模型

def unwritten_lane(addr: int, lane: int) -> int:
    """未写过的 64 位通道图案：与 rtl/tb/shell/tb_dma_ddr.sv 的 pat512 同一个式子。

    x = addr * 0x9E3779B97F4A7C15 + (lane+1) * 0xD1B54A32D192ED03（64 位回绕），
    再 x ^= x >> 31。全是整数运算，不含随机数，所以 RTL 仿真和 Python 侧一致。
    """
    x = (int(addr) * 0x9E3779B97F4A7C15 + (lane + 1) * 0xD1B54A32D192ED03) & M64_MASK
    x ^= x >> 31
    return x


def unwritten_word(addr: int) -> int:
    """未写过的 512 位字：8 个 64 位通道依次接起来（低 64 位是 lane 0）。"""
    word = 0
    for lane in range(8):
        word |= unwritten_lane(addr, lane) << (64 * lane)
    return word


def mask_bits(be: int) -> int:
    """64 位字节掩码展开成 512 位位掩码（第 i 位置 1 表示字节 i 的 8 位全选）。"""
    be = int(be) & M64_MASK
    m = 0
    for i in range(64):
        if (be >> i) & 1:
            m |= 0xFF << (8 * i)
    return m


def merge_word(old: int, wdata: int, be: int) -> int:
    """按字节掩码合并：be[i] 为 1 的字节取 wdata 的对应字节，否则保留 old。"""
    m = mask_bits(be)
    return (int(old) & (M512 ^ m)) | (int(wdata) & m & M512)


def words_covered(n: int, high: int) -> int:
    """一次突发覆盖多少个 DDR 字（也就是发多少条字命令）。

    低半起：ceil(n/2)；高半起：floor(n/2)+1。与 RTL 的合并规则一致：每个覆盖到的字
    恰好一条命令（落单的半拍单独一条）。
    """
    n = int(n)
    if n <= 0:
        raise ValueError(f"突发长度必须 >= 1：{n}")
    return ((int(high) + n - 1) >> 1) + 1


class Storage:
    """一路 DDR 的 512 位字存储模型（字地址 → 512 位整数）。"""

    def __init__(self) -> None:
        self.words: dict[int, int] = {}

    def read(self, addr: int) -> int:
        return self.words.get(int(addr), unwritten_word(int(addr)))

    def write(self, addr: int, wdata: int, be: int) -> None:
        self.words[int(addr)] = merge_word(self.read(addr), wdata, be)


class Model:
    """两路存储 + 累计命令数 + 期望读数据拍。"""

    def __init__(self) -> None:
        self.path = [Storage(), Storage()]
        self.beats: list[int] = []
        self.wr_cmds = 0
        self.rd_cmds = 0

    def write_burst(self, addr: int, n: int, data, be) -> None:
        addr = int(addr) & M32
        high = (addr >> 5) & 1
        for i in range(int(n)):
            a = (addr + 32 * i) & M32
            path = (a >> 31) & 1
            word = (a >> 6) & M25
            half = (a >> 5) & 1
            if half:
                self.path[path].write(word, int(data[i]) << 256, int(be[i]) << 32)
            else:
                self.path[path].write(word, int(data[i]), int(be[i]))
        self.wr_cmds += words_covered(n, high)

    def read_burst(self, addr: int, n: int) -> None:
        addr = int(addr) & M32
        high = (addr >> 5) & 1
        for i in range(int(n)):
            a = (addr + 32 * i) & M32
            path = (a >> 31) & 1
            word = (a >> 6) & M25
            half = (a >> 5) & 1
            value = self.path[path].read(word)
            self.beats.append((value >> 256) if half else (value & M256))
        self.rd_cmds += words_covered(n, high)

    def dump(self) -> list[list[tuple[int, int]]]:
        """两路被写过的字：[[(字地址, 512 位值)], [...]]，每路按地址排序。"""
        out: list[list[tuple[int, int]]] = []
        for path in (0, 1):
            out.append([(addr, self.path[path].words[addr])
                        for addr in sorted(self.path[path].words)])
        return out


# --------------------------------------------------------------------------- 记录

@dataclass
class Burst:
    seq: int
    kind: str                     # "sync" | "write" | "read"
    addr: int = 0                 # 低 32 位字节地址（含路位）
    n: int = 0
    data: list[int] = field(default_factory=list)
    be: list[int] = field(default_factory=list)
    sync_wr: int = 0
    sync_rd: int = 0
    sync_beats: int = 0


def byte_addr(path: int, word: int, half: int) -> int:
    return ((int(path) & 1) << 31) | ((int(word) & M25) << 6) | ((int(half) & 1) << 5)


def _rand256(rng) -> int:
    v = 0
    for lane in range(4):
        v |= int(rng.integers(0, 1 << 64, dtype=np.uint64)) << (64 * lane)
    return v


def _rand_mask(rng) -> int:
    """写掩码：约 78% 全 1、10% 全 0、12% 稀疏。"""
    k = int(rng.integers(0, 100))
    if k < 78:
        return 0xFFFF_FFFF
    if k < 88:
        return 0
    be = 0
    for _ in range(int(rng.integers(1, 8))):
        be |= 1 << int(rng.integers(0, 32))
    return be


def _burst_record(seq: int, kind: str, addr: int, n: int,
                  data: list[int] | None = None, be: list[int] | None = None) -> Burst:
    data = list(data) if data is not None else [0] * 16
    be = list(be) if be is not None else [0] * 16
    if len(data) < 16:
        data += [0] * (16 - len(data))
    if len(be) < 16:
        be += [0] * (16 - len(be))
    return Burst(seq=seq, kind=kind, addr=int(addr) & M32, n=int(n),
                 data=data[:16], be=be[:16])


def _sync_record(seq: int, model: Model) -> Burst:
    return Burst(seq=seq, kind="sync", sync_wr=model.wr_cmds, sync_rd=model.rd_cmds,
                 sync_beats=len(model.beats), data=[0] * 16, be=[0] * 16)


def _random_write_burst(rng, path: int, base: int, words: int, max_words: int) -> tuple:
    """随机写突发的（起始字, 长度, 起点半）。保证不越过给定字区的最后 max_words 个字。"""
    span = max(1, words - max_words + 1)
    word = base + int(rng.integers(0, span))
    n = int(rng.integers(1, 17))
    half = int(rng.integers(0, 2))
    if n > 1 and int(rng.integers(0, 2)) == 0:
        half = 0
    return word, n, half


# --------------------------------------------------------------------------- 向量导出辅助

def _record_columns(records: list[Burst]) -> dict:
    cols = {
        "seq": np.array([r.seq for r in records], dtype=np.int64),
        "sync": np.array([r.kind == "sync" for r in records], dtype=np.int64),
        "write": np.array([r.kind == "write" for r in records], dtype=np.int64),
        "addr": np.array([(ADDR_HI | (r.addr & M32)) if r.kind != "sync" else 0
                          for r in records], dtype=np.uint64),
        "n": np.array([r.n for r in records], dtype=np.int64),
        "sync_wr": np.array([r.sync_wr for r in records], dtype=np.int64),
        "sync_rd": np.array([r.sync_rd for r in records], dtype=np.int64),
        "sync_beats": np.array([r.sync_beats for r in records], dtype=np.int64),
    }
    for i in range(16):
        cols[f"d_{i}"] = np.array([r.data[i] for r in records], dtype=object)
        cols[f"be_{i}"] = np.array([r.be[i] for r in records], dtype=np.uint64)
    return cols


def _streams(records: list[Burst], model: Model, label: str):
    burst_stream = Stream(arg="burst", fields=list(BURST_FIELDS),
                          columns=_record_columns(records), source=BURST_SOURCE)
    rd_stream = Stream(arg="rd", fields=list(RD_FIELDS),
                       columns={"data": np.array(model.beats, dtype=object)},
                       source=RD_SOURCE, mode="ordered")
    dump = model.dump()
    mem_streams = []
    for path, name in ((0, "mem_a"), (1, "mem_b")):
        mem_streams.append(Stream(
            arg=name, fields=list(MEM_FIELDS),
            columns={
                "addr": np.array([d[0] for d in dump[path]], dtype=np.int64),
                "data": np.array([d[1] for d in dump[path]], dtype=object),
            },
            source=MEM_SOURCE, mode="sorted", key=["addr"]))
    n_wr = sum(1 for r in records if r.kind == "write")
    n_rd = sum(1 for r in records if r.kind == "read")
    n_sync = sum(1 for r in records if r.kind == "sync")
    print(f"{label} 向量：记录 {len(records)} 条（写突发 {n_wr}、读突发 {n_rd}、"
          f"sync {n_sync}）；期望读拍 {len(model.beats)}、写命令 {model.wr_cmds}、"
          f"读命令 {model.rd_cmds}；被写过的字 A {len(dump[0])}、B {len(dump[1])}",
          flush=True)
    return [burst_stream], [rd_stream] + mem_streams


def _parse_n(params: dict, default: int) -> int:
    n = int(params.get("n", default))
    if n < 0:
        raise ValueError(f"n 不能为负：{n}")
    return n


def _parse_seed(params: dict) -> int:
    return int(params.get("seed", 1))


# --------------------------------------------------------------------------- dma_ddr_write

def _write_export(params: dict):
    n = _parse_n(params, 400)
    seed = _parse_seed(params)
    rng = np.random.default_rng(seed)
    model = Model()
    recs: list[Burst] = []
    seq = 0

    def add_write(path: int, word: int, half: int, nbeat: int,
                  data=None, be=None) -> None:
        nonlocal seq
        addr = byte_addr(path, word, half)
        if data is None:
            data = [_rand256(rng) for _ in range(nbeat)]
        if be is None:
            be = [_rand_mask(rng) for _ in range(nbeat)]
        recs.append(_burst_record(seq, "write", addr, nbeat, data, be))
        seq += 1
        model.write_burst(addr, nbeat, data, be)

    # 固定边界：长度 1–16 × 起点低 / 高半，两路交替。地址互不重叠，方便看覆盖关系。
    order = 0
    for half in (0, 1):
        for nbeat in range(1, 17):
            path = order % 2
            word = WR_BASE + order * 10
            add_write(path, word, half, nbeat)
            order += 1

    # 随机突发：先按地址顺序造，再按 8 个一组洗牌（乱序到达）。
    rand: list[tuple] = []
    for _ in range(max(0, n)):
        path = int(rng.integers(0, 2))
        word, nbeat, half = _random_write_burst(rng, path, WR_BASE, WR_WORDS, 9)
        rand.append((path, word, half, nbeat))
    for g in range(0, len(rand), 8):
        group = rand[g:g + 8]
        order_idx = np.arange(len(group))
        rng.shuffle(order_idx)
        rand[g:g + 8] = [group[int(i)] for i in order_idx]
    for path, word, half, nbeat in rand:
        add_write(path, word, half, nbeat)

    recs.append(_sync_record(seq, model))
    return _streams(recs, model, "dma_ddr_write")


# --------------------------------------------------------------------------- dma_ddr_read

def _read_export(params: dict):
    n = _parse_n(params, 160)
    seed = _parse_seed(params)
    rng = np.random.default_rng(seed)
    model = Model()
    recs: list[Burst] = []
    seq = 0

    def add_write(path: int, word: int, half: int, nbeat: int) -> None:
        nonlocal seq
        data = [_rand256(rng) for _ in range(nbeat)]
        be = [_rand_mask(rng) for _ in range(nbeat)]
        addr = byte_addr(path, word, half)
        recs.append(_burst_record(seq, "write", addr, nbeat, data, be))
        seq += 1
        model.write_burst(addr, nbeat, data, be)

    def add_read(path: int, word: int, half: int, nbeat: int) -> None:
        nonlocal seq
        addr = byte_addr(path, word, half)
        recs.append(_burst_record(seq, "read", addr, nbeat))
        seq += 1
        model.read_burst(addr, nbeat)

    # 先写：每条突发覆盖 8 个字的倍数，把 RD_WORDS 覆盖一遍；起始半随机。
    words_per = 8
    for path in (0, 1):
        for k in range(0, RD_WORDS, words_per):
            half = int(rng.integers(0, 2))
            nbeat = 16 if half == 0 else 15
            add_write(path, RD_BASE + k, half, nbeat)
    # 再补一些随机半字覆盖，制造部分掩码的旧值。
    for _ in range(max(0, n)):
        path = int(rng.integers(0, 2))
        word, nbeat, half = _random_write_burst(rng, path, RD_BASE, RD_WORDS, 9)
        add_write(path, word, half, nbeat)

    recs.append(_sync_record(seq, model))

    # 读：A、B 交替，长度与起点随机；约 1/8 读未写过的区域（地址图案）。
    for k in range(max(0, n)):
        path = k % 2
        if k % 8 == 7:
            word = RD_BASE + RD_WORDS + int(rng.integers(0, RD_EXTRA))
        else:
            word = RD_BASE + int(rng.integers(0, RD_WORDS - 9))
        nbeat = int(rng.integers(1, 17))
        half = int(rng.integers(0, 2))
        if nbeat == 1:
            half = 0
        add_read(path, word, half, nbeat)

    recs.append(_sync_record(seq, model))
    return _streams(recs, model, "dma_ddr_read")


# --------------------------------------------------------------------------- dma_ddr_mixed

def _mixed_export(params: dict):
    n = _parse_n(params, 120)
    seed = _parse_seed(params)
    rng = np.random.default_rng(seed)
    model = Model()
    recs: list[Burst] = []
    seq = 0

    def add_write(path: int, word: int, half: int, nbeat: int) -> None:
        nonlocal seq
        data = [_rand256(rng) for _ in range(nbeat)]
        be = [_rand_mask(rng) for _ in range(nbeat)]
        addr = byte_addr(path, word, half)
        recs.append(_burst_record(seq, "write", addr, nbeat, data, be))
        seq += 1
        model.write_burst(addr, nbeat, data, be)

    def add_read(path: int, word: int, half: int, nbeat: int) -> None:
        nonlocal seq
        addr = byte_addr(path, word, half)
        recs.append(_burst_record(seq, "read", addr, nbeat))
        seq += 1
        model.read_burst(addr, nbeat)

    # 读区域先写满（sync 之前），之后的读只落在这里。
    for path in (0, 1):
        for k in range(0, MIX_R_WORDS, 8):
            half = int(rng.integers(0, 2))
            add_write(path, MIX_R_BASE + k, half, 16 if half == 0 else 15)
    recs.append(_sync_record(seq, model))

    # 交错：一条写（W 区）一条读（R 区）；写和读的地址段不相交。
    n = max(0, n)
    for k in range(n):
        path = k % 2
        word, nbeat, half = _random_write_burst(rng, path, MIX_W_BASE, MIX_W_WORDS, 9)
        add_write(path, word, half, nbeat)
        word = MIX_R_BASE + int(rng.integers(0, MIX_R_WORDS - 9))
        nbeat = int(rng.integers(1, 17))
        half = int(rng.integers(0, 2))
        if nbeat == 1:
            half = 0
        add_read(path, word, half, nbeat)

    recs.append(_sync_record(seq, model))
    return _streams(recs, model, "dma_ddr_mixed")


# --------------------------------------------------------------------------- dma_ddr_rate

def _rate_export(params: dict):
    rng = np.random.default_rng(_parse_seed(params))
    model = Model()
    recs: list[Burst] = []
    seq = 0

    # 256 条 16 拍写突发：A 路、低半起、地址连续（每条 8 个字），全掩码。
    for k in range(RATE_BURSTS):
        word = RATE_BASE + 8 * k
        data = [_rand256(rng) for _ in range(16)]
        be = [0xFFFF_FFFF] * 16
        addr = byte_addr(0, word, 0)
        recs.append(_burst_record(seq, "write", addr, 16, data, be))
        seq += 1
        model.write_burst(addr, 16, data, be)
    recs.append(_sync_record(seq, model))

    # 256 条 16 拍读突发，读同一片。
    for k in range(RATE_BURSTS):
        addr = byte_addr(0, RATE_BASE + 8 * k, 0)
        recs.append(_burst_record(seq, "read", addr, 16))
        seq += 1
        model.read_burst(addr, 16)

    recs.append(_sync_record(seq, model))
    return _streams(recs, model, "dma_ddr_rate")


# --------------------------------------------------------------------------- 登记

_SOURCES = [
    "rtl/src/shell/sru_dma_ddr.sv",
    "rtl/tb/shell/tb_dma_ddr.sv",
]

CASES["dma_ddr_write"] = Case(
    name="dma_ddr_write",
    top="tb_dma_ddr_write",
    sources=list(_SOURCES),
    export=_write_export,
    default_n=400,
)

CASES["dma_ddr_read"] = Case(
    name="dma_ddr_read",
    top="tb_dma_ddr_read",
    sources=list(_SOURCES),
    export=_read_export,
    default_n=160,
)

CASES["dma_ddr_mixed"] = Case(
    name="dma_ddr_mixed",
    top="tb_dma_ddr_mixed",
    sources=list(_SOURCES),
    export=_mixed_export,
    default_n=120,
)

CASES["dma_ddr_rate"] = Case(
    name="dma_ddr_rate",
    top="tb_dma_ddr_rate",
    sources=list(_SOURCES),
    export=_rate_export,
    default_n=RATE_BURSTS,
)
