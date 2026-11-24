#!/usr/bin/env python
"""DDR 通道单元 `sru_ddr_chan` 的仿真用例与 Python 存储模型。

四个用例：

- `ddr_chan_random`：P、H 各 4000 条随机读写（约一半读），地址集中在各自的
  128 个字上制造写后读；随机掩码含全 0、单字节、全 1。两口地址集合不相交，
  所以结果与两口的相对快慢无关。随机 valid / ready 反压。
- `ddr_chan_cross`：阶段 0 两个口各写自己的地址并读自己的；阶段 1 P 读 H 阶段 0
  写过的地址、H 读 P 阶段 0 写过的地址。测试平台等一个口排空（quiet）之后才
  进下一阶段，所以跨口读到的一定是对方已经落盘的值。
- `ddr_chan_rate`：EMIF 一直 ready、读数据一直收（忽略 +bp）。P 单独 2000 条写
  再 2000 条读，然后 H 同样；测试平台打印两个口各自时钟域里的读写拍数与
  P 口读延迟。
- `ddr_chan_reset`：四个阶段。阶段 0 P 写自己的字、发 32 条被压住不消费的读，
  第 33 条读握手后（延迟 256 拍）拉高 p_rst；H 同时不间断读写。阶段 1 H 读 P 复位前写过的
  地址（核对写是否落盘），P 写新值再读（核对读到的不是复位前的旧数据）。
  阶段 2 / 3 对调角色（h_rst）。

命令流记录（80 字节）：phase / rst / blk / write / addr / wdata / be。
`rst`、`blk` 只用在 reset 用例，含义见 `rtl/tb/shell/tb_ddr_chan.sv` 文件头。

期望读数据由本文件的 `Storage` 给出：512 位字按字节掩码合并；没写过的字是
由地址算出的固定图案（与测试平台的 EMIF 模型同一个式子），不是 X。

跑法：

    python -m tools.rtl_sim ddr_chan_random
    python -m tools.rtl_sim ddr_chan_rate --seed 7 --bp 80
    python -m tools.rtl_sim ddr_chan_reset --seed 23 --bp 50
    python -m tools.rtl_sim ddr_chan_cross --bp 0
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tools.rtl.cases import CASES, Case, Stream
from tools.rtl.vec import Field

M64 = (1 << 64) - 1
M512 = (1 << 512) - 1

# 两个口各用互不相交的地址区（25 位字地址，每路 2 GiB）。上界 2^25 = 0x0200_0000。
P_BASE = 0x0100_0000
H_BASE = 0x0180_0000
SLOTS = 128

CMD_FIELDS = [
    Field("phase", 2, False),
    Field("rst", 1, False),
    Field("blk", 1, False),
    Field("write", 1, False),
    Field("addr", 25, False),
    Field("wdata", 512, False),
    Field("be", 64, False),
]

RD_FIELDS = [Field("data", 512, False)]

CMD_SOURCE = ("tools.rtl.cases_ddr_chan（命令流；写数据与掩码随机）")
RD_SOURCE = "tools.rtl.cases_ddr_chan.Storage（按字节掩码合并，未写的字是由地址算出的图案）"


# --------------------------------------------------------------------------- 存储模型

def unwritten_lane(addr: int, lane: int) -> int:
    """未写过的 64 位通道图案：与 rtl/tb/shell/tb_ddr_chan.sv 的 pat512 同一个式子。

    x = addr * 0x9E3779B97F4A7C15 + (lane+1) * 0xD1B54A32D192ED03（64 位回绕），
    再 x ^= x >> 31。全是整数运算，不含随机数，所以 RTL 仿真和 Python 侧一致。
    """
    x = (int(addr) * 0x9E3779B97F4A7C15 + (lane + 1) * 0xD1B54A32D192ED03) & M64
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
    be = int(be) & M64
    m = 0
    for i in range(64):
        if (be >> i) & 1:
            m |= 0xFF << (8 * i)
    return m


def merge_word(old: int, wdata: int, be: int) -> int:
    """按字节掩码合并：be[i] 为 1 的字节取 wdata 的对应字节，否则保留 old。"""
    m = mask_bits(be)
    return (int(old) & (M512 ^ m)) | (int(wdata) & m & M512)


class Storage:
    """一个 DDR 通道的 512 位字存储模型（字地址 → 512 位整数）。"""

    def __init__(self) -> None:
        self.words: dict[int, int] = {}

    def read(self, addr: int) -> int:
        return self.words.get(int(addr), unwritten_word(int(addr)))

    def write(self, addr: int, wdata: int, be: int) -> None:
        self.words[int(addr)] = merge_word(self.read(addr), wdata, be)

    def apply(self, cmd: "Cmd", out: list | None = None) -> int | None:
        if cmd.write:
            self.write(cmd.addr, cmd.wdata, cmd.be)
            return None
        value = self.read(cmd.addr)
        if out is not None:
            out.append(value)
        return value


# --------------------------------------------------------------------------- 命令流

@dataclass(frozen=True)
class Cmd:
    phase: int
    rst: int
    blk: int
    write: int
    addr: int
    wdata: int = 0
    be: int = 0


def _rand64(rng) -> int:
    return (int(rng.integers(0, 1 << 32)) << 32) | int(rng.integers(0, 1 << 32))


def _rand512(rng) -> int:
    v = 0
    for lane in range(8):
        v |= _rand64(rng) << (64 * lane)
    return v


def _rand_mask(rng) -> int:
    """随机字节掩码：约 8% 全 0、8% 单字节、8% 全 1、8% 低 1–8 字节、其余随机。"""
    k = int(rng.integers(0, 100))
    if k < 8:
        return 0
    if k < 16:
        return 1 << int(rng.integers(0, 64))
    if k < 24:
        return M64
    if k < 32:
        return (1 << int(rng.integers(1, 9))) - 1
    if k < 40:
        # 随机挑 1–8 个字节。
        be = 0
        for _ in range(int(rng.integers(1, 9))):
            be |= 1 << int(rng.integers(0, 64))
        return be
    return _rand64(rng)


def _write_cmd(phase: int, addr: int, wdata: int, be: int, *,
               rst: int = 0, blk: int = 0) -> Cmd:
    return Cmd(phase=phase, rst=rst, blk=blk, write=1, addr=addr, wdata=wdata, be=be)


def _read_cmd(phase: int, addr: int, *, rst: int = 0, blk: int = 0) -> Cmd:
    return Cmd(phase=phase, rst=rst, blk=blk, write=0, addr=addr)


def _random_stream(rng, n: int, base: int, slots: int) -> list[Cmd]:
    """n 条随机读写；前三条写固定掩码（全 0、单字节、全 1）保证覆盖。"""
    cmds: list[Cmd] = []
    fixed = [0, 1 << 17, M64]
    for i, be in enumerate(fixed):
        if len(cmds) >= n:
            break
        addr = base + i * 3
        cmds.append(_write_cmd(0, addr, _rand512(rng), be))
    while len(cmds) < n:
        addr = base + int(rng.integers(0, slots))
        if rng.random() < 0.5:
            cmds.append(_write_cmd(0, addr, _rand512(rng), _rand_mask(rng)))
        else:
            cmds.append(_read_cmd(0, addr))
    return cmds[:n]


def _mixed_stream(rng, n: int, addrs: list[int], phase: int) -> list[Cmd]:
    """在给定地址集合上生成 n 条随机读写。"""
    cmds: list[Cmd] = []
    for _ in range(n):
        addr = addrs[int(rng.integers(0, len(addrs)))]
        if rng.random() < 0.5:
            cmds.append(_write_cmd(phase, addr, _rand512(rng), _rand_mask(rng)))
        else:
            cmds.append(_read_cmd(phase, addr))
    return cmds


# --------------------------------------------------------------------------- 导出辅助

def _cmd_columns(cmds: list[Cmd]) -> dict:
    return {
        "phase": np.array([c.phase for c in cmds], dtype=np.int64),
        "rst": np.array([c.rst for c in cmds], dtype=np.int64),
        "blk": np.array([c.blk for c in cmds], dtype=np.int64),
        "write": np.array([c.write for c in cmds], dtype=np.int64),
        "addr": np.array([c.addr for c in cmds], dtype=np.int64),
        "wdata": np.array([c.wdata for c in cmds], dtype=object),
        "be": np.array([c.be for c in cmds], dtype=np.uint64),
    }


def _streams(p_cmds: list[Cmd], h_cmds: list[Cmd],
             p_exp: list[int], h_exp: list[int], label: str):
    p_stream = Stream(arg="p_cmd", fields=list(CMD_FIELDS),
                      columns=_cmd_columns(p_cmds), source=CMD_SOURCE)
    h_stream = Stream(arg="h_cmd", fields=list(CMD_FIELDS),
                      columns=_cmd_columns(h_cmds), source=CMD_SOURCE)
    p_out = Stream(arg="p_rd", fields=list(RD_FIELDS),
                   columns={"data": np.array(p_exp, dtype=object)},
                   source=RD_SOURCE, mode="ordered")
    h_out = Stream(arg="h_rd", fields=list(RD_FIELDS),
                   columns={"data": np.array(h_exp, dtype=object)},
                   source=RD_SOURCE, mode="ordered")
    p_wr = sum(1 for c in p_cmds if c.write)
    h_wr = sum(1 for c in h_cmds if c.write)
    print(f"{label} 向量：P {len(p_cmds)} 条（写 {p_wr}、读 {len(p_cmds) - p_wr}）、"
          f"H {len(h_cmds)} 条（写 {h_wr}、读 {len(h_cmds) - h_wr}）；"
          f"期望读数据 P {len(p_exp)} 条、H {len(h_exp)} 条", flush=True)
    return [p_stream, h_stream], [p_out, h_out]


# --------------------------------------------------------------------------- 随机用例

def _random_export(params: dict):
    n = int(params["n"])
    seed = int(params["seed"])
    if n < 0:
        raise ValueError(f"n 不能为负：{n}")
    rng = np.random.default_rng(seed)
    mem = Storage()

    p_cmds = _random_stream(rng, n, P_BASE, SLOTS)
    h_cmds = _random_stream(rng, n, H_BASE, SLOTS)

    # 两个口的地址集合不相交，先后应用哪个都不影响结果。
    p_exp: list[int] = []
    h_exp: list[int] = []
    for c in p_cmds:
        mem.apply(c, p_exp)
    for c in h_cmds:
        mem.apply(c, h_exp)
    return _streams(p_cmds, h_cmds, p_exp, h_exp, "ddr_chan_random")


# --------------------------------------------------------------------------- 交叉用例

def _cross_export(params: dict):
    seed = int(params["seed"])
    rng = np.random.default_rng(seed)
    mem = Storage()

    p_addrs = [P_BASE + i for i in range(64)] + [P_BASE + 0x40 + i for i in range(64)]
    h_addrs = [H_BASE + i for i in range(64)] + [H_BASE + 0x40 + i for i in range(64)]

    p_cmds: list[Cmd] = []
    h_cmds: list[Cmd] = []
    p_exp: list[int] = []
    h_exp: list[int] = []

    # 阶段 0：P 写遍自己的 128 个字，再读其中 16 个；H 在自己的 128 个字上混合 200 条。
    for addr in p_addrs:
        p_cmds.append(_write_cmd(0, addr, _rand512(rng), _rand_mask(rng)))
    for addr in p_addrs[:16]:
        p_cmds.append(_read_cmd(0, addr))
    # H 也先写遍自己的 128 个字，再混 72 条读写：阶段 1 互读时两边都确实写过。
    for addr in h_addrs:
        h_cmds.append(_write_cmd(0, addr, _rand512(rng), _rand_mask(rng)))
    h_cmds += _mixed_stream(rng, 72, h_addrs, 0)

    for c in p_cmds:
        mem.apply(c, p_exp)
    for c in h_cmds:
        mem.apply(c, h_exp)

    # 阶段 1：互读对方阶段 0 写过的地址。没有写，两个口互不影响。
    p0 = len(p_cmds)
    h0 = len(h_cmds)
    for addr in h_addrs:
        p_cmds.append(_read_cmd(1, addr))
    for addr in p_addrs:
        h_cmds.append(_read_cmd(1, addr))
    for c in p_cmds[p0:]:
        mem.apply(c, p_exp)
    for c in h_cmds[h0:]:
        mem.apply(c, h_exp)
    return _streams(p_cmds, h_cmds, p_exp, h_exp, "ddr_chan_cross")


# --------------------------------------------------------------------------- 速率用例

RATE_N = 2000


def _rate_export(params: dict):
    seed = int(params["seed"])
    rng = np.random.default_rng(seed)
    mem = Storage()
    n = RATE_N

    p_addrs = [P_BASE + i for i in range(n)]
    h_addrs = [H_BASE + i for i in range(n)]

    p_cmds: list[Cmd] = []
    h_cmds: list[Cmd] = []
    p_exp: list[int] = []
    h_exp: list[int] = []

    # P（阶段 0）：连续 2000 条全掩码写，再连续 2000 条读。
    for addr in p_addrs:
        p_cmds.append(_write_cmd(0, addr, _rand512(rng), M64))
    for addr in p_addrs:
        p_cmds.append(_read_cmd(0, addr))
    # H（阶段 1）：同样，在 P 完全排空之后开始。
    for addr in h_addrs:
        h_cmds.append(_write_cmd(1, addr, _rand512(rng), M64))
    for addr in h_addrs:
        h_cmds.append(_read_cmd(1, addr))

    for c in p_cmds:
        mem.apply(c, p_exp)
    for c in h_cmds:
        mem.apply(c, h_exp)
    return _streams(p_cmds, h_cmds, p_exp, h_exp, "ddr_chan_rate")


# --------------------------------------------------------------------------- 复位用例

def _reset_export(params: dict):
    seed = int(params["seed"])
    rng = np.random.default_rng(seed)
    mem = Storage()

    pa0 = [P_BASE + i for i in range(64)]            # 复位前写，H 在阶段 1 读
    pa1 = [P_BASE + 0x100 + i for i in range(64)]    # 复位前写 + 读（读被丢），复位后写新值再读
    pa2 = [P_BASE + 0x200 + i for i in range(64)]    # H 复位期间 P 的混合流
    hb0 = [H_BASE + i for i in range(64)]            # H 阶段 0 的混合流，P 在阶段 3 读
    hb1 = [H_BASE + 0x100 + i for i in range(64)]    # 复位前写 + 读（读被丢），之后 P 读
    hb2 = [H_BASE + 0x200 + i for i in range(64)]    # 复位后写新值再读

    p_cmds: list[Cmd] = []
    h_cmds: list[Cmd] = []
    p_exp: list[int] = []
    h_exp: list[int] = []

    # 阶段 0：P 复位前的写 + 33 条被压住不消费的读（最后一条带 rst）；H 混合 200 条。
    for addr in pa0:
        p_cmds.append(_write_cmd(0, addr, _rand512(rng), _rand_mask(rng)))
    for addr in pa1:
        p_cmds.append(_write_cmd(0, addr, _rand512(rng), _rand_mask(rng)))
    # 32 条被压住不消费的读先填满返回 FIFO（深 32），第 33 条读握手后触发复位；
    # 复位控制延迟 256 拍再拉高，给在途读足够时间返回，读预留少留一个就会溢出。
    for addr in pa1[:32]:
        p_cmds.append(_read_cmd(0, addr, blk=1))
    p_cmds.append(_read_cmd(0, pa1[32], blk=1, rst=1))
    h_cmds += _mixed_stream(rng, 200, hb0, 0)

    # 阶段 0 的模型：P 的预复位读不进期望流；H 的读全部进。
    for c in p_cmds:
        mem.apply(c, None)
    for c in h_cmds:
        mem.apply(c, h_exp)

    # 阶段 1：H 读 P 复位前写的 pa0；P 写 pa1 的新值再读。
    p1 = len(p_cmds)
    h1 = len(h_cmds)
    for addr in pa1:
        p_cmds.append(_write_cmd(1, addr, _rand512(rng), _rand_mask(rng)))
    for addr in pa1:
        p_cmds.append(_read_cmd(1, addr))
    for addr in pa0:
        h_cmds.append(_read_cmd(1, addr))
    for c in p_cmds[p1:]:
        mem.apply(c, p_exp)
    for c in h_cmds[h1:]:
        mem.apply(c, h_exp)

    # 阶段 2：H 复位前的写 + 33 条被压住的读（最后一条带 rst）；P 在 pa2 上混合 200 条。
    p2 = len(p_cmds)
    h2 = len(h_cmds)
    for addr in hb1:
        h_cmds.append(_write_cmd(2, addr, _rand512(rng), _rand_mask(rng)))
    for addr in hb1[:32]:
        h_cmds.append(_read_cmd(2, addr, blk=1))
    h_cmds.append(_read_cmd(2, hb1[32], blk=1, rst=1))
    p_cmds += _mixed_stream(rng, 200, pa2, 2)
    for c in p_cmds[p2:]:
        mem.apply(c, p_exp)
    for c in h_cmds[h2:]:
        mem.apply(c, None)

    # 阶段 3：P 读 H 复位前写的 hb0 / hb1；H 写 hb2 的新值再读。
    p3 = len(p_cmds)
    h3 = len(h_cmds)
    for addr in hb0 + hb1:
        p_cmds.append(_read_cmd(3, addr))
    for addr in hb2:
        h_cmds.append(_write_cmd(3, addr, _rand512(rng), _rand_mask(rng)))
    for addr in hb2:
        h_cmds.append(_read_cmd(3, addr))
    for c in p_cmds[p3:]:
        mem.apply(c, p_exp)
    for c in h_cmds[h3:]:
        mem.apply(c, h_exp)

    return _streams(p_cmds, h_cmds, p_exp, h_exp, "ddr_chan_reset")


# --------------------------------------------------------------------------- 登记

_SOURCES = [
    "rtl/src/shell/sru_sync_bits.sv",
    "rtl/src/shell/sru_afifo.sv",
    "rtl/src/shell/sru_ddr_chan.sv",
    "rtl/tb/shell/tb_ddr_chan.sv",
]

CASES["ddr_chan_random"] = Case(
    name="ddr_chan_random",
    top="tb_ddr_chan_random",
    sources=list(_SOURCES),
    export=_random_export,
    default_n=4000,
)

CASES["ddr_chan_cross"] = Case(
    name="ddr_chan_cross",
    top="tb_ddr_chan_cross",
    sources=list(_SOURCES),
    export=_cross_export,
    default_n=272,
)

CASES["ddr_chan_rate"] = Case(
    name="ddr_chan_rate",
    top="tb_ddr_chan_rate",
    sources=list(_SOURCES),
    export=_rate_export,
    default_n=RATE_N,
)

CASES["ddr_chan_reset"] = Case(
    name="ddr_chan_reset",
    top="tb_ddr_chan_reset",
    sources=list(_SOURCES),
    export=_reset_export,
    default_n=600,
)
