#!/usr/bin/env python
"""测试核心 `sru_core_test` 与突发写适配 `sru_wr_adapt` 的仿真用例。

测试核心的用例（顶层都是 `tb_core_test`，寄存器口由 `op` 向量驱动，一次仿真里
可以顺序跑多个测试）：

- `core_test_rw`：测试 1（顺序写 + 读回比对），A、B 各 2000 字。
- `core_test_be`：测试 2（部分掩码），A、B 各 600 字。
- `core_test_lat`：测试 3（读延迟），A 上 GAP = 4、B 上 GAP = 0，各 600 字。
- `core_test_frame`：测试 4（测试图案帧），两个不同的 ADDR / SEED；帧缓冲
  30000 个字从 A 路存储模型导出，与 `framebuf.pack_frame(pattern.frame(seed))`
  逐位比较。
- `core_test_fault`：`+fault_be=1` 下测试 2 必须报错且 ERR_ADDR / ERR_INFO /
  ERR_EXP / ERR_GOT 正确；`+fault_bit=<B 路的一个字>` 下测试 1 必须恰好报 1 个
  错字且地址、期望、实际值正确。
- `core_test_abort`：测试 1 中途中止，然后再完整跑一次并通过。

适配单元的用例：

- `wr_adapt_random`：随机突发命令与数据，两侧随机反压；下游命令流与期望逐条比较，
  结束时检查 `err_len` 是否与向量里的坏 `last` 一致。

图案（512 位字与 800×600 帧）来自 `sru.board.pattern`，与 RTL 里的函数逐位对应。
`op` 记录的字段与 op 编号见 `rtl/tb/top/tb_core_test.sv` 文件头。

跑法：

    python -m tools.rtl_sim core_test_rw
    python -m tools.rtl_sim core_test_frame --seed 7 --bp 50
    python -m tools.rtl_sim wr_adapt_random --seed 1 --bp 80
"""

from __future__ import annotations

import numpy as np

from sru.board import pattern
from sru.core import framebuf
from tools.rtl.cases import CASES, Case, Stream
from tools.rtl.vec import Field

# --------------------------------------------------------------------------- 寄存器偏移
R_ID = 0x000
R_CTRL = 0x004
R_TEST = 0x008
R_STATUS = 0x00C
R_ADDR = 0x010
R_COUNT = 0x014
R_SEED = 0x018
R_GAP = 0x01C
R_ERR_WORDS = 0x020
R_ERR_ADDR = 0x024
R_ERR_INFO = 0x028
R_WR_CYCLES = 0x02C
R_RD_CYCLES = 0x030
R_WR_WORDS = 0x034
R_RD_WORDS = 0x038
R_LAT_MIN = 0x03C
R_LAT_MAX = 0x040
R_LAT_SUM_LO = 0x044
R_LAT_SUM_HI = 0x048
R_CLK_HZ = 0x04C
R_ERR_EXP = 0x080
R_ERR_GOT = 0x0C0
R_LAT_HIST = 0x100

ID_VALUE = 0x0001_5401
CLK_HZ = 150_000_000

# 测试 2 的 12 种掩码：0–7 单个 8 字节（第 j 个 8 字节为 1）、8 低 32 字节、
# 9 高 32 字节、10 全 0、11 0xAAAA...
MASKS = [0xFF << (8 * j) for j in range(8)] + [
    0x0000_0000_FFFF_FFFF,
    0xFFFF_FFFF_0000_0000,
    0x0000_0000_0000_0000,
    0xAAAA_AAAA_AAAA_AAAA,
]

M64 = (1 << 64) - 1
M512 = (1 << 512) - 1

# 用例用的地址（字地址；测试平台存储器 2^17 字）
A_BASE = 0x1000
B_BASE = 0x2000
FAULT_BIT_ADDR = B_BASE + 123        # core_test_fault：测试 1 里翻一位的字

# --------------------------------------------------------------------------- op 向量
OP_WRITE = 0
OP_READ = 1
OP_WAIT = 2
OP_DELAY = 3
OP_CHK_LAT = 4
OP_CHK_WORDS = 5
OP_CHK_CYC = 6

OP_FIELDS = [
    Field("op", 3, False),
    Field("addr", 10, False),
    Field("wdata", 32, False),
    Field("exp", 32, False),
    Field("mask", 32, False),
]

FRAME_FIELDS = [Field("data", 512, False)]

OP_SOURCE = ("tools.rtl.cases_core_test.Ops（写 / 读 / 等待完成 / 延时 / 查延迟 / "
             "查字数 / 查拍数）")
FRAME_SOURCE = "sru.core.framebuf.pack_frame(sru.board.pattern.frame)（每 64 字节一个字，小端）"


class Ops:
    """寄存器口操作序列（记录字段见 OP_FIELDS）。"""

    def __init__(self) -> None:
        self.rows: list[tuple[int, int, int, int, int]] = []

    def _add(self, op: int, off: int, wdata: int = 0, exp: int = 0,
             mask: int = 0) -> None:
        if off % 4:
            raise ValueError(f"寄存器偏移 {off:#x} 不是 4 的倍数")
        self.rows.append((op, off // 4, int(wdata) & 0xFFFFFFFF,
                          int(exp) & 0xFFFFFFFF, int(mask) & 0xFFFFFFFF))

    def write(self, off: int, value: int) -> None:
        self._add(OP_WRITE, off, value)

    def read(self, off: int, value: int = 0, mask: int = 0xFFFFFFFF) -> None:
        self._add(OP_READ, off, 0, value, mask)

    def read_any(self, off: int) -> None:
        """读但不比对（时序相关的寄存器）。"""
        self._add(OP_READ, off, 0, 0, 0)

    def wait(self, timeout: int = 2_000_000) -> None:
        self._add(OP_WAIT, 0, timeout)

    def delay(self, cycles: int) -> None:
        self._add(OP_DELAY, 0, cycles)

    def check_lat(self, count: int, max_lat: int = 0) -> None:
        self._add(OP_CHK_LAT, 0, count, max_lat)

    def check_words(self, wr_words: int, rd_words: int) -> None:
        self._add(OP_CHK_WORDS, 0, rd_words, wr_words)

    def check_cycles(self, wr_min: int, rd_min: int) -> None:
        self._add(OP_CHK_CYC, 0, rd_min, wr_min)

    def columns(self) -> dict:
        return {
            "op": np.array([r[0] for r in self.rows], dtype=np.int64),
            "addr": np.array([r[1] for r in self.rows], dtype=np.int64),
            "wdata": np.array([r[2] for r in self.rows], dtype=np.int64),
            "exp": np.array([r[3] for r in self.rows], dtype=np.int64),
            "mask": np.array([r[4] for r in self.rows], dtype=np.int64),
        }


def _merged(pattern_word: int, mask: int) -> int:
    """按字节掩码合并：掩码为 1 的字节取反图案，否则保留原图案。"""
    inv = (~pattern_word) & M512
    m = 0
    for b in range(64):
        if (mask >> b) & 1:
            m |= 0xFF << (8 * b)
    return (pattern_word & (M512 ^ m)) | (inv & m)


def _prologue(ops: Ops) -> None:
    """ID、时钟、复位后的 STATUS。"""
    ops.read(R_ID, ID_VALUE)
    ops.read(R_CLK_HZ, CLK_HZ)
    ops.read(R_STATUS, 0)


def _configure(ops: Ops, test: int, port: int, addr: int, count: int, seed: int,
               gap: int = 0) -> None:
    ops.write(R_TEST, test | (0x10 if port else 0))
    ops.write(R_ADDR, addr)
    ops.write(R_COUNT, count)
    ops.write(R_SEED, seed)
    ops.write(R_GAP, gap)
    ops.read(R_TEST, test | (0x10 if port else 0), mask=0x1F)
    ops.read(R_ADDR, addr, mask=0x01FF_FFFF)
    ops.read(R_COUNT, count)
    ops.read(R_SEED, seed & 0xFFFFFFFF)
    ops.read(R_GAP, gap & 0xFFFFFFFF)


def _start(ops: Ops) -> None:
    ops.write(R_CTRL, 1)
    ops.wait()


def _epilogue(ops: Ops, status: int, wr_words: int, rd_words: int,
              err_words: int = 0, err_addr: int = 0, err_info: int = 0,
              err_exp: int | None = None, err_got: int | None = None,
              wr_cyc_min: int = 0, rd_cyc_min: int = 0) -> None:
    ops.read(R_STATUS, status)
    ops.read(R_ERR_WORDS, err_words)
    ops.read(R_ERR_ADDR, err_addr, mask=0x01FF_FFFF)
    ops.read(R_ERR_INFO, err_info)
    ops.read(R_WR_WORDS, wr_words)
    ops.read(R_RD_WORDS, rd_words)
    ops.read_any(R_WR_CYCLES)
    ops.read_any(R_RD_CYCLES)
    ops.check_words(wr_words, rd_words)
    ops.check_cycles(wr_cyc_min, rd_cyc_min)
    if err_exp is not None and err_got is not None:
        for k in range(16):
            ops.read(R_ERR_EXP + 4 * k, (err_exp >> (32 * k)) & 0xFFFFFFFF)
        for k in range(16):
            ops.read(R_ERR_GOT + 4 * k, (err_got >> (32 * k)) & 0xFFFFFFFF)


def _latency_reads(ops: Ops, count: int, max_lat: int) -> None:
    """读延迟寄存器与 64 项直方图（只做范围检查），再查一致性。"""
    for off in (R_LAT_MIN, R_LAT_MAX, R_LAT_SUM_LO, R_LAT_SUM_HI):
        ops.read_any(off)
    for i in range(64):
        ops.read_any(R_LAT_HIST + 4 * i)
    ops.check_lat(count, max_lat)


# --------------------------------------------------------------------------- 用例导出

def _rw_export(params: dict):
    """测试 1：A、B 各 2000 字。"""
    ops = Ops()
    _prologue(ops)
    for port, base, seed in ((0, A_BASE, 0x1234_5678), (1, B_BASE, 0x0BAD_F00D)):
        _configure(ops, 1, port, base, 2000, seed)
        _start(ops)
        _epilogue(ops, 0x2, 2000, 2000, wr_cyc_min=1999, rd_cyc_min=1999)
    return [_op_stream(ops)], _frame_output([])


def _be_export(params: dict):
    """测试 2：A、B 各 600 字（12 种掩码循环）。"""
    ops = Ops()
    _prologue(ops)
    for port, base, seed in ((0, 0x3000, 0x1111_2222), (1, 0x4000, 0x3333_4444)):
        _configure(ops, 2, port, base, 600, seed)
        _start(ops)
        _epilogue(ops, 0x2, 1200, 600, wr_cyc_min=1199, rd_cyc_min=599)
    return [_op_stream(ops)], _frame_output([])


def _lat_export(params: dict):
    """测试 3：A 上 GAP = 4、B 上 GAP = 0，各 600 字。"""
    ops = Ops()
    _prologue(ops)
    for port, base, seed, gap in ((0, 0x5000, 0x2222_3333, 4),
                                  (1, 0x6000, 0x4444_5555, 0)):
        _configure(ops, 3, port, base, 600, seed, gap=gap)
        _start(ops)
        ops.read(R_STATUS, 0x2)
        ops.read(R_WR_WORDS, 0)
        ops.read(R_RD_WORDS, 600)
        ops.read(R_ERR_WORDS, 0)
        ops.read(R_ERR_ADDR, 0, mask=0x01FF_FFFF)
        ops.read(R_ERR_INFO, 0)
        ops.read_any(R_RD_CYCLES)
        ops.check_words(0, 600)
        ops.check_cycles(0, 599)
        _latency_reads(ops, 600, 40 if gap else 60)
    return [_op_stream(ops)], _frame_output([])


FRAME_TESTS = [(0x1000, 0x0000_1234), (0x9000, 0xA5A5_5A5A)]


def _frame_export(params: dict):
    """测试 4：两帧，不同基址与种子；帧缓冲按 A 路存储模型导出。"""
    ops = Ops()
    _prologue(ops)
    frames = []
    for base, seed in FRAME_TESTS:
        _configure(ops, 4, 0, base, pattern.FRAME_WORDS, seed)
        _start(ops)
        _epilogue(ops, 0x2, pattern.FRAME_WORDS, 0,
                  wr_cyc_min=pattern.FRAME_WORDS - 1)
        frames.append(seed)
    return [_op_stream(ops)], _frame_output(frames)


def _fault_export(params: dict):
    """故障注入：fault_be 下测试 2 报错；fault_bit 下测试 1 恰好 1 个错字。"""
    be_base, be_count, be_seed = 0x3000, 200, 0xDEAD_BEEF
    bit_base, bit_count, bit_seed = 0x2000, 300, 0x0BAD_F00D
    bit_addr = FAULT_BIT_ADDR

    ops = Ops()
    _prologue(ops)

    # 测试 2：掩码不全也按全掩码写，每个字的第一步（全掩码）没问题，第二步写反图案
    # 时把整字写成反图案；期望是按掩码合并。第一个字用掩码序号 0（低 8 字节）。
    pat0 = pattern.word(be_base, be_seed)
    inv0 = (~pat0) & M512
    exp0 = _merged(pat0, MASKS[0])
    _configure(ops, 2, 0, be_base, be_count, be_seed)
    _start(ops)
    _epilogue(ops, 0x6, 2 * be_count, be_count, err_words=be_count,
              err_addr=be_base, err_info=0, err_exp=exp0, err_got=inv0,
              wr_cyc_min=2 * be_count - 1, rd_cyc_min=be_count - 1)

    # 测试 1：fault_bit 的字读回翻最低位，恰好 1 个错字。
    pat = pattern.word(bit_addr, bit_seed)
    _configure(ops, 1, 1, bit_base, bit_count, bit_seed)
    _start(ops)
    _epilogue(ops, 0x6, bit_count, bit_count, err_words=1,
              err_addr=bit_addr, err_info=0, err_exp=pat, err_got=pat ^ 1,
              wr_cyc_min=bit_count - 1, rd_cyc_min=bit_count - 1)

    return [_op_stream(ops)], _frame_output([])


def _abort_export(params: dict):
    """测试 1 中途中止，再完整跑一次。"""
    ops = Ops()
    _prologue(ops)
    _configure(ops, 1, 0, A_BASE, 1000, 0x55AA_55AA)
    ops.write(R_CTRL, 1)
    ops.delay(2000)
    ops.write(R_CTRL, 2)
    ops.wait()
    ops.read(R_STATUS, 0x8)        # 被中止：不忙、没完成、没错误
    ops.read(R_ERR_WORDS, 0)

    _configure(ops, 1, 0, A_BASE, 1000, 0x55AA_55AA)
    _start(ops)
    _epilogue(ops, 0x2, 1000, 1000, wr_cyc_min=999, rd_cyc_min=999)
    return [_op_stream(ops)], _frame_output([])


def _op_stream(ops: Ops) -> Stream:
    return Stream(arg="op", fields=list(OP_FIELDS), columns=ops.columns(),
                  source=OP_SOURCE)


def _frame_output(frames: list[int]) -> list[Stream]:
    """每帧 30000 个 512 位字（小端），按导出顺序拼成一条流。"""
    words: list[int] = []
    for seed in frames:
        raw = framebuf.pack_frame(pattern.frame(seed))
        if len(raw) != pattern.FRAME_WORDS * 64:
            raise ValueError(f"帧字节数 {len(raw)} != {pattern.FRAME_WORDS} × 64")
        words.extend(int.from_bytes(raw[o:o + 64], "little")
                     for o in range(0, len(raw), 64))
    return [Stream(arg="frame", fields=list(FRAME_FIELDS),
                   columns={"data": np.array(words, dtype=object)},
                   source=FRAME_SOURCE, mode="ordered")]


# --------------------------------------------------------------------------- 适配用例

ADAPT_CMD_FIELDS = [
    Field("addr", 25, False),
    Field("len", 7, False),
    Field("bad", 1, False),
]

ADAPT_DAT_FIELDS = [
    Field("data", 512, False),
    Field("last", 1, False),
]

ADAPT_WR_FIELDS = [
    Field("addr", 25, False),
    Field("wdata", 512, False),
    Field("be", 64, False),
]

ADAPT_CMD_SOURCE = "tools.rtl.cases_core_test（随机突发命令；bad = last 位置故意错）"
ADAPT_DAT_SOURCE = "tools.rtl.cases_core_test（每个突发的数据字；last 由 bad 决定）"
ADAPT_WR_SOURCE = "tools.rtl.cases_core_test（期望下游命令：addr 逐字加 1、be 全 1）"


def _rand512(rng) -> int:
    v = 0
    for lane in range(8):
        v |= int(rng.integers(0, 1 << 32)) << (32 * lane)
    return v


def _wr_adapt_export(params: dict):
    """随机突发（含 len = 0 / 127、坏 last 早到 / 缺失）。"""
    n = int(params["n"])
    seed = int(params["seed"])
    if n < 0:
        raise ValueError(f"n 不能为负：{n}")
    rng = np.random.default_rng(seed)

    # (addr, len, bad)；前几条固定边界。
    bursts = [(0x1000, 0, False), (0x2000, 127, False),
              (0x3000, 5, True), (0x4000, 3, True)]
    for _ in range(n):
        addr = (0x0100_0000 + int(rng.integers(0, 0x00F0_0000))) & ~127
        length = int(rng.integers(0, 8))
        k = int(rng.integers(0, 8))          # 1/8 的突发带坏的 last
        bursts.append((addr, length, k == 0))

    cmd_addr, cmd_len, cmd_bad = [], [], []
    dat_data, dat_last = [], []
    wr_addr, wr_wdata, wr_be = [], [], []
    for addr, length, bad in bursts:
        words = [_rand512(rng) for _ in range(length + 1)]
        last = [0] * len(words)
        last[-1] = 1
        if bad:
            if length == 0:
                last[0] = 0                      # 缺失
            elif int(rng.integers(0, 2)) == 0:
                last[0] = 1                      # 早到
                last[-1] = 0
            else:
                last[-1] = 0                     # 缺失
        cmd_addr.append(addr)
        cmd_len.append(length)
        cmd_bad.append(1 if bad else 0)
        dat_data.extend(words)
        dat_last.extend(last)
        for k, w in enumerate(words):
            wr_addr.append(addr + k)
            wr_wdata.append(w)
            wr_be.append(M64)

    cmd_stream = Stream(arg="cmd", fields=list(ADAPT_CMD_FIELDS),
                        columns={"addr": np.array(cmd_addr, dtype=np.int64),
                                 "len": np.array(cmd_len, dtype=np.int64),
                                 "bad": np.array(cmd_bad, dtype=np.int64)},
                        source=ADAPT_CMD_SOURCE)
    dat_stream = Stream(arg="dat", fields=list(ADAPT_DAT_FIELDS),
                        columns={"data": np.array(dat_data, dtype=object),
                                 "last": np.array(dat_last, dtype=np.int64)},
                        source=ADAPT_DAT_SOURCE)
    wr_stream = Stream(arg="wr", fields=list(ADAPT_WR_FIELDS),
                       columns={"addr": np.array(wr_addr, dtype=np.int64),
                                "wdata": np.array(wr_wdata, dtype=object),
                                "be": np.array(wr_be, dtype=np.uint64)},
                       source=ADAPT_WR_SOURCE, mode="ordered")
    print(f"wr_adapt_random 向量：{len(bursts)} 个突发（坏 last {sum(cmd_bad)} 个）、"
          f"{len(wr_addr)} 个字，seed={seed}", flush=True)
    return [cmd_stream, dat_stream], [wr_stream]


# --------------------------------------------------------------------------- 登记

_CORE_SOURCES = [
    "rtl/src/tex/sru_frame_writer.sv",
    "rtl/src/shell/sru_wr_adapt.sv",
    "rtl/src/top/sru_core_test.sv",
    "rtl/tb/common/vec_sink.sv",
    "rtl/tb/top/tb_core_test.sv",
]

CASES["core_test_rw"] = Case(
    name="core_test_rw", top="tb_core_test", sources=list(_CORE_SOURCES),
    export=_rw_export, default_n=2,
)

CASES["core_test_be"] = Case(
    name="core_test_be", top="tb_core_test", sources=list(_CORE_SOURCES),
    export=_be_export, default_n=2,
)

CASES["core_test_lat"] = Case(
    name="core_test_lat", top="tb_core_test", sources=list(_CORE_SOURCES),
    export=_lat_export, default_n=2,
)

CASES["core_test_frame"] = Case(
    name="core_test_frame", top="tb_core_test", sources=list(_CORE_SOURCES),
    export=_frame_export, default_n=2,
)

CASES["core_test_fault"] = Case(
    name="core_test_fault", top="tb_core_test", sources=list(_CORE_SOURCES),
    export=_fault_export, default_n=2,
    plusargs=["+fault_be=1", f"+fault_bit={FAULT_BIT_ADDR}"],
)

CASES["core_test_abort"] = Case(
    name="core_test_abort", top="tb_core_test", sources=list(_CORE_SOURCES),
    export=_abort_export, default_n=1,
)

CASES["wr_adapt_random"] = Case(
    name="wr_adapt_random", top="tb_wr_adapt",
    sources=[
        "rtl/src/shell/sru_wr_adapt.sv",
        "rtl/tb/common/vec_source.sv",
        "rtl/tb/common/vec_sink.sv",
        "rtl/tb/shell/tb_wr_adapt.sv",
    ],
    export=_wr_adapt_export, default_n=64,
)
