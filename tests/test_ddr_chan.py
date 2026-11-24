"""DDR 通道单元（`sru_ddr_chan`）的 Python 存储模型、用例导出与仿真测试。

三部分：

1. 纯 Python（始终跑，不启动仿真）：`cases_ddr_chan` 的存储模型自测——按字节掩码
   合并、没写过的字是由地址算出的图案、与逐字节的独立实现一致；四个用例的登记
   与向量自洽（命令流字段、地址集合、期望读数据与独立模型一致、交叉/复位用例的
   阶段语义）。
2. 需要 Questa（没有设置 `SRU_RTL_SIM=all`、没有仿真器或仿真器正忙就跳过）：
   四个用例各跑一次（seed 1、bp 50、默认条数），返回 0。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from tools import rtl_sim
from tools.rtl import questa as Q
from tools.rtl.cases import CASES
from tools.rtl.cases_ddr_chan import (
    M64,
    P_BASE,
    RATE_N,
    Storage,
    mask_bits,
    merge_word,
    unwritten_lane,
    unwritten_word,
)

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()
RTL_SIM_LEVEL = os.environ.get("SRU_RTL_SIM", "")

EXPECTED_TOPS = {
    "ddr_chan_random": "tb_ddr_chan_random",
    "ddr_chan_cross": "tb_ddr_chan_cross",
    "ddr_chan_rate": "tb_ddr_chan_rate",
    "ddr_chan_reset": "tb_ddr_chan_reset",
}

M512 = (1 << 512) - 1


# --------------------------------------------------------------------------- 独立参考实现
# 全部按字节列表做，和 cases_ddr_chan.merge_word 的位运算写法不共享代码。

def _pat_byte(addr: int, i: int) -> int:
    return (unwritten_word(addr) >> (8 * i)) & 0xFF


class RefMem:
    """逐字节的参考存储；没写过的字节取图案。"""

    def __init__(self) -> None:
        self.bytes: dict[tuple[int, int], int] = {}

    def read(self, addr: int) -> int:
        word = 0
        for i in range(64):
            b = self.bytes.get((int(addr), i), _pat_byte(int(addr), i))
            word |= b << (8 * i)
        return word

    def write(self, addr: int, wdata: int, be: int) -> None:
        for i in range(64):
            if (int(be) >> i) & 1:
                self.bytes[(int(addr), i)] = (int(wdata) >> (8 * i)) & 0xFF


def _run(cmds, mem, out):
    for c in cmds:
        if c.write:
            mem.write(c.addr, c.wdata, c.be)
        else:
            out.append(mem.read(c.addr))


# --------------------------------------------------------------------------- 存储模型

def test_unwritten_pattern():
    """图案只由地址决定，8 个 64 位通道互不相同，512 位字非 0。"""
    for addr in (0, 1, 0x0100_0000, (1 << 25) - 1):
        w = unwritten_word(addr)
        assert 0 <= w <= M512
        assert w != 0
        lanes = [(w >> (64 * i)) & M64 for i in range(8)]
        assert len(set(lanes)) == 8, (addr, lanes)
        for i, lane in enumerate(lanes):
            assert lane == unwritten_lane(addr, i)
            assert lane != 0
    assert unwritten_word(0) != unwritten_word(1)
    assert unwritten_word(P_BASE) != unwritten_word(P_BASE + 1)
    # 25 位地址的高位也要参与：0 与 2^24 的图案不同。
    assert unwritten_word(0) != unwritten_word(1 << 24)


def test_mask_merge():
    rng = np.random.default_rng(11)
    for _ in range(200):
        old = int.from_bytes(rng.integers(0, 256, 64, dtype=np.uint8).tobytes(), "little")
        new = int.from_bytes(rng.integers(0, 256, 64, dtype=np.uint8).tobytes(), "little")
        be = int(rng.integers(0, 1 << 32)) | (int(rng.integers(0, 1 << 32)) << 32)
        got = merge_word(old, new, be)
        for i in range(64):
            exp = (new >> (8 * i)) & 0xFF if (be >> i) & 1 else (old >> (8 * i)) & 0xFF
            assert (got >> (8 * i)) & 0xFF == exp, (i, be)
    # 掩码 0 什么也不改；全 1 全取新值。
    assert merge_word(0x1234, 0xABCD, 0) == 0x1234
    assert merge_word(0x1234, 0xABCD, M64) == 0xABCD


def test_storage_against_byte_reference():
    rng = np.random.default_rng(5)
    mem = Storage()
    ref = RefMem()
    out, ref_out = [], []
    for _ in range(400):
        addr = P_BASE + int(rng.integers(0, 40))
        if rng.random() < 0.55:
            wdata = int.from_bytes(rng.integers(0, 256, 64, dtype=np.uint8).tobytes(), "little")
            be = int(rng.integers(0, 1 << 32)) | (int(rng.integers(0, 1 << 32)) << 32)
            mem.write(addr, wdata, be)
            ref.write(addr, wdata, be)
        else:
            out.append(mem.read(addr))
            ref_out.append(ref.read(addr))
    assert out == ref_out


def test_mask_bits():
    assert mask_bits(0) == 0
    assert mask_bits(1) == 0xFF
    assert mask_bits(1 << 63) == 0xFF << (8 * 63)
    assert mask_bits(M64) == M512
    # 单字节掩码在 512 位里只占一个字节。
    for i in (0, 7, 17, 63):
        m = mask_bits(1 << i)
        assert m == 0xFF << (8 * i)
        assert bin(m).count("1") == 8


# --------------------------------------------------------------------------- 用例登记

def test_ddr_chan_cases_registered():
    for name, top in EXPECTED_TOPS.items():
        assert name in CASES, f"没有登记用例 {name}"
        case = CASES[name]
        assert case.name == name
        assert case.top == top
        assert case.sources, f"{name} 没有源文件"
        for src in case.sources:
            assert (REPO / src).is_file(), f"{name} 缺少源文件 {src}"
        assert "rtl/src/shell/sru_afifo.sv" in case.sources
        assert "rtl/src/shell/sru_sync_bits.sv" in case.sources
        assert "rtl/src/shell/sru_ddr_chan.sv" in case.sources
        assert "rtl/tb/shell/tb_ddr_chan.sv" in case.sources
    assert CASES["ddr_chan_random"].default_n == 4000
    assert CASES["ddr_chan_rate"].default_n == RATE_N


# --------------------------------------------------------------------------- 向量自洽

def test_random_export():
    ins, exps = CASES["ddr_chan_random"].export({"n": 300, "seed": 1})
    assert [s.arg for s in ins] == ["p_cmd", "h_cmd"]
    assert [s.arg for s in exps] == ["p_rd", "h_rd"]
    p_cols, h_cols = ins[0].columns, ins[1].columns
    assert len(p_cols["addr"]) == 300 and len(h_cols["addr"]) == 300
    # 固定掩码：全 0、单字节、全 1。
    assert int(p_cols["be"][0]) == 0
    assert int(p_cols["be"][1]) == 1 << 17
    assert int(p_cols["be"][2]) == M64
    # 两个口的地址集合不相交。
    p_addrs = {int(a) for a in p_cols["addr"]}
    h_addrs = {int(a) for a in h_cols["addr"]}
    assert p_addrs.isdisjoint(h_addrs)
    assert all(a < (1 << 25) for a in p_addrs | h_addrs)
    # 约一半读。
    p_reads = len(p_cols["addr"]) - int(sum(p_cols["write"]))
    assert 100 < p_reads < 200
    # 期望读数据与独立模型一致。
    cmds = list(zip(
        [int(v) for v in p_cols["phase"]], [int(v) for v in p_cols["rst"]],
        [int(v) for v in p_cols["blk"]], [int(v) for v in p_cols["write"]],
        [int(v) for v in p_cols["addr"]], [int(v) for v in p_cols["wdata"]],
        [int(v) for v in p_cols["be"]]))
    from tools.rtl.cases_ddr_chan import Cmd
    p_cmds = [Cmd(*row) for row in cmds]
    ref = RefMem()
    ref_out: list[int] = []
    _run(p_cmds, ref, ref_out)
    assert len(exps[0].columns["data"]) == len(ref_out)
    assert [int(v) for v in exps[0].columns["data"]] == ref_out


def test_cross_export():
    ins, exps = CASES["ddr_chan_cross"].export({"n": 0, "seed": 3})
    p_cmds = _cmds(ins[0].columns)
    h_cmds = _cmds(ins[1].columns)
    # 阶段 0 各写自己的地址，阶段 1 互读对方的。
    p0_wr = {c.addr for c in p_cmds if c.phase == 0 and c.write}
    h0_wr = {c.addr for c in h_cmds if c.phase == 0 and c.write}
    p1_rd = {c.addr for c in p_cmds if c.phase == 1 and not c.write}
    h1_rd = {c.addr for c in h_cmds if c.phase == 1 and not c.write}
    assert p1_rd == h0_wr, "P 阶段 1 读的应当是 H 阶段 0 写过的地址"
    assert h1_rd == p0_wr, "H 阶段 1 读的应当是 P 阶段 0 写过的地址"
    assert not any(c.write for c in p_cmds if c.phase == 1)
    assert not any(c.write for c in h_cmds if c.phase == 1)
    # 期望值：独立模型。
    ref = RefMem()
    p_out, h_out = [], []
    for phase in (0, 1):
        _run([c for c in p_cmds if c.phase == phase], ref, p_out)
        _run([c for c in h_cmds if c.phase == phase], ref, h_out)
    assert [int(v) for v in exps[0].columns["data"]] == p_out
    assert [int(v) for v in exps[1].columns["data"]] == h_out


def test_rate_export():
    ins, exps = CASES["ddr_chan_rate"].export({"n": 0, "seed": 1})
    p_cmds = _cmds(ins[0].columns)
    h_cmds = _cmds(ins[1].columns)
    assert len(p_cmds) == 2 * RATE_N and len(h_cmds) == 2 * RATE_N
    for cmds, phase in ((p_cmds, 0), (h_cmds, 1)):
        writes = cmds[:RATE_N]
        reads = cmds[RATE_N:]
        assert all(c.write and c.phase == phase for c in writes)
        assert all(not c.write and c.phase == phase for c in reads)
        assert all(c.be == M64 for c in writes)
        assert [c.addr for c in writes] == [c.addr for c in reads]
    # 全掩码写、紧接着读：期望读数据就是写数据。
    assert [int(v) for v in exps[0].columns["data"]] == \
           [c.wdata for c in p_cmds[:RATE_N]]
    assert [int(v) for v in exps[1].columns["data"]] == \
           [c.wdata for c in h_cmds[:RATE_N]]


def test_reset_export():
    ins, exps = CASES["ddr_chan_reset"].export({"n": 0, "seed": 1})
    p_cmds = _cmds(ins[0].columns)
    h_cmds = _cmds(ins[1].columns)

    # P 的复位标记在阶段 0 最后一条读上，前面 16 条都是 blk=1 的读。
    p_rst_idx = [i for i, c in enumerate(p_cmds) if c.rst]
    assert p_rst_idx == [160]
    pre = p_cmds[128:161]
    assert all(c.blk and not c.write and c.phase == 0 for c in pre)
    assert pre[-1].rst == 1
    # H 的复位标记在阶段 2 最后一条读上。
    h_rst_idx = [i for i, c in enumerate(h_cmds) if c.rst]
    assert len(h_rst_idx) == 1
    h_pre = h_cmds[h_rst_idx[0] - 32:h_rst_idx[0] + 1]
    assert all(c.blk and not c.write and c.phase == 2 for c in h_pre)

    # 期望流里没有复位前的读：P 的总读数是 307，期望只有 291 条。
    p_reads = sum(1 for c in p_cmds if not c.write)
    assert len(exps[0].columns["data"]) == p_reads - 33
    h_reads = sum(1 for c in h_cmds if not c.write)
    assert len(exps[1].columns["data"]) == h_reads - 33

    # 阶段 1：H 读 P 复位前写过的 pa0；P 写 pa1 新值再读。
    p_pa0 = {c.addr for c in p_cmds if c.phase == 0 and c.write and c.addr < P_BASE + 0x100}
    h_p1 = [c for c in h_cmds if c.phase == 1]
    assert {c.addr for c in h_p1} == p_pa0
    h_p1_out = [c for c in h_p1 if not c.write]
    assert len(h_p1_out) == 64

    # 用独立模型核对：P 复位前的写全部落盘（H 阶段 1 读到的是它们），
    # P 复位后的读读到的是新值（与复位前同一地址的旧值不同）。
    ref = RefMem()
    pre_p_out: list[int] = []
    _run(p_cmds[:161], ref, pre_p_out)          # 预复位写 + 被丢的读
    p_p1 = [c for c in p_cmds if c.phase == 1]
    p_p1_out: list[int] = []
    _run(p_p1, ref, p_p1_out)
    # 阶段 1 的读期望值。
    p_exp_all = [int(v) for v in exps[0].columns["data"]]
    assert p_exp_all[0:64] == p_p1_out
    # 阶段 3 的 P 读（最后 128 条）是 H 复位前写过的 hb0 + hb1。
    assert len(p_exp_all[-128:]) == 128

    # 预复位 pa1 的旧值与复位后新值至少有一个不同（同一地址）。
    ref2 = RefMem()
    _run(p_cmds[:128], ref2, [])                # 只写 pa0/pa1 的预复位值
    old_vals = [ref2.read(c.addr) for c in p_p1 if not c.write]
    new_vals = [ref.read(c.addr) for c in p_p1 if not c.write]
    assert old_vals != new_vals
    assert sum(1 for a, b in zip(old_vals, new_vals) if a != b) >= 32


def _cmds(cols):
    from tools.rtl.cases_ddr_chan import Cmd
    n = len(cols["addr"])
    return [Cmd(int(cols["phase"][i]), int(cols["rst"][i]), int(cols["blk"][i]),
                int(cols["write"][i]), int(cols["addr"][i]),
                int(cols["wdata"][i]), int(cols["be"][i])) for i in range(n)]


# --------------------------------------------------------------------------- 需要 Questa

def _require_questa() -> None:
    if RTL_SIM_LEVEL != "all":
        pytest.skip("RTL 全量仿真：设置 SRU_RTL_SIM=all")
    if QUESTA is None:
        pytest.skip("没有 Questa")
    try:
        with Q.questa_session(wait_s=0):
            pass
    except Q.QuestaBusy:
        pytest.skip("Questa 正忙")


def test_ddr_chan_random_sim():
    _require_questa()
    assert rtl_sim.run_case("ddr_chan_random", seed=1, bp=50, wait_s=0) == 0


def test_ddr_chan_cross_sim():
    _require_questa()
    assert rtl_sim.run_case("ddr_chan_cross", seed=1, bp=50, wait_s=0) == 0


def test_ddr_chan_rate_sim():
    _require_questa()
    assert rtl_sim.run_case("ddr_chan_rate", seed=1, bp=50, wait_s=0) == 0


def test_ddr_chan_reset_sim():
    _require_questa()
    assert rtl_sim.run_case("ddr_chan_reset", seed=1, bp=50, wait_s=0) == 0
