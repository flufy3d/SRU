"""DMA ↔ DDR 桥（`sru_dma_ddr`）的 Python 模型、用例导出与仿真测试。

三部分：

1. 纯 Python（始终跑，不启动仿真）：`cases_dma_ddr` 的存储模型自测——按字节掩码合并、
   没写过的字是由地址算出的图案、突发的字覆盖数；四个用例的登记与向量自洽（突发字段、
   同步记录的累计值、期望读数据与独立逐字节模型一致、存储导出与模型一致、混合用例的
   读写地址段不相交、速率用例的条数与拍数）。
2. 需要 Questa（没有设置 `SRU_RTL_SIM=all`、没有仿真器或仿真器正忙就跳过）：
   四个用例各跑一次（seed 1、bp 50、默认条数），返回 0。
3. 完整的 4 用例 × 3 种子 × 3 反压矩阵是手工跑的，数字见 docs/board.md 3.3 节。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from tools import rtl_sim
from tools.rtl import questa as Q
from tools.rtl.cases import CASES
from tools.rtl.cases_dma_ddr import (
    ADDR_HI,
    M25,
    M32,
    RATE_BURSTS,
    Storage,
    byte_addr,
    mask_bits,
    merge_word,
    unwritten_lane,
    unwritten_word,
    words_covered,
)

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()
RTL_SIM_LEVEL = os.environ.get("SRU_RTL_SIM", "")

EXPECTED_TOPS = {
    "dma_ddr_write": "tb_dma_ddr_write",
    "dma_ddr_read": "tb_dma_ddr_read",
    "dma_ddr_mixed": "tb_dma_ddr_mixed",
    "dma_ddr_rate": "tb_dma_ddr_rate",
}

M256 = (1 << 256) - 1
M512 = (1 << 512) - 1


# --------------------------------------------------------------------------- 独立参考实现
# 全部按字节列表做，和 cases_dma_ddr.merge_word 的位运算写法不共享代码。

def _pat_byte(addr: int, i: int) -> int:
    return (unwritten_word(addr) >> (8 * i)) & 0xFF


class RefMem:
    """逐字节的参考存储；没写过的字节取图案。`touched` 记被任何写命令碰过的字。"""

    def __init__(self) -> None:
        self.bytes: dict[tuple[int, int], int] = {}
        self.touched: set[int] = set()

    def read(self, addr: int) -> int:
        word = 0
        for i in range(64):
            b = self.bytes.get((int(addr), i), _pat_byte(int(addr), i))
            word |= b << (8 * i)
        return word

    def write(self, addr: int, wdata: int, be: int) -> None:
        addr = int(addr)
        self.touched.add(addr)
        for i in range(64):
            if (int(be) >> i) & 1:
                self.bytes[(addr, i)] = (int(wdata) >> (8 * i)) & 0xFF


def _split(addr: int) -> tuple[int, int, int]:
    a = int(addr) & M32
    return (a >> 31) & 1, (a >> 6) & M25, (a >> 5) & 1


def _apply_write(ref: list[RefMem], addr: int, n: int, data, be) -> None:
    for i in range(int(n)):
        a = (int(addr) + 32 * i) & M32
        path, word, half = _split(a)
        if half:
            ref[path].write(word, int(data[i]) << 256, int(be[i]) << 32)
        else:
            ref[path].write(word, int(data[i]), int(be[i]))


def _apply_read(ref: list[RefMem], addr: int, n: int) -> list[int]:
    out = []
    for i in range(int(n)):
        a = (int(addr) + 32 * i) & M32
        path, word, half = _split(a)
        value = ref[path].read(word)
        out.append((value >> 256) if half else (value & M256))
    return out


def _burst_columns(stream) -> list[dict]:
    cols = stream.columns
    n = len(cols["seq"])
    return [{
        "seq": int(cols["seq"][i]),
        "sync": int(cols["sync"][i]),
        "write": int(cols["write"][i]),
        "addr": int(cols["addr"][i]),
        "n": int(cols["n"][i]),
        "data": [int(cols[f"d_{k}"][i]) for k in range(16)],
        "be": [int(cols[f"be_{k}"][i]) for k in range(16)],
        "sync_wr": int(cols["sync_wr"][i]),
        "sync_rd": int(cols["sync_rd"][i]),
        "sync_beats": int(cols["sync_beats"][i]),
    } for i in range(n)]


def _replay(records: list[dict]) -> tuple[list[RefMem], list[int], list[dict]]:
    """按记录顺序重放；返回 (两路参考存储, 期望读拍, 每个 sync 的累计值)。"""
    ref = [RefMem(), RefMem()]
    beats: list[int] = []
    syncs: list[dict] = []
    wr_cmds = 0
    rd_cmds = 0
    for r in records:
        if r["sync"]:
            syncs.append({"seq": r["seq"], "wr": wr_cmds, "rd": rd_cmds,
                          "beats": len(beats)})
            continue
        addr = r["addr"] & M32
        half = (addr >> 5) & 1
        if r["write"]:
            _apply_write(ref, addr, r["n"], r["data"], r["be"])
            wr_cmds += words_covered(r["n"], half)
        else:
            beats += _apply_read(ref, addr, r["n"])
            rd_cmds += words_covered(r["n"], half)
    return ref, beats, syncs


# --------------------------------------------------------------------------- 存储模型

def test_unwritten_pattern():
    """图案只由字地址决定，8 个 64 位通道互不相同，512 位字非 0。"""
    for addr in (0, 1, 0x1000, M25 - 1):
        w = unwritten_word(addr)
        assert 0 <= w <= M512
        assert w != 0
        lanes = [(w >> (64 * i)) & ((1 << 64) - 1) for i in range(8)]
        assert len(set(lanes)) == 8, (addr, lanes)
        for i, lane in enumerate(lanes):
            assert lane == unwritten_lane(addr, i)
            assert lane != 0
    assert unwritten_word(0) != unwritten_word(1)
    assert unwritten_word(0) != unwritten_word(1 << 24)


def test_mask_merge():
    rng = np.random.default_rng(11)
    for _ in range(100):
        old = int.from_bytes(rng.integers(0, 256, 64, dtype=np.uint8).tobytes(), "little")
        new = int.from_bytes(rng.integers(0, 256, 64, dtype=np.uint8).tobytes(), "little")
        be = int(rng.integers(0, 1 << 32)) | (int(rng.integers(0, 1 << 32)) << 32)
        got = merge_word(old, new, be)
        for i in range(64):
            exp = (new >> (8 * i)) & 0xFF if (be >> i) & 1 else (old >> (8 * i)) & 0xFF
            assert (got >> (8 * i)) & 0xFF == exp, (i, be)
    assert merge_word(0x1234, 0xABCD, 0) == 0x1234
    assert merge_word(0x1234, 0xABCD, (1 << 64) - 1) == 0xABCD
    assert mask_bits(0) == 0
    assert mask_bits(1) == 0xFF
    assert mask_bits(1 << 63) == 0xFF << (8 * 63)
    assert mask_bits((1 << 64) - 1) == M512


def test_words_covered():
    """字覆盖数 = 逐拍走一遍覆盖到的不同字数。"""
    for high in (0, 1):
        for n in range(1, 17):
            words = set()
            for i in range(n):
                words.add((high + i) >> 1)
            assert words_covered(n, high) == len(words), (n, high)


def test_storage_against_byte_reference():
    rng = np.random.default_rng(5)
    mem = Storage()
    ref = RefMem()
    out, ref_out = [], []
    for _ in range(300):
        addr = 0x1000 + int(rng.integers(0, 40))
        if rng.random() < 0.6:
            wdata = int.from_bytes(rng.integers(0, 256, 64, dtype=np.uint8).tobytes(), "little")
            be = int(rng.integers(0, 1 << 32)) | (int(rng.integers(0, 1 << 32)) << 32)
            mem.write(addr, wdata, be)
            ref.write(addr, wdata, be)
        else:
            out.append(mem.read(addr))
            ref_out.append(ref.read(addr))
    assert out == ref_out
    assert mem.words == {a: ref.read(a) for a in ref.touched}


# --------------------------------------------------------------------------- 用例登记

def test_dma_ddr_cases_registered():
    for name, top in EXPECTED_TOPS.items():
        assert name in CASES, f"没有登记用例 {name}"
        case = CASES[name]
        assert case.name == name
        assert case.top == top
        assert case.sources, f"{name} 没有源文件"
        for src in case.sources:
            assert (REPO / src).is_file(), f"{name} 缺少源文件 {src}"
        assert "rtl/src/shell/sru_dma_ddr.sv" in case.sources
        assert "rtl/tb/shell/tb_dma_ddr.sv" in case.sources
    assert CASES["dma_ddr_write"].default_n == 400
    assert CASES["dma_ddr_read"].default_n == 160
    assert CASES["dma_ddr_mixed"].default_n == 120
    assert CASES["dma_ddr_rate"].default_n == RATE_BURSTS


# --------------------------------------------------------------------------- 向量自洽

def _export(name: str, n: int, seed: int = 1):
    ins, exps = CASES[name].export({"n": n, "seed": seed})
    assert [s.arg for s in ins] == ["burst"]
    assert [s.arg for s in exps] == ["rd", "mem_a", "mem_b"]
    return _burst_columns(ins[0]), exps


def _check_sync_and_replay(records: list[dict], exps) -> None:
    ref, beats, syncs = _replay(records)
    got_beats = [int(v) for v in exps[0].columns["data"]]
    assert got_beats == beats, "期望读拍与独立模型不一致"
    # sync 记录的累计值 = 重放到该处的值。
    rec_syncs = [r for r in records if r["sync"]]
    assert len(rec_syncs) == len(syncs)
    for rec, exp in zip(rec_syncs, syncs):
        assert rec["seq"] == exp["seq"]
        assert (rec["sync_wr"], rec["sync_rd"], rec["sync_beats"]) == \
               (exp["wr"], exp["rd"], exp["beats"])
    # 存储导出 = 独立模型里被碰过的字（逐字节模型的值）。
    for path, stream in ((0, "mem_a"), (1, "mem_b")):
        dump = exps[1 + path].columns
        got = {int(a): int(d) for a, d in zip(dump["addr"], dump["data"])}
        want = {a: ref[path].read(a) for a in ref[path].touched}
        assert got == want, f"{stream} 的存储导出与模型不一致"


def test_write_export():
    records, exps = _export("dma_ddr_write", 60)
    assert all(r["sync"] or r["write"] for r in records), "只写用例不应有读突发"
    assert records[-1]["sync"], "最后一个记录应当是 sync"
    # 地址覆盖 A、B 两路，且高 32 位确实填了非零值。
    paths = {(_split(r["addr"])[0]) for r in records if not r["sync"]}
    assert paths == {0, 1}
    assert all((r["addr"] >> 32) == (ADDR_HI >> 32) for r in records if not r["sync"])
    # 掩码里既有全 1、也有整拍 0。
    masks = {be for r in records if r["write"] for be in r["be"][:r["n"]]}
    assert 0xFFFF_FFFF in masks
    assert 0 in masks
    # 固定边界突发：长度 1–16 × 起点低 / 高半都在。
    fixed = [(r["n"], _split(r["addr"])[2]) for r in records[:32]]
    assert sorted(fixed) == sorted([(n, h) for h in (0, 1) for n in range(1, 17)])
    _check_sync_and_replay(records, exps)


def test_read_export():
    records, exps = _export("dma_ddr_read", 40)
    sync_idx = [i for i, r in enumerate(records) if r["sync"]]
    assert len(sync_idx) == 2, "读用例应当有：先写后 sync、再读、末尾 sync"
    first_sync = sync_idx[0]
    assert all(r["write"] for r in records[:first_sync] if not r["sync"])
    assert not any(r["write"] for r in records[first_sync + 1:] if not r["sync"])
    paths = {_split(r["addr"])[0] for r in records[first_sync + 1:] if not r["sync"]}
    assert paths == {0, 1}, "读突发应当 A、B 交替"
    lengths = {r["n"] for r in records[first_sync + 1:] if not r["sync"]}
    assert min(lengths) >= 1 and max(lengths) <= 16
    _check_sync_and_replay(records, exps)


def test_mixed_export():
    records, exps = _export("dma_ddr_mixed", 30)
    sync_idx = [i for i, r in enumerate(records) if r["sync"]]
    assert len(sync_idx) == 2
    first_sync = sync_idx[0]
    assert not any(not r["write"] for r in records[:first_sync] if not r["sync"])
    # 交错的读只落在先写好的区域；交错期间的写落在另一片区域，两者不相交。
    read_words = set()
    write_words = set()
    for r in records[first_sync + 1:]:
        if r["sync"]:
            continue
        for i in range(r["n"]):
            a = (r["addr"] + 32 * i) & M32
            path, word, _ = _split(a)
            (write_words if r["write"] else read_words).add((path, word))
    assert read_words and write_words
    assert read_words.isdisjoint(write_words), "读、写地址段必须不相交"
    _check_sync_and_replay(records, exps)


def test_rate_export():
    records, exps = _export("dma_ddr_rate", RATE_BURSTS)
    bursts = [r for r in records if not r["sync"]]
    assert len(bursts) == 2 * RATE_BURSTS
    writes = bursts[:RATE_BURSTS]
    reads = bursts[RATE_BURSTS:]
    assert all(r["write"] and r["n"] == 16 for r in writes)
    assert all((not r["write"]) and r["n"] == 16 for r in reads)
    assert [r["addr"] for r in writes] == [r["addr"] for r in reads]
    assert all(be == 0xFFFF_FFFF for r in writes for be in r["be"])
    # 16 拍、低半起 = 8 个字；256 条 = 2048 条命令。
    syncs = [r for r in records if r["sync"]]
    assert len(syncs) == 2
    assert syncs[0]["sync_wr"] == 2048 and syncs[0]["sync_beats"] == 0
    assert syncs[1]["sync_rd"] == 2048 and syncs[1]["sync_beats"] == 4096
    assert len(exps[0].columns["data"]) == 4096
    _check_sync_and_replay(records, exps)


def test_sync_counts_monotone():
    for name, n in (("dma_ddr_write", 20), ("dma_ddr_read", 10), ("dma_ddr_mixed", 8)):
        records, _ = _export(name, n)
        syncs = [r for r in records if r["sync"]]
        wr = [r["sync_wr"] for r in syncs]
        rd = [r["sync_rd"] for r in syncs]
        be = [r["sync_beats"] for r in syncs]
        assert wr == sorted(wr) and rd == sorted(rd) and be == sorted(be)
        assert wr[-1] > 0 and be[-1] >= 0


def test_byte_addr():
    assert byte_addr(0, 0x1234, 1) == 0x1234 * 64 + 32
    assert byte_addr(1, 0x1234, 0) == (1 << 31) | (0x1234 << 6)
    path, word, half = _split(byte_addr(1, M25 - 1, 1))
    assert (path, word, half) == (1, M25 - 1, 1)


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


def test_dma_ddr_write_sim():
    _require_questa()
    assert rtl_sim.run_case("dma_ddr_write", seed=1, bp=50, wait_s=0) == 0


def test_dma_ddr_read_sim():
    _require_questa()
    assert rtl_sim.run_case("dma_ddr_read", seed=1, bp=50, wait_s=0) == 0


def test_dma_ddr_mixed_sim():
    _require_questa()
    assert rtl_sim.run_case("dma_ddr_mixed", seed=1, bp=50, wait_s=0) == 0


def test_dma_ddr_rate_sim():
    _require_questa()
    assert rtl_sim.run_case("dma_ddr_rate", seed=1, bp=0, wait_s=0) == 0
