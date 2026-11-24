"""测试核心的图案（`sru.board.pattern`）与用例向量自洽。

三部分：

1. 图案函数：一步 xorshift32 的输入 0 替换与三个移位、512 位字的 16 个 32 位字、
   测试图案帧的像素式子与尺寸。对照写法在测试里独立实现（手算），不调用被测函数。
2. 测试 2 的 12 种掩码与按字节合并（独立逐字节实现）。
3. 七个仿真用例的登记（顶层、源文件、plusarg）与 `core_test_*` / `wr_adapt_random`
   的向量自洽（op 记录内容、期望帧字数、适配用例的地址与掩码）。

RTL 仿真测试在 `tests/test_core_test.py`（`SRU_RTL_SIM=all` 时才跑）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sru.board import pattern
from sru.core import framebuf
from tools.rtl.cases import CASES

REPO = Path(__file__).resolve().parents[1]

CORE_CASES = ["core_test_rw", "core_test_be", "core_test_lat",
              "core_test_frame", "core_test_fault", "core_test_abort"]
ALL_CASES = CORE_CASES + ["wr_adapt_random"]


# --------------------------------------------------------------------------- 独立参考实现

def _xs_ref(x: int) -> int:
    """手算版：显式 32 位截断，三个移位 13 / 17 / 5。"""
    x = x & 0xFFFF_FFFF
    if x == 0:
        x = 0x9E37_79B9
    y = 0
    for i in range(32):
        # x ^ (x << 13)：第 i 位 = x[i] ^ x[i-13]
        a = ((x >> i) & 1) ^ (((x >> (i - 13)) & 1) if i >= 13 else 0)
        y |= a << i
    z = 0
    for i in range(32):
        # y ^ (y >> 17)
        b = ((y >> i) & 1) ^ (((y >> (i + 17)) & 1) if i + 17 < 32 else 0)
        z |= b << i
    w = 0
    for i in range(32):
        c = ((z >> i) & 1) ^ (((z >> (i - 5)) & 1) if i >= 5 else 0)
        w |= c << i
    return w


def _pixel_ref(x: int, y: int, seed: int):
    """手算版像素式子（逐位写）。"""
    r = ((x & 0xFF) ^ (seed & 0xFF)) & 0xFF
    g = ((y & 0xFF) ^ ((seed >> 8) & 0xFF)) & 0xFF
    b = (((x >> 8) & 3) << 6) | (((y >> 8) & 3) << 4)
    b |= 0x0F if (((x >> 4) & 1) ^ ((y >> 4) & 1)) else 0x00
    return r, g, b


def _merge_ref(pat: int, be: int) -> int:
    """手算版按字节合并：be 为 1 的字节取反，否则保留。"""
    out = 0
    for b in range(64):
        old = (pat >> (8 * b)) & 0xFF
        val = (~old) & 0xFF if (be >> b) & 1 else old
        out |= val << (8 * b)
    return out


# --------------------------------------------------------------------------- 图案

def test_xorshift32():
    # 独立的逐位实现与它一致。
    for v in (0, 1, 2, 3, 0x9E37_79B9, 0xDEAD_BEEF, 0x1234_5678, 0xFFFF_FFFF):
        assert pattern.xorshift32(v) == _xs_ref(v), hex(v)
    # 输入 0 换成 0x9E3779B9，所以 xs(0) == xs(0x9E3779B9)。
    assert pattern.xorshift32(0) == pattern.xorshift32(0x9E37_79B9)
    # 几个钉住的手算值。
    assert pattern.xorshift32(0) == 0x510C_4619
    assert pattern.xorshift32(1) == 0x0004_2021
    assert pattern.xorshift32(2) == 0x0008_4042
    assert pattern.xorshift32(0xDEAD_BEEF) == 0x477D_20B7


def test_word_pattern():
    assert pattern.LANES == 16
    # 字地址 0、种子 0：第 0 个 32 位字是 xs(0)，第 1 个是 xs(1)。
    assert pattern.word_lanes(0, 0)[0] == 0x510C_4619
    assert pattern.word_lanes(0, 0)[1] == 0x0004_2021
    assert pattern.word(0, 0) & 0xFFFF_FFFF == 0x510C_4619
    assert (pattern.word(0, 0) >> 32) & 0xFFFF_FFFF == 0x0004_2021
    # 每个通道 = xs(((addr << 4) | k) ^ seed)。
    for addr, seed in ((0, 0), (0x1234, 0xDEAD_BEEF), ((1 << 25) - 1, 0xFFFF_FFFF)):
        lanes = pattern.word_lanes(addr, seed)
        assert len(lanes) == 16
        for k, lane in enumerate(lanes):
            assert lane == _xs_ref(((addr << 4) | k) ^ seed), (addr, seed, k)
        assert all(0 <= v < (1 << 32) for v in lanes)
        w = pattern.word(addr, seed)
        assert 0 <= w < (1 << 512)
        for k in range(16):
            assert (w >> (32 * k)) & 0xFFFF_FFFF == lanes[k]
    # 地址 / 种子不同，字不同。
    assert pattern.word(0, 0) != pattern.word(1, 0)
    assert pattern.word(0, 0) != pattern.word(0, 1)
    with pytest.raises(ValueError):
        pattern.word_lanes(1 << 25, 0)
    with pytest.raises(ValueError):
        pattern.word_lanes(-1, 0)


def test_pixel():
    for x, y, seed in ((0, 0, 0), (1, 0, 0), (17, 42, 0x55AA),
                       (255, 255, 0xFFFF_FFFF), (256, 256, 0xA5A5),
                       (799, 599, 0x1234)):
        assert pattern.pixel(x, y, seed) == _pixel_ref(x, y, seed), (x, y, seed)
    # 几个钉住的手算值。
    assert pattern.pixel(0, 0, 0) == (0, 0, 0)
    assert pattern.pixel(799, 599, 0x1234) == (43, 69, 224)
    assert pattern.pixel(256, 256, 0xA5A5) == (165, 165, 80)
    assert pattern.pixel(17, 42, 0x55AA) == (187, 127, 15)
    # B 的高两位来自 x[9:8]、中间两位来自 y[9:8]；x = 799 -> x[9:8] = 3。
    assert pattern.pixel(799, 0, 0)[2] & 0xC0 == 0xC0
    assert pattern.pixel(0, 599, 0)[2] & 0x30 == 0x20


def test_frame():
    rgb = pattern.frame(0x1234)
    assert rgb.shape == (pattern.FRAME_H, pattern.FRAME_W, 3)
    assert rgb.dtype == np.uint8
    for y, x in ((0, 0), (0, 1), (1, 0), (299, 400), (599, 799), (255, 255)):
        assert tuple(int(v) for v in rgb[y, x]) == pattern.pixel(x, y, 0x1234)
    # 打包后 1 920 000 字节 = 30000 个 512 位字。
    raw = framebuf.pack_frame(rgb)
    assert len(raw) == pattern.FRAME_WORDS * 64
    assert pattern.FRAME_WORDS == 30000
    # 尺寸参数：小图也要逐像素一致。
    small = pattern.frame(7, width=32, height=3)
    assert small.shape == (3, 32, 3)
    for y in range(3):
        for x in range(32):
            assert tuple(int(v) for v in small[y, x]) == pattern.pixel(x, y, 7)


# --------------------------------------------------------------------------- 掩码

def test_masks():
    from tools.rtl.cases_core_test import MASKS
    assert len(MASKS) == 12
    for j in range(8):
        assert MASKS[j] == 0xFF << (8 * j)
        assert bin(MASKS[j]).count("1") == 8
    assert MASKS[8] == 0x0000_0000_FFFF_FFFF
    assert MASKS[9] == 0xFFFF_FFFF_0000_0000
    assert MASKS[10] == 0
    assert MASKS[11] == 0xAAAA_AAAA_AAAA_AAAA
    # 与 RTL `mask_of` 的 12 个常量同值（RTL 见 sru_core_test.sv）。
    rtl_values = [0x0000_0000_0000_00FF, 0x0000_0000_0000_FF00,
                  0x0000_0000_00FF_0000, 0x0000_0000_FF00_0000,
                  0x0000_00FF_0000_0000, 0x0000_FF00_0000_0000,
                  0x00FF_0000_0000_0000, 0xFF00_0000_0000_0000,
                  0x0000_0000_FFFF_FFFF, 0xFFFF_FFFF_0000_0000,
                  0x0000_0000_0000_0000, 0xAAAA_AAAA_AAAA_AAAA]
    assert MASKS == rtl_values


def test_merged():
    from tools.rtl.cases_core_test import MASKS, _merged
    rng = np.random.default_rng(3)
    for _ in range(100):
        pat = int.from_bytes(rng.integers(0, 256, 64, dtype=np.uint8).tobytes(), "little")
        be = MASKS[int(rng.integers(0, 12))]
        assert _merged(pat, be) == _merge_ref(pat, be), be
    # 掩码 0 什么也不改；低半 32 字节只改低半。
    pat = pattern.word(0x1234, 0xDEAD_BEEF)
    assert _merged(pat, 0) == pat
    low = _merged(pat, MASKS[8])
    assert low & 0xFFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF == \
        (~pat) & 0xFFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF
    assert (low >> 256) == (pat >> 256)


# --------------------------------------------------------------------------- 用例登记

def test_cases_registered():
    tops = {name: "tb_core_test" for name in CORE_CASES}
    tops["wr_adapt_random"] = "tb_wr_adapt"
    for name in ALL_CASES:
        assert name in CASES, f"没有登记用例 {name}"
        case = CASES[name]
        assert case.name == name
        assert case.top == tops[name]
        assert case.sources, f"{name} 没有源文件"
        for src in case.sources:
            assert (REPO / src).is_file(), f"{name} 缺少源文件 {src}"
    for name in CORE_CASES:
        assert "rtl/src/top/sru_core_test.sv" in CASES[name].sources
        assert "rtl/src/shell/sru_wr_adapt.sv" in CASES[name].sources
        assert "rtl/tb/top/tb_core_test.sv" in CASES[name].sources
    assert CASES["wr_adapt_random"].plusargs == []
    fault = CASES["core_test_fault"]
    assert any(p.startswith("+fault_be=") for p in fault.plusargs)
    assert any(p.startswith("+fault_bit=") for p in fault.plusargs)


# --------------------------------------------------------------------------- 向量自洽

def _ops(name: str, seed: int = 1):
    from tools.rtl.cases_core_test import (OP_CHK_CYC, OP_CHK_LAT,
                                           OP_CHK_WORDS, OP_DELAY, OP_READ,
                                           OP_WAIT, OP_WRITE)
    ins, exps = CASES[name].export({"n": CASES[name].default_n, "seed": seed})
    assert [s.arg for s in ins] == ["op"]
    assert [s.arg for s in exps] == ["frame"]
    cols = ins[0].columns
    rows = list(zip([int(v) for v in cols["op"]],
                    [int(v) for v in cols["addr"]],
                    [int(v) for v in cols["wdata"]],
                    [int(v) for v in cols["exp"]],
                    [int(v) for v in cols["mask"]]))
    return rows, exps[0].columns["data"], (OP_WRITE, OP_READ, OP_WAIT, OP_DELAY,
                                           OP_CHK_LAT, OP_CHK_WORDS, OP_CHK_CYC)


def _starts(rows) -> list[int]:
    """CTRL = 1 的写操作个数（启动次数）。"""
    return [i for i, r in enumerate(rows) if r[0] == 0 and r[1] == 0x004 // 4 and r[2] == 1]


def test_vector_rw_be():
    rows, frame, (W, R, WAIT, DELAY, CLAT, CWORDS, CCYC) = _ops("core_test_rw")
    assert len(frame) == 0
    assert rows[0][0] == R and rows[0][1] == 0 and rows[0][3] == 0x0001_5401
    assert any(r[0] == R and r[1] == 0x04C // 4 and r[3] == 150_000_000 for r in rows)
    assert len(_starts(rows)) == 2
    # 两个测试各写一次 TEST = 1 / 0x11。
    tests = [r[2] for r in rows if r[0] == W and r[1] == 0x008 // 4]
    assert tests == [1, 0x11]
    assert any(r[0] == WAIT for r in rows)
    assert any(r[0] == CWORDS for r in rows)
    assert any(r[0] == CCYC for r in rows)

    rows, frame, _ = _ops("core_test_be")
    assert len(frame) == 0
    tests = [r[2] for r in rows if r[0] == W and r[1] == 0x008 // 4]
    assert tests == [2, 0x12]
    # 测试 2 的期望写字数 = 2 × COUNT。
    cw = [r for r in rows if r[0] == CWORDS]
    assert len(cw) == 2
    assert [r[3] for r in cw] == [1200, 1200]
    assert [r[2] for r in cw] == [600, 600]


def test_vector_lat():
    rows, frame, (W, R, WAIT, DELAY, CLAT, CWORDS, CCYC) = _ops("core_test_lat")
    assert len(frame) == 0
    assert len(_starts(rows)) == 2
    # GAP 写的是 4 和 0。
    gaps = [r[2] for r in rows if r[0] == W and r[1] == 0x01C // 4]
    assert gaps == [4, 0]
    # 两次延迟检查，各读 64 项直方图。
    checks = [r for r in rows if r[0] == CLAT]
    assert len(checks) == 2
    assert [r[2] for r in checks] == [600, 600]
    hist_reads = [r for r in rows if r[0] == R and 0x100 // 4 <= r[1] < 0x200 // 4]
    assert len(hist_reads) == 128
    assert sorted({r[1] for r in hist_reads}) == list(range(0x100 // 4, 0x200 // 4))


def test_vector_frame():
    from sru.board import pattern
    rows, frame, (W, R, WAIT, DELAY, CLAT, CWORDS, CCYC) = _ops("core_test_frame")
    assert len(_starts(rows)) == 2
    tests = [r[2] for r in rows if r[0] == W and r[1] == 0x008 // 4]
    assert tests == [4, 4]
    addrs = [r[2] for r in rows if r[0] == W and r[1] == 0x010 // 4]
    assert addrs == [0x1000, 0x9000]
    # 期望帧 = 两帧的 pack_frame，逐字。
    seeds = [0x0000_1234, 0xA5A5_5A5A]
    exp_words: list[int] = []
    for seed in seeds:
        raw = framebuf.pack_frame(pattern.frame(seed))
        exp_words += [int.from_bytes(raw[o:o + 64], "little")
                      for o in range(0, len(raw), 64)]
    assert len(frame) == 2 * pattern.FRAME_WORDS
    assert [int(v) for v in frame] == exp_words
    # 一个字里的 16 个像素：字 0 的低 4 字节是第 0 个像素的 B, G, R, 0。
    first = int(frame[0])
    r, g, b = pattern.pixel(0, 0, seeds[0])
    assert first & 0xFF == b
    assert (first >> 8) & 0xFF == g
    assert (first >> 16) & 0xFF == r
    assert (first >> 24) & 0xFF == 0


def test_vector_fault():
    from tools.rtl.cases_core_test import MASKS, _merged
    from sru.board import pattern
    rows, frame, (W, R, WAIT, DELAY, CLAT, CWORDS, CCYC) = _ops("core_test_fault")
    assert frame.size == 0
    assert len(_starts(rows)) == 2
    # 第二个测试（fault_bit）的 ERR_EXP / ERR_GOT。
    exp_ops = [r for r in rows if r[0] == R and 0x080 // 4 <= r[1] < 0x0C0 // 4]
    got_ops = [r for r in rows if r[0] == R and 0x0C0 // 4 <= r[1] < 0x100 // 4]
    assert len(exp_ops) == 32 and len(got_ops) == 32
    # 第二个测试的 16 个字是 fault_bit 那个字的图案（第一个测试是 fault_be 的合并值）。
    pat_be = pattern.word(0x3000, 0xDEAD_BEEF)
    exp_be = _merged(pat_be, MASKS[0])
    got_be = (~pat_be) & ((1 << 512) - 1)
    pat_bit = pattern.word(0x2000 + 123, 0x0BAD_F00D)
    exp_words = [exp_be >> (32 * k) & 0xFFFF_FFFF for k in range(16)]
    got_words = [got_be >> (32 * k) & 0xFFFF_FFFF for k in range(16)]
    assert [r[3] for r in exp_ops[:16]] == exp_words
    assert [r[3] for r in got_ops[:16]] == got_words
    assert [r[3] for r in exp_ops[16:]] == [pat_bit >> (32 * k) & 0xFFFF_FFFF for k in range(16)]
    assert [r[3] for r in got_ops[16:]] == [((pat_bit ^ 1) >> (32 * k)) & 0xFFFF_FFFF
                                            for k in range(16)]
    assert "rtl/src/top/sru_core_test.sv" in CASES["core_test_fault"].sources


def test_vector_abort():
    rows, frame, (W, R, WAIT, DELAY, CLAT, CWORDS, CCYC) = _ops("core_test_abort")
    assert len(frame) == 0
    assert any(r[0] == DELAY and r[2] > 0 for r in rows)
    assert any(r[0] == W and r[1] == 0x004 // 4 and r[2] == 2 for r in rows)
    assert len(_starts(rows)) == 2
    # 中止后读 STATUS 期望 0x8。
    st = [r[3] for r in rows if r[0] == R and r[1] == 0x00C // 4]
    assert 0x8 in st


def test_vector_wr_adapt():
    from tools.rtl.cases_core_test import M64
    ins, exps = CASES["wr_adapt_random"].export({"n": 32, "seed": 1})
    assert [s.arg for s in ins] == ["cmd", "dat"]
    assert [s.arg for s in exps] == ["wr"]
    cmd, dat, wr = ins[0].columns, ins[1].columns, exps[0].columns
    n_cmd = len(cmd["addr"])
    assert n_cmd == 4 + 32
    assert len(dat["data"]) == len(wr["addr"])
    # 每个突发的字数 = len + 1，数据流的 last 每段正好一个或零个（坏 last）。
    expect_words = 0
    pos = 0
    for i in range(n_cmd):
        length = int(cmd["len"][i])
        expect_words += length + 1
        last = [int(v) for v in dat["last"][pos:pos + length + 1]]
        if int(cmd["bad"][i]):
            assert sum(last) <= 1
        else:
            assert last == [0] * length + [1], (i, length, last)
        pos += length + 1
    assert expect_words == len(wr["addr"])
    # 下游地址逐字加 1、掩码全 1。
    pos = 0
    for i in range(n_cmd):
        base = int(cmd["addr"][i])
        length = int(cmd["len"][i])
        for k in range(length + 1):
            assert int(wr["addr"][pos + k]) == base + k
            assert int(wr["be"][pos + k]) == M64
            assert int(wr["wdata"][pos + k]) == int(dat["data"][pos + k])
        pos += length + 1
    assert sum(int(v) for v in cmd["bad"]) >= 1
