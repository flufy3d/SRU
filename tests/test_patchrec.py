"""根面片记录（`sru.board.patchrec`）与两个 DDR 输入用例的向量自洽。

三部分：

1. 记录格式：字段位置手算对照（pid / eid / flip / count 的位偏移、s_p 的字顺序、
   32 位有符号控制点的补码）与字节序（一个字的 bit 0 在第一个字节的最低位）。
2. `pack / unpack` 往返：随机内容（含 32 位有符号控制点的最小值与最大值）。
3. 用例登记与向量自洽：`rd_adapt_random`、`patch_feed_teapot`、`patch_feed_random`
   的顶层 / 源文件 / 期望条数；`patchrec.unpack(patchrec.pack(...))` 与同一批数组一致；
   存储映像里按字地址读出的记录能解回原来的数组。

这些检查都是纯 Python。RTL 仿真测试在 `tests/test_core_io.py`。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sru.board import patchrec
from tools.rtl.cases import CASES

REPO = Path(__file__).resolve().parents[1]

M512 = (1 << 512) - 1


# --------------------------------------------------------------------------- 手算对照

def test_pack_field_positions():
    pids = np.array([0x2ABC], dtype=np.int64)
    eids = np.array([[0x1201, 0x3403, 0x5605, 0x7807]], dtype=np.int64)
    flips = np.array([0b1010], dtype=np.int64)
    counts = np.array([[1, 2, 3, 5]], dtype=np.int64)
    ctrl = np.zeros((1, 4, 4, 3), dtype=np.int64)
    for a in range(4):
        for b in range(4):
            for c in range(3):
                ctrl[0, a, b, c] = (a + 1) * 1000 + (b + 1) * 100 + (c + 1)
    ctrl[0, 3, 3, 2] = -1

    raw = patchrec.pack(pids, eids, flips, counts, ctrl)
    assert len(raw) == patchrec.BYTES_PER_PATCH == 256

    # 字 0 低 16 位是 pid，低字节在前。
    w0 = int.from_bytes(raw[0:64], "little")
    assert w0 & 0x3FFF == 0x2ABC
    assert (w0 >> 16) & 0xFFFF == 0x1201
    assert (w0 >> 32) & 0xFFFF == 0x3403
    assert (w0 >> 48) & 0xFFFF == 0x5605
    assert (w0 >> 64) & 0xFFFF == 0x7807
    assert (w0 >> 80) & 0xF == 0b1010
    for s, value in enumerate((1, 2, 3, 5)):
        assert (w0 >> (84 + 3 * s)) & 0x7 == value
    # 100 位以上全是 0。
    assert (w0 >> 96) == 0
    # 小端：pid 的最低字节在 raw[0]。
    assert raw[0] == 0xBC and raw[1] == 0x2A
    assert raw[2] == 0x01 and raw[3] == 0x12

    # s_p 的 48 个 32 位字：a、b、c 展开，前一个在字的低 32 位。
    flat = ctrl.reshape(48)
    p = 0
    for k, value in enumerate(flat):
        p |= (int(value) & 0xFFFFFFFF) << (32 * k)
    assert int.from_bytes(raw[64:128], "little") == p & M512
    assert int.from_bytes(raw[128:192], "little") == (p >> 512) & M512
    assert int.from_bytes(raw[192:256], "little") == (p >> 1024) & M512
    # 第 47 个控制点（最后一个字的高 32 位）是 -1 的补码。
    assert int.from_bytes(raw[192 + 60:192 + 64], "little") == 0xFFFFFFFF

    # unpack 回到同一组值，负的控制点符号扩展。
    got = patchrec.unpack(raw)
    assert [int(v) for v in got[0]] == [0x2ABC]
    assert [[int(v) for v in row] for row in got[1]] == [[0x1201, 0x3403, 0x5605, 0x7807]]
    assert [int(v) for v in got[2]] == [0b1010]
    assert [[int(v) for v in row] for row in got[3]] == [[1, 2, 3, 5]]
    assert int(got[4][0, 3, 3, 2]) == -1
    assert np.array_equal(got[4], ctrl)


def test_byte_order_matches_other_ddr_images():
    """一个 512 位字按小端写出，与 framebuf / ddrimage 的约定相同。"""
    pids = np.array([1], dtype=np.int64)
    eids = np.zeros((1, 4), dtype=np.int64)
    flips = np.zeros(1, dtype=np.int64)
    counts = np.zeros((1, 4), dtype=np.int64)
    ctrl = np.zeros((1, 4, 4, 3), dtype=np.int64)
    ctrl[0, 0, 0, 0] = 0x1122_3344
    raw = patchrec.pack(pids, eids, flips, counts, ctrl)
    # s_p 的第一个 32 位字在字 1 的最低 4 个字节。
    assert raw[64:68] == bytes((0x44, 0x33, 0x22, 0x11))
    assert int.from_bytes(raw[64:128], "little") & 0xFFFFFFFF == 0x1122_3344


# --------------------------------------------------------------------------- 往返

def test_roundtrip_random():
    rng = np.random.default_rng(1234)
    for count in (0, 1, 5, 17, 64):
        pids = rng.integers(0, 1 << 14, count, dtype=np.int64)
        eids = rng.integers(0, 1 << 16, (count, 4), dtype=np.int64)
        flips = rng.integers(0, 1 << 4, count, dtype=np.int64)
        counts = rng.integers(0, 1 << 3, (count, 4), dtype=np.int64)
        ctrl = rng.integers(-(1 << 31), 1 << 31, (count, 4, 4, 3),
                            dtype=np.int64)
        if count:
            ctrl[0, 0, 0, 0] = -(1 << 31)
            ctrl[-1, 3, 3, 2] = (1 << 31) - 1
        raw = patchrec.pack(pids, eids, flips, counts, ctrl)
        assert len(raw) == count * patchrec.BYTES_PER_PATCH
        gp, ge, gf, gc, gt = patchrec.unpack(raw)
        assert np.array_equal(gp, pids)
        assert np.array_equal(ge, eids)
        assert np.array_equal(gf, flips)
        assert np.array_equal(gc, counts)
        assert np.array_equal(gt, ctrl)
        assert gp.shape == (count,)
        assert ge.shape == (count, 4)
        assert gt.shape == (count, 4, 4, 3)


def test_pack_rejects_bad_input():
    z = np.zeros(1, dtype=np.int64)
    with pytest.raises(ValueError):
        patchrec.pack(np.array([1 << 14]), np.zeros((1, 4), np.int64),
                      z, np.zeros((1, 4), np.int64), np.zeros((1, 4, 4, 3), np.int64))
    with pytest.raises(ValueError):
        patchrec.pack(z, np.zeros((1, 4), np.int64), np.array([16]),
                      np.zeros((1, 4), np.int64), np.zeros((1, 4, 4, 3), np.int64))
    with pytest.raises(ValueError):
        patchrec.pack(z, np.zeros((1, 4), np.int64), z,
                      np.array([[8, 0, 0, 0]]), np.zeros((1, 4, 4, 3), np.int64))
    with pytest.raises(ValueError):
        patchrec.pack(z, np.zeros((1, 4), np.int64), z,
                      np.zeros((1, 4), np.int64),
                      np.full((1, 4, 4, 3), 1 << 31, np.int64))
    with pytest.raises(ValueError):
        patchrec.unpack(b"\x00" * 255)


# --------------------------------------------------------------------------- 用例与向量

EXPECTED_TOPS = {
    "rd_adapt_random": "tb_rd_adapt",
    "patch_feed_teapot": "tb_patch_feed",
    "patch_feed_random": "tb_patch_feed",
}


def test_cases_registered():
    for name, top in EXPECTED_TOPS.items():
        assert name in CASES, f"没有登记用例 {name}"
        case = CASES[name]
        assert case.name == name
        assert case.top == top
        assert case.sources
        for src in case.sources:
            assert (REPO / src).is_file(), f"{name} 缺少源文件 {src}"
    assert "rtl/src/shell/sru_rd_adapt.sv" in CASES["rd_adapt_random"].sources
    assert "rtl/src/top/sru_patch_feed.sv" in CASES["patch_feed_teapot"].sources
    assert "rtl/tb/shell/tb_rd_adapt.sv" in CASES["rd_adapt_random"].sources
    assert "rtl/tb/top/tb_patch_feed.sv" in CASES["patch_feed_random"].sources


def _frame_arrays_from_mem(image: list[int], base: int, count: int):
    words = image[base:base + count * patchrec.WORDS_PER_PATCH]
    assert len(words) == count * patchrec.WORDS_PER_PATCH
    raw = b"".join(int(w).to_bytes(64, "little") for w in words)
    return patchrec.unpack(raw)


def test_rd_adapt_random_export():
    ins, exps = CASES["rd_adapt_random"].export({"n": 20, "seed": 3})
    assert [s.arg for s in ins] == ["cmd", "mem"]
    assert [s.arg for s in exps] == ["rd"]
    cmd, mem, rd = ins[0].columns, ins[1].columns, exps[0].columns
    assert len(cmd["addr"]) == 23
    assert len(mem["data"]) == 1 << 14
    exp_data, exp_last = [], []
    for addr, length in zip(cmd["addr"], cmd["len"]):
        off = int(addr) - 0x1000
        assert 0 <= off and off + int(length) < len(mem["data"])
        for k in range(int(length) + 1):
            exp_data.append(int(mem["data"][off + k]))
            exp_last.append(1 if k == int(length) else 0)
    assert [int(v) for v in rd["data"]] == exp_data
    assert [int(v) for v in rd["last"]] == exp_last
    assert sum(exp_last) == len(cmd["addr"])
    assert int(rd["last"][-1]) == 1


def test_patch_feed_random_export():
    ins, exps = CASES["patch_feed_random"].export({"n": 0, "seed": 7})
    assert [s.arg for s in ins] == ["frames", "mem"]
    assert [s.arg for s in exps] == ["s"]
    frames, mem, s = ins[0].columns, ins[1].columns, exps[0].columns
    assert [int(v) for v in frames["count"]] == [0, 1, 31, 32, 33, 100, 513]
    assert len(s["pid"]) == sum(int(v) for v in frames["count"]) == 710

    # 每帧的映像能解回原来的数组，期望流按同样的顺序拼出来。
    pos = 0
    for base, count in zip(frames["base"], frames["count"]):
        c = int(count)
        gp, ge, gf, gc, gt = _frame_arrays_from_mem(mem["data"], int(base), c)
        assert np.array_equal(gp, np.asarray(s["pid"])[pos:pos + c])
        for k in range(4):
            assert np.array_equal(ge[:, k], np.asarray(s[f"eid{k}"])[pos:pos + c])
            assert np.array_equal(gc[:, k], np.asarray(s[f"count{k}"])[pos:pos + c])
        assert np.array_equal(gf, np.asarray(s["flip"])[pos:pos + c])
        for a in range(4):
            for b in range(4):
                for cc in range(3):
                    assert np.array_equal(gt[:, a, b, cc],
                                          np.asarray(s[f"p_{a}_{b}_{cc}"])[pos:pos + c])
        pos += c
    assert pos == 710


def test_patch_feed_teapot_export():
    ins, exps = CASES["patch_feed_teapot"].export({"n": 0, "seed": 1})
    frames, mem, s = ins[0].columns, ins[1].columns, exps[0].columns
    assert [int(v) for v in frames["base"]] == [0x1000, 0x2000]
    assert [int(v) for v in frames["count"]] == [32, 32]
    assert len(s["pid"]) == 64

    arrays = []
    for base, count in zip(frames["base"], frames["count"]):
        arrays.append(_frame_arrays_from_mem(mem["data"], int(base), int(count)))
    # 第二帧是第一帧的倒序。
    for k in range(5):
        first = arrays[0][k]
        second = arrays[1][k]
        if first.ndim == 1:
            assert np.array_equal(second, first[::-1])
        else:
            assert np.array_equal(second, first[::-1])
    # 期望流逐字段等于两帧拼起来。
    assert np.array_equal(np.asarray(s["pid"]),
                          np.concatenate([arrays[0][0], arrays[1][0]]))
    # 边号 / count / flip 至少有一个非零，证明邻接表真的带上了。
    assert int(np.asarray(s["eid0"]).max()) > 0
    assert int(np.asarray(s["count0"]).max()) > 0
    assert int(np.asarray(s["flip"]).max()) > 0
