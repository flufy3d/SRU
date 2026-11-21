"""成品帧写出单元（`sru_frame_writer`）与帧缓冲定义（`sru.core.framebuf`）的测试。

两部分：

1. 纯 Python（始终跑，不启动仿真）：`pack_frame / unpack_frame` 往返、字节序
   （像素 (x, y) 的 4 个字节在偏移 `(y * W + x) * 4` 处是 B, G, R, 0）、
   `write_trace` 的地址与长度、宽度不是 16 的倍数与一行超过 64 字的报错、
   三个仿真用例的登记与 `frame_writer_small / frame_writer_badlast` 的向量自洽。
2. 需要 Questa（没有设置 `SRU_RTL_SIM=all`、没有仿真器或仿真器正忙就跳过）：
   `frame_writer_small` 与 `frame_writer_badlast` 返回 0。后者在测试平台里核对
   `err_count`，向量的 `s_last` 提前一拍。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from sru.core import framebuf
from tools import rtl_sim
from tools.rtl import questa as Q
from tools.rtl.cases import CASES

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()
RTL_SIM_LEVEL = os.environ.get("SRU_RTL_SIM", "")

SMALL = "frame_writer_small"
BADLAST = "frame_writer_badlast"
FULL = "frame_writer_full"

EXPECTED_TOPS = {
    SMALL: "tb_frame_writer_small",
    BADLAST: "tb_frame_writer_badlast",
    FULL: "tb_frame_writer_full",
}


# --------------------------------------------------------------------------- 纯 Python

def test_frame_writer_cases_registered():
    for name, top in EXPECTED_TOPS.items():
        assert name in CASES, f"没有登记用例 {name}"
        case = CASES[name]
        assert case.name == name
        assert case.top == top
        assert case.sources, f"{name} 没有源文件"
        for src in case.sources:
            assert (REPO / src).is_file(), f"{name} 缺少源文件 {src}"
        assert "rtl/src/tex/sru_frame_writer.sv" in case.sources
        assert "rtl/tb/tex/tb_frame_writer.sv" in case.sources
    assert CASES[SMALL].default_n == 27
    assert CASES[BADLAST].default_n == 18
    assert CASES[FULL].default_n == 1200


def test_pack_unpack_roundtrip():
    rng = np.random.default_rng(3)
    for W, H in ((16, 1), (64, 9), (800, 3)):
        rgb = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
        data = framebuf.pack_frame(rgb)
        assert len(data) == W * H * 4
        back = framebuf.unpack_frame(data, W, H)
        assert back.dtype == np.uint8
        assert back.shape == (H, W, 3)
        assert np.array_equal(back, rgb), (W, H)


def test_pack_byte_order():
    """像素 (x, y) 的四个字节在 (y*W + x)*4 处是 B、G、R、0。"""
    W, H = 32, 3
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    rgb[0, 0] = (0x11, 0x22, 0x33)
    rgb[1, 5] = (0xAA, 0xBB, 0xCC)
    rgb[2, 31] = (0x01, 0x02, 0x03)
    data = framebuf.pack_frame(rgb)
    for (y, x), (r, g, b) in (((0, 0), (0x11, 0x22, 0x33)),
                             ((1, 5), (0xAA, 0xBB, 0xCC)),
                             ((2, 31), (0x01, 0x02, 0x03))):
        off = (y * W + x) * 4
        assert data[off:off + 4] == bytes((b, g, r, 0)), (x, y)
    # 一行 32 像素 = 2 个字；像素 15 是第一个字的最后 4 字节、像素 16 是第二个字的开头。
    assert data[15 * 4:16 * 4] == b"\x00\x00\x00\x00"
    assert data[16 * 4:17 * 4] == b"\x00\x00\x00\x00"
    # 第二行从字边界开始（一行恰好 2 个字），第 0 行第 15 个像素是第一个字末尾的 4 字节。
    assert data[W * 4:W * 4 + 4] == b"\x00\x00\x00\x00"


def test_write_trace():
    for W, H, base, row_words in ((64, 9, 0x100, 4),
                                  (800, 600, 0x8000, 50),
                                  (1024, 2, 0, 64)):
        trace = framebuf.write_trace(W, H, base)
        assert len(trace) == H
        for y, (addr, length) in enumerate(trace):
            assert addr == base + y * row_words
            assert length == row_words - 1
        assert trace[0] == (base, row_words - 1)
        if H > 1:
            assert trace[1] == (base + row_words, row_words - 1)
        assert framebuf.words_per_row(W) == row_words
        assert framebuf.frame_words(W, H) == row_words * H


def test_geometry_errors():
    # 宽度不是 16 的倍数（W*4 不是 64 的倍数）。
    with pytest.raises(ValueError):
        framebuf.words_per_row(10)
    with pytest.raises(ValueError):
        framebuf.write_trace(10, 5, 0)
    with pytest.raises(ValueError):
        framebuf.pack_frame(np.zeros((2, 10, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        framebuf.unpack_frame(b"\x00" * 80, 10, 2)
    # 一行超过 64 字（W = 1040 -> 65 字）。
    with pytest.raises(ValueError):
        framebuf.write_trace(1040, 5, 0)
    with pytest.raises(ValueError):
        framebuf.pack_frame(np.zeros((2, 1040, 3), dtype=np.uint8))
    # 形状 / 长度 / 值 / 基址。
    with pytest.raises(ValueError):
        framebuf.pack_frame(np.zeros((2, 16), dtype=np.uint8))
    with pytest.raises(ValueError):
        framebuf.unpack_frame(b"\x00" * 63, 16, 1)
    with pytest.raises(ValueError):
        framebuf.pack_frame(np.full((1, 16, 3), 256, dtype=np.int64))
    with pytest.raises(ValueError):
        framebuf.write_trace(16, 1, -1)
    with pytest.raises(ValueError):
        framebuf.write_trace(800, 600, (1 << 25) - 1)


def _decode_rgb24(values, W: int, H: int) -> np.ndarray:
    v = np.asarray(values, dtype=np.int64).reshape(H, W)
    return np.stack([(v >> 16) & 0xFF, (v >> 8) & 0xFF, v & 0xFF], axis=-1)


def _packed_words(rgb) -> list[int]:
    raw = framebuf.pack_frame(np.asarray(rgb, dtype=np.uint8))
    return [int.from_bytes(raw[off:off + 64], "little")
            for off in range(0, len(raw), 64)]


def test_small_export():
    """64x9、3 帧：像素、基址、last、命令序列与字流都与 framebuf 一致。"""
    W, H = 64, 9
    n = W * H
    ins, exps = CASES[SMALL].export({"n": 27, "seed": 1})
    assert [s.arg for s in ins] == ["in"]
    assert [s.arg for s in exps] == ["cmd", "word"]
    cols = ins[0].columns
    assert len(cols["rgb"]) == 3 * n
    assert len(cols["last"]) == 3 * n
    assert len(cols["base"]) == 3 * n

    last = np.asarray(cols["last"])
    assert int(last.sum()) == 3
    assert np.flatnonzero(last).tolist() == [n - 1, 2 * n - 1, 3 * n - 1]
    bases = (0x0000, 0x0100, 0x0200)
    for i, base in enumerate(bases):
        assert np.all(cols["base"][i * n:(i + 1) * n] == base)

    cmd = exps[0].columns
    assert len(cmd["addr"]) == 27
    assert len(cmd["len"]) == 27
    for fi, base in enumerate(bases):
        for y in range(H):
            idx = fi * H + y
            assert int(cmd["addr"][idx]) == base + y * 4
            assert int(cmd["len"][idx]) == 3

    words = exps[1].columns["data"]
    assert len(words) == 3 * 36
    for fi in range(3):
        rgb = _decode_rgb24(cols["rgb"][fi * n:(fi + 1) * n], W, H)
        assert [int(v) for v in words[fi * 36:(fi + 1) * 36]] == _packed_words(rgb)


def test_badlast_export():
    """坏 last 只出现在第 0 帧：倒数第二个像素带 last、最后一个不带。"""
    W, H = 64, 9
    n = W * H
    ins, exps = CASES[BADLAST].export({"n": 18, "seed": 2})
    last = np.asarray(ins[0].columns["last"])
    assert int(last.sum()) == 2
    assert int(last[n - 2]) == 1 and int(last[n - 1]) == 0
    assert int(last[2 * n - 1]) == 1 and int(last[2 * n - 2]) == 0
    # 数据仍然是完整的两帧。
    assert len(exps[0].columns["addr"]) == 18
    assert len(exps[1].columns["data"]) == 2 * 36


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


def test_frame_writer_small_sim():
    _require_questa()
    assert rtl_sim.run_case(SMALL, seed=1, bp=50, wait_s=0) == 0


def test_frame_writer_badlast_sim():
    _require_questa()
    assert rtl_sim.run_case(BADLAST, seed=1, bp=50, wait_s=0) == 0
