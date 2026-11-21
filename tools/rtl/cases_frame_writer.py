#!/usr/bin/env python
"""成品帧写出单元 `sru_frame_writer` 的仿真用例。

三个用例：

- `frame_writer_small`：W = 64、H = 9（一行 4 个字、一帧 36 个字），连续 3 帧随机像素，
  三帧的 `cfg_base` 不同（0x0000 / 0x0100 / 0x0200）。默认参数跑。
- `frame_writer_badlast`：同样的 64x9，2 帧；第 0 帧的 `s_last` 提前一拍（放在倒数第二个
  像素上，最后一个像素不带），第 1 帧正常。数据仍然完整，测试平台只核对 `err_count`。
- `frame_writer_full`：W = 800、H = 600（一行 50 个字、一帧 30000 个字），2 帧：
  第一帧随机像素，第二帧渐变图案；基址用规范里两个帧缓冲槽的默认地址
  （0x0000000、0x0008000）。

输入流 `in` 每个像素一条：`rgb`（{R,G,B}）、`last`、`base`。期望输出两路：

- `cmd`：每行一条 `(addr, len)`，来自 `sru.core.framebuf.write_trace`；
- `word`：这一帧的 512 位字按地址顺序，来自 `sru.core.framebuf.pack_frame` 的
  64 字节分组（小端）。

测试平台见 `rtl/tb/tex/tb_frame_writer.sv`。这里不自己算字节序或地址，只调用
`sru.core.framebuf`；输入像素由用例生成。

跑法：

    python -m tools.rtl_sim frame_writer_small
    python -m tools.rtl_sim frame_writer_small --seed 7 --bp 80
    python -m tools.rtl_sim frame_writer_small --bp 0
    python -m tools.rtl_sim frame_writer_full
"""

from __future__ import annotations

import numpy as np

from sru.core import framebuf
from tools.rtl.cases import CASES, Case, Stream
from tools.rtl.vec import Field

# 输入像素记录：rgb（{R,G,B}）、last、base（帧基址，字地址）。
IN_FIELDS = [
    Field("rgb", 24, False),
    Field("last", 1, False),
    Field("base", 25, False),
]

# 写命令：起始字地址、字数减 1。
CMD_FIELDS = [
    Field("addr", 25, False),
    Field("len", 7, False),
]

# 帧缓冲字：512 位，字节序与 DDR 写口一致。
WORD_FIELDS = [
    Field("data", 512, False),
]

IN_SOURCE = "tools.rtl.cases_frame_writer（随机像素 / 渐变图案，行优先）"
CMD_SOURCE = "sru.core.framebuf.write_trace"
WORD_SOURCE = "sru.core.framebuf.pack_frame（每 64 字节一个 512 位字，小端）"

_SOURCES = [
    "rtl/tb/common/vec_source.sv",
    "rtl/tb/common/vec_sink.sv",
    "rtl/src/tex/sru_frame_writer.sv",
    "rtl/tb/tex/tb_frame_writer.sv",
]


def _random_frame(W: int, H: int, rng) -> np.ndarray:
    """随机像素，`(H, W, 3)` uint8。"""
    return rng.integers(0, 256, (H, W, 3), dtype=np.uint8)


def _gradient_frame(W: int, H: int) -> np.ndarray:
    """渐变图案，`(H, W, 3)` uint8：R 随 x、G 随 y、B 随 x+y。"""
    py, px = np.mgrid[0:H, 0:W]
    r = (px * 255 // max(W - 1, 1)).astype(np.uint8)
    g = (py * 255 // max(H - 1, 1)).astype(np.uint8)
    b = ((px + py) * 255 // max(W + H - 2, 1)).astype(np.uint8)
    return np.stack([r, g, b], axis=-1)


def _pack_words(rgb) -> np.ndarray:
    """一帧像素 → 512 位字（每 64 字节按小端读成一个整数）；对象数组。"""
    raw = framebuf.pack_frame(rgb)
    return np.array([int.from_bytes(raw[off:off + 64], "little")
                     for off in range(0, len(raw), 64)], dtype=object)


def _export(width: int, height: int, frames: list, bases: list,
            bad_frames=()):
    """把若干帧拼成 (输入流, 期望输出流)。"""
    if len(frames) != len(bases):
        raise ValueError(f"帧数 {len(frames)} 与基址数 {len(bases)} 不符")
    for rgb in frames:
        if rgb.shape != (height, width, 3):
            raise ValueError(f"帧形状 {rgb.shape} != ({height}, {width}, 3)")

    npix = width * height
    rgb_parts = []
    last_parts = []
    base_parts = []
    for i, (rgb, base) in enumerate(zip(frames, bases)):
        flat = np.asarray(rgb, dtype=np.int64).reshape(-1, 3)
        rgb24 = (flat[:, 0] << 16) | (flat[:, 1] << 8) | flat[:, 2]
        last = np.zeros(npix, dtype=np.int64)
        last[-1] = 1
        if i in bad_frames:
            # s_last 提前一拍：倒数第二个像素带 last，最后一个不带。
            last[-1] = 0
            last[-2] = 1
        rgb_parts.append(rgb24)
        last_parts.append(last)
        base_parts.append(np.full(npix, int(base), dtype=np.int64))

    in_stream = Stream(
        arg="in",
        fields=list(IN_FIELDS),
        columns={
            "rgb": np.concatenate(rgb_parts),
            "last": np.concatenate(last_parts),
            "base": np.concatenate(base_parts),
        },
        source=IN_SOURCE,
    )

    cmd_addr = []
    cmd_len = []
    word_data = []
    for i, (rgb, base) in enumerate(zip(frames, bases)):
        for addr, length in framebuf.write_trace(width, height, base):
            cmd_addr.append(addr)
            cmd_len.append(length)
        word_data.append(_pack_words(rgb))

    cmd_stream = Stream(
        arg="cmd",
        fields=list(CMD_FIELDS),
        columns={
            "addr": np.array(cmd_addr, dtype=np.int64),
            "len": np.array(cmd_len, dtype=np.int64),
        },
        source=CMD_SOURCE,
        mode="ordered",
    )
    word_stream = Stream(
        arg="word",
        fields=list(WORD_FIELDS),
        columns={"data": np.concatenate(word_data)},
        source=WORD_SOURCE,
        mode="ordered",
    )

    row_words = framebuf.words_per_row(width)
    print(f"frame_writer {width}x{height} 向量：{len(frames)} 帧、{npix * len(frames)} 像素、"
          f"一行 {row_words} 字、{len(cmd_addr)} 条命令、"
          f"{sum(len(w) for w in word_data)} 个字；基址 "
          f"{', '.join(f'0x{b:X}' for b in bases)}"
          f"{'；坏 last 帧 ' + str(sorted(bad_frames)) if bad_frames else ''}",
          flush=True)
    return [in_stream], [cmd_stream, word_stream]


def _small_export(params: dict):
    """64x9、3 帧随机像素、三个不同基址。"""
    seed = int(params["seed"])
    rng = np.random.default_rng(seed)
    W, H = 64, 9
    frames = [_random_frame(W, H, rng) for _ in range(3)]
    return _export(W, H, frames, [0x0000, 0x0100, 0x0200])


def _badlast_export(params: dict):
    """64x9、2 帧；第 0 帧的 s_last 提前一拍。"""
    seed = int(params["seed"])
    rng = np.random.default_rng(seed)
    W, H = 64, 9
    frames = [_random_frame(W, H, rng) for _ in range(2)]
    return _export(W, H, frames, [0x0000, 0x0100], bad_frames=(0,))


def _full_export(params: dict):
    """800x600、2 帧：随机像素 + 渐变；两个槽的默认基址。"""
    seed = int(params["seed"])
    rng = np.random.default_rng(seed)
    W, H = 800, 600
    frames = [_random_frame(W, H, rng), _gradient_frame(W, H)]
    return _export(W, H, frames, [0x000_0000, 0x000_8000])


CASES["frame_writer_small"] = Case(
    name="frame_writer_small",
    top="tb_frame_writer_small",
    sources=list(_SOURCES),
    export=_small_export,
    default_n=3 * 9,          # 命令条数（3 帧 x 9 行）；n 本身不参与用例
)

CASES["frame_writer_badlast"] = Case(
    name="frame_writer_badlast",
    top="tb_frame_writer_badlast",
    sources=list(_SOURCES),
    export=_badlast_export,
    default_n=2 * 9,
)

CASES["frame_writer_full"] = Case(
    name="frame_writer_full",
    top="tb_frame_writer_full",
    sources=list(_SOURCES),
    export=_full_export,
    default_n=2 * 600,
)
