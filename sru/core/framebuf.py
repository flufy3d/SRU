"""帧缓冲的字节布局与 DDR 写口命令（全整数）。

规范：[`docs/spec/shell-core-interface-v0.md`](../../docs/spec/shell-core-interface-v0.md)
第 4.1、4.4、5 节。

- 每像素 32 位，字节序 `B, G, R, 0`（小端的 `0x00RRGGBB`）；R、G、B 就是成品帧的 8 位值。
- 行优先、自上而下，行内自左到右。像素 (x, y) 在槽内的字节偏移是 `(y * W + x) * 4`。
- DDR 字 512 位（64 字节）。一行 `W * 4` 字节必须是 64 的整数倍，即 **W 是 16 的倍数**；
  一行恰好 `W // 16` 个字（800 宽是 50 字）。
- 写口一个突发最多 64 字，所以一行的字数不能超过 64（本任务不支持更宽的帧，W <= 1024）。
- 每行一条写命令：地址 `base + y * 一行字数`，长度字段是「字数减 1」。

用法：

    from sru.core import framebuf

    data = framebuf.pack_frame(rgb)             # (H, W, 3) uint8 -> bytes
    rgb = framebuf.unpack_frame(data, W, H)     # bytes -> (H, W, 3) uint8
    trace = framebuf.write_trace(W, H, base)    # [(addr, len_minus_1), ...]

这里只做位与字节的重排，没有浮点、没有舍入。
"""

from __future__ import annotations

import operator

import numpy as np

__all__ = [
    "PIXEL_BYTES",
    "WORD_BYTES",
    "MAX_ROW_WORDS",
    "words_per_row",
    "frame_words",
    "pack_frame",
    "unpack_frame",
    "write_trace",
]

PIXEL_BYTES = 4                  # 每像素 {8'h00, R, G, B}
WORD_BYTES = 64                  # DDR 写口的字（512 位）
MAX_ROW_WORDS = 64               # 一个突发最多 64 字
ADDR_BITS = 25                   # 字地址 25 位


def _as_int(value, name: str) -> int:
    """接受 Python / numpy 整数，其它类型报 ValueError。"""
    try:
        return operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} 必须是整数，实际 {value!r}") from exc


def _geometry(W, H) -> tuple[int, int]:
    """检查几何并返回 (W, H)：W 是 16 的倍数、一行不超过 64 个字。"""
    W = _as_int(W, "W")
    H = _as_int(H, "H")
    if W <= 0 or H <= 0:
        raise ValueError(f"画面尺寸必须为正：W={W}，H={H}")
    if (W * PIXEL_BYTES) % WORD_BYTES != 0:
        raise ValueError(
            f"W * 4 = {W * PIXEL_BYTES} 字节不是 {WORD_BYTES} 的整数倍："
            f"W 必须是 16 的倍数（实际 W={W}）")
    row_words = W * PIXEL_BYTES // WORD_BYTES
    if row_words > MAX_ROW_WORDS:
        raise ValueError(
            f"一行的字数 {row_words} 超过一个突发最多 {MAX_ROW_WORDS} 字"
            f"（W={W}；本任务不支持更宽的帧）")
    return W, H


def words_per_row(W) -> int:
    """一行占多少个 512 位字（W 必须是 16 的倍数）。"""
    W = _as_int(W, "W")
    if W <= 0:
        raise ValueError(f"W 必须为正：{W}")
    if (W * PIXEL_BYTES) % WORD_BYTES != 0:
        raise ValueError(
            f"W * 4 = {W * PIXEL_BYTES} 字节不是 {WORD_BYTES} 的整数倍："
            f"W 必须是 16 的倍数（实际 W={W}）")
    row_words = W * PIXEL_BYTES // WORD_BYTES
    if row_words > MAX_ROW_WORDS:
        raise ValueError(
            f"一行的字数 {row_words} 超过一个突发最多 {MAX_ROW_WORDS} 字"
            f"（W={W}；本任务不支持更宽的帧）")
    return row_words


def frame_words(W, H) -> int:
    """一帧占多少个 512 位字。"""
    W, H = _geometry(W, H)
    return words_per_row(W) * H


def pack_frame(rgb) -> bytes:
    """`(H, W, 3)` uint8（R、G、B）→ 帧缓冲字节（每像素 `B, G, R, 0`，行优先）。

    W 必须是 16 的倍数（W * 4 是 64 的整数倍）；一行不超过 64 个字。
    """
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"rgb 必须是 (H, W, 3)，实际形状 {arr.shape}")
    H, W, _ = arr.shape
    W, H = _geometry(W, H)
    if arr.dtype != np.uint8:
        if arr.dtype.kind not in "iu":
            raise ValueError(f"rgb 必须是整数数组，实际 dtype={arr.dtype}")
        if arr.size and (int(arr.min()) < 0 or int(arr.max()) > 255):
            raise ValueError("rgb 的值必须在 0..255（每通道 8 位）")
        arr = arr.astype(np.uint8)
    else:
        arr = np.ascontiguousarray(arr)

    # 逐像素重排成 B, G, R, 0；alpha 字节恒为 0。
    out = np.empty((H, W, 4), dtype=np.uint8)
    out[..., 0] = arr[..., 2]
    out[..., 1] = arr[..., 1]
    out[..., 2] = arr[..., 0]
    out[..., 3] = 0
    return out.tobytes()


def unpack_frame(data, W, H) -> np.ndarray:
    """帧缓冲字节 → `(H, W, 3)` uint8（R、G、B），`pack_frame` 的逆运算。"""
    W, H = _geometry(W, H)
    nbytes = W * H * PIXEL_BYTES
    raw = bytes(data)
    if len(raw) != nbytes:
        raise ValueError(f"帧缓冲字节数 {len(raw)} != W*H*4 = {nbytes}（W={W}，H={H}）")
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(H, W, 4)
    rgb = np.empty((H, W, 3), dtype=np.uint8)
    rgb[..., 0] = arr[..., 2]
    rgb[..., 1] = arr[..., 1]
    rgb[..., 2] = arr[..., 0]
    return rgb


def write_trace(W, H, base) -> list[tuple[int, int]]:
    """硬件发出的写命令序列：每行一条 `(addr, len_minus_1)`。

    行地址用累加：`base + y * 一行字数`，长度一行的字数减 1（800 宽是 50 字、len = 49）。
    """
    W, H = _geometry(W, H)
    row_words = words_per_row(W)
    base = _as_int(base, "base")
    if base < 0 or base >= (1 << ADDR_BITS):
        raise ValueError(f"基址 {base} 超出 {ADDR_BITS} 位字地址")
    end = base + row_words * H
    if end > (1 << ADDR_BITS):
        raise ValueError(
            f"帧缓冲 [0x{base:X}, 0x{end:X}) 越过 {ADDR_BITS} 位字地址空间")
    return [(base + y * row_words, row_words - 1) for y in range(H)]
