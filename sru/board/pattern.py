"""测试核心 `sru_core_test` 的图案（全整数，没有浮点）。

两个式子，RTL（`rtl/src/top/sru_core_test.sv`）、主机工具
（`board/host/cap_sru.c` 的 `expected_frame`）和这里必须逐位一致：

1. **512 位字图案**：字地址 a、种子 s，第 k 个 32 位字（k = 0..15，k = 0 是最低 32 位）是

       u = ((a << 4) | k) ^ s        # 就是 {a[24:0], 4'(k)} ^ s
       xorshift32(u)

   `xorshift32` 一步三个移位 13 / 17 / 5，输入为 0 时先换成 32'h9E3779B9。
   用在测试 1（写读比对）和测试 2（部分掩码的「取反图案」）。

2. **测试图案帧**：像素 (x, y) 的 8 位颜色

       R = x[7:0] ^ s[7:0]
       G = y[7:0] ^ s[15:8]
       B = (x[9:8] << 6) | (y[9:8] << 4) | ((x[4] ^ y[4]) ? 4'hF : 4'h0)

   800×600，经 `sru.core.framebuf.pack_frame` 打包后直接与 DDR 里的帧缓冲逐位比较。

纯整数：没有浮点、没有随机数；同样的输入永远得到同样的输出。

用法：

    from sru.board import pattern

    w = pattern.word(0x1234, 0xDEADBEEF)      # 512 位整数
    r, g, b = pattern.pixel(17, 42, 0x55AA)
    rgb = pattern.frame(0x55AA)               # (600, 800, 3) uint8
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "ZERO_INPUT",
    "LANES",
    "FRAME_W",
    "FRAME_H",
    "FRAME_WORDS",
    "xorshift32",
    "word_lanes",
    "word",
    "pixel",
    "frame",
]

ZERO_INPUT = 0x9E3779B9     # 输入为 0 时替换成的常数（RTL 同）
LANES = 16                  # 一个 512 位字里 32 位字的个数
FRAME_W = 800
FRAME_H = 600
FRAME_WORDS = FRAME_W * FRAME_H * 4 // 64    # 30000

_M32 = 0xFFFFFFFF
_M512 = (1 << 512) - 1


def xorshift32(x: int) -> int:
    """一步 xorshift32（移位 13 / 17 / 5，32 位回绕）；输入 0 先换成 0x9E3779B9。"""
    x = int(x) & _M32
    if x == 0:
        x = ZERO_INPUT
    x ^= (x << 13) & _M32
    x ^= x >> 17
    x ^= (x << 5) & _M32
    return x & _M32


def word_lanes(addr: int, seed: int) -> tuple[int, ...]:
    """512 位字的 16 个 32 位字，k = 0 在最前（最低 32 位）。"""
    addr = int(addr)
    if not 0 <= addr < (1 << 25):
        raise ValueError(f"字地址 {addr} 超出 25 位")
    seed = int(seed) & _M32
    base = (addr << 4) & _M32
    return tuple(xorshift32((base | k) ^ seed) for k in range(LANES))


def word(addr: int, seed: int) -> int:
    """字地址 addr、种子 seed 的 512 位图案（低 32 位是 k = 0）。"""
    value = 0
    for k, lane in enumerate(word_lanes(addr, seed)):
        value |= lane << (32 * k)
    return value & _M512


def pixel(x: int, y: int, seed: int) -> tuple[int, int, int]:
    """测试图案帧在 (x, y) 的 (R, G, B)，各 8 位。"""
    x = int(x)
    y = int(y)
    seed = int(seed) & _M32
    r = (x & 0xFF) ^ (seed & 0xFF)
    g = (y & 0xFF) ^ ((seed >> 8) & 0xFF)
    b = (((x >> 8) & 3) << 6) | (((y >> 8) & 3) << 4) | \
        (0x0F if ((x >> 4) ^ (y >> 4)) & 1 else 0x00)
    return r, g, b


def frame(seed: int, width: int = FRAME_W, height: int = FRAME_H) -> np.ndarray:
    """整帧的 `(height, width, 3)` uint8（R、G、B），全部是整数运算。"""
    seed = int(seed) & _M32
    xs = np.arange(int(width), dtype=np.int64)
    ys = np.arange(int(height), dtype=np.int64)
    r = (xs & 0xFF) ^ (seed & 0xFF)
    g = (ys & 0xFF) ^ ((seed >> 8) & 0xFF)
    bx = ((xs >> 8) & 3) << 6
    by = ((ys >> 8) & 3) << 4
    bt = (((xs[None, :] >> 4) ^ (ys[:, None] >> 4)) & 1) * 0x0F
    b = bx[None, :] | by[:, None] | bt  # 按位或：三项的位不重叠
    shp = (int(height), int(width))
    rgb = np.empty(shp + (3,), dtype=np.uint8)
    rgb[..., 0] = np.broadcast_to(r.astype(np.uint8), shp)
    rgb[..., 1] = np.broadcast_to(g.astype(np.uint8)[:, None], shp)
    rgb[..., 2] = b.astype(np.uint8)
    return rgb
