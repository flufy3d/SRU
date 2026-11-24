"""一帧根面片表的 DDR 记录格式（A 路 DDR，主机写、核心读）。

每个根面片 4 个 512 位字（256 字节），按提交顺序排：

| 字 | 内容 |
|---|---|
| 0 | `[13:0]` 面片号 pid；`[79:16]` 四条边的边号 eid（槽位 s 在 `[16+16s +: 16]`）；`[83:80]` flip；`[95:84]` 四条边的 count（槽位 s 在 `[84+3s +: 3]`）；其余为 0 |
| 1 | `s_p[511:0]` |
| 2 | `s_p[1023:512]` |
| 3 | `s_p[1535:1024]` |

`s_p` 里控制点的排法与 `rtl/src/top/sru_gbuf_lanes.sv` 的端口一致：
`p[a][b][c]` 在 `s_p[((a*4+b)*3+c)*32 +: 32]`（与 `rtl/tb/top/tb_gbuf_pipe.sv` 的
`GP_CTRL` 宏相同）。`p[a][b][c]` 是 32 位有符号整数。

字节序：一个 512 位字的 bit 0 在第一个字节的最低位（小端）。与
`sru/core/framebuf.py::pack_frame` 的帧缓冲、`sru/asset/ddrimage.py` 的资产映像一致：
一个字的 8 个 64 位通道按低到高依次写出，每个通道 8 字节小端。

本模块只做离线的打包 / 解包，纯整数、numpy 向量化；入参就是仿真用例里已有的数组：
`pids (N,)`、`eids (N,4)`、`flips (N,)`、`counts (N,4)`、`ctrl (N,4,4,3)`。
"""

from __future__ import annotations

import numpy as np

BYTES_PER_WORD = 64
WORDS_PER_PATCH = 4
BYTES_PER_PATCH = BYTES_PER_WORD * WORDS_PER_PATCH
PATCHES_PER_CMD = 32                     # 一条突发读最多 32 个面片 = 128 个字
WORDS_PER_CMD = PATCHES_PER_CMD * WORDS_PER_PATCH

_U16 = (1 << 16) - 1
_U14 = (1 << 14) - 1
_U4 = (1 << 4) - 1
_U3 = (1 << 3) - 1
_I32_MIN = -(1 << 31)
_I32_MAX = (1 << 31) - 1


def _matrix(value, count: int, width: int, bits: int, name: str) -> np.ndarray:
    """检查形状与无符号范围，返回 (N, width) 的 int64 数组。"""
    arr = np.asarray(value, dtype=np.int64)
    if arr.shape != (count, width):
        raise ValueError(f"{name} 的形状必须是 ({count}, {width})，实际 {arr.shape}")
    if arr.size:
        if int(arr.min()) < 0 or int(arr.max()) > (1 << bits) - 1:
            raise ValueError(f"{name} 超出 {bits} 位无符号范围")
    return arr


def _vector(value, count: int, bits: int, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.int64).reshape(-1)
    if arr.size != count:
        raise ValueError(f"{name} 的长度必须是 {count}，实际 {arr.size}")
    if arr.size:
        if int(arr.min()) < 0 or int(arr.max()) > (1 << bits) - 1:
            raise ValueError(f"{name} 超出 {bits} 位无符号范围")
    return arr


def pack(pids, eids, flips, counts, ctrl) -> bytes:
    """把一帧的根面片记录打包成 DDR 字节（每片 256 字节）。

    `eids` / `counts` 是 `(N, 4)`，`ctrl` 是 `(N, 4, 4, 3)`，`ctrl` 的值按 32 位
    有符号数的补码写入 `s_p`。返回 `bytes`，可以按字地址 `base` 直接写进 A 路 DDR。
    """
    count = len(np.asarray(pids).reshape(-1))
    pid = _vector(pids, count, 14, "pids")
    eid = _matrix(eids, count, 4, 16, "eids")
    flip = _vector(flips, count, 4, "flips")
    cnt = _matrix(counts, count, 4, 3, "counts")
    c = np.asarray(ctrl, dtype=np.int64)
    if c.shape != (count, 4, 4, 3):
        raise ValueError(f"ctrl 的形状必须是 ({count}, 4, 4, 3)，实际 {c.shape}")
    if c.size:
        if int(c.min()) < _I32_MIN or int(c.max()) > _I32_MAX:
            raise ValueError("ctrl 超出 32 位有符号范围")

    # (N, 4 字, 8 个 64 位通道)。字 0 只有低 128 位有内容，其余 0。
    lanes = np.zeros((count, WORDS_PER_PATCH, 8), dtype=np.uint64)
    lanes[:, 0, 0] = (pid.astype(np.uint64)
                      | (eid[:, 0].astype(np.uint64) << np.uint64(16))
                      | (eid[:, 1].astype(np.uint64) << np.uint64(32))
                      | (eid[:, 2].astype(np.uint64) << np.uint64(48)))
    lanes[:, 0, 1] = (eid[:, 3].astype(np.uint64)
                      | (flip.astype(np.uint64) << np.uint64(16))
                      | (cnt[:, 0].astype(np.uint64) << np.uint64(20))
                      | (cnt[:, 1].astype(np.uint64) << np.uint64(23))
                      | (cnt[:, 2].astype(np.uint64) << np.uint64(26))
                      | (cnt[:, 3].astype(np.uint64) << np.uint64(29)))
    # s_p 的 48 个 32 位字：前一个在通道的低 32 位，后一个在高 32 位。
    flat = c.reshape(count, 48).astype(np.uint64) & np.uint64(0xFFFF_FFFF)
    lanes[:, 1:, :] = ((flat[:, 0::2] | (flat[:, 1::2] << np.uint64(32)))
                       .reshape(count, 3, 8))
    return np.ascontiguousarray(lanes, dtype="<u8").tobytes()


def unpack(data) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """`pack` 的逆运算，返回 `(pids, eids, flips, counts, ctrl)`。

    `ctrl` 按 32 位有符号数符号扩展到 int64；其余字段是无符号整数。
    """
    raw = bytes(data)
    if len(raw) % BYTES_PER_PATCH:
        raise ValueError(f"字节数 {len(raw)} 不是每片 {BYTES_PER_PATCH} 字节的整数倍")
    count = len(raw) // BYTES_PER_PATCH
    lanes = np.frombuffer(raw, dtype="<u8").reshape(count, WORDS_PER_PATCH, 8)

    pids = (lanes[:, 0, 0] & np.uint64(_U14)).astype(np.int64)
    eids = np.empty((count, 4), dtype=np.int64)
    eids[:, 0] = (lanes[:, 0, 0] >> np.uint64(16)) & np.uint64(_U16)
    eids[:, 1] = (lanes[:, 0, 0] >> np.uint64(32)) & np.uint64(_U16)
    eids[:, 2] = (lanes[:, 0, 0] >> np.uint64(48)) & np.uint64(_U16)
    eids[:, 3] = lanes[:, 0, 1] & np.uint64(_U16)
    flips = ((lanes[:, 0, 1] >> np.uint64(16)) & np.uint64(_U4)).astype(np.int64)
    counts = np.empty((count, 4), dtype=np.int64)
    for s in range(4):
        counts[:, s] = ((lanes[:, 0, 1] >> np.uint64(20 + 3 * s))
                        & np.uint64(_U3)).astype(np.int64)

    c32 = np.empty((count, 48), dtype=np.int64)
    c32[:, 0::2] = (lanes[:, 1:, :] & np.uint64(0xFFFF_FFFF)).reshape(count, 24)
    c32[:, 1::2] = (lanes[:, 1:, :] >> np.uint64(32)).reshape(count, 24)
    c32 = np.where(c32 >= (1 << 31), c32 - (1 << 32), c32)
    return pids, eids, flips, counts, c32.reshape(count, 4, 4, 3)
