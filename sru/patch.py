"""双三次 B 样条面片：浮点参考求值与位精确的前向差分切分。

约定（见 docs/spec/primitive-fd-bicubic-v0.md）：

- 一片由 4x4 控制点 ``P[a][b]`` 定义，``a`` 沿 u，``b`` 沿 v，参数域 [0,1]^2。
- 切分步长 h = 2^-k，两个方向各自取 ku、kv，输出 (2^kv + 1) x (2^ku + 1) 个采样点。
- 整数切分的输出带固定比例 ``fd_scale(ku, kv) = 36 * 2^(3ku + 3kv)``：
  36 来自 B 样条基的 1/6（两个方向），2^(3k) 是每个方向的保护位。
  在这个比例下递推没有任何舍入，结果与多项式精确值逐位相等。
- 递推只用加法；初值只用移位和常系数加法（6a = 4a + 2a）。
"""

from __future__ import annotations

import numpy as np

# 6 * (B 样条基 -> 幂基)。第 i 行是 t^i 的系数，列是 4 个控制点。
BSPLINE_M6 = np.array(
    [
        [1, 4, 1, 0],
        [-3, 0, 3, 0],
        [3, -6, 3, 0],
        [-1, 3, -3, 1],
    ],
    dtype=np.int64,
)


def fd_scale(ku: int, kv: int) -> int:
    """整数切分输出相对真实坐标的放大倍数。"""
    return 36 << (3 * ku + 3 * kv)


def fd_init_matrix(k: int) -> np.ndarray:
    """幂基系数 (c0..c3) -> t=0 处的 (f, d1, d2, d3)，整体放大 2^(3k)。"""
    s = 1 << k
    return np.array(
        [
            [s * s * s, 0, 0, 0],
            [0, s * s, s, 1],
            [0, 0, 2 * s, 6],
            [0, 0, 0, 6],
        ],
        dtype=object,
    )


def eval_float(ctrl: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """浮点参考：ctrl (..., 4, 4, C)，u/v 可广播，返回 (..., *u.shape, C)。"""
    m = BSPLINE_M6.astype(np.float64) / 6.0
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    bu = np.stack([u**i for i in range(4)], axis=-1) @ m  # (..., 4)
    bv = np.stack([v**i for i in range(4)], axis=-1) @ m
    return np.einsum("...a,...b,...abc->...c", bu, bv, np.asarray(ctrl, dtype=np.float64))


def required_bits(ctrl_max_abs: int, ku: int, kv: int) -> int:
    """切分器寄存器位宽的保守上界（含符号位）。

    外层状态要同时带两个方向的保护位，这是位宽的主要来源；
    内层（沿 u）理论上只需 3ku 位保护位，能否截短由 M1 的位精确实验决定。
    """
    bound = int(ctrl_max_abs) * 144 * 64 << (3 * ku + 3 * kv)
    return bound.bit_length() + 1


def dice(ctrl: np.ndarray, ku: int, kv: int) -> np.ndarray:
    """位精确前向差分切分。

    ctrl: 整数数组 (N, 4, 4, C)。返回 (N, 2^kv + 1, 2^ku + 1, C)，
    数值 = fd_scale(ku, kv) * X(u_i, v_j)，精确无舍入。
    位宽不超过 63 位时用 int64，否则退回 Python 大整数（慢，但仍精确）。
    """
    ctrl = np.asarray(ctrl)
    if not (np.issubdtype(ctrl.dtype, np.integer) or ctrl.dtype == object):
        raise TypeError("dice() 只接受整数控制点；先做定点量化")
    if ctrl.ndim != 4 or ctrl.shape[1:3] != (4, 4):
        raise ValueError("ctrl 形状必须是 (N, 4, 4, C)")
    n, _, _, c = ctrl.shape
    max_abs = int(max(abs(int(ctrl.max())), abs(int(ctrl.min())))) if ctrl.size else 0
    dtype = np.int64 if required_bits(max_abs, ku, kv) <= 63 else object

    m = BSPLINE_M6.astype(object)
    eu = fd_init_matrix(ku)
    ev = fd_init_matrix(kv)
    # d[n, i, j, c]：u 方向第 i 阶差分的 v 方向第 j 阶差分。
    d = np.einsum("ia,nabc,jb->nijc", eu @ m, ctrl.astype(object), ev @ m).astype(dtype)

    nu, nv = 1 << ku, 1 << kv
    out = np.empty((n, nv + 1, nu + 1, c), dtype=dtype)
    for j in range(nv + 1):
        row = d[:, :, 0, :].copy()  # (N, 4, C)：本行的 f, du1, du2, du3
        for i in range(nu + 1):
            out[:, j, i] = row[:, 0]
            row[:, 0] += row[:, 1]
            row[:, 1] += row[:, 2]
            row[:, 2] += row[:, 3]
        d[:, :, 0] += d[:, :, 1]
        d[:, :, 1] += d[:, :, 2]
        d[:, :, 2] += d[:, :, 3]
    return out


def max_ctrl_step(ctrl: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """每片在 u、v 方向上相邻控制点的最大间距，是 |dX/du|、|dX/dv| 的上界。

    均匀三次 B 样条的导数是相邻控制点差的凸组合，所以这个上界是严格的。
    ctrl: (N, 4, 4, C) 浮点。返回两个 (N,) 数组。
    """
    ctrl = np.asarray(ctrl, dtype=np.float64)
    du = np.linalg.norm(ctrl[:, 1:] - ctrl[:, :-1], axis=-1).max(axis=(1, 2))
    dv = np.linalg.norm(ctrl[:, :, 1:] - ctrl[:, :, :-1], axis=-1).max(axis=(1, 2))
    return du, dv
