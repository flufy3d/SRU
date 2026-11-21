"""沿法线位移（全整数，逐顶点，向量化）。

金模型里位移顶点的那一步，从 `sru.core.fill.prepare` 抽出来：

    dq = (code - zero) * step_q16            # Q16 米
    x' = x + round_div(dq * nx, 2^14)        # Q16 视图坐标
    y' = y + round_div(dq * ny, 2^14)
    d' = d - round_div(dq * nz, 2^14)        # d 是深度 = -z，所以法线 z 分量取负

`round_div` 是 `sru.core.golden.round_div`：四舍五入、恰好一半时远离零。

各量的位宽与符号（正式资产 `m41_shade.sru` 三个机位 800×600 实测，2026-11-21）：

- `x_q` / `y_q` / `d_q`：有符号 40 位（`sru_vertex_q16` 的输出）。实测位移前
  -58092..261680（19 位有符号），位移后不变宽，仍在 40 位内。
- `nx` / `ny` / `nz`：有符号 16 位，Q1.14（`normal.normal_from_tangents`），
  实测 -16385..16384。
- `code`：无符号 8 位，0..255；`zero = 128`，所以 `code - zero` 是 −128..127。
- `step_q16`：有符号，Q16 米 / 码值。正式资产 16128 片实测 1..8（5 位有符号）；
  RTL 的 `SW` 默认 8 位（-128..127，对实测最大值留 16 倍余量）。
- `dq`：`(code - zero) * step_q16`，Q16 米；实测 -904..679（11 位有符号）。
- `dq * n`：Q30 米（Q16 × Q1.14）；实测 -12_278_888..12_811_488（25 位有符号）。
- 位移量 `round_div(dq * n, 2^14)`：实测最大绝对值 782（11 位有符号）。
- 每帧经过本函数的顶点 142609 / 168320 / 177261 个（胸像 / 脸 / 全身），
  其中位移量非零的 87639 / 143895 / 111186 个（这三个机位上 `dq != 0` 的顶点
  都会至少动一个分量）。

整批 numpy 运算，没有逐顶点循环；只做整数乘、加、减与常数除法，与 RTL
逐位一致（RTL 见 `rtl/src/tex/sru_displace.sv`）。
"""

from __future__ import annotations

import numpy as np

from . import golden

SHIFT = 14          # 法线小数位（Q1.14）
ZERO = 128          # 位移码值的中性值（0 位移）


def displace_q16(x_q, y_q, d_q, nx, ny, nz, code, step_q16, zero: int = ZERO):
    """按法线位移一批顶点，返回 (x_q, y_q, d_q)；全部是 int64 数组。

    参数见模块文档。`zero` 是位移码值的中性值，正式资产固定 128。
    """
    x_q = np.asarray(x_q, dtype=np.int64)
    y_q = np.asarray(y_q, dtype=np.int64)
    d_q = np.asarray(d_q, dtype=np.int64)
    nx = np.asarray(nx, dtype=np.int64)
    ny = np.asarray(ny, dtype=np.int64)
    nz = np.asarray(nz, dtype=np.int64)
    code = np.asarray(code, dtype=np.int64)
    step_q16 = np.asarray(step_q16, dtype=np.int64)

    dq = (code - int(zero)) * step_q16                       # Q16 米
    den = 1 << SHIFT
    dx = golden.round_div(dq * nx, den)
    dy = golden.round_div(dq * ny, den)
    dz = golden.round_div(dq * nz, den)
    return x_q + dx, y_q + dy, d_q - dz
