"""M1.4 法线与 G-buffer 辅助（整数，可综合形式）。

后端：大数组走 `sru.core.xp.pick_arrs` 选的数组库（默认 numpy；`SRU_BACKEND=cuda`
时 cupy）。所有运算仍是 int64 的加减乘、比较、移位，两个后端逐位相同。
`_floor_log2` / `_block_float` 的移位量用整数位长直接算（6 次条件右移），
与原来 63 次循环的结论逐位相同，同时避免在显卡上提交 63 个内核。
"""

from __future__ import annotations

import numpy as np

from . import golden
from . import xp as _xp

NORMAL_T_BITS = 16  # 块浮点有效位数（含符号）


def _bit_len(x, xp):
    """非负 int64 的位长（= floor(log2(x)) + 1，x=0 时为 0），全整数。"""
    m = xp.asarray(x, dtype=xp.int64).copy()
    n = xp.zeros(m.shape, dtype=xp.int64)
    for shift in (32, 16, 8, 4, 2, 1):
        big = m >> shift
        pos = big > 0
        n = n + xp.where(pos, xp.int64(shift), xp.int64(0))
        m = xp.where(pos, big, m)
    return n + (m > 0).astype(xp.int64)


def _floor_log2(x, xp=None):
    """floor(log2(x))（x <= 0 时为 0），等价于原来 63 次条件比较的循环。"""
    if xp is None:
        xp = _xp.pick_arrs(x)
    x = xp.asarray(x, dtype=xp.int64).reshape(-1)
    bl = _bit_len(xp.maximum(x, xp.int64(0)), xp)
    return xp.where(x > 0, bl - 1, xp.int64(0))


_RSQRT_LUT = np.zeros(1 << 8, dtype=np.int64)
for _i in range(1 << 8):
    _m_mid = (1 << 24) + (_i << 16) + (1 << 15)
    _M = np.divide(_m_mid, (1 << 24))
    _RSQRT_LUT[_i] = int(round(np.divide((1 << 19), np.sqrt(_M))))


def _block_float(arr, T, xp=None):
    if xp is None:
        xp = _xp.pick_arrs(arr)
    arr = xp.asarray(arr, dtype=xp.int64)
    orig = arr.shape
    arr = arr.reshape(-1, 3)
    K = arr.shape[0]
    maxabs = xp.max(xp.abs(arr), axis=1)
    # 原来对 s=1..63 逐个比较 `maxabs >= 2^(T-2+s)`，取最大的 s；
    # 这个条件等价于 `bitlen(maxabs) >= T-1+s`，所以 s = bitlen - (T-1)，
    # 再夹到 0（没有条件成立）与 62（超出 int64 正数范围的条件恒为假）。
    shifts = xp.clip(_bit_len(maxabs, xp) - xp.int64(T - 1),
                     xp.int64(0), xp.int64(62))

    shifts3 = xp.broadcast_to(shifts[:, None], arr.shape).copy()
    safe = xp.where(shifts3 > 0, shifts3 - 1, xp.int64(0))
    half = xp.where(shifts3 > 0, xp.left_shift(xp.ones_like(shifts3), safe),
                    xp.int64(0))
    sign = xp.sign(arr).astype(xp.int64)
    out = xp.where(shifts3 == 0, arr, xp.right_shift(arr + sign * half, shifts3))
    return out.reshape(orig).astype(xp.int64), shifts


def _rsqrt_unit(x, xp=None):
    if xp is None:
        xp = _xp.pick_arrs(x)
    x = xp.asarray(x, dtype=xp.int64).reshape(-1)
    K = x.shape[0]
    out_y = xp.zeros(K, dtype=xp.int64)
    out_s = xp.zeros(K, dtype=xp.int64)

    pos = x > 0
    if not bool(xp.any(pos)):
        return out_y.reshape(-1), out_s.reshape(-1)

    xx = x[pos].astype(xp.int64)
    fl = _floor_log2(xx, xp)
    e = fl - 24
    neg = e < 0
    m = xp.empty(xx.shape, dtype=xp.int64)
    if bool(xp.any(neg)):
        m[neg] = xx[neg] << (-e[neg])
    e = xp.where(neg, xp.int64(0), e)
    nneg = ~neg
    if bool(xp.any(nneg)):
        m[nneg] = xx[nneg] >> e[nneg]

    odd = (e % 2 == 1)

    LUT = (_xp.device_const(_RSQRT_LUT, "rsqrt_lut", _RSQRT_LUT)
           if xp is not np else _RSQRT_LUT)
    idx = (m >> 16) & 0xFF
    y = LUT[idx].copy()

    q = 19
    r = 24
    for _ in range(2):
        t = (m * y * y) >> (24 + 2 * q - r)
        factor = (3 << r) - t
        y = (y * factor) >> (r + 1)

    if bool(xp.any(odd)):
        C = int(round(np.divide((1 << q), np.sqrt(2))))
        y = xp.where(odd, (y * C) >> q, y)

    s = q + 12 + (e // 2)

    out_y[pos] = y.astype(xp.int64)
    out_s[pos] = s.astype(xp.int64)
    return out_y.reshape(-1), out_s.reshape(-1)


def normal_from_tangents(du, dv, T=NORMAL_T_BITS, xp=None):
    if xp is None:
        xp = _xp.pick_arrs(du, dv)
    du = xp.asarray(du)
    dv = xp.asarray(dv)
    orig_shape = du.shape
    du = du.reshape(-1, 3)
    dv = dv.reshape(-1, 3)
    K = du.shape[0]

    du_bf, shu = _block_float(du, T, xp)
    dv_bf, shv = _block_float(dv, T, xp)

    cx = du_bf[:, 1] * dv_bf[:, 2] - du_bf[:, 2] * dv_bf[:, 1]
    cy = du_bf[:, 2] * dv_bf[:, 0] - du_bf[:, 0] * dv_bf[:, 2]
    cz = du_bf[:, 0] * dv_bf[:, 1] - du_bf[:, 1] * dv_bf[:, 0]

    r = max(0, (4 * T - 62 + 1) // 2)
    if r > 0:
        half = 1 << (r - 1)
        cxr = xp.where(cx >= 0, (cx + half) >> r, -((-cx + half) >> r))
        cyr = xp.where(cy >= 0, (cy + half) >> r, -((-cy + half) >> r))
        czr = xp.where(cz >= 0, (cz + half) >> r, -((-cz + half) >> r))
    else:
        cxr, cyr, czr = cx, cy, cz

    mag2 = cxr * cxr + cyr * cyr + czr * czr

    y, s = _rsqrt_unit(mag2, xp)

    Q = 1 << 14
    out = xp.zeros((K, 3), dtype=xp.int64)
    nz = mag2 > 0
    if bool(xp.any(nz)):
        yy = y[nz]
        ss = s[nz]
        for ci, comp in enumerate((cxr, cyr, czr)):
            cc = comp[nz].astype(xp.int64)
            num = cc * yy
            den_exp = ss - 14
            # den_exp > 0 guaranteed (s >= 31)
            halfd = xp.left_shift(xp.ones_like(den_exp), den_exp - 1)
            sign = xp.sign(num).astype(xp.int64)
            vals = xp.right_shift(num + sign * halfd, den_exp)
            out[nz, ci] = vals.astype(xp.int64)

    deg = ~nz
    if bool(xp.any(deg)):
        out[deg, 2] = Q

    return out.reshape(orig_shape).astype(xp.int64)


def oct_encode(nx, ny, nz):
    # 按输入数组所在的后端（不按大小）：G-buffer 打包要与其输入同一后端。
    xp = _xp.module_of(nx)
    nx = xp.asarray(nx, dtype=xp.int64).reshape(-1)
    ny = xp.asarray(ny, dtype=xp.int64).reshape(-1)
    nz = xp.asarray(nz, dtype=xp.int64).reshape(-1)
    l1 = xp.abs(nx) + xp.abs(ny) + xp.abs(nz)
    l1 = xp.where(l1 == 0, xp.int64(1), l1)
    rec_r, rec_s = golden.reciprocal(l1, xp)
    SCALE = 255
    half = xp.left_shift(xp.ones_like(rec_s), rec_s - 1)
    ax = xp.right_shift(xp.abs(nx) * SCALE * rec_r + half, rec_s)
    ay = xp.right_shift(xp.abs(ny) * SCALE * rec_r + half, rec_s)
    sx = xp.where(nx >= 0, xp.int64(1), xp.int64(-1))
    sy = xp.where(ny >= 0, xp.int64(1), xp.int64(-1))
    tx = sx * ax
    ty = sy * ay
    mask = nz < 0
    if bool(xp.any(mask)):
        ox = tx.copy()
        oy = ty.copy()
        tx = xp.where(mask, xp.where(ox >= 0, xp.int64(1), xp.int64(-1))
                      * (SCALE - xp.abs(oy)), tx)
        ty = xp.where(mask, xp.where(oy >= 0, xp.int64(1), xp.int64(-1))
                      * (SCALE - xp.abs(ox)), ty)
    tx = xp.clip(tx, -SCALE, SCALE)
    ty = xp.clip(ty, -SCALE, SCALE)
    return tx, ty


def oct_decode(tx, ty):
    xp = _xp.module_of(tx)
    tx = xp.asarray(tx, dtype=xp.int64).reshape(-1)
    ty = xp.asarray(ty, dtype=xp.int64).reshape(-1)
    x = tx.copy()
    y = ty.copy()
    SCALE = 255
    z = SCALE - xp.abs(x) - xp.abs(y)
    mask = z < 0
    if bool(xp.any(mask)):
        sx = xp.where(x >= 0, xp.int64(1), xp.int64(-1))
        sy = xp.where(y >= 0, xp.int64(1), xp.int64(-1))
        ax = xp.abs(x)
        ay = xp.abs(y)
        x_new = sx * (SCALE - ay)
        y_new = sy * (SCALE - ax)
        x = xp.where(mask, x_new, x)
        y = xp.where(mask, y_new, y)
    return xp.stack([x, y, z], axis=1)


def compute_normal(du, dv):
    return normal_from_tangents(du, dv)
