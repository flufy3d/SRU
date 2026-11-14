"""M1.4 法线与 G-buffer 辅助（整数，可综合形式）。"""

from __future__ import annotations

import numpy as np

from . import golden

NORMAL_T_BITS = 16  # 块浮点有效位数（含符号）


def _floor_log2(x):
    x = np.asarray(x, dtype=np.int64).reshape(-1)
    fl = np.zeros(x.shape, dtype=np.int64)
    for k in range(1, 64):
        fl = np.where(x >= (1 << k), k, fl)
    return fl


_RSQRT_LUT = np.zeros(1 << 8, dtype=np.int64)
for _i in range(1 << 8):
    _m_mid = (1 << 24) + (_i << 16) + (1 << 15)
    _M = np.divide(_m_mid, (1 << 24))
    _RSQRT_LUT[_i] = int(round(np.divide((1 << 19), np.sqrt(_M))))


def _block_float(arr, T):
    arr = np.asarray(arr, dtype=np.int64)
    orig = arr.shape
    arr = arr.reshape(-1, 3)
    K = arr.shape[0]
    maxabs = np.max(np.abs(arr), axis=1)
    shifts = np.zeros(K, dtype=np.int64)
    for s in range(1, 64):
        shifts = np.where(maxabs >= (1 << (T - 2 + s)), s, shifts)

    shifts3 = np.broadcast_to(shifts[:, None], arr.shape).copy()
    safe = np.where(shifts3 > 0, shifts3 - 1, 0)
    half = np.where(shifts3 > 0, np.left_shift(np.ones_like(shifts3), safe), 0)
    sign = np.sign(arr).astype(np.int64)
    out = np.where(shifts3 == 0, arr, np.right_shift(arr + sign * half, shifts3))
    return out.reshape(orig).astype(np.int64), shifts


def _rsqrt_unit(x):
    x = np.asarray(x, dtype=np.int64).reshape(-1)
    K = x.shape[0]
    out_y = np.zeros(K, dtype=np.int64)
    out_s = np.zeros(K, dtype=np.int64)

    pos = x > 0
    if not bool(pos.any()):
        return out_y.reshape(-1), out_s.reshape(-1)

    xx = x[pos].astype(np.int64)
    fl = _floor_log2(xx)
    e = fl - 24
    neg = e < 0
    m = np.empty(xx.shape, dtype=np.int64)
    if bool(neg.any()):
        m[neg] = xx[neg] << (-e[neg])
    e = np.where(neg, 0, e)
    nneg = ~neg
    if bool(nneg.any()):
        m[nneg] = xx[nneg] >> e[nneg]

    odd = (e % 2 == 1)

    LUT = _RSQRT_LUT
    idx = (m >> 16) & 0xFF
    y = LUT[idx].copy()

    q = 19
    r = 24
    for _ in range(2):
        t = (m * y * y) >> (24 + 2 * q - r)
        factor = (3 << r) - t
        y = (y * factor) >> (r + 1)

    if bool(odd.any()):
        C = int(round(np.divide((1 << q), np.sqrt(2))))
        y = np.where(odd, (y * C) >> q, y)

    s = q + 12 + (e // 2)

    out_y[pos] = y.astype(np.int64)
    out_s[pos] = s.astype(np.int64)
    return out_y.reshape(-1), out_s.reshape(-1)


def normal_from_tangents(du, dv, T=NORMAL_T_BITS):
    du = np.asarray(du)
    dv = np.asarray(dv)
    orig_shape = du.shape
    du = du.reshape(-1, 3)
    dv = dv.reshape(-1, 3)
    K = du.shape[0]

    du_bf, shu = _block_float(du, T)
    dv_bf, shv = _block_float(dv, T)

    cx = du_bf[:, 1] * dv_bf[:, 2] - du_bf[:, 2] * dv_bf[:, 1]
    cy = du_bf[:, 2] * dv_bf[:, 0] - du_bf[:, 0] * dv_bf[:, 2]
    cz = du_bf[:, 0] * dv_bf[:, 1] - du_bf[:, 1] * dv_bf[:, 0]

    r = max(0, (4 * T - 62 + 1) // 2)
    if r > 0:
        half = 1 << (r - 1)
        cxr = np.where(cx >= 0, (cx + half) >> r, -((-cx + half) >> r))
        cyr = np.where(cy >= 0, (cy + half) >> r, -((-cy + half) >> r))
        czr = np.where(cz >= 0, (cz + half) >> r, -((-cz + half) >> r))
    else:
        cxr, cyr, czr = cx, cy, cz

    mag2 = cxr * cxr + cyr * cyr + czr * czr

    y, s = _rsqrt_unit(mag2)

    Q = 1 << 14
    out = np.zeros((K, 3), dtype=np.int64)
    nz = mag2 > 0
    if bool(nz.any()):
        yy = y[nz]
        ss = s[nz]
        for ci, comp in enumerate((cxr, cyr, czr)):
            cc = comp[nz].astype(np.int64)
            num = cc * yy
            den_exp = ss - 14
            # den_exp > 0 guaranteed (s >= 31)
            halfd = np.left_shift(np.ones_like(den_exp), den_exp - 1)
            sign = np.sign(num).astype(np.int64)
            vals = np.right_shift(num + sign * halfd, den_exp)
            out[nz, ci] = vals.astype(np.int64)

    deg = ~nz
    if bool(deg.any()):
        out[deg, 2] = Q

    return out.reshape(orig_shape).astype(np.int64)


def oct_encode(nx, ny, nz):
    nx = np.asarray(nx, dtype=np.int64).reshape(-1)
    ny = np.asarray(ny, dtype=np.int64).reshape(-1)
    nz = np.asarray(nz, dtype=np.int64).reshape(-1)
    l1 = np.abs(nx) + np.abs(ny) + np.abs(nz)
    l1 = np.where(l1 == 0, 1, l1)
    rec_r, rec_s = golden.reciprocal(l1)
    SCALE = 255
    half = np.left_shift(np.ones_like(rec_s), rec_s - 1)
    ax = np.right_shift(np.abs(nx) * SCALE * rec_r + half, rec_s)
    ay = np.right_shift(np.abs(ny) * SCALE * rec_r + half, rec_s)
    sx = np.where(nx >= 0, 1, -1)
    sy = np.where(ny >= 0, 1, -1)
    tx = sx * ax
    ty = sy * ay
    mask = nz < 0
    if bool(mask.any()):
        ox = tx.copy()
        oy = ty.copy()
        tx = np.where(mask, np.where(ox >= 0, 1, -1) * (SCALE - np.abs(oy)), tx)
        ty = np.where(mask, np.where(oy >= 0, 1, -1) * (SCALE - np.abs(ox)), ty)
    tx = np.clip(tx, -SCALE, SCALE)
    ty = np.clip(ty, -SCALE, SCALE)
    return tx, ty


def oct_decode(tx, ty):
    tx = np.asarray(tx, dtype=np.int64).reshape(-1)
    ty = np.asarray(ty, dtype=np.int64).reshape(-1)
    x = tx.copy()
    y = ty.copy()
    SCALE = 255
    z = SCALE - np.abs(x) - np.abs(y)
    mask = z < 0
    if bool(mask.any()):
        sx = np.where(x >= 0, 1, -1)
        sy = np.where(y >= 0, 1, -1)
        ax = np.abs(x)
        ay = np.abs(y)
        x_new = sx * (SCALE - ay)
        y_new = sy * (SCALE - ax)
        x = np.where(mask, x_new, x)
        y = np.where(mask, y_new, y)
    return np.stack([x, y, z], axis=1)


def compute_normal(du, dv):
    return normal_from_tangents(du, dv)
