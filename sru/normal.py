"""M1.4 法线与 G-buffer 辅助（整数）。"""

from __future__ import annotations

import math

import numpy as np

from . import golden
from . import patch as _patch


def normal_from_tangents(du, dv):
    du = np.asarray(du)
    dv = np.asarray(dv)
    orig_shape = du.shape
    du = du.reshape(-1, 3)
    dv = dv.reshape(-1, 3)
    K = du.shape[0]

    if du.dtype != object:
        du = du.astype(object)
    if dv.dtype != object:
        dv = dv.astype(object)

    cross = np.cross(du, dv)  # (K,3) object
    mag2 = (cross ** 2).sum(axis=1)
    magi = np.array([math.isqrt(int(x)) for x in mag2.ravel()], dtype=object).reshape(mag2.shape)
    need = (magi + 1) * (magi + 1) <= mag2
    magi = np.where(need, magi + 1, magi)
    need2 = magi * magi > mag2
    magi = np.where(need2, magi - 1, magi)

    Q = 1 << 14
    out = np.zeros((K, 3), dtype=np.int64)
    nz = np.array([int(x) > 0 for x in magi.ravel()], dtype=bool).reshape(magi.shape)
    if nz.any():
        mags = magi[nz]
        comp0 = cross[nz, 0]
        comp1 = cross[nz, 1]
        comp2 = cross[nz, 2]
        for ci, comp in enumerate((comp0, comp1, comp2)):
            vals = []
            for cc, mm in zip(comp.ravel(), mags.ravel()):
                mm = int(mm)
                v = int(cc)
                if mm == 0:
                    vals.append(0)
                else:
                    q = (abs(v) * Q + mm // 2) // mm
                    if v < 0:
                        q = -q
                    vals.append(q)
            out[nz, ci] = np.array(vals, dtype=np.int64)
    deg = ~nz
    if deg.any():
        out[deg, 2] = Q
    return out.reshape(orig_shape).astype(np.int64)


def oct_encode(nx, ny, nz):
    nx = np.asarray(nx, dtype=np.int64).reshape(-1)
    ny = np.asarray(ny, dtype=np.int64).reshape(-1)
    nz = np.asarray(nz, dtype=np.int64).reshape(-1)
    l1 = np.abs(nx) + np.abs(ny) + np.abs(nz)
    l1 = np.where(l1 == 0, 1, l1)
    SCALE = 255
    ax = (np.abs(nx) * SCALE + l1 // 2) // l1
    ay = (np.abs(ny) * SCALE + l1 // 2) // l1
    sx = np.where(nx >= 0, 1, -1)
    sy = np.where(ny >= 0, 1, -1)
    tx = sx * ax
    ty = sy * ay
    mask = nz < 0
    if mask.any():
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
    if mask.any():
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
