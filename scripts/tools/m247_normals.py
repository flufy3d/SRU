"""M2.47-A：正确的「两侧极限法线夹角」参考实现（用于核对 dispedge 的判据）。"""
from __future__ import annotations

import numpy as np


def bern(t):
    t = np.atleast_1d(np.asarray(t, np.float64))
    return np.stack([(1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t ** 3], -1)


def bern_d(t):
    t = np.atleast_1d(np.asarray(t, np.float64))
    return np.stack([-3 * (1 - t) ** 2, 3 * (1 - t) ** 2 - 6 * t * (1 - t),
                     6 * t * (1 - t) - 3 * t * t, 3 * t * t], -1)


def side_normal(Cp, side, t):
    """Cp (4,4,3) = C[v,u]。返回该侧沿边参数 t 处的极限法线 cross(du, dv)（未归一）。"""
    Cp = np.asarray(Cp, np.float64)
    one = np.array([0.0])
    ts = np.array([t], np.float64)
    if side == 0:      # u=0, 沿 v
        bv, bvd, bu, bud = bern(ts)[0], bern_d(ts)[0], bern(one)[0], bern_d(one)[0]
    elif side == 1:    # u=1
        bv, bvd, bu, bud = bern(ts)[0], bern_d(ts)[0], bern(1.0)[0], bern_d(1.0)[0]
    elif side == 2:    # v=0, 沿 u
        bv, bvd, bu, bud = bern(one)[0], bern_d(one)[0], bern(ts)[0], bern_d(ts)[0]
    else:              # v=1
        bv, bvd, bu, bud = bern(1.0)[0], bern_d(1.0)[0], bern(ts)[0], bern_d(ts)[0]
    du = np.einsum("v,u,vuc->c", bv, bud, Cp)
    dv = np.einsum("v,u,vuc->c", bvd, bu, Cp)
    return np.cross(du, dv)


def angle_deg(a, b):
    la, lb = np.linalg.norm(a), np.linalg.norm(b)
    if la < 1e-12 or lb < 1e-12:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(a @ b / (la * lb), -1, 1))))
