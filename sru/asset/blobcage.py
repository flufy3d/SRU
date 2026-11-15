"""小零件的控制笼：把一个方球网格贴到零件表面（离线工具，浮点）。

纽扣、小蝴蝶结的花瓣这类两三厘米的小壳，弦收缩抽不动（弦都是闭合的），带状网格又会把它
压成一张平片。这里用固定拓扑：立方体每条棱分 n 段的表面网格（n=1 是 8 点 6 面，n=2 是
26 点 24 面，n=3 是 56 点 54 面），全是四边面，只有 8 个价为 3 的奇异点。顶点从零件中心
沿方向射线打到原网格最远的交点上；打不中（零件背面是敞开的）就取原网格上的最近点。
"""
from __future__ import annotations

import numpy as np

from .purequad import closest_points_and_normals


def cube_sphere(n: int):
    """立方体表面网格。返回 (points (K,3) 取值在 [-1,1]，quads (6n²,4) 外法线朝外)。"""
    n = int(n)
    index = {}
    pts = []

    def vid(i, j, k):
        key = (i, j, k)
        if key not in index:
            index[key] = len(pts)
            pts.append((2.0 * i / n - 1.0, 2.0 * j / n - 1.0, 2.0 * k / n - 1.0))
        return index[key]

    quads = []
    for axis in range(3):
        a, b = (axis + 1) % 3, (axis + 2) % 3
        for side in (0, n):
            for i in range(n):
                for j in range(n):
                    ring = []
                    for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        c = [0, 0, 0]
                        c[axis], c[a], c[b] = side, i + di, j + dj
                        ring.append(vid(*c))
                    quads.append(ring if side == n else ring[::-1])
    return np.asarray(pts, np.float64), np.asarray(quads, np.int64)


def _ray_farthest(origin, dirs, v, t):
    """每条射线与三角网格最远的交点参数；打不中为 -1。"""
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    e1, e2 = b - a, c - a                                   # (T,3)
    p = np.cross(dirs[:, None, :], e2[None])                # (R,T,3)
    det = np.einsum('tk,rtk->rt', e1, p)
    ok = np.abs(det) > 1e-18
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = origin[None, :] - a                                 # (T,3)
    uu = np.einsum('tk,rtk->rt', s, p) * inv
    q = np.cross(s, e1)                                     # (T,3)
    vv = np.einsum('rk,tk->rt', dirs, q) * inv
    tt = np.einsum('tk,tk->t', e2, q)[None, :] * inv
    hit = ok & (uu >= -1e-9) & (vv >= -1e-9) & (uu + vv <= 1 + 1e-9) & (tt > 1e-9)
    return np.where(hit, tt, -1.0).max(axis=1)


def blob_cage(v: np.ndarray, t: np.ndarray, n: int = 2):
    """把方球网格贴到小零件 (v, t) 上。返回 (vertices (K,3), quads (M,4))。"""
    v = np.asarray(v, np.float64)
    t = np.asarray(t, np.int64)
    ctr0 = v.mean(0)
    _, _, axes = np.linalg.svd(v - ctr0, full_matrices=False)       # 主轴
    local = (v - ctr0) @ axes.T
    lo, hi = local.min(0), local.max(0)
    ctr = ctr0 + ((lo + hi) / 2) @ axes
    half = np.maximum((hi - lo) / 2, 1e-5)
    cube, quads = cube_sphere(n)
    unit = cube / np.linalg.norm(cube, axis=1, keepdims=True)
    dirs = (unit * half) @ axes                                     # 椭球方向（世界坐标）
    length = np.linalg.norm(dirs, axis=1, keepdims=True)
    dirs_n = dirs / length
    far = _ray_farthest(ctr, dirs_n, v, t)
    out = ctr[None] + dirs_n * far[:, None]
    miss = far < 0
    if miss.any():
        cp, _ = closest_points_and_normals(ctr[None] + dirs[miss], v, t, k=min(16, len(t)))
        out[miss] = cp
    if np.linalg.det(axes) < 0:                                     # 主轴系是左手系时翻回外法线朝外
        quads = quads[:, ::-1]
    return out, quads
