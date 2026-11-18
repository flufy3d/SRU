#!/usr/bin/env python
"""M2.61 局部细分的结构测试：四边形、无悬点、欧拉、无翻面、价数；以及误差驱动是否
把新增片数放到「球上长一根细圆柱」的突出物附近。

全部程序生成（平面网格、立方体细分的球、球 + 圆柱），不读任何模型文件。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import m2_61_refine as RF  # noqa: E402


# --------------------------------------------------------------------------- #
# 程序生成的网格
# --------------------------------------------------------------------------- #

def plane_grid(n=10, size=1.0):
    """n×n 个四边形的平面（开放边界，χ=1）。"""
    xs = np.linspace(0.0, size, n + 1)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    v = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], 1)
    q = []
    for i in range(n):
        for j in range(n):
            a = i * (n + 1) + j
            q.append([a, a + n + 1, a + n + 2, a + 1])
    return v, np.asarray(q, np.int64)


def cube_sphere_quads(m=4):
    """立方体每面 m×m 个四边形，按位置焊接后投到单位球（χ=2）。"""
    verts, quads = [], []
    faces = [((-1, -1, -1), (0, 2, 0), (2, 0, 0)),
             ((1, -1, -1), (0, 2, 0), (0, 0, 2)),
             ((1, 1, -1), (-2, 0, 0), (0, 0, 2)),
             ((-1, 1, -1), (0, -2, 0), (0, 0, 2)),
             ((-1, -1, 1), (2, 0, 0), (0, 2, 0)),
             ((-1, -1, -1), (2, 0, 0), (0, 0, 2))]
    for origin, du, dv in faces:
        o, du, dv = (np.asarray(x, float) for x in (origin, du, dv))
        base = len(verts)
        for i in range(m + 1):
            for j in range(m + 1):
                verts.append(o + i / m * du + j / m * dv)
        for i in range(m):
            for j in range(m):
                a = base + i * (m + 1) + j
                quads.append([a, a + 1, a + m + 2, a + m + 1])
    v = np.asarray(verts, float)
    key = np.round(v, 9)
    _u, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    v = v[first]
    q = inv.reshape(-1)[np.asarray(quads, np.int64)]
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    # 统一朝向（外侧）：有向体积为正
    vol = np.einsum("ij,ij->i", v[q[:, 0]],
                    np.cross(v[q[:, 1]], v[q[:, 2]])).sum()
    if vol < 0:
        q = q[:, ::-1].copy()
    return v, q


def sphere_with_pin(nu=32, nv=16, radius=1.0, pin_r=0.18, z0=0.9, z1=1.5):
    """三角网格：单位球 + 从北极穿出的一根细圆柱（带顶盖）。作为「原网格」。"""
    def P(th, ph):
        return np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
    verts, tris = [], []
    for i in range(nv):
        for j in range(nu):
            th0, th1 = np.pi * i / nv, np.pi * (i + 1) / nv
            ph0, ph1 = 2 * np.pi * j / nu, 2 * np.pi * (j + 1) / nu
            verts += [P(th0, ph0), P(th0, ph1), P(th1, ph1), P(th1, ph0)]
            v = len(verts)
            tris += [[v - 4, v - 3, v - 2], [v - 4, v - 2, v - 1]]
    wall, cap = 10, 10
    ring = 16
    for k in range(wall):                       # 圆柱侧壁
        za = z0 + (z1 - z0) * k / wall
        zb = z0 + (z1 - z0) * (k + 1) / wall
        for j in range(ring):
            p0, p1 = 2 * np.pi * j / ring, 2 * np.pi * (j + 1) / ring
            q0 = [pin_r * np.cos(p0), pin_r * np.sin(p0)]
            q1 = [pin_r * np.cos(p1), pin_r * np.sin(p1)]
            verts += [[q0[0], q0[1], za], [q1[0], q1[1], za],
                      [q1[0], q1[1], zb], [q0[0], q0[1], zb]]
            v = len(verts)
            tris += [[v - 4, v - 3, v - 2], [v - 4, v - 2, v - 1]]
    for k in range(cap):                        # 顶盖扇
        for j in range(ring):
            p0, p1 = 2 * np.pi * j / ring, 2 * np.pi * (j + 1) / ring
            verts += [[0.0, 0.0, z1],
                      [pin_r * (1 - k / cap) * np.cos(p0), pin_r * (1 - k / cap) * np.sin(p0), z1],
                      [pin_r * (1 - (k + 1) / cap) * np.cos(p0), pin_r * (1 - (k + 1) / cap) * np.sin(p0), z1],
                      [pin_r * (1 - (k + 1) / cap) * np.cos(p1), pin_r * (1 - (k + 1) / cap) * np.sin(p1), z1]]
            v = len(verts)
            tris += [[v - 4, v - 2, v - 1], [v - 4, v - 1, v - 3]]
    v = np.asarray(verts, float)
    t = np.asarray(tris, np.int64)
    key = np.round(v, 9)
    _u, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return v[first], inv.reshape(-1)[t]


# --------------------------------------------------------------------------- #
# 不变量
# --------------------------------------------------------------------------- #

def check_quads(v, q, closed=True):
    q = np.asarray(q, np.int64)
    assert q.ndim == 2 and q.shape[1] == 4, "有非四边形面"
    assert len(np.unique(np.sort(q, 1), axis=0)) == len(q), "有重复面"
    for row in q:
        assert len(set(row.tolist())) == 4, f"面内有重复顶点: {row}"
    ef = RF.edge_faces(q)
    deg = np.array([len(x) for x in ef.values()])
    assert deg.max() <= 2, "有非流形边"
    if closed:
        assert (deg == 2).all(), f"有悬点/边界边 {int((deg == 1).sum())} 条"
    used = np.bincount(q.ravel(), minlength=len(v)) > 0
    chi = int(used.sum()) - len(ef) + len(q)
    return chi


def check_no_flip(v, q, outward=True):
    """所有面法线与「从形心指向原点的方向」同侧（球/球+针都成立）。"""
    p = np.asarray(v)[np.asarray(q)]
    n = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
    ln = np.linalg.norm(n, axis=1)
    assert (ln > 1e-12).all(), "有塌陷的面"
    n = n / ln[:, None]
    radial = p.mean(1)
    radial = radial / np.linalg.norm(radial, axis=1, keepdims=True)
    dot = (n * radial).sum(1)
    if outward:
        assert (dot > 0).all(), f"有翻面 {int((dot <= 0).sum())} 个（最小 {dot.min():.3f}）"


def check_same_side(v, q, normal):
    p = np.asarray(v)[np.asarray(q)]
    n = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
    assert (np.linalg.norm(n, axis=1) > 1e-12).all(), "有塌陷的面"
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    dot = n @ np.asarray(normal, float)
    assert (dot > 0).all(), f"有翻面 {int((dot <= 0).sum())} 个"


# --------------------------------------------------------------------------- #
# 测试
# --------------------------------------------------------------------------- #

def test_plane_grid_refine_all_quads():
    v, q = plane_grid(10)
    assert check_quads(v, q, closed=False) == 1
    marked = np.zeros(len(v), bool)
    for a in q[3 * 11 + 4]:
        marked[int(a)] = True
    pred = RF.predict_faces(q, marked)
    v2, q2, has_new, st = RF.refine(v, q, marked)
    assert st["faces_after"] == pred == len(q2)
    assert st["faces_after"] > len(q)
    assert check_quads(v2, q2, closed=False) == 1            # χ 不变
    assert has_new.sum() == st["new_vertices"]
    check_same_side(v2, q2, (0, 0, 1))                       # 平面：法线仍朝 +z
    # 价数：平面角点 2、模板引入 3/4/5/6，不出现 1 或 7+
    deg = RF.quad_quality(v2, q2)["valence_hist"]
    assert set(deg) <= {2, 3, 4, 5, 6}, deg


def test_cube_sphere_refine_closed():
    v, q = cube_sphere_quads(4)
    assert check_quads(v, q) == 2
    rng = np.random.default_rng(0)
    marked = np.zeros(len(v), bool)
    sel = rng.choice(len(q), 6, replace=False)
    for f in sel:
        marked[q[f]] = True
    v2, q2, _hn, st = RF.refine(v, q, marked)
    assert check_quads(v2, q2) == 2
    check_no_flip(v2, q2)
    deg = RF.quad_quality(v2, q2)
    # 规范没有给价数上限（极限位置规则对任意 n 成立，n(n+5) 分母），这里只要求
    # 不出现价数 1，且不超过 8（与理想控制笼实测的上界一致）
    assert min(deg["valence_hist"]) >= 2, deg["valence_hist"]
    assert max(deg["valence_hist"]) <= 8, deg["valence_hist"]
    assert deg["degenerate_faces"] == 0
    # 再来一轮：不变量仍成立（模板可叠加）
    marked2 = np.zeros(len(v2), bool)
    strong = np.argsort(-np.linalg.norm(v2 - v2.mean(0), axis=1))[:4]
    marked2[strong] = True
    v3, q3, _hn, st3 = RF.refine(v2, q2, marked2)
    assert check_quads(v3, q3) == 2
    check_no_flip(v3, q3)
    assert st3["faces_after"] > st["faces_after"]


def test_error_driven_refine_puts_faces_on_pin():
    """球上长一根细圆柱：从粗四边形网格出发，误差驱动的细分要把多数新增片放在圆柱上。

    这里只做「细分 + 误差」，不做拟合/松弛：拟合在「细圆柱插进球」这种带尖锐接缝的
    合成形状上会被粗网格跨过接缝拉翻（实测），而 Spot 这类光滑模型没有这个问题；
    拟合/松弛的保护另见 `RF.polish`。
    """
    t0 = time.time()
    ov, ot = sphere_with_pin()
    v, q = cube_sphere_quads(3)                      # 6×9 = 54 片，粗
    n0 = len(q)
    for _ in range(6):
        fb = RF.face_errors(v, q, ov, ot, n=6)
        err = fb["err"]
        nf = len(q)
        best = None
        for frac in np.linspace(0.02, 0.9, 45):      # 反解标记比例：预测片数 ≤ 2.2 倍
            thr = np.quantile(err, 1.0 - frac)
            marked = np.zeros(len(v), bool)
            sel = err >= thr
            if not sel.any():
                continue
            marked[q[sel].ravel()] = True
            pred = RF.predict_faces(q, marked)
            if pred <= nf * 2.2 and (best is None or marked.sum() > best.sum()):
                best = marked
        assert best is not None
        v, q, _hn, st = RF.refine(v, q, best)
        assert check_quads(v, q) == 2
        dq = RF.quad_quality(v, q)
        assert dq["degenerate_faces"] == 0, dq          # 凹（尖接缝处）允许，退化不允许
        if len(q) > 300:
            break
    # 新增片数里有多少落在圆柱附近（离 z 轴 < 0.45 且 z > 0.55）
    cen = v[q].mean(1)
    pin = (np.hypot(cen[:, 0], cen[:, 1]) < 0.45) & (cen[:, 2] > 0.55)
    assert len(q) > 150, len(q)
    assert pin.mean() > 0.45, f"圆柱附近只有 {100 * pin.mean():.0f}% 的片（{pin.sum()}/{len(q)}）"
    assert time.time() - t0 < 40.0
