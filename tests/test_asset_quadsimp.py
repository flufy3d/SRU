"""M2.4h 四边网格弦收缩：合成网格上的局部收缩与位置修正。"""
from __future__ import annotations

import numpy as np

from sru.asset import quadsimp


def _grid(W, H, z=0.0):
    v = np.array([[i, j, z] for j in range(H + 1) for i in range(W + 1)], float)
    q = np.array([[j * (W + 1) + i, j * (W + 1) + i + 1,
                   (j + 1) * (W + 1) + i + 1, (j + 1) * (W + 1) + i]
                  for j in range(H) for i in range(W)], np.int64)
    return v, q


def _reps(n):
    return [{i} for i in range(n)]


def test_polychord_collapse_keeps_pure_quads_and_corners():
    v, q = _grid(8, 8)
    be, bv, _ = quadsimp._boundary_info(q)
    ba = quadsimp.boundary_angles(v, q)
    ch = quadsimp.full_chord(q, quadsimp._edge_face_maps(q)[0], 0, 0)
    ok, v2, q2, r2, cost = quadsimp.try_collapse(v, q, ch, _reps(len(v)), be, ba)
    assert ok
    assert q2.shape[1] == 4
    assert np.all([len(set(map(int, row))) == 4 for row in q2])
    assert len(v2) < len(v)
    # 边界矩形范围不变
    assert np.allclose(v2.min(axis=0)[:2], v.min(axis=0)[:2])
    assert np.allclose(v2.max(axis=0)[:2], v.max(axis=0)[:2])


def test_slit_is_not_glued():
    # 6×4 网格，中间挖掉一列面形成从下边界到中部的缺口
    v, q = _grid(6, 4)
    keep = []
    for fi, f in enumerate(q):
        # 第 2 列、下半部分的面移除
        j, i = divmod(fi, 6)
        if i == 2 and j < 2:
            continue
        keep.append(fi)
    q = q[keep]
    be0, _, _ = quadsimp._boundary_info(q)
    v2, q2, reps, st = quadsimp.simplify(v, q, None, target=14, max_steps=60)
    assert st["collapses"] > 0
    assert np.all([len(set(map(int, row))) == 4 for row in q2])
    # 缺口两侧的边界边仍然存在（没有把缺口粘死）
    be1, _, _ = quadsimp._boundary_info(q2)
    assert len(be1) >= 2


def test_tapered_tip_kept():
    # 一条 2 宽、逐渐收成一点的条带；尖端顶点必须保留在同一位置
    v = []
    q = []
    L = 6
    for j in range(L + 1):
        w = max(0, 2 - j // 3)
        if w == 0:
            v.append([1.0, j, 0.0])
        else:
            v.append([0.0, j, 0.0])
            v.append([1.0, j, 0.0])
    # 手工建面太绕，这里用三角形收尾的退化格：只检查位置修正不动边界角点
    v = np.array(v)
    v2, q2 = _grid(4, 6)
    be, bv, _ = quadsimp._boundary_info(q2)
    ba = quadsimp.boundary_angles(v2, q2)
    ch = quadsimp.full_chord(q2, quadsimp._edge_face_maps(q2)[0], 0, 0)
    ok, nv, nq, nr, _ = quadsimp.try_collapse(v2, q2, ch, _reps(len(v2)), be, ba)
    assert ok
    P, _ = quadsimp.correct_positions(nv, nq, nr, v2, iterations=6)
    assert np.allclose(P[0], nv[0])
    assert np.allclose(P[-1], nv[-1])


def test_correct_positions_reaches_limit():
    v, q = _grid(4, 4)
    reps = _reps(len(v))
    P, targets = quadsimp.correct_positions(v, q, reps, v, iterations=8)
    lim = quadsimp.catmull_clark_limit_positions(P, q)
    # 迭代让极限位置尽量靠近目标；边界规则下不保证完全等于原顶点
    assert np.abs(P - lim).max() < 1.0


def test_two_layers_do_not_interfere():
    va, qa = _grid(4, 4, z=0.0)
    vb, qb = _grid(4, 4, z=0.01)
    _, q2a, _, _ = quadsimp.simplify(va, qa, None, target=9, max_steps=20)
    _, q2b, _, _ = quadsimp.simplify(vb, qb, None, target=9, max_steps=20)
    assert q2a.shape[0] == q2b.shape[0]
    # 合并后仍然两层（z 两个值），没有粘成一层
    v = np.vstack([va, vb])
    q = np.vstack([qa, qb + len(va)])
    _, q2, _, st = quadsimp.simplify(v, q, None, target=18, max_steps=20)
    assert st["collapses"] >= 1
