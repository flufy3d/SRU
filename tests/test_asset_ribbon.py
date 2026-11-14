"""M2.4f 沿原网格行列结构抽稀：配对、条带分解、抽稀拟合。"""
from __future__ import annotations

import numpy as np

from sru.asset import ribbon


def _ladder(W=2, L=8, z=0.0, curl=0.03):
    v = []
    for j in range(L + 1):
        for i in range(W + 1):
            v.append([0.01 * i, 0.01 * j, z + curl * np.sin(j * 0.5) + 0.001 * i])
    v = np.asarray(v, dtype=float)
    q = np.asarray([[j * (W + 1) + i, j * (W + 1) + i + 1,
                     (j + 1) * (W + 1) + i + 1, (j + 1) * (W + 1) + i]
                    for j in range(L) for i in range(W)], dtype=np.int64)
    t = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(v))
    inv = np.argsort(perm)
    return v[perm], inv[t], W, L


def test_pair_and_decompose_triangulated_ribbon():
    v, t, W, L = _ladder()
    rr, _, _, st = ribbon.decompose(v, t)
    assert st["quad_ratio"] > 0.99
    assert st["ribbons"] >= 2
    assert max(r.L for r in rr) >= 3
    assert st["coverage"] > 0.55
    # 所有条带的横向都是 1 格（1 格宽的梯子链）
    assert all(r.W == 1 and r.grid.shape[1] == 2 for r in rr)


def test_two_overlapping_strips_do_not_interfere():
    va, ta, _, _ = _ladder(z=0.0)
    vb, tb, _, _ = _ladder(z=0.004, curl=0.02)
    # 分开分解，坐标不因另一层改变
    ra, _, _, sa = ribbon.decompose(va, ta)
    rb, _, _, sb = ribbon.decompose(vb, tb)
    assert sa["coverage"] > 0.55 and sb["coverage"] > 0.55
    assert abs(len(ra) - len(rb)) <= 3
    # 合并后每层仍各自成链（链数约等于两层之和）
    v = np.vstack([va, vb])
    t = np.vstack([ta, tb + len(va)])
    rm, _, _, sm = ribbon.decompose(v, t)
    assert len(rm) >= max(len(ra), len(rb))
    assert sm["coverage"] > 0.5


def test_cage_approximation_error_decreases_with_rows():
    v, t, W, L = _ladder(curl=0.05)
    rr, _, _, _ = ribbon.decompose(v, t)
    r = max(rr, key=lambda x: x.L)
    w = 1
    rows0 = [0, r.L]
    rows1 = sorted(set([0, r.L // 2, r.L]))
    e0 = ribbon.ribbon_error(v, r, w, rows0, n=4)
    e1 = ribbon.ribbon_error(v, r, w, rows1, n=4)
    assert e0["p95_mm"] >= e1["p95_mm"] - 1e-6
    assert e1["p95_mm"] < 20.0


def test_greedy_row_selection_is_monotone():
    v, t, W, L = _ladder(curl=0.06)
    rr, _, _, _ = ribbon.decompose(v, t)
    r = max(rr, key=lambda x: x.L)
    rows = [0, r.L]
    e_prev = ribbon.ribbon_error(v, r, 1, rows, n=4)["p95_mm"]
    for _ in range(3):
        js = ribbon.next_rows(v, r, 1, rows, k=1)
        if not js:
            break
        rows = sorted(rows + [js[0]])
        e = ribbon.ribbon_error(v, r, 1, rows, n=4)["p95_mm"]
        assert e <= e_prev + 1e-6
        e_prev = e
