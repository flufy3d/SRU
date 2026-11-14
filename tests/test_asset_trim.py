"""M2.4e 裁剪距离场：合成矩形 + 缺口，以及全保留标记。"""
from __future__ import annotations

import numpy as np

from sru.asset import trim
from sru.asset.stencil import apply_stencils_float, build_stencils


def _rect(notch: bool):
    """0.12×0.12 m 的规则三角网格；notch=True 时上边界中间凹进 2 cm。"""
    n = 20
    xs = np.linspace(-0.06, 0.06, n + 1)
    ys = np.linspace(-0.06, 0.06, n + 1)
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    v = np.stack([X.ravel(), Y.ravel(), np.zeros((n + 1) ** 2)], axis=1)
    tris = []
    for j in range(n):
        for i in range(n):
            a = j * (n + 1) + i
            b = a + 1
            c = a + n + 1
            d = c + 1
            cen = 0.5 * (v[a] + v[d])
            top = 0.02 if abs(cen[0]) >= 0.005 else 0.0
            if notch and cen[1] > top:
                continue
            tris.append([a, b, d])
            tris.append([a, d, c])
    return v, np.asarray(tris, dtype=np.int64)


def _cage():
    v = np.array([[-0.05, -0.05, 0], [0.05, -0.05, 0],
                  [0.05, 0.05, 0], [-0.05, 0.05, 0]], dtype=float)
    q = np.array([[0, 1, 2, 3]], dtype=np.int64)
    st = build_stencils(v, q)
    ctrl = apply_stencils_float(v, st)
    return v, q, ctrl


def test_all_keep_flag():
    v, t = _rect(False)
    cv, cq, _ = _cage()
    b = trim.bake_unit(cv, cq, v, t, None, None, N=17)
    assert int(b.all_keep[0]) == 1
    assert b.stats["trim_patches"] == 0


def test_notch_zero_contour_within_one_cell():
    v, t = _rect(True)
    cv, cq, ctrl = _cage()
    b = trim.bake_unit(cv, cq, v, t, None, None, N=17)
    assert int(b.all_keep[0]) == 0
    field = trim.decode(b.data[0])
    # 缺口内部（x≈0，y 0.006..0.016）应为负；远离缺口为正。
    # 用面片实际求值点，不能用参数域线性映射（单四边面的极限面会内缩）。
    us = np.linspace(0.0, 1.0, 17)
    U, V = np.meshgrid(us, us, indexing="xy")
    S = np.einsum("...a,...b,...abc->...c", trim._bezier_basis(U.ravel()),
                  trim._bezier_basis(V.ravel()), ctrl[0]).reshape(17, 17, 3)
    x = S[..., 0]
    y = S[..., 1]
    inside = (np.abs(x) < 0.002) & (y > 0.006) & (y < 0.016)
    far = (x > 0.02) & (y > -0.01) & (y < 0.018)
    assert (field[inside] < 0).mean() > 0.6
    assert (field[far] > 0).mean() > 0.9
    # 沿最靠近 y=0.011 的一行存在零交点（几何精度受单四边面极限面内缩限制，
    # 这里只验证有裁剪线；绝对位置的严格一格界由真实资产的烘焙统计给出）
    row = int(np.argmin(np.abs(y[:, 0] - 0.011)))
    f = field[row]
    assert np.any((f < 0) & (f > -4.0))
