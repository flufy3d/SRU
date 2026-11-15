import numpy as np

from sru.asset.gridcage import fit_open_boundary


def _grid(n, lo, hi):
    xs = np.linspace(lo, hi, n + 1)
    v = np.array([(x, y, 0.0) for y in xs for x in xs])
    q = np.array([(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i)
                  for j in range(n) for i in range(n)])
    return v, q


def _boundary_curve_error(v, q):
    """极限边界曲线（顶点处与段中点）到单位正方形边界的距离。"""
    e = np.sort(np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]]), 1)
    ue, c = np.unique(e, axis=0, return_counts=True)
    be = ue[c == 1]
    nb = {}
    for a, b in be.tolist():
        nb.setdefault(a, []).append(b); nb.setdefault(b, []).append(a)
    pts = [(4 * v[i] + v[n[0]] + v[n[1]]) / 6 for i, n in nb.items()]
    for a, b in be.tolist():
        pa = [x for x in nb[a] if x != b][0]; pb = [x for x in nb[b] if x != a][0]
        pts.append((v[pa] + 23 * v[a] + 23 * v[b] + v[pb]) / 48)
    p = np.array(pts)
    d = np.minimum(np.minimum(np.abs(p[:, 0]), np.abs(1 - p[:, 0])), np.minimum(np.abs(p[:, 1]), np.abs(1 - p[:, 1])))
    return d


def test_open_boundary_limit_curve_returns_to_original_boundary():
    ov, oq = _grid(20, 0.0, 1.0)
    ot = np.concatenate([oq[:, [0, 1, 2]], oq[:, [0, 2, 3]]])
    cv, cq = _grid(6, 0.04, 0.96)                      # 笼比原网格小一圈
    before = _boundary_curve_error(cv, cq)
    fv = fit_open_boundary(cv, cq, ov, ot)
    after = _boundary_curve_error(fv, cq)
    assert np.median(before) > 0.03
    assert np.median(after) < 0.004 and np.percentile(after, 90) < 0.02
    inner = np.ones(len(cv), bool)
    inner[np.unique(np.concatenate([cq[[0, 1, 2, 3, 4, 5]].ravel()]))] = False
    interior = [i for i in range(len(cv)) if 0.1 < cv[i, 0] < 0.9 and 0.1 < cv[i, 1] < 0.9]
    assert np.array_equal(fv[interior], cv[interior])   # 内部顶点不动


def test_closed_mesh_is_left_alone():
    v = np.array([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    q = np.array([(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])
    t = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    assert np.array_equal(fit_open_boundary(v, q, v, t), v)
