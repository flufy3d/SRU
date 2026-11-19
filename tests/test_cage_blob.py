import numpy as np

from sru.asset.blobcage import blob_cage, cube_sphere


def _icosphere(radius=(0.02, 0.01, 0.006)):
    p = (1 + 5 ** 0.5) / 2
    v = np.array([(-1, p, 0), (1, p, 0), (-1, -p, 0), (1, -p, 0), (0, -1, p), (0, 1, p),
                  (0, -1, -p), (0, 1, -p), (p, 0, -1), (p, 0, 1), (-p, 0, -1), (-p, 0, 1)], float)
    t = np.array([(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
                  (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
                  (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)])
    for _ in range(2):
        mid, nt = {}, []
        v = list(map(tuple, v))
        def m(a, b):
            k = (min(a, b), max(a, b))
            if k not in mid:
                mid[k] = len(v); v.append(tuple((np.array(v[a]) + np.array(v[b])) / 2))
            return mid[k]
        for a, b, c in t:
            ab, bc, ca = m(a, b), m(b, c), m(c, a)
            nt += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        v, t = np.array(v), np.array(nt)
    v = v / np.linalg.norm(v, axis=1, keepdims=True) * np.array(radius)
    return v + np.array([0.2, 1.3, 0.3]), t


def test_cube_sphere_counts_and_closed():
    for n, nv in ((1, 8), (2, 26), (3, 56)):
        p, q = cube_sphere(n)
        assert len(p) == nv and len(q) == 6 * n * n
        e = np.sort(np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]]), 1)
        _, c = np.unique(e, axis=0, return_counts=True)
        assert (c == 2).all()


def test_blob_cage_lies_on_closed_part_and_faces_out():
    v, t = _icosphere()
    cv, cq = blob_cage(v, t, 2)
    assert cv.shape == (26, 3)
    r = (cv - np.array([0.2, 1.3, 0.3])) / np.array([0.02, 0.01, 0.006])
    assert np.abs(np.linalg.norm(r, axis=1) - 1).max() < 0.06      # 顶点落在椭球面上（细分球的弦误差内）
    c = cv[cq].mean(1)
    nrm = np.cross(cv[cq[:, 1]] - cv[cq[:, 0]], cv[cq[:, 3]] - cv[cq[:, 0]])
    assert (np.einsum('ij,ij->i', nrm, c - cv.mean(0)) > 0).all()


def test_blob_cage_open_part_falls_back_to_closest_point():
    v, t = _icosphere()
    keep = v[t].mean(1)[:, 2] > 0.3                                 # 只留前半个壳
    cv, cq = blob_cage(v, t[keep], 2)
    assert np.isfinite(cv).all()
    r = (cv - np.array([0.2, 1.3, 0.3])) / np.array([0.02, 0.01, 0.006])
    assert np.abs(np.linalg.norm(r, axis=1) - 1).max() < 0.08      # 仍在原曲面上
