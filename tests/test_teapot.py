import math
from fractions import Fraction

import numpy as np

from sru import patch
from sru.scenes import _load_teapot_raw, teapot


def test_bezier_dice_exact():
    """Bézier 基切分与多项式精确值逐位相等。"""
    rng = np.random.default_rng(12345)
    ctrl = rng.integers(-(1 << 12), 1 << 12, size=(4, 4, 2))
    ku, kv = 4, 3
    out = patch.dice(ctrl[None], ku, kv, basis="bezier")
    scale = patch.fd_scale(ku, kv)
    nu, nv = 1 << ku, 1 << kv

    def exact(i, j, c):
        u = Fraction(i, nu)
        v = Fraction(j, nv)
        bu = [Fraction(math.comb(3, r)) * (u ** r) * ((1 - u) ** (3 - r)) for r in range(4)]
        bv = [Fraction(math.comb(3, r)) * (v ** r) * ((1 - v) ** (3 - r)) for r in range(4)]
        val = sum(bu[x] * bv[y] * int(ctrl[x, y, c]) for x in range(4) for y in range(4))
        return val * scale

    for i in (0, nu // 3, nu // 2, nu):
        for j in (0, nv // 2, nv):
            for c in range(2):
                want = exact(i, j, c)
                assert want.denominator == 1
                assert int(out[0, j, i, c]) == want.numerator


def test_basis_change_exact():
    """同一曲面：B 样条控制点与等价 Bézier 控制点，两种基切分结果逐位一致。"""
    rng = np.random.default_rng(7)
    bs = rng.integers(-50, 50, size=(3, 4, 4, 2)) * 36
    bz = patch.bspline_to_bezier(bs)
    bz_int = np.rint(bz).astype(np.int64)
    assert np.allclose(bz, bz_int, atol=0)

    ku, kv = 3, 4
    out_bs = patch.dice(bs, ku, kv, basis="bspline")
    out_bz = patch.dice(bz_int, ku, kv, basis="bezier")
    assert np.array_equal(out_bs, out_bz)

    bs_back = patch.bezier_to_bspline(bz_int)
    assert np.array_equal(bs_back, bs)


def test_teapot_data_integrity():
    ctrl, idx = _load_teapot_raw()
    assert ctrl.shape == (306, 3)
    assert idx.shape == (32, 4, 4)
    assert idx.min() >= 0
    assert idx.max() < 306
    assert idx.reshape(32, -1).shape[1] == 16

    scene = teapot()
    assert scene.num_patches == 32
    assert scene.basis == "bezier"
    assert scene.ctrl.shape[0] == 306
    assert scene.index.shape == (32, 4, 4)


def test_teapot_shared_edges_exact():
    """茶壶中共享边的面片，在同幂次下公共边采样点逐位相等。"""
    ctrl, idx = _load_teapot_raw()
    idx = idx.reshape(-1, 4, 4)
    n_patches = idx.shape[0]

    q = 1 << 12
    ictrl = np.rint(ctrl * q).astype(np.int64)

    ku, kv = 3, 3
    outs = []
    for p in range(n_patches):
        pc = ictrl[idx[p]]
        out = patch.dice(pc[None], ku, kv, basis="bezier")[0]
        outs.append(out)

    def edge_arr(p, side):
        out = outs[p]
        if side == "u0":
            return out[:, 0, :]
        if side == "u1":
            return out[:, -1, :]
        if side == "v0":
            return out[0, :, :]
        if side == "v1":
            return out[-1, :, :]
        raise ValueError(side)

    def patch_edges(p):
        return {
            "u0": tuple(idx[p][0, :].tolist()),
            "u1": tuple(idx[p][-1, :].tolist()),
            "v0": tuple(idx[p][:, 0].tolist()),
            "v1": tuple(idx[p][:, -1].tolist()),
        }

    checked = 0
    for a in range(n_patches):
        ea = patch_edges(a)
        for b in range(a + 1, n_patches):
            eb = patch_edges(b)
            for sa, ea_ in ea.items():
                for sb, eb_ in eb.items():
                    if ea_ == eb_:
                        assert np.array_equal(edge_arr(a, sa), edge_arr(b, sb)), (a, b, sa, sb)
                        checked += 1
    assert checked > 0
