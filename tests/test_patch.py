from fractions import Fraction

import numpy as np
import pytest

from sru.core import patch


def _exact(ctrl, u: Fraction, v: Fraction):
    """用有理数直接求值 36 * X(u, v)。"""
    m = patch.BSPLINE_M6.astype(object)
    bu = [sum(int(m[i, a]) * u**i for i in range(4)) for a in range(4)]
    bv = [sum(int(m[i, b]) * v**i for i in range(4)) for b in range(4)]
    return sum(bu[a] * bv[b] * int(ctrl[a, b]) for a in range(4) for b in range(4))


@pytest.mark.parametrize("ku,kv", [(0, 0), (1, 3), (4, 2), (5, 5), (7, 6)])
def test_dice_is_exact(ku, kv):
    rng = np.random.default_rng(ku * 10 + kv)
    ctrl = rng.integers(-(1 << 15), 1 << 15, size=(3, 4, 4, 2))
    out = patch.dice(ctrl, ku, kv)
    assert out.shape == (3, (1 << kv) + 1, (1 << ku) + 1, 2)
    scale = 1 << (3 * ku + 3 * kv)
    for n, j, i, c in [(0, 0, 0, 0), (1, 1 << kv, 1 << ku, 1), (2, (1 << kv) // 2, 1, 0), (0, 1, (1 << ku) // 2, 1)]:
        want = _exact(ctrl[n, :, :, c], Fraction(i, 1 << ku), Fraction(j, 1 << kv)) * scale
        assert want.denominator == 1
        assert int(out[n, j, i, c]) == want.numerator


def test_dice_matches_float_reference():
    rng = np.random.default_rng(0)
    ctrl = rng.integers(-4096, 4096, size=(5, 4, 4, 3))
    ku, kv = 3, 4
    out = patch.dice(ctrl, ku, kv).astype(np.float64) / patch.fd_scale(ku, kv)
    u = np.linspace(0, 1, (1 << ku) + 1)[None, :]
    v = np.linspace(0, 1, (1 << kv) + 1)[:, None]
    ref = np.stack([patch.eval_float(c, u, v) for c in ctrl])
    assert np.allclose(out, ref, atol=1e-6)


def test_adjacent_patches_share_edge_exactly():
    """共享 12 个控制点的相邻两片，公共边上的采样点逐位相等（无接缝）。"""
    rng = np.random.default_rng(1)
    strip = rng.integers(-(1 << 15), 1 << 15, size=(5, 4, 3))
    left, right = strip[0:4], strip[1:5]
    out = patch.dice(np.stack([left, right]), 4, 4)
    assert np.array_equal(out[0, :, -1], out[1, :, 0])


def test_wide_registers_fall_back_to_bigint():
    ctrl = np.full((1, 4, 4, 1), (1 << 23) - 1, dtype=np.int64)
    assert patch.required_bits((1 << 23) - 1, 6, 6) > 63
    out = patch.dice(ctrl, 6, 6)
    assert out.dtype == object
    assert all(int(x) == ((1 << 23) - 1) * patch.fd_scale(6, 6) for x in out.ravel()[:5])


def test_rejects_float_control_points():
    with pytest.raises(TypeError):
        patch.dice(np.zeros((1, 4, 4, 3)), 1, 1)


def _replay_max_reg(ctrl, ku, kv, basis):
    ctrl = np.asarray(ctrl)
    m = patch._basis_matrix(basis).astype(object)
    eu = patch.fd_init_matrix(ku)
    ev = patch.fd_init_matrix(kv)
    d = np.einsum("ia,nabc,jb->nijc", eu @ m, ctrl.astype(object), ev @ m).astype(object)
    nu, nv = 1 << ku, 1 << kv
    maxreg = 0
    for j in range(nv + 1):
        row = d[:, :, 0, :].copy()
        maxreg = max(maxreg, int(np.max(np.abs(row))) if row.size else 0)
        for i in range(nu + 1):
            maxreg = max(maxreg, int(np.max(np.abs(row[:, 0:1]))) if row.size else 0)
            row[:, 0] = row[:, 0] + row[:, 1]
            row[:, 1] = row[:, 1] + row[:, 2]
            row[:, 2] = row[:, 2] + row[:, 3]
            maxreg = max(maxreg, int(np.max(np.abs(row))) if row.size else 0)
        d[:, :, 0] = d[:, :, 0] + d[:, :, 1]
        d[:, :, 1] = d[:, :, 1] + d[:, :, 2]
        d[:, :, 2] = d[:, :, 2] + d[:, :, 3]
        maxreg = max(maxreg, int(np.max(np.abs(d))) if d.size else 0)
    return maxreg


@pytest.mark.parametrize("basis", ["bspline", "bezier"])
@pytest.mark.parametrize("ku,kv", [(2, 3), (4, 2), (3, 3)])
def test_required_bits_is_strict_upper_bound(basis, ku, kv):
    rng = np.random.default_rng(ku * 100 + kv + (0 if basis == "bspline" else 1))
    ctrl = rng.integers(-8, 8, size=(2, 4, 4, 2))
    ctrl_max = int(max(abs(int(ctrl.max())), abs(int(ctrl.min()))))
    bound = patch.required_bits(ctrl_max, ku, kv, basis)
    maxreg = _replay_max_reg(ctrl, ku, kv, basis)
    assert maxreg.bit_length() + 1 <= bound, (basis, ku, kv, maxreg, bound)
