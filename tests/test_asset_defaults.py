"""M2.63：编译默认切换（shared + intrinsic）与只展开位移的 `dense_disp`。

- 默认参数是正式资产的组合（`disp_edge=shared`、`level_rule=intrinsic`），旧值仍可显式传；
- `render.dense_disp` 与 `render.dense_maps` 的第一项逐位相同（两张等级表不同时也对），
  M3.4 的 `--disp` 用它省掉颜色/alpha 的两份展开。
"""

from __future__ import annotations

import inspect

import numpy as np

from sru.asset import compile as C
from sru.asset import textures as R


class _Asset:
    """只够 `dense_maps` / `dense_disp` 用的小资产（两张表不同）。"""

    def __init__(self):
        rng = np.random.default_rng(3)
        lc = np.array([1, 2, 0, 1], dtype=np.uint8)
        ld = np.array([0, 1, 2, 1], dtype=np.uint8)
        self.num_patches = int(lc.size)
        self._lc, self._ld = lc, ld
        self.bake_disp = [rng.integers(0, 256, size=(1 << int(v)) ** 2, dtype=np.uint8)
                          for v in ld]
        self.bake_color = [rng.integers(0, 65536, size=(1 << int(v)) ** 2, dtype=np.uint16)
                           for v in lc]
        self.bake_alpha = [rng.integers(0, 256, size=(1 << int(v)) ** 2, dtype=np.uint8)
                           for v in lc]

    def level_log2_tables(self):
        return self._lc, self._ld


def test_compile_defaults_are_the_official_asset_rules():
    sig = inspect.signature(C.compile_asset)
    assert sig.parameters["disp_edge"].default == "shared"
    assert sig.parameters["level_rule"].default == "intrinsic"


def test_dense_disp_matches_dense_maps():
    a = _Asset()
    stride = 8
    dm, _cm, _am = R.dense_maps(a, stride=stride)
    d2 = R.dense_disp(a, stride=stride)
    assert d2.shape == (a.num_patches, stride, stride)
    assert d2.dtype == np.uint8
    assert np.array_equal(d2.astype(np.int64), dm)


def test_dense_disp_native_level_is_identity():
    """1 级（1×1）的片只有常数，展开后四处相同。"""
    a = _Asset()
    d = R.dense_disp(a, stride=4)
    assert d[0, 0, 0] == d[0, 3, 3] == a.bake_disp[0][0]
