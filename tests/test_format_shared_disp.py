"""M2.46：共享边位移块进 .sru 的格式往返 / 旧资产兼容 / render_kwargs。

覆盖：
- 0.4.1 的 DISP_EDGE 块写出再读回，十张表逐位相同；
- `compile.verify_roundtrip` 覆盖新块（不只是控制点）；
- 没有这个块的资产（0.4.0 布局）读出来 `disp_edge is None`，渲染参数里没有
  `disp_edge`（走旧的「边界位移恒 0」规则）；
- `sru.asset.render.render_kwargs`：有位移 + 有块 → 带 `disp_edge` 与步长；
  有位移 + 无块 → 只有步长；没有位移 → 两者都不带。
"""

from __future__ import annotations

import struct

import numpy as np
import pytest

from sru.asset import textures as render_mod
from sru.asset.compile import verify_roundtrip
from sru.asset.format import (
    CHUNK_DISP_EDGE, FORMAT_VERSION, FORMAT_VERSION_LEGACY, SruAsset, read_sru,
    write_sru)

P = 3
E = 5
LMAX = 4
V = 4


def _disp_edge_payload():
    peid = np.array([[0, 1, 2, 3], [1, 0, 4, -1], [0, 1, 2, 3]], np.int32)
    rng = np.random.default_rng(7)
    return {
        "patch_edge_id": peid,
        "patch_edge_flip": np.array([[0, 1, 0, 1], [1, 0, 0, 0], [0, 0, 0, 0]], bool),
        "patch_edge_pinned": np.array([[0, 0, 0, 0], [0, 0, 1, 1], [0, 0, 0, 0]], bool),
        "patch_degenerate": np.array([0, 1, 0], bool),
        "patch_corner_vid": np.array([[0, 1, 2, 3], [1, 2, 3, 0], [2, 3, 0, 1]], np.int32),
        "edge_cols": rng.integers(0, 256, size=(E, LMAX), dtype=np.uint8),
        "edge_len": np.array([4, 3, 2, 1, 4], np.int32),
        "edge_step_q16": np.array([10, 20, 30, 40, 50], np.int32),
        "vert_disp": rng.integers(0, 256, size=V, dtype=np.uint8),
        "vert_step_q16": np.array([7, 8, 9, 10], np.int32),
    }


def _base_asset(with_edge: bool) -> SruAsset:
    ctrl = np.zeros((16, 3), np.int64)
    ctrl[:, 0] = np.arange(16) * 64
    a = SruAsset(
        control_points=ctrl,
        patch_indices=np.arange(P * 16, dtype=np.int64).reshape(P, 4, 4) % 16,
        patch_basis=np.zeros(P, np.int8),
        patch_material=np.zeros(P, np.int32),
        patch_double_sided=np.ones(P, np.uint8),
        patch_flip=np.zeros(P, np.uint8),
        patch_texture_slot=np.full(P, -1, np.int32),
        patch_max_displacement=np.zeros(P, np.int32),
        metadata={"source": "synthetic"},
    )
    if with_edge:
        a.disp_edge = _disp_edge_payload()
    return a


def test_disp_edge_roundtrip(tmp_path):
    a = _base_asset(True)
    path = tmp_path / "with_edge.sru"
    write_sru(path, a)
    b = read_sru(path)
    assert b.disp_edge is not None
    for k, v in a.disp_edge.items():
        assert np.array_equal(np.asarray(v), np.asarray(b.disp_edge[k])), k
    assert b.has_disp_edge is True


def test_verify_roundtrip_covers_disp_edge(tmp_path):
    a = _base_asset(True)
    path = tmp_path / "with_edge.sru"
    write_sru(path, a)
    checks = verify_roundtrip(path, a)
    assert checks["disp_edge"] is True
    # 篡改一张表后被检查抓到
    b = read_sru(path)
    b.disp_edge["edge_step_q16"] = b.disp_edge["edge_step_q16"] + 1
    with pytest.raises(RuntimeError):
        verify_roundtrip(path, b)


def test_old_asset_without_chunk_reads_none(tmp_path):
    a = _base_asset(False)
    path = tmp_path / "no_edge.sru"
    write_sru(path, a)
    assert b"\x0c\x00\x00\x00" not in path.read_bytes()[:64]
    b = read_sru(path)
    assert b.disp_edge is None
    assert b.has_disp_edge is False
    # 把版本字节改回 0.4.0：读取端必须继续接受
    raw = bytearray(path.read_bytes())
    struct.pack_into("<I", raw, 4, 0x00040000)
    p2 = tmp_path / "v040.sru"
    p2.write_bytes(bytes(raw))
    c = read_sru(p2)
    assert c.disp_edge is None
    assert np.array_equal(c.control_points, a.control_points)


def test_format_version_is_bumped():
    # M2.58：0.5.0（两张等级表）；两张表相同时仍按 0.4.1 布局写出。
    assert FORMAT_VERSION == 0x00050000
    assert FORMAT_VERSION_LEGACY == 0x00040001
    assert FORMAT_VERSION > FORMAT_VERSION_LEGACY > 0x00040000


def test_new_chunk_type_present_in_file(tmp_path):
    a = _base_asset(True)
    path = tmp_path / "with_edge.sru"
    write_sru(path, a)
    raw = path.read_bytes()
    # chunk 头是 <II (type, length)
    assert struct.pack("<I", CHUNK_DISP_EDGE) in raw


class _Asset:
    def __init__(self, de):
        self.disp_edge = de
        self.bake_disp_step_q16 = np.arange(P, dtype=np.int32) + 1


def test_render_kwargs_no_chunk_keeps_old_path():
    a = _Asset(None)
    dm = np.zeros((P, 4, 4), np.int64)
    kw = render_mod.render_kwargs(a, disp_map=dm)
    assert "disp_edge" not in kw
    assert np.array_equal(kw["disp_step_q16"], np.arange(P) + 1)
    assert kw["normal_after_disp"] == "keep"
    # 没有位移时连步长也不带
    kw2 = render_mod.render_kwargs(a)
    assert "disp_edge" not in kw2 and "disp_map" not in kw2


def test_render_kwargs_with_chunk_uses_shared_edges():
    de = _disp_edge_payload()
    a = _Asset(de)
    dm = np.zeros((P, 4, 4), np.int64)
    kw = render_mod.render_kwargs(a, disp_map=dm, alpha_map=dm, alpha_threshold=64)
    assert kw["disp_edge"] is de
    assert kw["alpha_threshold"] == 64
    assert render_mod.disp_edge_of(a) is de
    # 没有位移时不带（属主复制是纯开销）
    assert "disp_edge" not in render_mod.render_kwargs(a, alpha_map=dm)
