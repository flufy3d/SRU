import json
import struct
import zlib
from pathlib import Path

import numpy as np
import pytest

from sru.core import golden, quantize
from sru.asset.format import (
    SruAsset, read_sru, write_sru, scene_to_asset, asset_to_scene, SruFormatError,
    CHUNK_CTRL,
)
from sru.scene.raster import Camera, look_at
from sru.scene.scenes import SCENES


def _basis_str(asset):
    codes = np.asarray(asset.patch_basis).reshape(-1)
    if codes.size and np.all(codes == 1):
        return "bezier"
    return "bspline"


@pytest.mark.parametrize("scene_name", ["torus", "teapot"])
def test_roundtrip_fields(tmp_path, scene_name):
    scene = SCENES[scene_name]()
    asset = scene_to_asset(scene, name=scene_name)
    path = tmp_path / f"{scene_name}.sru"
    write_sru(path, asset)
    asset2 = read_sru(path)
    assert np.array_equal(asset.control_points, asset2.control_points)
    assert np.array_equal(asset.patch_indices, asset2.patch_indices)
    assert np.array_equal(asset.patch_basis, asset2.patch_basis)
    assert np.array_equal(asset.patch_material, asset2.patch_material)
    assert np.array_equal(asset.patch_double_sided, asset2.patch_double_sided)
    assert np.array_equal(asset.patch_flip, asset2.patch_flip)
    assert np.array_equal(asset.patch_texture_slot, asset2.patch_texture_slot)
    assert np.array_equal(asset.patch_max_displacement, asset2.patch_max_displacement)
    assert asset.ctrl_frac_bits == asset2.ctrl_frac_bits
    assert asset.metadata == asset2.metadata


@pytest.mark.parametrize("scene_name", ["torus", "teapot"])
def test_roundtrip_render_gbuffer(tmp_path, scene_name):
    scene = SCENES[scene_name]()
    # 只验证资产往返后渲染逐位一致，与分辨率无关，用小分辨率
    cam = Camera(width=96, height=72, view=look_at((0.0, 2.2, 4.0), (0, 0, 0)))
    frame_direct = quantize.render_scene(scene, cam, rate=1.0)

    asset = scene_to_asset(scene, name=scene_name)
    path = tmp_path / f"{scene_name}.sru"
    write_sru(path, asset)
    asset2 = read_sru(path)

    ctrl_q = np.asarray(asset2.control_points, dtype=np.int64)
    index = np.asarray(asset2.patch_indices, dtype=np.int64).reshape(-1, 4, 4)
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    frame_asset = golden.render(ctrl_q, index, _basis_str(asset2), cam_q)

    assert np.array_equal(frame_direct.gbuffer, frame_asset.gbuffer)
    assert np.array_equal(frame_direct.depth, frame_asset.depth)


def test_skinning_expressions_materials_roundtrip(tmp_path):
    N = 5
    V = 4
    asset = SruAsset(
        control_points=np.arange(V * 3, dtype=np.int64).reshape(V, 3) % 100,
        patch_indices=np.zeros((2, 4, 4), dtype=np.int64),
        patch_basis=np.zeros(2, dtype=np.int8),
        patch_material=np.zeros(2, dtype=np.int32),
        patch_double_sided=np.zeros(2, dtype=np.uint8),
        patch_flip=np.zeros(2, dtype=np.uint8),
        patch_texture_slot=np.full(2, -1, dtype=np.int32),
        patch_max_displacement=np.zeros(2, dtype=np.int32),
        bone_names=["root", "child"],
        bone_parents=np.array([-1, 0], dtype=np.int32),
        bone_rest_matrices=np.stack([np.eye(4), np.eye(4) * 2], axis=0),
        cp_bone_indices=np.array([[0, 1, 0, 0]] * V, dtype=np.int32),
        cp_bone_weights=np.array([[3000, 1096, 0, 0]] * V, dtype=np.int32),
        skin_weight_frac=12,
        expression_names=["smile", "blink"],
        expression_increments=[
            {"name": "smile", "increments": [{"cp": 0, "dx": 10, "dy": 2, "dz": -1}]},
            {"name": "blink", "increments": []},
        ],
        materials=[{"category": "skin", "base": 1.0}, {"category": "hair"}],
        spring_data={"springs": [{"name": "s1"}]},
        metadata={"source": "synthetic"},
    )
    path = tmp_path / "synth.sru"
    write_sru(path, asset)
    asset2 = read_sru(path)
    assert asset.bone_names == asset2.bone_names
    assert np.array_equal(asset.bone_parents, asset2.bone_parents)
    assert np.allclose(asset.bone_rest_matrices, asset2.bone_rest_matrices)
    assert np.array_equal(asset.cp_bone_indices, asset2.cp_bone_indices)
    assert np.array_equal(asset.cp_bone_weights, asset2.cp_bone_weights)
    assert asset.expression_names == asset2.expression_names
    assert asset.expression_increments == asset2.expression_increments
    assert asset.materials == asset2.materials
    assert asset.spring_data == asset2.spring_data
    assert asset.metadata == asset2.metadata


def test_corrupted_crc_detected(tmp_path):
    scene = SCENES["torus"]()
    asset = scene_to_asset(scene, name="torus")
    path = tmp_path / "t.sru"
    write_sru(path, asset)
    data = bytearray(path.read_bytes())
    # flip a byte in the middle of file (payload region)
    mid = len(data) // 2
    data[mid] ^= 0xFF
    path.write_bytes(data)
    with pytest.raises(SruFormatError):
        read_sru(path)


def test_unknown_chunk_skipped(tmp_path):
    scene = SCENES["torus"]()
    asset = scene_to_asset(scene, name="torus")
    path = tmp_path / "t.sru"
    write_sru(path, asset)
    # append an unknown chunk with valid CRC
    payload = b"hello unknown"
    chunk = struct.pack("<II", 9999, len(payload)) + payload + struct.pack("<I", zlib.crc32(payload) & 0xFFFFFFFF)
    with open(path, "ab") as f:
        f.write(chunk)
    # should still read fine
    asset2 = read_sru(path)
    assert np.array_equal(asset.control_points, asset2.control_points)


def test_asset_to_scene_roundtrip(tmp_path):
    scene = SCENES["teapot"]()
    asset = scene_to_asset(scene, name="teapot")
    path = tmp_path / "t.sru"
    write_sru(path, asset)
    asset2 = read_sru(path)
    s2 = asset_to_scene(asset2)
    assert s2.basis == scene.basis
    assert s2.index.shape == scene.index.shape
    # control points approximately equal
    assert np.allclose(s2.ctrl, scene.ctrl, atol=1e-3)


def test_stencil_asset_roundtrip(tmp_path):
    from sru.asset.stencil import build_stencils
    n = 4
    v = np.array([[float(i), float(j), 0.0] for j in range(n) for i in range(n)])
    q = []
    for j in range(n - 1):
        for i in range(n - 1):
            q.append([j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i])
    q = np.asarray(q, dtype=np.int64)
    st = build_stencils(v, q)
    P = st.num_patches
    asset = SruAsset(
        control_points=np.rint(v * 4096).astype(np.int64),
        patch_indices=np.zeros((0, 4, 4), dtype=np.int64),
        patch_basis=np.zeros(P, dtype=np.int8),
        patch_material=np.zeros(P, dtype=np.int32),
        patch_double_sided=np.ones(P, dtype=np.uint8),
        patch_flip=np.zeros(P, dtype=np.uint8),
        patch_texture_slot=np.full(P, -1, dtype=np.int32),
        patch_max_displacement=np.zeros(P, dtype=np.int32),
        materials=[{"category": "test"}],
        metadata={"source": "synthetic"},
        stencil_mode=True,
        patch_neighbors=st.patch_neighbors,
        patch_row_template=st.patch_row_template,
        patch_row_local=st.patch_row_local,
        stencil_weights=st.row_template_weights,
        stencil_frac_bits=14,
    )
    path = tmp_path / "stencil.sru"
    write_sru(path, asset)
    a2 = read_sru(path)
    assert a2.stencil_mode
    assert a2.num_patches == P
    assert a2.num_control_points == v.shape[0]
    assert len(a2.stencil_weights) == len(st.row_template_weights)
    assert np.array_equal(a2.patch_row_template, st.patch_row_template)
    for x, y in zip(a2.patch_neighbors, st.patch_neighbors):
        assert np.array_equal(x, y)
    for x, y in zip(a2.stencil_weights, st.row_template_weights):
        assert np.array_equal(x, y)


def test_version_mismatch(tmp_path):
    scene = SCENES["torus"]()
    asset = scene_to_asset(scene, name="torus")
    path = tmp_path / "t.sru"
    write_sru(path, asset)
    data = bytearray(path.read_bytes())
    # change version field (bytes 4..8)：0.6.0 是未实现的版本（0.2–0.5 都可读）
    data[4:8] = struct.pack("<I", 0x00060000)
    path.write_bytes(data)
    with pytest.raises(SruFormatError):
        read_sru(path)
