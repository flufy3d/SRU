import io
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from sru.asset.vrm import load_glb, decode_accessor, load_vrm


MODEL = Path(__file__).resolve().parents[2] / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"


@pytest.fixture(scope="module")
def vrm_model():
    """解析一次模型，两个清点测试共用（VRM 解析约 0.7 秒）。"""
    if not MODEL.exists():
        pytest.skip("model file not present")
    return load_vrm(MODEL)


def _make_glb(gltf: dict, bin_data: bytes) -> bytes:
    json_str = json.dumps(gltf, separators=(",", ":"))
    # pad json to 4-byte
    json_bytes = json_str.encode("utf-8")
    while len(json_bytes) % 4:
        json_bytes += b" "
    bin_bytes = bin_data
    while len(bin_bytes) % 4:
        bin_bytes += b"\x00"
    total = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    out = io.BytesIO()
    out.write(struct.pack("<III", 0x46546C67, 2, total))
    out.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
    out.write(json_bytes)
    out.write(struct.pack("<II", len(bin_bytes), 0x004E4942))
    out.write(bin_bytes)
    return out.getvalue()


def test_synthetic_glb_parse(tmp_path):
    # positions: one triangle
    positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    indices = np.array([0, 1, 2], dtype=np.uint16)
    # morph target delta
    deltas = np.array([[0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]], dtype=np.float32)
    # skin: one joint, inverse bind matrix identity
    ibm = np.eye(4, dtype=np.float32).reshape(1, 16)
    joints = np.array([[0, 0, 0, 0]], dtype=np.uint8)  # 1 vertex? need 3 vertices -> shape (3,4)
    joints = np.zeros((3, 4), dtype=np.uint8)
    weights = np.array([[1, 0, 0, 0]] * 3, dtype=np.float32)

    # pack binary: positions, indices, deltas, ibm, joints, weights
    buf = io.BytesIO()
    def append(arr):
        off = buf.tell()
        buf.write(arr.tobytes())
        # pad
        while buf.tell() % 4:
            buf.write(b"\x00")
        return off, arr.nbytes

    p_off, _ = append(positions)
    i_off, _ = append(indices)
    d_off, _ = append(deltas)
    ibm_off, _ = append(ibm.reshape(-1).astype(np.float32))
    j_off, _ = append(joints)
    w_off, _ = append(weights)

    bin_data = buf.getvalue()

    # bufferViews
    def bv(off, length):
        return {"buffer": 0, "byteOffset": off, "byteLength": length}

    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "skin": 0}],
        "meshes": [{
            "name": "tri",
            "primitives": [{
                "attributes": {
                    "POSITION": 0,
                    "JOINTS_0": 4,
                    "WEIGHTS_0": 5,
                },
                "indices": 1,
                "targets": [{"POSITION": 2}],
            }],
            "extras": {"targetNames": ["morph0"]},
            "weights": [0.0],
        }],
        "skins": [{"joints": [0], "inverseBindMatrices": 3}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "byteOffset": 0},  # positions
            {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR", "byteOffset": 0},  # indices
            {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC3", "byteOffset": 0},  # deltas
            {"bufferView": 3, "componentType": 5126, "count": 1, "type": "MAT4", "byteOffset": 0},  # ibm
            {"bufferView": 4, "componentType": 5121, "count": 3, "type": "VEC4", "byteOffset": 0},  # joints
            {"bufferView": 5, "componentType": 5126, "count": 3, "type": "VEC4", "byteOffset": 0},  # weights
        ],
        "bufferViews": [
            bv(p_off, positions.nbytes),
            bv(i_off, indices.nbytes),
            bv(d_off, deltas.nbytes),
            bv(ibm_off, ibm.nbytes),
            bv(j_off, joints.nbytes),
            bv(w_off, weights.nbytes),
        ],
        "buffers": [{"byteLength": len(bin_data)}],
    }

    glb = _make_glb(gltf, bin_data)
    path = tmp_path / "synth.glb"
    path.write_bytes(glb)

    # load_glb
    g, bd = load_glb(path)
    assert g["meshes"][0]["name"] == "tri"
    # decode accessors
    pos = decode_accessor(g, bd, 0)
    assert pos.shape == (3, 3)
    idx = decode_accessor(g, bd, 1).reshape(-1)
    assert idx.shape == (3,)
    # joints/weights
    js = decode_accessor(g, bd, 4)
    ws = decode_accessor(g, bd, 5)
    assert js.shape == (3, 4)
    assert ws.shape == (3, 4)
    # load_vrm should not crash (no VRM ext)
    model = load_vrm(path)
    assert len(model.meshes) == 1
    prim = model.meshes[0].primitives[0]
    assert prim.vertex_count == 3
    assert prim.triangle_count == 1
    assert len(prim.morph_targets) == 1
    assert prim.morph_targets[0].name == "morph0"
    assert prim.morph_targets[0].position is not None
    assert prim.morph_targets[0].position.shape == (3, 3)
    # skin
    assert len(model.skins) == 1
    assert model.skins[0].inverse_bind_matrices.shape == (1, 4, 4)
    # weights sum
    assert np.allclose(prim.weights.sum(axis=1), 1.0)


@pytest.mark.skipif(not MODEL.exists(), reason="model file not present")
def test_vrm_inventory_key_numbers(vrm_model):
    model = vrm_model
    assert len(model.meshes) == 66
    assert sum(len(m.primitives) for m in model.meshes) == 73
    tris = sum(p.triangle_count for m in model.meshes for p in m.primitives)
    assert tris == 92344
    assert len(model.expressions_preset) + len(model.expressions_custom) == 41
    assert len(model.springs) == 40
    assert len(model.colliders) == 11
    assert len(model.images) == 8
    assert len(model.materials) == 10


@pytest.mark.skipif(not MODEL.exists(), reason="model file not present")
def test_accessor_self_check(vrm_model):
    model = vrm_model
    for mesh in model.meshes:
        for prim in mesh.primitives:
            if prim.indices is not None and prim.indices.size:
                assert prim.indices.min() >= 0
                assert prim.indices.max() < prim.vertex_count
            if prim.weights is not None:
                s = prim.weights.sum(axis=1)
                # weights may be zero for unskinned? but all skinned; allow approx
                assert np.all((s < 1e-9) | np.isclose(s, 1.0, atol=1e-5))
    for skin in model.skins:
        assert skin.inverse_bind_matrices.shape[0] == len(skin.joints)
