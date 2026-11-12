"""Tests for the W4 base + per-character asset format."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from nru.assets import (
    Asset,
    fixed_motion_sequence,
    load_asset,
    load_asset_model,
    load_base,
    merge_state,
    model_config_hash,
    render_compare,
    save_asset,
    save_base,
    split_state_dict,
    state_diff,
    state_sha256,
)
from nru.models.student import StudentModel
from nru.motion import DIM_INDEX, MOTION_VERSION, NUM_DIMS, motion_to_input

ROOT = Path(__file__).resolve().parents[1]
REAL_CHECKPOINT = ROOT / "runs" / "a2p_512_final" / "best.pth"

TINY_CONFIG = {
    "input_dim": 36,
    "z_dim": 8,
    "warp_grid": 8,
    "warp_scale": 0.15,
    "channels": 8,
    "char_table": [16, 16],
    "scene_table": [24, 24],
    "frame_hidden": 16,
    "pixel_hidden": 16,
    "resolution": 32,
    "dyn_basis": 4,
    "dyn_table": 16,
    "dyn_window": [0.3, 0.27, 0.7, 0.7],
    "iris_layer": True,
    "iris_texture_size": 8,
    "iris_alpha": 0.8,
    "iris_warp_mask": "tight",
    "iris_warp_mask_center": [0.5, 0.5625],
    "iris_warp_mask_radius": 0.2,
    "iris_warp_mask_feather": 0.1,
}


def _tiny_model(seed: int = 11) -> StudentModel:
    torch.manual_seed(seed)
    model = StudentModel.from_config(TINY_CONFIG)
    # Zero-initialised heads / tables are indistinguishable; perturb everything
    # so the reference pass actually depends on the loaded weights.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(torch.randn_like(parameter) * 0.05)
    return model.eval()


@pytest.fixture(scope="module")
def tiny_model() -> StudentModel:
    return _tiny_model()


@pytest.fixture(scope="module")
def split(tiny_model):
    state = tiny_model.state_dict()
    base, asset, meta = split_state_dict(state, dict(TINY_CONFIG))
    return state, base, asset, meta


def test_split_partitions_every_key(split):
    state, base, asset, meta = split
    assert set(base) | set(asset) == set(state)
    assert not (set(base) & set(asset))
    assert meta["model_config_hash"] == model_config_hash(TINY_CONFIG)
    assert meta["base_numel"] + meta["asset_numel"] == sum(t.numel() for t in state.values())
    assert meta["base_keys"] == sorted(base)
    assert meta["asset_keys"] == sorted(asset)
    assert meta["base_shapes"]["frame_net.trunk.0.weight"] == [16, 36]
    assert meta["asset_shapes"]["renderer.char_feature_table"] == [8, 16, 16]


def test_key_ownership(split):
    _state, base, asset, _meta = split
    expected_base = {
        "frame_net.trunk.0.weight",
        "frame_net.char_warp_head.weight",
        "renderer.char_decoder.0.weight",
        "renderer.scene_decoder.0.weight",
        "renderer.char_film.weight",
        "renderer.scene_film.weight",
    }
    assert expected_base <= set(base)
    expected_asset = {
        "renderer.char_feature_table",
        "renderer.scene_feature_table",
        "renderer.char_dyn_basis",
        "iris.texture",
        "iris.iris_mask",
        "iris.warp_mask",
        "iris.aligner.0.weight",
        "iris.head.weight",
    }
    assert expected_asset <= set(asset)
    # FiLM and decoders are shared; appearance / geometry are not.
    assert not any(key.startswith("iris.") for key in base)
    assert "renderer.char_feature_table" not in base


def test_merge_is_bitwise_lossless(split, tiny_model):
    state, base, asset, _meta = split
    merged = merge_state(base, asset)
    diff = state_diff(state, merged)
    assert diff["bitwise_equal"], diff
    assert diff["max_abs_diff"] == 0.0
    assert diff["missing"] == [] and diff["unexpected"] == []
    assert state_sha256(merged) == state_sha256(state)

    fresh = StudentModel.from_config(dict(TINY_CONFIG)).eval()
    fresh.load_state_dict(merged, strict=True)
    cmp = render_compare(
        tiny_model, fresh, fixed_motion_sequence()[:3], resolution=32
    )
    assert cmp["bitwise_equal"], cmp
    assert cmp["max_abs_diff"] == 0.0


def test_split_without_optional_layers():
    config = {
        "input_dim": 36,
        "z_dim": 8,
        "warp_grid": 8,
        "warp_scale": 0.15,
        "channels": 8,
        "char_table": [8, 8],
        "scene_table": [12, 12],
        "frame_hidden": 16,
        "pixel_hidden": 16,
        "resolution": 16,
    }
    model = StudentModel.from_config(config)
    state = model.state_dict()
    base, asset, meta = split_state_dict(state, config)
    assert set(asset) == {
        "renderer.char_feature_table",
        "renderer.scene_feature_table",
    }
    assert set(base) | set(asset) == set(state)
    diff = state_diff(state, merge_state(base, asset))
    assert diff["bitwise_equal"], diff


def test_split_rejects_unknown_keys(split):
    state, _base, _asset, _meta = split
    bad = dict(state)
    bad["renderer.mystery_table"] = torch.zeros(2)
    with pytest.raises(ValueError, match="unassigned state keys"):
        split_state_dict(bad, dict(TINY_CONFIG))


def test_merge_rejects_overlap(split):
    _state, base, asset, _meta = split
    with pytest.raises(ValueError, match="share keys"):
        merge_state(base, {**asset, next(iter(base)): torch.zeros(1)})


def test_base_and_asset_files_roundtrip(tmp_path, split):
    _state, base, asset, meta = split
    base_path = save_base(tmp_path / "base.pth", base, meta, source="unit-test")
    payload = load_base(base_path)
    assert payload["format"] == "nru.base"
    assert payload["model_config"] == dict(TINY_CONFIG)
    assert payload["model_config_hash"] == model_config_hash(TINY_CONFIG)
    assert payload["state_sha256"] == state_sha256(base)
    assert payload["asset_keys"] == meta["asset_keys"]

    asset_meta = Asset(
        name="test_char",
        resolution=32,
        face_box=(0.2, 0.25, 0.75, 0.8),
        source="unit-test",
        created="2026-11-12T00:00:00+00:00",
        model_config=dict(TINY_CONFIG),
        base_sha256=payload["state_sha256"],
        asset_keys=meta["asset_keys"],
        asset_shapes=meta["asset_shapes"],
    )
    npz_path, json_path = save_asset(tmp_path / "asset", asset_meta, asset)
    assert npz_path.name == "asset.npz" and json_path.name == "asset.json"

    loaded, tensors = load_asset(tmp_path / "asset")
    assert loaded.name == "test_char"
    assert loaded.resolution == (32, 32)
    assert loaded.face_box == (0.2, 0.25, 0.75, 0.8)
    assert loaded.motion_version == MOTION_VERSION
    assert loaded.created == "2026-11-12T00:00:00+00:00"
    assert loaded.model_config_hash == model_config_hash(TINY_CONFIG)
    assert loaded.base_sha256 == payload["state_sha256"]
    assert set(tensors) == set(asset)
    for key in asset:
        assert torch.equal(tensors[key], asset[key])

    raw = json.loads(json_path.read_text(encoding="utf-8"))
    assert raw["face_box"] == [0.2, 0.25, 0.75, 0.8]
    assert raw["motion_version"] == MOTION_VERSION

    # Both file paths resolve to the same asset pair.
    for path in (json_path, npz_path):
        reloaded, retensors = load_asset(path)
        assert reloaded.name == "test_char"
        assert set(retensors) == set(tensors)

    model, asset_obj = load_asset_model(base_path, tmp_path / "asset")
    assert isinstance(model, StudentModel)
    assert not model.training
    assert asset_obj.name == "test_char"
    diff = state_diff(model.state_dict(), merge_state(base, tensors))
    assert diff["bitwise_equal"], diff


def test_asset_rejects_bad_model_config_hash(split):
    _state, _base, _asset, meta = split
    with pytest.raises(ValueError, match="model_config_hash"):
        Asset(
            name="x",
            resolution=[32, 32],
            model_config=dict(TINY_CONFIG),
            model_config_hash="0" * 64,
        )
    with pytest.raises(ValueError, match="non-empty"):
        Asset(name="", resolution=[32, 32], model_config=dict(TINY_CONFIG))
    with pytest.raises(ValueError, match="face_box"):
        Asset(
            name="x",
            resolution=[32, 32],
            face_box=(0.5, 0.5, 0.5001, 0.9),
            model_config=dict(TINY_CONFIG),
        )


def test_asset_base_hash_binding(tmp_path, split):
    _state, base, asset, meta = split
    base_path = save_base(tmp_path / "base.pth", base, meta)
    payload = load_base(base_path)
    asset_meta = Asset(
        name="x",
        resolution=[32, 32],
        model_config=dict(TINY_CONFIG),
        base_sha256="f" * 64,
        asset_keys=meta["asset_keys"],
        asset_shapes=meta["asset_shapes"],
    )
    save_asset(tmp_path / "asset", asset_meta, asset)
    with pytest.raises(ValueError, match="different base"):
        load_asset_model(base_path, tmp_path / "asset")
    # The content hash itself is stable and differs from the bogus one.
    assert payload["state_sha256"] != "f" * 64


def test_fixed_motion_sequence_coverage():
    motion = fixed_motion_sequence()
    assert motion.shape == (8, NUM_DIMS)
    assert motion.dtype == np.float32
    assert np.all(np.abs(motion) <= 1.0)
    assert motion[0].sum() == 0.0
    moved = {
        "head": (DIM_INDEX["head_yaw"], DIM_INDEX["head_pitch"], DIM_INDEX["head_roll"]),
        "eyes": (DIM_INDEX["eye_blink_l"], DIM_INDEX["eye_blink_r"],
                 DIM_INDEX["eye_gaze_x"], DIM_INDEX["eye_gaze_y"]),
        "mouth": (DIM_INDEX["mouth_open"], DIM_INDEX["mouth_smile"],
                  DIM_INDEX["mouth_o"], DIM_INDEX["mouth_u"]),
        "camera": (DIM_INDEX["cam_orbit_x"], DIM_INDEX["cam_orbit_y"],
                   DIM_INDEX["cam_distance"]),
    }
    for group, indices in moved.items():
        assert np.abs(motion[:, list(indices)]).max() > 0.5, group
    inputs = motion_to_input(motion)
    assert inputs.shape == (8, 2 * NUM_DIMS)
    # Velocity of the first frame is zero by construction.
    assert np.allclose(inputs[0, NUM_DIMS:], 0.0)


@pytest.mark.skipif(
    not REAL_CHECKPOINT.is_file(), reason="runs/a2p_512_final/best.pth not available"
)
def test_real_checkpoint_split_equivalence(tmp_path):
    ckpt = torch.load(REAL_CHECKPOINT, map_location="cpu", weights_only=False)
    config = ckpt["model_config"]
    state = ckpt["model"]
    base, asset, meta = split_state_dict(state, config)

    base_path = save_base(tmp_path / "base.pth", base, meta, source=str(REAL_CHECKPOINT))
    payload = load_base(base_path)
    asset_meta = Asset(
        name="mingyue",
        resolution=config["resolution"],
        face_box=(0.36483538150787354, 0.32669612765312195,
                  0.6351646184921265, 0.6611260175704956),
        source=str(REAL_CHECKPOINT),
        model_config=config,
        base_sha256=payload["state_sha256"],
        asset_keys=meta["asset_keys"],
        asset_shapes=meta["asset_shapes"],
    )
    save_asset(tmp_path / "asset", asset_meta, asset)

    merged = merge_state(payload["base_state"], load_asset(tmp_path / "asset")[1])
    diff = state_diff(state, merged)
    assert diff["bitwise_equal"], diff
    assert diff["max_abs_diff"] == 0.0

    reference = StudentModel.from_config(config).eval()
    reference.load_state_dict(state, strict=True)
    split_model, _ = load_asset_model(base_path, tmp_path / "asset")
    # 128 px keeps the test fast; the network is fully convolutional.
    cmp = render_compare(
        reference, split_model, fixed_motion_sequence()[:2], resolution=128
    )
    assert cmp["max_abs_diff"] < 1e-7, cmp
    assert cmp["image"]["max_abs_diff"] < 1e-7
    assert cmp["alpha"]["max_abs_diff"] < 1e-7
