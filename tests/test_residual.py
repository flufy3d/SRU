"""Tests for the residual-v1 asset schema, layer order, anchors and LDI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from nru.residual.io import load_residual, save_residual
from nru.residual.schema import (
    LAYER_ANCHORS,
    LAYER_ORDER,
    LAYER_PART_IDS,
    LDI_K,
    MAX_LAYERS,
    ResidualAsset,
    ResidualLayer,
    validate_asset,
)

ROOT = Path(__file__).resolve().parents[1]


def _dummy_layer(layer_id: str, index: int) -> ResidualLayer:
    verts = np.asarray(
        [
            [-0.05, 0.0, 1.55],
            [0.05, 0.0, 1.55],
            [0.05, 0.0, 1.65],
            [-0.05, 0.0, 1.65],
        ],
        dtype=np.float32,
    )
    faces = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    uv = np.asarray([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    alpha = np.full((8, 8), 255, dtype=np.uint8)
    color = np.zeros((3, 8, 8), dtype=np.uint8)
    color[0] = 40
    color[2] = 90
    return ResidualLayer(
        layer_id=layer_id,
        part_id=LAYER_PART_IDS[layer_id],
        render_order=index,
        depth_offset=0.001 * index,
        thickness=0.004,
        verts=verts,
        faces=faces,
        uv=uv,
        alpha_map=alpha,
        feature_map=color,
        face_part=np.full(len(faces), LAYER_PART_IDS[layer_id], dtype=np.uint8),
        anchor=LAYER_ANCHORS[layer_id],
        anchor_point=np.asarray([0.0, -0.018, 1.556], dtype=np.float32),
        weights=np.ones(4, dtype=np.float32),
    )


def _dummy_asset() -> ResidualAsset:
    layers = [_dummy_layer(name, index) for index, name in enumerate(LAYER_ORDER)]
    return ResidualAsset(
        character="test",
        layers=layers,
        anchors={
            "head": np.asarray([0.0, -0.018, 1.556], dtype=np.float32),
            "chest": np.asarray([0.0, -0.020, 1.400], dtype=np.float32),
        },
        ldi_rgba=np.zeros((LDI_K, 16, 16, 4), dtype=np.uint8),
        ldi_depth=np.zeros((LDI_K, 16, 16), dtype=np.float16),
        metrics={"passes": {"overall": True}},
    )


def test_layer_order_and_part_ids() -> None:
    assert len(LAYER_ORDER) == MAX_LAYERS == 8
    assert LAYER_ORDER[0] == "L00_hair_back"
    assert LAYER_ORDER[-1] == "L07_hair_front"
    assert LAYER_PART_IDS["L06_headband"] == 23
    assert LAYER_ANCHORS["L01_clothes"] == "chest"
    assert LAYER_ANCHORS["L07_hair_front"] == "head"


def test_dummy_asset_validates() -> None:
    asset = _dummy_asset()
    assert validate_asset(asset, strict=False) == []
    assert asset.ldi_rgba.shape[0] == LDI_K


def test_validation_rejects_wrong_order() -> None:
    asset = _dummy_asset()
    asset.layers[0], asset.layers[1] = asset.layers[1], asset.layers[0]
    errors = validate_asset(asset, strict=False)
    assert errors
    with pytest.raises(ValueError):
        validate_asset(asset, strict=True)


def test_save_load_roundtrip(tmp_path: Path) -> None:
    asset = _dummy_asset()
    path = tmp_path / "residual.npz"
    save_residual(asset, path, alpha_dir=tmp_path / "alpha_atlas")
    assert path.is_file()
    assert (tmp_path / "alpha_atlas" / "L00_hair_back.png").is_file()
    loaded = load_residual(path)
    assert loaded.character == asset.character
    assert [layer.layer_id for layer in loaded.layers] == [layer.layer_id for layer in asset.layers]
    for original, copy in zip(asset.layers, loaded.layers):
        assert np.array_equal(original.verts, copy.verts)
        assert np.array_equal(original.faces, copy.faces)
        assert np.array_equal(original.alpha_map, copy.alpha_map)
        assert np.array_equal(original.feature_map, copy.feature_map)
    assert loaded.ldi_rgba.shape[0] == LDI_K
    assert validate_asset(loaded, strict=False) == []


def test_ldi_requires_k4() -> None:
    asset = _dummy_asset()
    asset.ldi_rgba = np.zeros((3, 16, 16, 4), dtype=np.uint8)
    errors = validate_asset(asset, strict=False)
    assert any("LDI K" in error for error in errors)


def test_anchor_points_are_present() -> None:
    asset = _dummy_asset()
    assert "head" in asset.anchors and "chest" in asset.anchors
    for layer in asset.layers:
        assert layer.anchor in asset.anchors
        assert layer.anchor_point.shape == (3,)
        assert np.all(layer.weights == 1.0)


def test_actual_residual_if_present() -> None:
    path = ROOT / "data/residual/mingyue/residual.npz"
    if not path.is_file():
        pytest.skip("residual asset not generated in this checkout")
    asset = load_residual(path)
    assert len(asset.layers) == 3
    assert [layer.layer_id for layer in asset.layers] == [
        "L00_hair_back", "L01_clothes", "L07_hair_front"
    ]
    assert validate_asset(asset, strict=False) == []
    assert asset.ldi_rgba is not None and asset.ldi_rgba.shape[0] == LDI_K
    assert asset.metrics["face_occlusion_turn_max"] < 0.05
    assert asset.metrics["layer_inversion_max"] <= 0.02
    assert asset.metrics["visual_gate"]["visual_pass"] is True
    assert asset.meta["no_manual_masks"] is True


def test_per_frame_ldi_schema_and_alignment_if_present() -> None:
    root = ROOT / "data/residual/mingyue/per_frame/pilot_05_heldout"
    path = root / "residual.npz"
    if not path.is_file():
        pytest.skip("per-frame LDI not generated in this checkout")
    data = np.load(path, mmap_mode="r")
    assert data["depth"].shape == (124, 4, 1, 512, 512)
    assert data["alpha"].shape == (124, 4, 1, 512, 512)
    assert data["normal"].shape == (124, 4, 3, 512, 512)
    assert data["uv"].shape == (124, 4, 2, 512, 512)
    assert data["part"].shape == (124, 4, 1, 512, 512)
    assert data["feature"].shape == (124, 4, 4, 512, 512)
    assert data["depth"].dtype == np.float16
    assert data["alpha"].dtype == np.float16
    assert data["part"].dtype == np.uint8
    for t in range(2):
        depth = np.asarray(data["depth"][t, :, 0])
        alpha = np.asarray(data["alpha"][t, :, 0])
        uv = np.asarray(data["uv"][t])
        part = np.asarray(data["part"][t, :, 0])
        assert np.isfinite(depth).all()
        assert depth.min() >= 0.0
        assert alpha.min() >= 0.0 and alpha.max() <= 1.0
        assert uv.min() >= 0.0 and uv.max() <= 1.0
        assert part.max() <= 31 and part.min() >= 0
        assert set(np.unique(part)).issubset({0, 15, 16, 17, 18, 21, 22, 23, 25, 26})
        # front-to-back where both layers exist
        both = (alpha[0] > 0.5) & (alpha[1] > 0.5)
        if both.any():
            assert np.all(depth[0][both] <= depth[1][both] + 1e-3)
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    assert meta["K"] == 4
    assert meta["layer_order"][0] == "L00_hair_back"
    # face features must not be covered (eyes/mouth parts 6-9, 12-14)
    base_path = ROOT / "runs/base_family/control_maps_vita/pilot_05_heldout/control.npz"
    if not base_path.is_file():
        base_path = ROOT / "data/b8/mingyue/clips/pilot_05_heldout/control.npz"
    if base_path.is_file():
        base = np.load(base_path)
        face = np.isin(base["part"][0, 0], [6, 7, 8, 9, 12, 13, 14])
        if face.any():
            residual = np.asarray(data["alpha"][0, :, 0]).max(axis=0) > 0.5
            assert (residual & face).sum() / face.sum() < 0.05
        # front LDI sample must not be behind the base head where both exist
        base_alpha = base["alpha"][0, 0] > 0.5
        overlap = (np.asarray(data["alpha"][0, 0, 0]) > 0.5) & base_alpha
        if overlap.any():
            front_depth = np.asarray(data["depth"][0, 0, 0])
            base_depth = np.asarray(base["depth"][0, 0])
            assert (front_depth[overlap] <= base_depth[overlap] + 0.02).mean() > 0.90


def test_v3_visual_gate_if_present() -> None:
    path = ROOT / "data/residual/mingyue/residual.npz"
    previews = ROOT / "data/residual/mingyue/previews"
    if not path.is_file() or not previews.is_dir():
        pytest.skip("residual previews not generated")
    from nru.residual.v3 import visual_gate_v3
    vita = ROOT / "data/base_family/head_anime_vita/mesh.npz"
    result = visual_gate_v3(
        load_residual(path), previews,
        base_mesh=vita if vita.is_file() else None,
    )
    assert result["visual_pass"] is True
    assert result["reasons"] == []
    assert (previews / "compare_h3_front.png").is_file()


def test_multiview_bake_synthetic_if_asset_present() -> None:
    path = ROOT / "data/residual/mingyue/residual.npz"
    if not path.is_file():
        pytest.skip("residual asset not generated")
    from nru.residual.multiview import make_b1_view, bake_layer_texture
    from nru.residual.schema import ResidualLayer

    # small front-facing plane in the canonical head region
    verts = np.asarray([
        [-0.03, -0.13, 1.54], [0.03, -0.13, 1.54],
        [0.03, -0.13, 1.60], [-0.03, -0.13, 1.60],
    ], np.float32)
    faces = np.asarray([[0, 1, 2], [0, 2, 3]], np.int32)
    uv = np.asarray([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    layer = ResidualLayer(
        layer_id="L07_hair_front", part_id=16, render_order=7,
        depth_offset=-0.18, thickness=0.003,
        verts=verts, faces=faces, uv=uv,
        alpha_map=np.full((32, 32), 255, np.uint8),
        feature_map=np.zeros((3, 32, 32), np.uint8),
        face_part=np.full(2, 16, np.uint8), anchor="head",
        anchor_point=np.asarray([0, 0, 1.55], np.float32),
        weights=np.ones(4, np.float32),
    )
    view = make_b1_view()
    view.part_ids = (0,)  # smoke: accept background labels to exercise projection
    result = bake_layer_texture(layer, [view], atlas_size=32)
    assert result["feature_map"].shape == (3, 32, 32)
    assert result["feature_map"].dtype == np.uint8
    assert result["feature_map"].max() > 0


def test_vita_pose_source_and_control_mask() -> None:
    from nru.residual.ldi import load_clip_pose

    pose = load_clip_pose("pilot_05_heldout")
    assert pose.source.startswith("runs/base_family/control_maps_vita/")
    assert pose.control_mask is not None
    assert float(pose.control_mask.mean()) > 0.0
    assert len(pose.camera["fit_points"]) == 10


def test_clda_phase1_asset_if_present() -> None:
    path = ROOT / "data/residual/mingyue_vita/canonical/canonical_phase1.npz"
    previews = ROOT / "data/residual/mingyue_vita/canonical/previews_phase1"
    if not path.is_file():
        pytest.skip("CLDA phase-1 asset not generated")
    d = np.load(path, allow_pickle=False)
    for key, shape in {
        "rgba": (4, 512, 512, 4), "depth": (4, 512, 512),
        "normal": (4, 512, 512, 3), "part": (4, 512, 512),
        "alpha": (4, 512, 512),
    }.items():
        assert d[key].shape == shape
    expected = ([15], [1, 2, 25, 26], [16, 17, 18], [21, 22, 23, 24, 27])
    for i, ids in enumerate(expected):
        present = set(np.unique(d["part"][i][d["alpha"][i] > 0.05]).astype(int).tolist())
        assert present.issubset(set(ids) | {0})
    assert (previews / "front.png").is_file()
    assert (previews / "three_quarter.png").is_file()
    assert (previews / "side.png").is_file()
    gate = json.loads((previews / "visual_gate_clda_landmark_pilot_05_heldout_000.json").read_text(encoding="utf-8"))
    assert gate["checks"]["residual_black_face_pixels"] == 0
    assert gate["checks"]["visible_face_leak"] < 0.02


def test_clda_phase1b_viewbank_if_present() -> None:
    root = ROOT / "data/residual/mingyue_vita/canonical/phase1b"
    manifest = root / "manifest.json"
    if not manifest.is_file():
        pytest.skip("CLDA phase-1b view bank not generated")
    m = json.loads(manifest.read_text(encoding="utf-8"))
    assert len(m["views"]) >= 3
    for view in m["views"]:
        d = np.load(root / "stacks" / f"{view['name']}.npz", allow_pickle=False)
        assert d["rgba"].shape == (4, 512, 512, 4)
        assert d["depth"].shape == (4, 512, 512)
        assert d["part"].shape == (4, 512, 512)
    previews = root / "previews_phase1b"
    for name in ("front.png", "three_quarter.png", "side.png"):
        assert (previews / name).is_file()
    summary = json.loads((previews / "visual_gate_phase1b_summary.json").read_text(encoding="utf-8"))
    assert summary["human_visual_pass"] is False
    assert summary["front"]["reason"].startswith("visible_face_leak")


def test_identity_head_swap_hook_blocks_without_identity() -> None:
    from nru.residual.identity import IdentityHeadMissing, MESH_CANDIDATES, DEFORM_CANDIDATES, resolve_identity_head
    from nru.residual.clda_phase2 import prepare

    if any(p.is_file() for p in MESH_CANDIDATES + DEFORM_CANDIDATES):
        pytest.skip("identity-fitted head present; swap hook is live")
    with pytest.raises(IdentityHeadMissing):
        resolve_identity_head()
    plan = prepare()
    assert plan["status"] == "blocked"
    assert plan["previews_generated"] is False
