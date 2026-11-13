"""H3 camera / 7D label / control-map schema tests (no Blender, no MediaPipe)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from nru.base.h3_proxy import (POSE_LANDMARKS_VITA, camera_from_fit, load_labels,
                               project_points)
from nru.base.parts import NUM_PARTS

ROOT = Path(__file__).resolve().parents[1]
H3 = ROOT / "data" / "base_family" / "h3"
MAPS = ROOT / "runs" / "base_family" / "control_maps"
MAPS_VITA = ROOT / "runs" / "base_family" / "control_maps_vita"
CLIPS = ("pilot_04_turn_pitch", "pilot_05_heldout", "pilot_06_expr", "pilot_07_neutral",
         "pilot_08_heldout_turn")


def _clip_dirs():
    return [H3 / c for c in CLIPS if (H3 / c / "labels.npz").exists()]


def test_camera_fit_is_a_pinhole():
    cam = camera_from_fit(800.0, 260.0, 250.0, resolution=512)
    r = np.asarray(cam["R_wc"])
    assert np.allclose(r @ r.T, np.eye(3), atol=1e-9)
    # The contract camera is left-handed (X right, Y up, Z forward).
    assert abs(np.linalg.det(r)) == pytest.approx(1.0)
    assert cam["fx"] == pytest.approx(800.0 * 2.2)
    assert cam["fy"] == cam["fx"]
    assert cam["resolution"] == [512, 512]
    # A point on the optical axis at the fit distance lands at (cx, cy).
    pt = np.array([[0.0, -0.0, 1.55]])
    # camera is at (0,-2.2,1.55); world point (0,0,1.55) is 2.2m ahead
    uv = project_points(pt, cam)
    assert uv[0, 0] == pytest.approx(cam["cx"], abs=1e-6)
    assert uv[0, 1] == pytest.approx(cam["cy"], abs=1e-6)
    # x moves right, z moves up (image y decreases).
    pt2 = np.array([[0.1, 0.0, 1.55], [0.0, 0.0, 1.65]])
    uv2 = project_points(pt2, cam)
    assert uv2[0, 0] > cam["cx"]
    assert uv2[1, 1] < cam["cy"]


@pytest.mark.skipif(not _clip_dirs(), reason="H3 labels not extracted")
def test_h3_labels_schema():
    for clip_dir in _clip_dirs():
        labels = load_labels(clip_dir / "labels.npz")
        c = labels["control7"]
        assert c.shape == (124, 7), clip_dir
        assert c.dtype == np.float32
        assert np.isfinite(c).all()
        assert (c >= -1.0).all() and (c <= 1.0).all()
        assert labels["control_mask"].shape == (124, 7)
        assert labels["landmarks"].shape == (124, 478, 3)
        assert labels["arkit_cal"].shape[1] == 52
        names = [str(x) for x in labels["control7_names"]]
        assert names == ["head_yaw", "head_pitch", "head_roll", "eye_blink_l",
                         "eye_blink_r", "mouth_open", "mouth_smile"]
        # Blink is separate per eye where the clip actually contains blinks.
        if max(float(c[:, 3].max()), float(c[:, 4].max())) > 0.1:
            assert not np.allclose(c[:, 3], c[:, 4])
        cam = json.loads((clip_dir / "camera.json").read_text())
        assert cam["version"] == "camera-v1"
        assert cam["fx"] > 100 and cam["fy"] > 100
        assert cam["fit_rmse_px"] <= 5.0
        assert cam["fit"]["neutral_frames"]
        meta = json.loads((clip_dir / "meta.json").read_text())
        assert meta["label_source"] == "h3_proxy_fit"
        assert meta["num_frames"] == 124
        assert meta["detected_frames"] > 0


@pytest.mark.skipif(not _clip_dirs(), reason="H3 labels not extracted")
def test_h3_control_coverage_and_ranges():
    total = valid = 0
    for clip_dir in _clip_dirs():
        labels = load_labels(clip_dir / "labels.npz")
        mask = labels["control_mask"]
        total += len(mask)
        valid += int(mask[:, 0].sum())
        c = labels["control7"]
        # Head-pose dimensions use the whole range; expressions are [0,1].
        assert np.abs(c[:, :3]).max() <= 1.0 + 1e-6
        assert c[:, 3:].min() >= 0.0 and c[:, 3:].max() <= 1.0 + 1e-6
        # The expression clip must contain real blinks.
        if clip_dir.name == "pilot_06_expr":
            assert c[:, 3].max() > 0.8
            assert c[:, 4].max() > 0.8
    assert valid / total >= 0.75


@pytest.mark.skipif(not _clip_dirs(), reason="H3 labels not extracted")
def test_h3_eye_mouth_scale_matches_base():
    from nru.base.anime_head import EYE_OPEN_A, build_anime_head
    from nru.base.h3_proxy import LANDMARK_MAP

    labels = load_labels(H3 / "pilot_07_neutral" / "labels.npz")
    lm = labels["landmarks"][0, :, :2]
    def d(a, b):
        return float(np.linalg.norm(lm[LANDMARK_MAP[a]] - lm[LANDMARK_MAP[b]]))
    face = d("face_l", "face_r")
    h3_eye = 0.5 * (d("eye_l_outer", "eye_l_inner") + d("eye_r_outer", "eye_r_inner")) / face
    h3_mouth = d("mouth_l", "mouth_r") / face
    mesh = build_anime_head()
    width = mesh.verts[:, 0].max() - mesh.verts[:, 0].min()
    base_eye = 2 * EYE_OPEN_A / width
    base_mouth = 0.050 / width
    assert abs(base_eye / h3_eye - 1.0) <= 0.12
    assert abs(base_mouth / h3_mouth - 1.0) <= 0.12


def _control_dirs():
    return [MAPS / c for c in CLIPS if (MAPS / c / "control.npz").exists()]


@pytest.mark.skipif(not _control_dirs(), reason="control maps not rendered yet")
def test_control_map_schema():
    for clip_dir in _control_dirs():
        with np.load(clip_dir / "control.npz") as d:
            depth = d["depth"]
            normal = d["normal"]
            uv = d["uv"]
            part = d["part"]
            alpha = d["alpha"]
            vis = d["visibility"]
            landmark = d["landmark"]
            control = d["control7"]
            has_rgb = "rgb" in d.files
            rgb = d["rgb"] if has_rgb else None
        t = depth.shape[0]
        assert depth.shape == (t, 1, 512, 512)
        assert normal.shape == (t, 3, 512, 512)
        assert uv.shape == (t, 2, 512, 512)
        assert part.shape == (t, 1, 512, 512)
        assert alpha.shape == (t, 1, 512, 512)
        assert vis.shape == (t, 1, 512, 512)
        assert landmark.shape[0] == t and landmark.shape[2] == 3
        if has_rgb:
            assert rgb.shape == (t, 3, 512, 512)
            assert rgb.dtype in (np.uint8, np.float16)
            assert int(rgb.min()) >= 0
            if rgb.dtype == np.uint8:
                assert int(rgb.max()) <= 255
            else:
                assert float(rgb.max()) <= 1.0 + 1e-6
        assert depth.dtype == np.float16 and normal.dtype == np.float16
        assert uv.dtype == np.float16 and alpha.dtype == np.float16
        assert part.dtype == np.uint8 and vis.dtype == np.uint8
        assert control.shape == (t, 7)
        # Background rule.
        bg = vis[:, 0] == 0
        assert float(np.abs(depth[:, 0][bg]).max()) == 0.0
        n_bg = normal.transpose(0, 2, 3, 1)[bg]
        uv_bg = uv.transpose(0, 2, 3, 1)[bg]
        assert float(np.abs(n_bg).max()) == 0.0
        assert float(np.abs(uv_bg).max()) == 0.0
        assert int(part[:, 0][bg].max()) == 0
        assert float(alpha[:, 0][bg].max()) <= 0.5
        if has_rgb:
            assert int(rgb.transpose(0, 2, 3, 1)[bg].max()) == 0
        # Foreground ranges.
        fg = vis[:, 0] > 0
        assert depth[:, 0][fg].min() > 0.1
        assert depth[:, 0][fg].max() < 5.0
        uv_fg = uv.transpose(0, 2, 3, 1)[fg]
        n_fg = normal.transpose(0, 2, 3, 1)[fg].astype(np.float32)
        assert uv_fg.min() >= -1e-4
        assert uv_fg.max() <= 1.0 + 1e-4
        assert int(part[:, 0][fg].max()) < NUM_PARTS
        norms = np.linalg.norm(n_fg, axis=1)
        assert 0.90 <= float(norms.mean()) <= 1.10
        # Landmarks: normalized x,y and positive camera z where visible.
        assert np.isfinite(landmark).all()
        assert landmark[..., 0].min() >= 0.0 and landmark[..., 0].max() <= 1.0
        assert landmark[..., 1].min() >= 0.0 and landmark[..., 1].max() <= 1.0
        assert landmark[..., 2].min() > 0.0
        meta = json.loads((clip_dir / "meta.json").read_text())
        assert meta["version"] == "control-v1"
        if has_rgb:
            assert meta["arrays"]["rgb"]["shape"] == [t, 3, 512, 512]
            assert meta["base_rgb"]["head_id"] == "head_anime_mingyue_hitem3d"
            assert meta["base_rgb"]["head_hash"] == (
                "a796a0e13f7ea02bc500b10030a4baa930131ecd0c755e268e5ad4102cc4d58f")
            assert meta["rgb_alignment"]["preserved_existing_arrays"] is True
        assert meta["camera"]["fx"] == pytest.approx(
            json.loads((H3 / clip_dir.name / "camera.json").read_text())["fx"], rel=1e-9)
        assert meta["background"].startswith("depth=0")


@pytest.mark.skipif(not (MAPS_VITA / "pilot_07_neutral" / "control.npz").exists(),
                    reason="Vita control maps not rendered yet")
def test_vita_control_map_rgb_buffers():
    for clip in CLIPS:
        d = MAPS_VITA / clip
        with np.load(d / "control.npz") as data:
            rgb = data["rgb"]
            vis = data["visibility"]
            t = rgb.shape[0]
        assert rgb.shape == (t, 3, 512, 512)
        assert rgb.dtype == np.uint8
        assert int(rgb.min()) == 0 and int(rgb.max()) <= 255
        bg = vis[:, 0] == 0
        assert int(rgb.transpose(0, 2, 3, 1)[bg].max()) == 0
        meta = json.loads((d / "meta.json").read_text())
        assert meta["arrays"]["rgb"] == {"shape": [t, 3, 512, 512], "dtype": "uint8"}
        assert meta["base_rgb"]["head_hash"] == (
            "a796a0e13f7ea02bc500b10030a4baa930131ecd0c755e268e5ad4102cc4d58f")
        assert meta["rgb_alignment"]["preserved_existing_arrays"] is True


@pytest.mark.skipif(not (MAPS / "pilot_07_neutral" / "control.npz").exists(),
                    reason="head_anime control maps not rendered yet")
def test_rasterizer_blender_parity_head_anime():
    """D's frozen rasterizer must match the Blender control map (G1d)."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from check_base_parity import compare

    result = compare("pilot_07_neutral", 0)
    assert result["passed"], result
    assert result["silhouette_iou"] >= 0.99
    assert result["depth_mean_abs_m"] < 1e-3
    assert result["normal_mean_deg"] < 1.0
    assert result["uv_mean_px"] < 0.5
    assert result["part_mismatch_frac"] < 0.005


@pytest.mark.skipif(not (MAPS_VITA / "pilot_07_neutral" / "control.npz").exists(),
                    reason="Vita control maps not rendered yet")
def test_vita_control_map_schema_and_parity():
    d = MAPS_VITA / "pilot_07_neutral"
    with np.load(d / "control.npz") as data:
        assert data["depth"].shape[1:] == (1, 512, 512)
        assert data["normal"].shape[1:] == (3, 512, 512)
        assert data["uv"].shape[1:] == (2, 512, 512)
        assert data["part"].shape[1:] == (1, 512, 512)
        assert data["alpha"].shape[1:] == (1, 512, 512)
        assert data["visibility"].shape[1:] == (1, 512, 512)
        assert data["landmark"].shape[1:] == (26, 3)
    meta = json.loads((d / "meta.json").read_text())
    assert meta["head_id"] == "head_anime_vita"
    cam = json.loads((ROOT / "data" / "base_family" / "h3_vita" / "pilot_07_neutral" / "camera.json").read_text())
    assert meta["camera"]["fx"] == pytest.approx(cam["fx"])
    sys.path.insert(0, str(ROOT / "scripts"))
    from check_base_parity import compare

    result = compare("pilot_07_neutral", 0, "head_anime_vita")
    assert result["passed"], result


@pytest.mark.skipif(not (ROOT / "data" / "base_family" / "h3_vita" / "pilot_07_neutral" / "camera.json").exists(),
                    reason="Vita labels not generated yet")
def test_vita_camera_fit_is_vita_specific():
    cam = json.loads((ROOT / "data" / "base_family" / "h3_vita" / "pilot_07_neutral" /
                      "camera.json").read_text())
    assert tuple(cam["fit_points"]) == POSE_LANDMARKS_VITA
    assert cam["fit_rmse_px"] <= 5.0
    a_v2 = json.loads((ROOT / "data" / "base_family" / "h3" / "pilot_07_neutral" /
                       "camera.json").read_text())
    # A v2 used a different canonical head; the Vita camera must be a new fit.
    assert cam["fx"] != pytest.approx(a_v2["fx"], abs=1e-6)
    assert cam["fit_points"] != a_v2["fit_points"]
