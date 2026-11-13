"""Base Family schema, blendshape and export tests (no Blender required)."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from nru.base.anime_head import (ANIME_BLENDSHAPES, EYE_OPEN_A, EYE_OPEN_B_DOWN,
                                 EYE_OPEN_B_UP, MOUTH_Z, build_anime_head,
                                 compute_blendshapes)
from nru.base.bust import BUST_ID, load_bust, validate_bust
from nru.base.identity import apply_identity, apply_identity_delta, load_identity
from nru.base.export import (CONTROL7_NAMES, PAYLOAD_FILES, aggregate_hash,
                             compose_control7_arkit, export_anime, load_branch,
                             save_mesh, sha256_file, validate_branch)
from nru.base.parts import NUM_PARTS, PARTS, part_name, parts_json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "base_family"
RIG_RAW = DATA / "rig_mpfb.json"


@pytest.fixture(scope="module")
def anime_mesh():
    return build_anime_head()


@pytest.fixture(scope="module")
def anime_deltas(anime_mesh):
    return compute_blendshapes(anime_mesh)


def test_parts_v1_table():
    assert len(PARTS) == NUM_PARTS
    names = [v[0] for v in PARTS.values()]
    assert len(names) == len(set(names))
    assert part_name(2) == "face_skin"
    assert part_name(15) == "hair_back"
    payload = parts_json()
    assert payload["version"] == "parts-v1"
    assert len(payload["parts"]) == NUM_PARTS


def test_anime_mesh_schema(anime_mesh):
    m = anime_mesh
    assert m.verts.ndim == 2 and m.verts.shape[1] == 3
    assert m.faces.ndim == 2 and m.faces.shape[1] == 3
    assert len(m.uvs) == len(m.verts)
    assert len(m.part_id) == len(m.faces)
    assert np.isfinite(m.verts).all()
    assert np.isfinite(m.uvs).all()
    assert m.uvs.min() >= -1e-6 and m.uvs.max() <= 1.0 + 1e-6
    assert m.faces.min() >= 0 and m.faces.max() < len(m.verts)
    assert int(m.part_id.max()) < NUM_PARTS
    for pid in np.unique(m.part_id):
        part_name(int(pid))
    total = np.zeros(len(m.verts))
    for w in m.weights.values():
        total += w
    assert np.allclose(total, 1.0, atol=1e-6)
    for bone in ("head", "jaw", "neck02", "neck03", "eye.L", "eye.R"):
        assert bone in m.weights
    # No degenerate triangles (tearing / collapsed grid corners).
    a, b, c = (m.verts[m.faces[:, i]] for i in range(3))
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    assert area.min() > 1e-12


def test_anime_blendshapes(anime_mesh, anime_deltas):
    assert set(anime_deltas) == set(ANIME_BLENDSHAPES)
    n = len(anime_mesh.verts)
    for name, delta in anime_deltas.items():
        assert delta.shape == (n, 3)
        assert np.isfinite(delta).all()
        assert np.abs(delta).max() > 1e-4
    # Separate left/right blink with no cross leakage.
    lid_l = anime_mesh.groups["lid_upper_L"]
    lid_r = anime_mesh.groups["lid_upper_R"]
    bl = anime_deltas["blink_l"]
    br = anime_deltas["blink_r"]
    assert np.linalg.norm(bl[lid_l], axis=1).max() > 0.01
    assert np.linalg.norm(bl[lid_r], axis=1).max() < 1e-6
    assert np.linalg.norm(br[lid_r], axis=1).max() > 0.01
    assert np.linalg.norm(br[lid_l], axis=1).max() < 1e-6
    assert not np.allclose(bl, br)
    # Blink travels most of the opening height at the centre.
    free = lid_l[anime_mesh.group_t["lid_upper_L"] < 0.01]
    central = free[np.abs(anime_mesh.verts[free, 0] - 0.047) < 0.5 * EYE_OPEN_A]
    assert abs(bl[central, 2].mean()) > 0.8 * (EYE_OPEN_B_UP + EYE_OPEN_B_DOWN)
    # Jaw opens downward; upper lip does not move.
    shell = anime_mesh.groups["head_shell"]
    v = anime_mesh.verts[shell]
    jaw = anime_deltas["jaw_open"][shell]
    lower = (v[:, 2] < MOUTH_Z - 0.002) & (v[:, 2] > MOUTH_Z - 0.020) & (np.abs(v[:, 0]) < 0.02) & (v[:, 1] < -0.06)
    upper = (v[:, 2] > MOUTH_Z + 0.002) & (v[:, 2] < MOUTH_Z + 0.010) & (np.abs(v[:, 0]) < 0.02)
    assert jaw[lower, 2].mean() < -0.003
    assert abs(jaw[upper, 2].mean()) < 0.003
    # Smile lifts the corners.
    corners = ((np.abs(v[:, 0]) > 0.020) & (np.abs(v[:, 0]) < 0.030)
               & (np.abs(v[:, 2] - MOUTH_Z) < 0.006))
    assert anime_deltas["smile"][shell][corners, 2].mean() > 0.003


def test_anime_mesh_dimensions(anime_mesh):
    v = anime_mesh.verts
    width = v[:, 0].max() - v[:, 0].min()
    # Anime eye opening >= 20% of head width, mouth ~20-25%.
    assert 2 * EYE_OPEN_A / width >= 0.20
    assert 0.050 / width >= 0.15
    # Neck attaches around the MPFB neck ring and overlaps the body.
    neck = anime_mesh.groups["neck"]
    assert v[neck, 2].min() <= 1.41
    assert v[neck, 2].max() >= 1.46


@pytest.mark.skipif(not (DATA / "head_anime").exists(), reason="head_anime not exported")
def test_exported_head_anime():
    problems = validate_branch(DATA / "head_anime", expect_head_id="head_anime")
    assert problems == []
    branch = load_branch(DATA / "head_anime")
    assert branch["meta"]["head_id"] == "head_anime"
    assert set(str(x) for x in branch["blendshapes"]["names"]) == set(ANIME_BLENDSHAPES)
    assert branch["blendshapes"]["control7"].shape[0] == 7
    assert list(branch["blendshapes"]["control7_names"]) == list(CONTROL7_NAMES)
    assert branch["meta"]["num_verts"] == len(branch["mesh"]["verts"])


@pytest.mark.skipif(not (DATA / "head_real").exists(), reason="head_real not exported")
def test_exported_head_real():
    problems = validate_branch(DATA / "head_real", expect_head_id="head_real")
    assert problems == []
    branch = load_branch(DATA / "head_real")
    names = [str(n) for n in branch["blendshapes"]["names"]]
    assert len(names) == 52
    assert "jawOpen" in names and "eyeBlinkLeft" in names and "eyeBlinkRight" in names
    c7 = branch["blendshapes"]["control7"]
    assert c7.shape == (7, len(branch["mesh"]["verts"]), 3)
    # Composed smile = mean of left/right ARKit smile.
    smile = 0.5 * (branch["blendshapes"]["mouthSmileLeft"]
                   + branch["blendshapes"]["mouthSmileRight"])
    assert np.allclose(c7[6], smile, atol=1e-6)


@pytest.mark.skipif(not RIG_RAW.exists(), reason="MPFB rig not extracted")
def test_export_is_deterministic(tmp_path):
    rig = json.loads(RIG_RAW.read_text(encoding="utf-8"))
    a = tmp_path / "a"
    b = tmp_path / "b"
    export_anime(a, rig)
    export_anime(b, rig)
    for name in PAYLOAD_FILES:
        assert (a / name).read_bytes() == (b / name).read_bytes(), name
    assert json.loads((a / "meta.json").read_text()) == json.loads((b / "meta.json").read_text())


@pytest.mark.skipif(not RIG_RAW.exists(), reason="MPFB rig not extracted")
def test_export_rejects_quads(tmp_path):
    m = build_anime_head()
    with pytest.raises(ValueError):
        save_mesh(tmp_path / "mesh.npz", m.verts, np.zeros((4, 4), dtype=np.int32),
                  m.uvs, m.part_id, m.weights)


@pytest.mark.skipif(not (DATA / "head_real").exists(), reason="head_real not exported")
def test_control7_arkit_composition():
    branch = load_branch(DATA / "head_real")
    deltas = {str(k): branch["blendshapes"][k]
              for k in branch["blendshapes"]["names"]}
    c7 = compose_control7_arkit(deltas)
    assert c7.shape == (7, len(branch["mesh"]["verts"]), 3)
    assert np.allclose(c7[3], deltas["eyeBlinkLeft"])
    assert np.allclose(c7[4], deltas["eyeBlinkRight"])
    assert np.allclose(c7[5], deltas["jawOpen"])


VITA = DATA / "head_anime_vita"


@pytest.mark.skipif(not VITA.exists(), reason="Vita branch not exported")
def test_vita_export_and_license():
    problems = validate_branch(VITA, expect_head_id="head_anime_vita")
    assert problems == []
    branch = load_branch(VITA)
    meta = branch["meta"]
    assert meta["license_name"] == "CC0"
    assert meta["license_meta"]["allowedUserName"] == "Everyone"
    assert meta["license_meta"]["commercialUssageName"] == "Allow"
    assert meta["source_sha256"] == (
        "f2bf78f28a24e2f75f5ca0b6c3b646654c394e4b03592dfaa0d0633ef0972b4d")
    assert meta["variant"] == "vita" and meta["branch"] == "head_anime"
    assert meta["num_verts"] == 5988 and meta["num_faces"] == 10014
    names = [str(n) for n in branch["blendshapes"]["names"]]
    assert set(names) == {"blink_l", "blink_r", "jaw_open", "smile"}
    assert not np.allclose(branch["blendshapes"]["blink_l"],
                           branch["blendshapes"]["blink_r"])
    c7 = branch["blendshapes"]["control7"]
    assert c7.shape == (7, 5988, 3)
    assert np.isfinite(c7).all()
    verts = branch["mesh"]["verts"]
    assert verts.min() < 1.4 and verts.max() > 1.6
    assert meta["retarget_map"]["head"] == "head"
    assert meta["face_verts"] == 2339
    assert meta["body_head_verts"] > 3000
    assert meta["neck_verts"] == 344
    assert (branch["mesh"]["part_id"] == 3).sum() > 1000


BUST = DATA / "body_anime_vita_bust"


@pytest.mark.skipif(not BUST.exists(), reason="Vita bust not exported")
def test_vita_bust_export_hash_license_bbox_weights_seam():
    problems = validate_bust(BUST)
    assert problems == []
    bust = load_bust(BUST)
    meta, mesh, rig = bust["meta"], bust["mesh"], bust["rig"]
    assert meta["hash"] == "0d232c4c882db376bdaf2b58aa8e79fb505f922dc469701bbe85944266d28e0d"
    assert meta["bust_id"] == BUST_ID == "body_anime_vita_bust"
    assert meta["role"] == "optional_anime_bust"
    assert meta["license_name"] == "CC0"
    assert meta["license_meta"]["allowedUserName"] == "Everyone"
    assert meta["license_meta"]["commercialUssageName"] == "Allow"
    assert meta["source_sha256"] == (
        "f2bf78f28a24e2f75f5ca0b6c3b646654c394e4b03592dfaa0d0633ef0972b4d")
    assert meta["head_asset_hash"] == (
        "a437f4e0aa2fd8fd6096b99bd248df327efa93f4201d742c7061596f8bedc628")
    # The head branch is read-only in the bust builder and must remain unchanged.
    assert aggregate_hash([VITA / n for n in PAYLOAD_FILES]) == meta["head_asset_hash"]

    verts = mesh["verts"]
    assert verts[:, 2].min() == pytest.approx(1.270, abs=2e-3)
    assert verts[:, 2].max() == pytest.approx(1.475, abs=2e-3)
    assert verts[:, 0].max() - verts[:, 0].min() == pytest.approx(0.350, abs=5e-3)
    assert verts[:, 1].max() - verts[:, 1].min() > 0.15
    assert set(int(v) for v in mesh["part_id"].ravel()) == {1}

    bones = [str(b) for b in mesh["bone_names"]]
    assert set(bones) == {"spine01", "neck01", "neck02", "neck03"}
    assert "head" not in bones and "jaw" not in bones
    assert not any(b.startswith(("J_Bip", "upperarm", "shoulder")) for b in bones)
    w = mesh["weights"].astype(np.float32)
    assert np.allclose(w.sum(axis=1), 1.0, atol=2e-3)
    rig_names = {b["name"] for b in rig["bones"]}
    assert not any(name.startswith("J_Bip") for name in rig_names)
    assert all(b in rig_names for b in bones)

    seam = meta["neck_seam"]
    assert seam["head_ring_z_m"] == [1.36, 1.475]
    assert seam["bust_top_z_m"] == pytest.approx(float(verts[:, 2].max()), abs=1e-6)
    assert seam["overlap_z_m"][1] >= 1.47
    assert seam["bust_neck_z_m"][1] == pytest.approx(1.475, abs=2e-3)
    assert seam["nearest_head_neck_m"]["min"] < 0.005
    assert seam["nearest_head_neck_m"]["mean"] < 0.015


CLAY = ROOT / "runs" / "base_family" / "head_anime_vita" / "clay"


def _png_size(path: Path) -> tuple[int, int]:
    data = path.read_bytes()[:24]
    assert data[:8].hex() == "89504e470d0a1a0a"
    return struct.unpack(">II", data[16:24])


@pytest.mark.skipif(not (CLAY / "clay_preview.json").exists(),
                    reason="Vita clay preview not rendered")
def test_vita_clay_preview_is_neutral_and_asset_read_only():
    payload = json.loads((CLAY / "clay_preview.json").read_text(encoding="utf-8"))
    assert payload["head_id"] == "head_anime_vita"
    assert payload["head_hash"] == (
        "a437f4e0aa2fd8fd6096b99bd248df327efa93f4201d742c7061596f8bedc628")
    assert payload["asset_unchanged"] is True
    assert aggregate_hash([VITA / n for n in PAYLOAD_FILES]) == payload["head_hash"]
    material = payload["material"]
    assert material["all_head_parts"] is True
    assert material["textures"] is False
    assert material["name"] == "Clay_Neutral_Matte"

    views = {int(v["view_yaw_deg"]): v for v in payload["views"]}
    assert set(views) == {0, 20, -20, 30, -30}
    for yaw, view in views.items():
        path = CLAY / view["file"]
        assert path.exists(), path
        assert _png_size(path) == (512, 512)
        assert view["head_pose_deg"] == [0.0, 0.0, 0.0]
        assert view["camera"] == "b1_closeup"

    exact = {(v["clip"], int(v["frame"])): v for v in payload["exact_poses"]}
    assert set(exact) == {("pilot_05_heldout", 0),
                          ("pilot_04_turn_pitch", 13),
                          ("pilot_08_heldout_turn", 33)}
    for (clip, frame), view in exact.items():
        path = CLAY / view["file"]
        assert path.exists(), path
        assert _png_size(path) == (512, 512)
        assert view["camera"]["fx"] > 0 and view["camera"]["fy"] > 0
        assert len(view["control7"]) == 7

    # The original blocky brow/mouth bug produced near-black face pixels.
    try:
        from PIL import Image
    except ImportError:
        return
    for view in list(views.values()) + list(exact.values()):
        arr = np.asarray(Image.open(CLAY / view["file"]).convert("RGB"),
                         dtype=np.float32) / 255.0
        dark = float((arr.max(axis=2) < 0.15).mean())
        assert dark < 1e-3, (view["file"], dark)


CLAY_H3 = ROOT / "runs" / "base_family" / "head_anime_vita" / "clay_h3"


@pytest.mark.skipif(not (CLAY_H3 / "clay_h3_preview.json").exists(),
                    reason="Vita h3_vita clay preview not rendered")
def test_vita_clay_h3_uses_h3_vita_camera_and_control_maps():
    payload = json.loads((CLAY_H3 / "clay_h3_preview.json").read_text(encoding="utf-8"))
    assert payload["head_id"] == "head_anime_vita"
    assert payload["head_hash"] == (
        "a437f4e0aa2fd8fd6096b99bd248df327efa93f4201d742c7061596f8bedc628")
    assert payload["asset_unchanged"] is True
    assert aggregate_hash([VITA / n for n in PAYLOAD_FILES]) == payload["head_hash"]
    assert payload["camera_set"] == "h3_vita"
    assert payload["resolution"] == [512, 512]
    assert payload["material"]["all_head_parts"] is True
    assert payload["material"]["textures"] is False

    yaw_cam_path = ROOT / "data" / "base_family" / "h3_vita" / "pilot_05_heldout" / "camera.json"
    yaw_cam = json.loads(yaw_cam_path.read_text(encoding="utf-8"))
    views = {int(v["view_yaw_deg"]): v for v in payload["views"]}
    assert set(views) == {0, 20, -20, 30, -30}
    for yaw, view in views.items():
        assert view["camera_json"] == yaw_cam_path.relative_to(ROOT).as_posix()
        assert view["camera"]["fx"] == pytest.approx(yaw_cam["fx"])
        assert view["camera"]["fy"] == pytest.approx(yaw_cam["fy"])
        assert view["head_pose_deg"] == [float(yaw), 0.0, 0.0]
        assert view["control7"] == [pytest.approx(float(yaw) / 30.0), 0, 0, 0, 0, 0, 0]
        assert _png_size(CLAY_H3 / view["file"]) == (512, 512)

    exact = {(v["clip"], int(v["frame"])): v for v in payload["exact_poses"]}
    assert set(exact) == {("pilot_05_heldout", 0),
                          ("pilot_04_turn_pitch", 13),
                          ("pilot_08_heldout_turn", 33)}
    for (clip, frame), view in exact.items():
        cam_path = ROOT / "data" / "base_family" / "h3_vita" / clip / "camera.json"
        cam = json.loads(cam_path.read_text(encoding="utf-8"))
        assert view["camera_json"] == cam_path.relative_to(ROOT).as_posix()
        assert view["camera"]["fx"] == pytest.approx(cam["fx"])
        assert view["camera"]["fy"] == pytest.approx(cam["fy"])
        control_path = ROOT / "runs" / "base_family" / "control_maps_vita" / clip / "control.npz"
        assert view["control_source"] == control_path.relative_to(ROOT).as_posix()
        with np.load(control_path) as data:
            cp = data["control7"][frame].astype(np.float64)
            mask = data["control_mask"][frame].astype(int).tolist()
        assert np.allclose(view["control7"], cp, atol=1e-6)
        assert view["control_mask"] == mask
        assert np.allclose(view["head_pose_deg"], cp[:3] * [30.0, 20.0, 20.0], atol=1e-6)
        assert _png_size(CLAY_H3 / view["file"]) == (512, 512)

    try:
        from PIL import Image
    except ImportError:
        return
    for view in list(views.values()) + list(exact.values()):
        arr = np.asarray(Image.open(CLAY_H3 / view["file"]).convert("RGB"),
                         dtype=np.float32) / 255.0
        assert float((arr.max(axis=2) < 0.15).mean()) < 1e-3, view["file"]


IDENT = VITA / "identity" / "mingyue.npz"


@pytest.mark.skipif(not IDENT.exists(), reason="Vita identity probe not fitted")
def test_vita_identity_probe_is_marked_and_applies_smoothly():
    ident = load_identity(IDENT)
    assert str(ident["version"]) == "identity-rbf-v1"
    assert str(ident["base_head"]) == "head_anime_vita"
    assert str(ident["head_hash"]) == (
        "a437f4e0aa2fd8fd6096b99bd248df327efa93f4201d742c7061596f8bedc628")
    assert aggregate_hash([VITA / n for n in PAYLOAD_FILES]) == str(ident["head_hash"])
    cp = ident["control_points"]
    disp = ident["displacements"]
    assert cp.shape == disp.shape == (24, 3)
    assert np.isfinite(cp).all() and np.isfinite(disp).all()
    assert np.abs(disp).max() > 1e-4

    mesh = np.load(VITA / "mesh.npz")
    v = mesh["verts"].astype(np.float64)
    vi = apply_identity(v, ident)
    assert vi.shape == v.shape and np.isfinite(vi).all()
    assert not np.allclose(v, vi)
    delta = apply_identity_delta(v, np.full_like(v, 0.001), ident)
    assert delta.shape == v.shape and np.isfinite(delta).all()

    metrics = json.loads(str(ident["metrics_json"]))
    assert metrics["status"] == "prototype_not_gate_passing"
    assert metrics["landmark_count"] == 24
    assert metrics["mean_landmark_rmse_px"] == pytest.approx(6.595, abs=0.02)
    assert metrics["mean_silhouette_iou"] == pytest.approx(0.8327, abs=0.002)
    assert any("H3 hairline" in x or "hair-occluded" in x for x in metrics["limits"])
    assert any("per-character H3 head mesh" in x for x in metrics["limits"])


H1 = DATA / "head_anime_mingyue_h1"


@pytest.mark.skipif(not (H1 / "meta.json").exists(), reason="H1 head prototype not built")
def test_h1_mingyue_head_is_marked_prototype_and_head_unchanged():
    meta = json.loads((H1 / "meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "prototype"
    assert meta["head_id"] == "head_anime_mingyue_h1"
    assert meta["base_head"] == "head_anime_vita"
    assert meta["head_hash"] == (
        "a437f4e0aa2fd8fd6096b99bd248df327efa93f4201d742c7061596f8bedc628")
    assert aggregate_hash([VITA / n for n in PAYLOAD_FILES]) == meta["head_hash"]
    mesh = np.load(H1 / "mesh.npz")
    v = mesh["verts"]
    assert mesh["faces"].shape[1] == 3
    assert mesh["uvs"].shape == (len(v), 2)
    assert len(mesh["part_id"]) == len(mesh["faces"])
    assert set(int(x) for x in mesh["part_id"].ravel()) >= {1, 2, 3}
    assert meta["num_verts"] == len(v) and meta["num_faces"] == len(mesh["faces"])
    assert v[:, 2].min() > 1.25 and v[:, 2].max() < 1.75
    assert meta["hash"] == "2d541a6016471569bc935a932e763a3a86192a99c041f7af26024a2fa058a845"
    assert meta["files"]["texture.png"] == "9cfe8497da1e9b2b193f0b9021bf11587dc1df4bdbedfc94ada7b0a1a7b66abf"
    from PIL import Image
    tex = Image.open(H1 / "texture.png")
    assert tex.size == (1024, 1024) and tex.mode == "RGBA"
    m = meta["metrics"]
    assert m["face_silhouette_iou_front"] == pytest.approx(0.9474, abs=0.002)
    assert m["skin_silhouette_iou_front"] == pytest.approx(0.6619, abs=0.003)
    assert m["landmark_rmse_px_24_nearest"] == pytest.approx(1.248, abs=0.01)
    assert any("visual hull" in x for x in meta["limitations"])
    assert meta["h2"]["feasible"] is False
    assert any("side/back" in x or "open" in x for x in meta["limitations"])


HITEM = DATA / "head_anime_mingyue_hitem3d"


@pytest.mark.skipif(not (HITEM / "meta.json").exists(), reason="HiTem3D asset not built")
def test_hitem3d_head_asset_provenance_uv_rig_7d():
    meta = json.loads((HITEM / "meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "prototype"
    assert meta["head_id"] == "head_anime_mingyue_hitem3d"
    assert meta["source_sha256"] == (
        "f86e4c523135c56dfc77b7db8c0325439f88adc692ad1e738d199196dd915921")
    assert meta["provenance"]["app_id"] == "2032307627018948609"
    assert meta["provenance"]["workflow_id"] == "2032024113782464513"
    assert meta["provenance"]["points_cost"] == pytest.approx(989.23)
    assert meta["source_counts"] == {"verts": 1032851, "faces": 1996708}
    assert 100_000 <= meta["num_faces"] <= 200_000
    assert meta["num_verts"] == 90354 and meta["num_faces"] == 159999
    assert meta["hash"] == "a796a0e13f7ea02bc500b10030a4baa930131ecd0c755e268e5ad4102cc4d58f"
    assert meta["textures"]["size"] == [4096, 4096]
    assert meta["uv"]["loops"] == 479997
    assert meta["uv"]["per_vertex_seam_safe"] is True
    assert meta["uv"]["seam_vertices_added"] == 9625
    assert meta["uv"]["range"][0] >= 0 and meta["uv"]["range"][1] <= 1
    assert set(meta["part_ids"]) >= {2, 6, 8, 12, 15, 23, 25}
    assert meta["visual"]["geometry"] == "pass_with_caveats"
    assert meta["eye_symmetry"]["status"] == "blocked"
    assert meta["h2"]["7d"].startswith("partial")

    mesh = np.load(HITEM / "mesh.npz")
    assert mesh["uvs"].shape == (len(mesh["verts"]), 2)
    assert set(str(b) for b in mesh["bone_names"]) == {
        "head", "neck01", "neck02", "neck03", "spine01"}
    w = mesh["weights"].astype(np.float32)
    assert np.allclose(w.sum(axis=1), 1.0, atol=2e-3)
    shapes = np.load(HITEM / "blendshapes.npz")
    assert set(str(n) for n in shapes["names"]) == {"blink_l", "blink_r", "jaw_open", "smile"}
    assert shapes["control7"].shape == (7, 90354, 3)
    assert aggregate_hash([VITA / n for n in PAYLOAD_FILES]) == (
        "a437f4e0aa2fd8fd6096b99bd248df327efa93f4201d742c7061596f8bedc628")
    from PIL import Image
    assert Image.open(HITEM / "texture_diffuse.png").size == (4096, 4096)
    assert Image.open(HITEM / "texture_pbr.png").size == (4096, 4096)
    for yaw in (0, 45, 90):
        assert (ROOT / "runs" / "base_family" / "head_anime_mingyue_hitem3d" /
                "npz_views" / f"npz_yaw_{yaw:03d}.png").exists()
