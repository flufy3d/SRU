"""Build, export and validate the NRU Base Family (head_real + head_anime).

Examples
--------
Full build (export both branches, render validation views, comparison, G1a):

    .venv/Scripts/python.exe scripts/build_base_family.py

Export only (no Blender render):

    .venv/Scripts/python.exe scripts/build_base_family.py --steps export

The head_real extraction and all Blender renders are invoked headless; the
head_anime export and metric code are pure Python.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BLENDER = Path("D:/Tools/blender-4.5.16-windows-x64/blender.exe")
GREY = ROOT / "assets" / "grey_model.blend"
BASE_DATA = ROOT / "data" / "base_family"
RUNS = ROOT / "runs" / "base_family"
VIEWS = RUNS / "head_anime" / "views"


def _blender(script: Path, *extra: str, blend: Path | None = GREY) -> None:
    cmd = [str(BLENDER), "-b"]
    if blend is not None:
        cmd.append(str(blend))
    cmd += ["-P", str(script)]
    if extra:
        cmd += ["--", *extra]
    print("RUN", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def export_all() -> None:
    from nru.base.export import export_anime, load_branch, validate_branch

    _blender(ROOT / "blender" / "base_family" / "export_head_real.py")
    rig = json.loads((BASE_DATA / "rig_mpfb.json").read_text(encoding="utf-8"))
    meta = export_anime(BASE_DATA / "head_anime", rig)
    print(f"head_anime hash={meta['hash']} verts={meta['num_verts']} faces={meta['num_faces']}")
    ok = True
    manifest = {"version": "base-family-v1", "branches": {}}
    for head in ("head_real", "head_anime", "head_anime_vita"):
        problems = validate_branch(BASE_DATA / head, expect_head_id=head)
        print(f"{head}: {'OK' if not problems else problems}")
        ok &= not problems
        meta = json.loads((BASE_DATA / head / "meta.json").read_text(encoding="utf-8"))
        manifest["branches"][head] = {
            "hash": meta["hash"],
            "num_verts": meta["num_verts"],
            "num_faces": meta["num_faces"],
            "blendshapes": meta["blendshapes"],
        }
    (BASE_DATA / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if not ok:
        raise SystemExit("base family validation failed")


def render_views() -> None:
    _blender(ROOT / "blender" / "base_family" / "preview_head.py",
             "--out", str(VIEWS.relative_to(ROOT)), "--resolution", "512",
             "--samples", "24")


def _load_rgb(path: Path, size=(512, 512)):
    from PIL import Image, ImageDraw
    img = Image.open(path).convert("RGB")
    if img.size != size:
        img = img.resize(size, Image.LANCZOS)
    return img


def make_comparison() -> Path:
    from PIL import Image, ImageDraw, ImageFont
    h3 = RUNS / "h3_frames"
    pairs = [
        ("H3 pilot_05 f000 (neutral)", h3 / "pilot_05_heldout_f000.png", "base 0 deg", VIEWS / "neutral_000.png"),
        ("H3 pilot_05 f033 (smile)", h3 / "pilot_05_heldout_f033.png", "base 30 deg", VIEWS / "neutral_030.png"),
        ("H3 pilot_04 f025 (3/4)", h3 / "pilot_04_turn_pitch_f025.png", "base 60 deg", VIEWS / "neutral_060.png"),
        ("H3 pilot_04 f049 (profile-ish)", h3 / "pilot_04_turn_pitch_f049.png", "base 90 deg", VIEWS / "neutral_090.png"),
    ]
    cols, rows = 4, 2
    cell = 384
    sheet = Image.new("RGB", (cols * cell, rows * (cell + 30) + 30), (24, 24, 28))
    draw = ImageDraw.Draw(sheet)
    draw.text((10, 8), "NRU Base Family G1a: H3 reference (top) vs shared head_anime base (bottom)",
              fill=(235, 235, 235))
    for i, (h3_label, h3_path, base_label, base_path) in enumerate(pairs):
        x = i * cell
        if h3_path.exists():
            sheet.paste(_load_rgb(h3_path, (cell, cell)), (x, 30))
        draw.text((x + 8, 30 + cell + 4), h3_label, fill=(220, 220, 220))
        if base_path.exists():
            sheet.paste(_load_rgb(base_path, (cell, cell)), (x, 30 + cell + 30))
        draw.text((x + 8, 30 + 2 * cell + 34), base_label, fill=(220, 220, 220))
    out = RUNS / "comparison" / "h3_vs_head_anime.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def make_expression_sheet() -> Path:
    from PIL import Image, ImageDraw
    names = [("neutral", "neutral_000.png"), ("blink_l", "expr_blink_l.png"),
             ("blink_r", "expr_blink_r.png"), ("jaw_open", "expr_jaw_open.png"),
             ("smile", "expr_smile.png")]
    cell = 320
    sheet = Image.new("RGB", (len(names) * cell, cell + 28), (24, 24, 28))
    draw = ImageDraw.Draw(sheet)
    for i, (label, name) in enumerate(names):
        path = VIEWS / name
        if path.exists():
            sheet.paste(_load_rgb(path, (cell, cell)), (i * cell, 28))
        draw.text((i * cell + 8, 6), label, fill=(235, 235, 235))
    out = RUNS / "comparison" / "head_anime_expressions.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def _mesh_metrics() -> dict:
    from nru.base.anime_head import (EYE_OPEN_A, EYE_OPEN_B_DOWN, EYE_OPEN_B_UP,
                                     MOUTH_Z, blink_open_ratio, build_anime_head,
                                     compute_blendshapes)
    from nru.base.h3_proxy import LANDMARK_MAP, load_labels

    mesh = build_anime_head()
    deltas = compute_blendshapes(mesh)
    v = mesh.verts
    width = float(v[:, 0].max() - v[:, 0].min())
    height = float(v[:, 2].max() - v[:, 2].min())
    eye_w = 2.0 * EYE_OPEN_A
    eye_h = EYE_OPEN_B_UP + EYE_OPEN_B_DOWN
    eye_ratio = eye_w / width

    def front_y(z0, z1, xmax=0.004):
        m = (np.abs(v[:, 0]) < xmax) & (v[:, 2] >= z0) & (v[:, 2] < z1)
        return float(v[m, 1].min()) if m.any() else float("nan")
    nose_y = front_y(1.496, 1.520)
    brow_y = front_y(1.575, 1.605)
    mouth_y = front_y(1.466, 1.474)
    chin_y = front_y(1.442, 1.452, xmax=0.012)
    nose_protrusion_m = brow_y - nose_y

    # Blink independence and travel.
    lid_l = mesh.groups["lid_upper_L"]
    lid_r = mesh.groups["lid_upper_R"]
    blink_l = deltas["blink_l"]
    blink_r = deltas["blink_r"]
    blink_l_left = float(np.linalg.norm(blink_l[lid_l], axis=1).max())
    blink_l_right = float(np.linalg.norm(blink_l[lid_r], axis=1).max())
    blink_r_left = float(np.linalg.norm(blink_r[lid_l], axis=1).max())
    blink_r_right = float(np.linalg.norm(blink_r[lid_r], axis=1).max())
    # Central free-edge travel (corners naturally move less).
    from nru.base.anime_head import EYE_CENTER_X
    free = lid_l[mesh.group_t["lid_upper_L"] < 0.01]
    central = free[np.abs(v[free, 0] - EYE_CENTER_X) < 0.5 * EYE_OPEN_A]
    blink_dz = float(blink_l[central, 2].mean())

    # Jaw and smile direction (head-shell vertices only).
    shell = mesh.groups["head_shell"]
    sv = v[shell]
    lower = (sv[:, 2] < MOUTH_Z - 0.002) & (sv[:, 2] > MOUTH_Z - 0.020) & (np.abs(sv[:, 0]) < 0.02) & (sv[:, 1] < -0.06)
    upper = (sv[:, 2] > MOUTH_Z + 0.002) & (sv[:, 2] < MOUTH_Z + 0.010) & (np.abs(sv[:, 0]) < 0.02)
    jaw = deltas["jaw_open"][shell]
    jaw_lower_dz = float(jaw[lower, 2].mean())
    jaw_upper_dz = float(jaw[upper, 2].mean())
    corners = (np.abs(sv[:, 0]) > 0.020) & (np.abs(sv[:, 0]) < 0.030) & (np.abs(sv[:, 2] - MOUTH_Z) < 0.006)
    smile = deltas["smile"][shell]
    smile_corner_dz = float(smile[corners, 2].mean())
    smile_corner_dx = float((smile[corners, 0] * np.sign(sv[corners, 0])).mean())

    # Triangle validity across all shapes (tearing/collapse check).
    faces = mesh.faces
    def min_area(verts):
        a = verts[faces[:, 0]]
        b = verts[faces[:, 1]]
        c = verts[faces[:, 2]]
        return float(np.linalg.norm(np.cross(b - a, c - a), axis=1).min() * 0.5)
    min_areas = {"rest": min_area(v)}
    for name, delta in deltas.items():
        min_areas[name] = min_area(v + delta)
    finite = all(np.isfinite(d).all() for d in deltas.values())

    # H3 scale ratios at the neutral frame (normalized image coords).
    h3 = {}
    try:
        labels = load_labels(BASE_DATA / "h3" / "pilot_07_neutral" / "labels.npz")
        lm = labels["landmarks"][0, :, :2]
        def d(a, b):
            return float(np.linalg.norm(lm[LANDMARK_MAP[a]] - lm[LANDMARK_MAP[b]]))
        face_w = d("face_l", "face_r")
        h3 = {
            "face_width": face_w,
            "eye_width": 0.5 * (d("eye_l_outer", "eye_l_inner") + d("eye_r_outer", "eye_r_inner")),
            "mouth_width": d("mouth_l", "mouth_r"),
        }
        h3["eye_ratio"] = h3["eye_width"] / face_w
        h3["mouth_ratio"] = h3["mouth_width"] / face_w
    except Exception as exc:  # pragma: no cover - labels optional
        h3 = {"error": str(exc)}
    mouth_ratio = 0.050 / width
    out = {
        "head_width_m": width,
        "head_height_m": height,
        "eye_opening_m": [eye_w, eye_h],
        "eye_width_over_head_width": eye_ratio,
        "mouth_width_over_head_width": mouth_ratio,
        "nose_protrusion_mm": nose_protrusion_m * 1000.0,
        "profile_y_mm": {"nose": nose_y * 1000, "brow": brow_y * 1000,
                         "mouth": mouth_y * 1000, "chin": chin_y * 1000},
        "blink": {"left_lid_max_m": blink_l_left, "left_cross_m": blink_l_right,
                  "right_lid_max_m": blink_r_right, "right_cross_m": blink_r_left,
                  "free_edge_dz_m": blink_dz,
                  "independent": bool(blink_l_left > 0.01 and blink_l_right < 1e-4
                                      and blink_r_right > 0.01 and blink_r_left < 1e-4)},
        "jaw": {"lower_dz_m": jaw_lower_dz, "upper_dz_m": jaw_upper_dz,
                "correct": bool(jaw_lower_dz < -0.003 and abs(jaw_upper_dz) < 0.003)},
        "smile": {"corner_dz_m": smile_corner_dz, "corner_dx_m": smile_corner_dx,
                  "correct": bool(smile_corner_dz > 0.003)},
        "min_triangle_area_m2": min_areas,
        "finite_deltas": bool(finite),
        "h3": h3,
        "deltas": {k: float(np.abs(v).max()) for k, v in deltas.items()},
    }
    h3_eye = h3.get("eye_ratio")
    h3_mouth = h3.get("mouth_ratio")
    out["gate"] = {
        "side_profile_no_human_nose": bool(nose_protrusion_m * 1000 < 15.0),
        "eye_scale_within_10pct": bool(h3_eye and abs(eye_ratio / h3_eye - 1.0) <= 0.10),
        "mouth_scale_within_10pct": bool(h3_mouth and abs(mouth_ratio / h3_mouth - 1.0) <= 0.10),
        "no_eyelid_tearing": bool(min(min_areas.values()) > 1e-12
                                  and abs(blink_dz) > 0.8 * eye_h),
        "seven_d_correct": bool(out["blink"]["independent"] and out["jaw"]["correct"]
                                and out["smile"]["correct"]),
    }
    return out


def _label_metrics() -> dict:
    out = {}
    for clip_dir in sorted((BASE_DATA / "h3").glob("pilot_*")):
        meta_path = clip_dir / "meta.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        labels_path = clip_dir / "labels.npz"
        with np.load(labels_path) as d:
            mask = d["control_mask"]
            control = d["control7"]
        out[clip_dir.name] = {
            "frames": int(meta["num_frames"]),
            "detected": int(meta["detected_frames"]),
            "valid_frames": int(mask[:, 0].sum()),
            "control_coverage": float(mask[:, 0].mean()),
            "camera_fit_rmse_px": float(meta["fit"]["rmse_px"]),
            "pose_rmse_px_mean": float(meta["pose_rmse_px_mean"]),
            "pose_rmse_px_p95": float(meta["pose_rmse_px_p95"]),
            "ranges": {
                name: [float(control[:, i].min()), float(control[:, i].max())]
                for i, name in enumerate(meta["control7_names"])
            },
        }
    total = sum(v["frames"] for v in out.values())
    valid = sum(v["valid_frames"] for v in out.values())
    out["_summary"] = {
        "num_clips": len(out),
        "total_frames": total,
        "valid_frames": valid,
        "control_coverage": valid / max(total, 1),
        "mean_camera_fit_rmse_px": float(np.mean([v["camera_fit_rmse_px"] for v in out.values()])),
        "max_camera_fit_rmse_px": float(np.max([v["camera_fit_rmse_px"] for v in out.values()])),
    }
    return out


def metrics() -> dict:
    mesh = _mesh_metrics()
    labels = _label_metrics()
    g1a = {
        "geometry": mesh,
        "h3_labels": labels,
    }
    gate = mesh["gate"]
    gate["neutral_landmark_rmse"] = bool(labels["_summary"]["max_camera_fit_rmse_px"] <= 5.0)
    gate["heuristic_passed"] = bool(all(v for k, v in gate.items() if isinstance(v, bool)))
    review_path = RUNS / "visual_review.json"
    review = json.loads(review_path.read_text(encoding="utf-8")) if review_path.exists() else {}
    gate["visual_passed"] = bool(review.get("visual_passed", False))
    gate["overall_passed"] = bool(gate["heuristic_passed"] and gate["visual_passed"])
    gate["visual_review"] = review.get("sheet", "")
    gate.pop("passed", None)
    g1a["gate"] = gate
    out = RUNS / "g1a_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(g1a, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(gate, indent=2))
    return g1a


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default="export,render,compare,metrics",
                    help="comma list: export,render,compare,metrics")
    args = ap.parse_args()
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    if "export" in steps:
        export_all()
    if "render" in steps:
        render_views()
    if "compare" in steps:
        print("comparison", make_comparison())
        print("expressions", make_expression_sheet())
    if "metrics" in steps:
        m = metrics()
        print("G1a heuristic:", m["gate"]["heuristic_passed"], "visual:", m["gate"]["visual_passed"])


if __name__ == "__main__":
    main()
