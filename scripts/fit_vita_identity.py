"""Fit the prototype Mingyue identity deformation to the shared Vita head.

Inputs are H3 neutral MediaPipe-478 labels, h3_vita cameras and H3 part masks.
The fit is a face-shell Gaussian-RBF displacement field anchored at 24 visible
face landmarks; cranium/back/neck are preserved.  It writes a coefficient asset
(not a new head branch):

  data/base_family/head_anime_vita/identity/mingyue.npz
  data/base_family/head_anime_vita/identity/mingyue.json

Run in the normal venv:
  PYTHONPATH=. .venv/Scripts/python.exe scripts/fit_vita_identity.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nru.base.export import PAYLOAD_FILES, aggregate_hash  # noqa: E402
from nru.base.h3_proxy import project_points  # noqa: E402
from nru.base.identity import save_identity  # noqa: E402

HEAD = ROOT / "data" / "base_family" / "head_anime_vita"
HEAD_HASH = "a437f4e0aa2fd8fd6096b99bd248df327efa93f4201d742c7061596f8bedc628"
H3 = ROOT / "data" / "base_family" / "h3_vita"
B8 = ROOT / "data" / "b8" / "mingyue" / "clips"
CLIPS = ("pilot_07_neutral", "pilot_05_heldout", "pilot_04_turn_pitch")
SIGMA = 0.035

# Vita26 semantic points on the face.  neck_l/r are intentionally omitted:
# MediaPipe-478 has no neck points, and the H3 neck is occluded by clothes.
TARGETS = {
    "eye_l_outer": (0.065, 1.528), "eye_l_inner": (0.018, 1.528),
    "eye_l_top": (0.041, 1.545), "eye_l_bottom": (0.041, 1.512),
    "eye_r_outer": (-0.065, 1.528), "eye_r_inner": (-0.018, 1.528),
    "eye_r_top": (-0.041, 1.545), "eye_r_bottom": (-0.041, 1.512),
    "brow_l_inner": (0.018, 1.560), "brow_l_mid": (0.040, 1.565), "brow_l_outer": (0.062, 1.560),
    "brow_r_inner": (-0.018, 1.560), "brow_r_mid": (-0.040, 1.565), "brow_r_outer": (-0.062, 1.560),
    "nose_tip": (0.0, 1.480), "nose_bridge": (0.0, 1.530),
    "mouth_l": (0.026, 1.477), "mouth_r": (-0.026, 1.477),
    "mouth_top": (0.0, 1.486), "mouth_bottom": (0.0, 1.466),
    "chin": (0.0, 1.444), "forehead": (0.0, 1.600),
    "face_l": (0.094, 1.528), "face_r": (-0.094, 1.528),
}
NAMES = list(TARGETS)
H3MAP = {
    "eye_l_outer": 263, "eye_l_inner": 362, "eye_l_top": 386, "eye_l_bottom": 374,
    "eye_r_outer": 33, "eye_r_inner": 133, "eye_r_top": 159, "eye_r_bottom": 145,
    "brow_l_inner": 336, "brow_l_mid": 334, "brow_l_outer": 293,
    "brow_r_inner": 107, "brow_r_mid": 105, "brow_r_outer": 70,
    "nose_tip": 1, "nose_bridge": 168,
    "mouth_l": 291, "mouth_r": 61, "mouth_top": 13, "mouth_bottom": 14,
    "chin": 152, "forehead": 10, "face_l": 454, "face_r": 234,
}


def landmark_indices(verts: np.ndarray) -> np.ndarray:
    out = []
    for _name, (x, z) in TARGETS.items():
        d2 = (verts[:, 0] - x) ** 2 + (verts[:, 2] - z) ** 2
        if z > 1.45:
            d2 = d2 + np.where(verts[:, 1] < 0.02, 0.0, 0.001)
        out.append(int(np.argmin(d2)))
    return np.asarray(out, dtype=np.int64)


def vertex_parts(verts: np.ndarray, faces: np.ndarray, part_id: np.ndarray) -> np.ndarray:
    votes: dict[int, dict[int, int]] = {}
    for tri, pid in zip(faces, part_id):
        for vi in tri:
            votes.setdefault(int(vi), {})
            votes[int(vi)][int(pid)] = votes[int(vi)].get(int(pid), 0) + 1
    out = np.zeros(len(verts), dtype=np.uint8)
    for vi, v in votes.items():
        out[vi] = max(v.items(), key=lambda kv: kv[1])[0]
    return out


def smoothstep(x, a, b):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def ratios(pts: np.ndarray) -> np.ndarray:
    q = {n: pts[i] for i, n in enumerate(NAMES)}
    face_w = np.linalg.norm(q["face_l"] - q["face_r"])
    face_h = abs(q["chin"][1] - q["forehead"][1])
    eye_w = 0.5 * (np.linalg.norm(q["eye_l_outer"] - q["eye_l_inner"])
                   + np.linalg.norm(q["eye_r_outer"] - q["eye_r_inner"]))
    eye_open = 0.5 * (np.linalg.norm(q["eye_l_top"] - q["eye_l_bottom"])
                      + np.linalg.norm(q["eye_r_top"] - q["eye_r_bottom"]))
    mouth_w = np.linalg.norm(q["mouth_l"] - q["mouth_r"])
    return np.array([eye_w / face_w, eye_open / face_w, face_w / face_h,
                     mouth_w / face_w,
                     abs(q["mouth_bottom"][1] - q["chin"][1]) / face_h])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path,
                    default=HEAD / "identity" / "mingyue.npz")
    ap.add_argument("--sigma", type=float, default=SIGMA)
    ap.add_argument("--max-nfev", type=int, default=300)
    args = ap.parse_args()

    head_hash = aggregate_hash([HEAD / n for n in PAYLOAD_FILES])
    if head_hash != HEAD_HASH:
        raise RuntimeError(f"head hash changed before identity fit: {head_hash}")
    mesh = np.load(HEAD / "mesh.npz")
    V0 = mesh["verts"].astype(np.float64)
    F = mesh["faces"]
    P = mesh["part_id"]
    LM = landmark_indices(V0)
    VP = vertex_parts(V0, F, P)
    face_shell = np.isin(VP, [2, 4, 5, 6, 7, 8, 9, 10, 11, 12]).astype(np.float64)

    target_pts: dict[str, np.ndarray] = {}
    cameras: dict[str, dict] = {}
    mask_info: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, int, list[int]]] = {}
    for clip in CLIPS:
        d = np.load(H3 / clip / "labels.npz")
        lm = d["landmarks"].astype(np.float64)
        c = d["control7"]
        valid = d["control_mask"][:, 0] > 0
        score = np.abs(c[:, :3]).sum(1) + np.abs(c[:, 3:]).sum(1)
        neutral = np.flatnonzero(valid & (score < 0.05))[:5]
        if len(neutral) == 0:
            neutral = np.flatnonzero(valid)[:3]
        target_pts[clip] = lm[neutral][:, [H3MAP[n] for n in NAMES], :2].mean(0)
        cameras[clip] = json.loads((H3 / clip / "camera.json").read_text(encoding="utf-8"))
        f = int(neutral[0])
        pm = np.load(B8 / clip / "part_masks.npy", mmap_mode="r")
        parts = {i: (np.asarray(pm[f, i]) > 0) for i in range(32)}
        face = parts[2]
        hair = (parts[15] | parts[16] | parts[17] | parts[18]
                | parts[21] | parts[22] | parts[23] | parts[24])
        mask_info[clip] = (cameras[clip], face, hair, f, neutral.tolist())

    d2 = ((V0[:, None, :] - V0[LM][None, :, :]) ** 2).sum(axis=2)
    Wr = np.exp(-d2 / (2.0 * args.sigma ** 2))
    Wr /= np.maximum(Wr.sum(axis=1, keepdims=True), 1e-12)
    Wr *= face_shell[:, None]

    def deform(c):
        D = np.zeros((len(LM), 3), dtype=np.float64)
        D[:, 0] = c[:len(LM)]
        D[:, 2] = c[len(LM):]
        return V0 + Wr @ D

    def residual(c):
        V = deform(c)
        r = []
        for clip in CLIPS:
            pred = project_points(V[LM], cameras[clip]) / 512.0
            r.append(((pred - target_pts[clip]) * 512.0).ravel())
        r.append(np.asarray(c) * 30.0)
        return np.concatenate(r)

    c0 = np.zeros(2 * len(LM))
    res = least_squares(residual, c0, bounds=(-0.06, 0.06),
                        max_nfev=args.max_nfev, x_scale="jac")

    def raster(V, cam):
        im = Image.new("L", (512, 512), 0)
        draw = ImageDraw.Draw(im)
        for tri in F[P == 2]:
            draw.polygon([tuple(p) for p in project_points(V[tri], cam)], fill=1)
        return np.asarray(im) > 0

    V = deform(res.x)
    tr = np.mean([ratios(target_pts[c]) for c in CLIPS], axis=0)
    metrics = {
        "status": "prototype_not_gate_passing",
        "landmark_names": NAMES,
        "landmark_count": len(NAMES),
        "sigma_m": float(args.sigma),
        "targets": "H3 neutral MediaPipe-478 mapped to 24 visible face landmarks; "
                   "neck_l/r excluded because MediaPipe-478 has no neck points",
        "baseline": {}, "per_clip": {}, "feature_ratios": {},
        "limits": [
            "Vita face shell has no H3 hairline/scalp/ear silhouette; only visible face is fittable",
            "H3 visible-face mask is hair-occluded, so a 0.95 IoU against it is not a clean head-shape target",
            "eye opening and chin ratios remain outside 10% with a smooth face-shell warp",
            "Vita topology cannot represent the H3 hairline/ear silhouette; a per-character H3 head mesh is the better fallback",
        ],
    }
    for clip in CLIPS:
        cam = cameras[clip]
        pred0 = project_points(V0[LM], cam) / 512.0
        err0 = np.linalg.norm(pred0 - target_pts[clip], axis=1) * 512.0
        metrics["baseline"][clip] = {"landmark_rmse_px": float(np.sqrt(np.mean(err0 ** 2))),
                                     "max_px": float(err0.max())}
    for clip in CLIPS:
        cam, target, hair, f, neutral = mask_info[clip]
        pred = project_points(V[LM], cam) / 512.0
        err = np.linalg.norm(pred - target_pts[clip], axis=1) * 512.0
        pm = raster(V, cam) & ~hair
        iou = float((target & pm).sum() / max((target | pm).sum(), 1))
        metrics["per_clip"][clip] = {
            "landmark_rmse_px": float(np.sqrt(np.mean(err ** 2))),
            "max_px": float(err.max()),
            "silhouette_iou": iou,
            "neutral_frames": neutral,
        }
    pr = np.mean([ratios(project_points(V[LM], cameras[c]) / 512.0) for c in CLIPS], axis=0)
    metrics["feature_ratios"] = {
        "target": tr.tolist(), "fit": pr.tolist(),
        "relative_pct": ((pr / tr - 1) * 100).tolist(),
        "names": ["eye_width/face_width", "eye_open/face_width",
                  "face_width/face_height", "mouth_width/face_width",
                  "chin_from_mouth/face_height"],
    }
    metrics["mean_landmark_rmse_px"] = float(np.sqrt(np.mean(
        [v["landmark_rmse_px"] ** 2 for v in metrics["per_clip"].values()])))
    metrics["mean_silhouette_iou"] = float(np.mean(
        [v["silhouette_iou"] for v in metrics["per_clip"].values()]))

    D = np.zeros((len(LM), 3), dtype=np.float32)
    D[:, 0] = res.x[:len(LM)]
    D[:, 2] = res.x[len(LM):]
    out = args.out if args.out.is_absolute() else ROOT / args.out
    payload = save_identity(
        out, control_points=V0[LM], displacements=D, sigma_m=args.sigma,
        head_hash=head_hash, landmark_names=NAMES, landmark_indices=LM,
        source_frames={c: {"neutral_frames": mask_info[c][4],
                           "target_mask_frame": mask_info[c][3]} for c in CLIPS},
        metrics=metrics,
        notes="Prototype face-shell RBF identity fit. Cranium/back/neck are preserved; "
              "this does not meet the 5 px / 0.95 gate. A per-character H3 head mesh is "
              "the recommended fallback for B's residual alignment.",
    )
    json_path = out.with_suffix(".json")
    json_path.write_text(json.dumps({
        "version": "identity-rbf-v1", "path": out.relative_to(ROOT).as_posix(),
        "head_hash": payload["head_hash"], "metrics": metrics,
    }, indent=2) + "\n", encoding="utf-8")
    if aggregate_hash([HEAD / n for n in PAYLOAD_FILES]) != HEAD_HASH:
        raise RuntimeError("head hash changed during identity fit")
    print(f"wrote {out}")
    print(f"mean landmark RMSE {metrics['mean_landmark_rmse_px']:.3f} px; "
          f"mean silhouette IoU {metrics['mean_silhouette_iou']:.4f}")


if __name__ == "__main__":
    main()
