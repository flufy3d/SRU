"""CLDA Phase-1 landmark-aligned canonical layers.

The 3-D pose inverse in ``clda.py`` is kept as a diagnostic; this module uses
A's per-frame 26 face/neck landmarks to align every H3 observation into the
neutral frame-0 canonical image.  Depth is still a canonical metre field per
layer (base depth + smooth per-part prior).  Runtime warps the canonical layers
with the inverse landmark transform; no hand-placed cards.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from .clda import LAYERS, REF_CLIP, REF_FRAME, SOURCE_CLIPS, _body_mask, _clean_ids, _sha, _soft, VITA_CTRL, VITA_H3, SEG_ROOT, H3_CACHE, VITA_MESH, OUT_ROOT
from .canonical import load_camera

ROOT = Path(__file__).resolve().parents[2]


def _affine_from_landmarks(src_lm: np.ndarray, dst_lm: np.ndarray) -> np.ndarray:
    src = np.asarray(src_lm[:, :2], np.float64) * 512.0
    dst = np.asarray(dst_lm[:, :2], np.float64) * 512.0
    A = np.hstack([src, np.ones((len(src), 1))])
    sol, *_ = np.linalg.lstsq(A, dst, rcond=None)
    return sol.T.astype(np.float64)  # 2x3 input->output


def _warp(img: np.ndarray, M: np.ndarray, order: int, cval=0.0) -> np.ndarray:
    A = np.vstack([M, [0, 0, 1]])
    inv = np.linalg.inv(A)
    mat = inv[:2, :2]
    off = inv[:2, 2]
    if img.ndim == 2:
        return ndi.affine_transform(img, mat, offset=off, output_shape=(512, 512), order=order, mode="constant", cval=cval)
    out = [ndi.affine_transform(img[..., c], mat, offset=off, output_shape=(512, 512), order=order, mode="constant", cval=cval) for c in range(img.shape[2])]
    return np.stack(out, -1)


def build(out_root: Path = OUT_ROOT) -> dict:
    ref = np.load(VITA_CTRL / REF_CLIP / "control.npz", allow_pickle=False)
    ref_lm = np.asarray(ref["landmark"][REF_FRAME], np.float64)
    K = 4; H = W = 512
    sum_rgb = np.zeros((K, H, W, 3), np.float32)
    sum_d = np.zeros((K, H, W), np.float32)
    sum_n = np.zeros((K, H, W, 3), np.float32)
    sum_w = np.zeros((K, H, W), np.float32)
    amax = np.zeros((K, H, W), np.float32)
    counts = np.zeros((K, H, W), np.uint16)
    votes = np.zeros((K, H, W, 32), np.float32)
    view_w = {REF_CLIP: 1.0, "pilot_04_turn_pitch": 0.9, "pilot_08_heldout_turn": 0.8}
    for clip in SOURCE_CLIPS:
        ctrl = np.load(VITA_CTRL / clip / "control.npz", allow_pickle=False)
        labels = np.load(SEG_ROOT / clip / "labels.npy", mmap_mode="r")
        depth_all = np.asarray(ctrl["depth"], np.float32)
        alpha_all = np.asarray(ctrl["alpha"], np.float32)
        normal_all = np.asarray(ctrl["normal"], np.float32)
        lms = np.asarray(ctrl["landmark"], np.float64)
        T = min(len(labels), len(lms), len(depth_all))
        for t in range(T):
            M = _affine_from_landmarks(lms[t], ref_lm)
            rgb = _warp(np.asarray(Image.open(H3_CACHE / clip / "frames" / f"{t:06d}.png").convert("RGB"), np.float32) / 255.0, M, 1)
            lab = _warp(np.asarray(labels[t], np.float32), M, 0).astype(np.uint8)
            bd = _warp(depth_all[t, 0], M, 0)
            ba = _warp((alpha_all[t, 0] > 0.5).astype(np.float32), M, 0) > 0.5
            bn = _warp(normal_all[t, 0], M, 0)
            for k, (name, ids, bias) in enumerate(LAYERS):
                if k == 1:
                    mask, part = _body_mask(lab)
                else:
                    mask, part = _clean_ids(lab, ids)
                if not mask.any():
                    continue
                soft = _soft(mask)
                if k == 2:
                    # bangs in front, side locks behind the face/cheek
                    dbias = np.where(np.isin(part, (17, 18)), 0.025, bias)
                else:
                    dbias = np.full((H, W), bias, np.float32)
                d = np.where(ba, bd + dbias, 2.10 + dbias).astype(np.float32)
                nrm = np.where(ba[None], bn, np.array([0, 0, 1], np.float32)[:, None, None])
                w = soft * view_w.get(clip, 0.7)
                for c in range(3):
                    np.add.at(sum_rgb[k, :, :, c], (np.mgrid[0:H, 0:W][0], np.mgrid[0:H, 0:W][1]), rgb[..., c] * w)
                    np.add.at(sum_n[k, :, :, c], (np.mgrid[0:H, 0:W][0], np.mgrid[0:H, 0:W][1]), nrm[c] * w)
                yy, xx = np.mgrid[0:H, 0:W]
                np.add.at(sum_d[k], (yy, xx), d * w)
                np.add.at(sum_w[k], (yy, xx), w)
                np.maximum.at(amax[k], (yy, xx), w)
                np.add.at(counts[k], (yy, xx), 1)
                flat = ((k * H + yy) * W + xx) * 32 + part
                np.add.at(votes.reshape(-1), flat, w)
    valid = sum_w > 1e-6
    rgba = np.zeros((K, H, W, 4), np.float32)
    depth = np.zeros((K, H, W), np.float32)
    normal = np.zeros((K, H, W, 3), np.float32)
    part = np.zeros((K, H, W), np.uint8)
    alpha = np.clip(amax, 0, 1).astype(np.float32)
    conf = (sum_w / np.maximum(1, counts)).astype(np.float16)
    for k in range(K):
        m = valid[k]
        if not m.any():
            continue
        rgba[k, :, :, :3][m] = sum_rgb[k][m] / sum_w[k][m, None]
        depth[k][m] = sum_d[k][m] / sum_w[k][m]
        normal[k][m] = sum_n[k][m] / sum_w[k][m, None]
        n = np.linalg.norm(normal[k][m], axis=1, keepdims=True); normal[k][m] /= np.maximum(1e-8, n)
        part[k][m] = np.argmax(votes[k][m], axis=1).astype(np.uint8)
        rgba[k, :, :, 3] = alpha[k]
        holes = ndi.binary_fill_holes(alpha[k] > 0.02) & ~(alpha[k] > 0.02)
        if holes.any() and m.any():
            idx = ndi.distance_transform_edt(~m, return_distances=False, return_indices=True)
            for c in range(3): rgba[k, :, :, c][holes] = rgba[k, :, :, c][idx[0][holes], idx[1][holes]]
            depth[k][holes] = depth[k][idx[0][holes], idx[1][holes]]
            normal[k][holes] = normal[k][idx[0][holes], idx[1][holes]]
            part[k][holes] = part[k][idx[0][holes], idx[1][holes]]
            alpha[k][holes] = 1.0; rgba[k, :, :, 3] = alpha[k]
    asset = {"rgba": rgba, "depth": depth, "normal": normal, "part": part, "alpha": alpha, "confidence": conf, "visibility": counts}
    out_root = Path(out_root); out_root.mkdir(parents=True, exist_ok=True)
    np.savez(out_root / "canonical_landmark.npz", **asset)
    manifest = {
        "version": "clda-v6-phase1-landmark",
        "canonical_space": {"head_mesh": "data/base_family/head_anime_vita/mesh.npz", "head_id": "head_anime_vita", "camera": "data/base_family/h3_vita/pilot_05_heldout/camera.json", "reference_clip": REF_CLIP, "reference_frame": REF_FRAME, "alignment": "26 A control landmarks; affine to frame-0 canonical image"},
        "layers": [{"index": i, "name": n, "part_ids": list(ids), "depth_bias": b} for i, (n, ids, b) in enumerate(LAYERS)],
        "K": 4, "resolution": [512, 512], "source_clips": list(SOURCE_CLIPS),
        "depth_ranges": {n: [float(depth[i][alpha[i] > 0.05].min()), float(depth[i][alpha[i] > 0.05].max())] for i, (n, _, _) in enumerate(LAYERS)},
        "part_ids_present": {n: sorted(set(part[i][alpha[i] > 0.05].astype(int).tolist())) for i, (n, _, _) in enumerate(LAYERS)},
        "source_hashes": {"head_mesh": _sha(VITA_MESH), "camera_json": _sha(VITA_H3 / REF_CLIP / "camera.json"), "control_npz": _sha(VITA_CTRL / REF_CLIP / "control.npz"), "labels_npy": _sha(SEG_ROOT / REF_CLIP / "labels.npy")},
        "limitations": ["landmark affine canonicalization (not full 3-D pose inverse)", "depth is base depth + smooth per-part prior; no plane sweep", "fusion is weighted mean/alpha-max approximation to weighted median"],
    }
    (out_root / "manifest_landmark.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return asset


def render(asset: dict, clip_id: str, frame: int, *, size: int = 512) -> tuple[np.ndarray, dict]:
    import nru.residual.render as render_mod
    ref = np.load(VITA_CTRL / REF_CLIP / "control.npz", allow_pickle=False)
    ref_lm = np.asarray(ref["landmark"][REF_FRAME], np.float64)
    ctrl = np.load(VITA_CTRL / clip_id / "control.npz", allow_pickle=False)
    tgt_lm = np.asarray(ctrl["landmark"][frame], np.float64)
    M = _affine_from_landmarks(ref_lm, tgt_lm)
    cam_path = VITA_H3 / clip_id / "camera.json"
    render_mod.CAMERA_PATH = str(cam_path)
    c7 = np.asarray(ctrl["control7"][frame], np.float32)
    base = render_mod._render_base(size, 0, 1.0, base_mesh=VITA_MESH, control7=c7, angle_scale=30.0, translation_scale=0.0)
    color = base.color.copy(); alpha = base.alpha.copy(); depth = base.depth.copy()
    bufs = {}
    for k in range(4):
        a = _warp(np.asarray(asset["alpha"][k], np.float32), M, 0)
        d = _warp(np.asarray(asset["depth"][k], np.float32), M, 0)
        if k in (2, 3):
            tgt_labels = np.load(SEG_ROOT / clip_id / "labels.npy", mmap_mode="r")[frame]
            face = tgt_labels == 2
            names = list(ctrl["landmark_names"])
            eye_ids = [names.index(n) for n in ("eye_l_top", "eye_l_bottom", "eye_r_top", "eye_r_bottom") if n in names]
            eye_y = float(np.mean(ctrl["landmark"][frame, eye_ids, 1]) * 512) if eye_ids else 250.0
            lower_face = face & (np.mgrid[0:512, 0:512][0] > eye_y - 4)
            a = np.where(lower_face, 0.0, a).astype(np.float32)
            d = np.where(lower_face, np.inf, d).astype(np.float32)
        p = _warp(np.asarray(asset["part"][k], np.float32), M, 0).astype(np.uint8)
        col = _warp(np.asarray(asset["rgba"][k, :, :, :3], np.float32), M, 1)
        a = np.clip(a, 0, 1)
        bufs[k] = {"alpha": a, "depth": np.where(a > 0.02, d, np.inf), "part": p, "color": col}
        vis = (a > 0.02) & ((base.alpha < 0.5) | (d < depth + 1e-4))
        sa = a[vis]; da = alpha[vis]; oa = sa + da * (1 - sa)
        color[vis] = (col[vis] * sa[:, None] + color[vis] * da[:, None] * (1 - sa[:, None])) / np.maximum(1e-6, oa[:, None])
        alpha[vis] = oa; depth[vis] = np.minimum(depth[vis], d[vis])
    bg = np.zeros_like(color); bg[:] = [0.06, 0.08, 0.12]
    out = color * alpha[..., None] + bg * (1 - alpha[..., None])
    return (np.clip(out, 0, 1) * 255).astype(np.uint8), {"base": base, "layers": bufs}


def gate(asset: dict, clip_id: str, frame: int, preview_path: Path) -> dict:
    img, bufs = render(asset, clip_id, frame)
    labels = np.load(SEG_ROOT / clip_id / "labels.npy", mmap_mode="r")[frame]
    yy, xx = np.mgrid[0:512, 0:512]
    face = labels == 2
    fy = np.where(face)[0] if face.any() else np.array([0]); fy0, fy1 = int(fy.min()), int(fy.max())
    lower = face & (yy > fy0 + 0.30 * max(1, fy1 - fy0))
    reasons = []; checks = {}
    checks["black_face_pixels"] = int((face & (img.max(2) < 25)).sum())
    residual_black = np.zeros((512, 512), bool)
    for k in range(4):
        a = bufs["layers"][k]["alpha"]; c = bufs["layers"][k]["color"]
        residual_black |= (a > 0.05) & (c.max(2) < 0.02)
    checks["residual_black_face_pixels"] = int((face & residual_black).sum())
    checks["base_black_face_pixels"] = int((face & (img.max(2) < 25) & ~residual_black).sum())
    if checks["residual_black_face_pixels"] > 0.005 * max(1, face.sum()):
        reasons.append(f"residual black face pixels: {checks['residual_black_face_pixels']}")
    elif checks["base_black_face_pixels"] > 0.005 * max(1, face.sum()):
        reasons.append(f"Vita base black brow/mouth material: {checks['base_black_face_pixels']}")
    b = bufs["layers"][1]
    neck = ((labels == 1) | (labels == 2)) & (yy > fy1 - 24)
    checks["neck_chest_coverage"] = float(((b["alpha"] > 0.5) & neck).sum() / max(1, neck.sum()))
    if checks["neck_chest_coverage"] < 0.55: reasons.append("neck/chest not covered")
    m = b["alpha"] > 0.5; holes = int(ndi.binary_fill_holes(m).sum() - m.sum()) if m.any() else 0
    checks["body_clothes_holes"] = holes
    if holes > 0.02 * max(1, m.sum()): reasons.append("transparent holes")
    checks["identity_coverage"] = float((bufs["layers"][3]["alpha"] > 0.5).mean())
    if checks["identity_coverage"] < 0.003: reasons.append("identity parts missing")
    checks["clothes_width"] = float((np.where(m)[1].max() - np.where(m)[1].min() + 1) / 512) if m.any() else 0.0
    if checks["clothes_width"] < 0.40: reasons.append("clothes shoulders too narrow")
    ctrl = np.load(VITA_CTRL / clip_id / "control.npz", allow_pickle=False)
    base_a = np.asarray(ctrl["alpha"][frame, 0], np.float32) > 0.5
    base_d = np.asarray(ctrl["depth"][frame, 0], np.float32)
    leak = np.zeros((512, 512), bool)
    for k in (2, 3):
        a = bufs["layers"][k]["alpha"]; d = bufs["layers"][k]["depth"]
        leak |= (a > 0.05) & base_a & (d < base_d + 1e-4)
    checks["visible_face_leak"] = float((leak & lower).sum() / max(1, lower.sum()))
    if checks["visible_face_leak"] > 0.02: reasons.append("visible face leak")
    result = {"version": "clda-v6-landmark-gate", "clip_id": clip_id, "frame": int(frame), "visual_pass": len(reasons) == 0, "reasons": reasons, "checks": checks}
    Path(preview_path).parent.mkdir(parents=True, exist_ok=True)
    (Path(preview_path).parent / f"visual_gate_clda_landmark_{clip_id}_{frame:03d}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
