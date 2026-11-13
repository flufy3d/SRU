"""Canonical Layered Depth Avatar (CLDA), v6 prototype.

Builds one canonical 4-layer asset in neutral Vita head/chest space from the
automatic H3 masks and observed H3 frames, then warps it with A's 7-D head
control at preview time.  No hand-placed cards.

Phase-1 depth policy: smooth per-layer prior from the Vita base depth plus
multi-view fusion.  The optional multi-view plane sweep is documented as a
limitation; this prototype uses the prior + weighted fusion (weighted mean
approximation to a per-pixel weighted median).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from .canonical import HEAD_PIVOT, load_camera

ROOT = Path(__file__).resolve().parents[2]
SEG_ROOT = ROOT / "data/residual/mingyue/segmentation"
H3_CACHE = ROOT / "data/residual/h3_cache"
VITA_CTRL = ROOT / "runs/base_family/control_maps_vita"
VITA_H3 = ROOT / "data/base_family/h3_vita"
VITA_MESH = ROOT / "data/base_family/head_anime_vita/mesh.npz"
OUT_ROOT = ROOT / "data/residual/mingyue_vita/canonical"
REF_CLIP = "pilot_05_heldout"
REF_FRAME = 0
SOURCE_CLIPS = ("pilot_05_heldout", "pilot_04_turn_pitch", "pilot_08_heldout_turn")

LAYERS = (
    ("hair_back", (15, 19, 20), 0.040),
    ("body_clothes", (1, 2, 25, 26), -0.020),
    ("hair_front", (16, 17, 18), -0.040),
    ("accessories", (21, 22, 23, 24, 27), -0.050),
)
HEAD_LAYERS = (0, 2, 3)


def _sha(path: Path) -> str | None:
    path = Path(path)
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rot(control7: np.ndarray, angle_scale: float = 30.0) -> tuple[np.ndarray, np.ndarray]:
    c = np.asarray(control7, np.float64).reshape(7)
    yaw = math.radians(-angle_scale * c[0])
    pitch = math.radians(-angle_scale * c[1])
    roll = math.radians(-20.0 * c[2])
    rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]], np.float64)
    rx = np.array([[1, 0, 0], [0, math.cos(pitch), -math.sin(pitch)], [0, math.sin(pitch), math.cos(pitch)]], np.float64)
    ry = np.array([[math.cos(roll), 0, math.sin(roll)], [0, 1, 0], [-math.sin(roll), 0, math.cos(roll)]], np.float64)
    return rz @ rx @ ry, c[3:6] * 0.10


def _unproject(depth: np.ndarray, camera: dict, R: np.ndarray, C: np.ndarray) -> np.ndarray:
    h, w = depth.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    z = depth.astype(np.float64)
    xc = (xx + 0.5 - camera["cx"]) / camera["fx"] * z
    yc = (camera["cy"] - (yy + 0.5)) / camera["fy"] * z
    cam = np.stack([xc, yc, z], -1)
    return (R.T @ cam.reshape(-1, 3).T).T.reshape(h, w, 3) + C


def _project(points: np.ndarray, camera: dict, R: np.ndarray, C: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vc = (R @ (points - C).T).T
    z = vc[:, 2]
    u = camera["fx"] * vc[:, 0] / np.maximum(1e-8, z) + camera["cx"]
    v = camera["cy"] - camera["fy"] * vc[:, 1] / np.maximum(1e-8, z)
    return u, v, z


def _clean(mask: np.ndarray) -> np.ndarray:
    m = ndi.binary_closing(mask, iterations=1)
    m = ndi.binary_fill_holes(m)
    lab, n = ndi.label(m)
    if n:
        sizes = ndi.sum(m, lab, range(1, n + 1))
        out = np.zeros_like(m)
        for i, s in enumerate(sizes, 1):
            if s >= 24:
                out |= lab == i
        m = out
    return m


def _soft(mask: np.ndarray) -> np.ndarray:
    a = ndi.gaussian_filter(mask.astype(np.float32), 1.2) * mask
    a[a < 0.04] = 0
    return np.clip(a, 0, 1)


def _clean_ids(labels: np.ndarray, ids: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    mask = np.zeros(labels.shape, bool)
    part = np.zeros(labels.shape, np.uint8)
    for pid in ids:
        m = labels == pid
        if not m.any():
            continue
        m = ndi.binary_closing(m, iterations=1)
        lab, n = ndi.label(m)
        if n:
            out = np.zeros_like(m)
            for i in range(1, n + 1):
                mm = lab == i
                if int(mm.sum()) >= 24:
                    out |= mm
            m = out
        mask |= m
        part[m] = pid
    return mask, part


def _body_mask(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    yy = np.mgrid[0:labels.shape[0], 0:labels.shape[1]][0]
    face = labels == 2
    fy1 = int(np.where(face)[0].max()) if face.any() else 0
    mask = np.zeros(labels.shape, bool)
    part = np.zeros(labels.shape, np.uint8)
    for pid in (1, 25, 26):
        m, p = _clean_ids(labels, (pid,))
        mask |= m; part[m] = p[m]
    m2 = (labels == 2) & (yy > fy1 - 28)
    m2, p2 = _clean_ids(np.where(m2, 2, 0), (2,))
    mask |= m2; part[m2] = p2[m2]
    return mask, part


def _load_clip(clip_id: str):
    ctrl = np.load(VITA_CTRL / clip_id / "control.npz", allow_pickle=False)
    camera, R, C = load_camera(VITA_H3 / clip_id / "camera.json")
    labels = np.load(SEG_ROOT / clip_id / "labels.npy", mmap_mode="r")
    return ctrl, camera, R, C, labels


def build_canonical(clips: tuple[str, ...] = SOURCE_CLIPS) -> dict:
    ref_ctrl, ref_cam, ref_R, ref_C, _ = _load_clip(REF_CLIP)
    c_ref = np.asarray(ref_ctrl["control7"][REF_FRAME], np.float32)
    R_ref, t_ref = _rot(c_ref)
    H = W = 512
    K = len(LAYERS)
    sum_rgb = np.zeros((K, H, W, 3), np.float32)
    sum_depth = np.zeros((K, H, W), np.float32)
    sum_normal = np.zeros((K, H, W, 3), np.float32)
    sum_w = np.zeros((K, H, W), np.float32)
    alpha_max = np.zeros((K, H, W), np.float32)
    counts = np.zeros((K, H, W), np.uint16)
    votes = np.zeros((K, H, W, 32), np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    view_weight = {REF_CLIP: 1.0, "pilot_04_turn_pitch": 0.85, "pilot_08_heldout_turn": 0.75}
    for clip in clips:
        ctrl, camera, R, C, labels = _load_clip(clip)
        depth_all = np.asarray(ctrl["depth"], np.float32)
        alpha_all = np.asarray(ctrl["alpha"], np.float32)
        normal_all = np.asarray(ctrl["normal"], np.float32)
        ctrl7 = np.asarray(ctrl["control7"], np.float32)
        T = min(len(labels), len(depth_all))
        for t in range(T):
            rgb = np.asarray(Image.open(H3_CACHE / clip / "frames" / f"{t:06d}.png").convert("RGB"), np.float32) / 255.0
            lab = np.asarray(labels[t])
            bd = depth_all[t, 0]
            ba = alpha_all[t, 0] > 0.5
            bn = normal_all[t, 0]
            R_t, t_t = _rot(ctrl7[t])
            for k, (name, ids, bias) in enumerate(LAYERS):
                if k == 1:
                    mask, slot_part = _body_mask(lab)
                else:
                    mask, slot_part = _clean_ids(lab, ids)
                if not mask.any():
                    continue
                soft = _soft(mask)
                d = np.where(ba, bd + bias, 2.10 + bias).astype(np.float32)
                nrm = np.where(ba[None], bn, np.array([0, 0, 1], np.float32)[:, None, None])
                world = _unproject(d, camera, R, C)
                if k in HEAD_LAYERS:
                    rest = (R_t.T @ (world - HEAD_PIVOT - t_t).reshape(-1, 3).T).T.reshape(H, W, 3) + HEAD_PIVOT
                    canon = (R_ref @ (rest - HEAD_PIVOT).reshape(-1, 3).T).T.reshape(H, W, 3) + HEAD_PIVOT + t_ref
                else:
                    canon = world + (t_ref - t_t)
                pts = canon[mask]
                u, v, z = _project(pts, ref_cam, ref_R, ref_C)
                ui = np.rint(u).astype(np.int64); vi = np.rint(v).astype(np.int64)
                ok = (z > 0) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
                if not ok.any():
                    continue
                src_rgb = rgb[mask][ok]
                src_d = d[mask][ok]
                src_n = nrm.transpose(1, 2, 0)[mask][ok]
                src_p = slot_part[mask][ok].astype(np.uint8)
                w = (soft[mask][ok] * view_weight.get(clip, 0.7)).astype(np.float32)
                yi, xi = vi[ok], ui[ok]
                for c in range(3):
                    np.add.at(sum_rgb[k, :, :, c], (yi, xi), src_rgb[:, c] * w)
                    np.add.at(sum_normal[k, :, :, c], (yi, xi), src_n[:, c] * w)
                np.add.at(sum_depth[k], (yi, xi), src_d * w)
                np.add.at(sum_w[k], (yi, xi), w)
                np.maximum.at(alpha_max[k], (yi, xi), soft[mask][ok] * view_weight.get(clip, 0.7))
                np.add.at(counts[k], (yi, xi), 1)
                flat = ((k * H + yi) * W + xi) * 32 + src_p
                np.add.at(votes.reshape(-1), flat, w)
    valid = sum_w > 1e-6
    rgba = np.zeros((K, H, W, 4), np.float32)
    depth = np.zeros((K, H, W), np.float32)
    normal = np.zeros((K, H, W, 3), np.float32)
    part = np.zeros((K, H, W), np.uint8)
    alpha = np.clip(alpha_max, 0, 1).astype(np.float32)
    conf = sum_w / np.maximum(1, counts)
    for k in range(K):
        m = valid[k]
        if not m.any():
     
            continue
        rgba[k, :, :, :3][m] = sum_rgb[k][m] / sum_w[k][m, None]
        depth[k][m] = sum_depth[k][m] / sum_w[k][m]
        normal[k][m] = sum_normal[k][m] / sum_w[k][m, None]
        n = np.linalg.norm(normal[k][m], axis=1, keepdims=True)
        normal[k][m] /= np.maximum(1e-8, n)
        part[k][m] = np.argmax(votes[k][m], axis=1).astype(np.uint8)
        rgba[k, :, :, 3] = alpha[k]
        holes = ndi.binary_fill_holes(alpha[k] > 0.02) & ~(alpha[k] > 0.02)
        if holes.any() and m.any():
            idx = ndi.distance_transform_edt(~m, return_distances=False, return_indices=True)
            for c in range(3):
                rgba[k, :, :, c][holes] = rgba[k, :, :, c][idx[0][holes], idx[1][holes]]
            depth[k][holes] = depth[k][idx[0][holes], idx[1][holes]]
            normal[k][holes] = normal[k][idx[0][holes], idx[1][holes]]
            part[k][holes] = part[k][idx[0][holes], idx[1][holes]]
            alpha[k][holes] = 1.0
            rgba[k, :, :, 3] = alpha[k]
    return {"rgba": rgba, "depth": depth, "normal": normal, "part": part, "alpha": alpha,
            "confidence": conf.astype(np.float16), "visibility": counts}


def save_canonical(asset: dict, out_root: Path = OUT_ROOT) -> dict:
    out_root = Path(out_root); out_root.mkdir(parents=True, exist_ok=True)
    np.savez(out_root / "canonical.npz", **asset)
    ref_cam_path = VITA_H3 / REF_CLIP / "camera.json"
    manifest = {
        "version": "clda-v6-phase1",
        "canonical_space": {
            "head_mesh": "data/base_family/head_anime_vita/mesh.npz",
            "head_id": "head_anime_vita",
            "camera": str(ref_cam_path.relative_to(ROOT)),
            "reference_clip": REF_CLIP, "reference_frame": REF_FRAME,
            "note": "neutral Vita head/chest pose; A h3_vita camera",
        },
        "layers": [{"index": i, "name": n, "part_ids": list(ids), "depth_bias": b} for i, (n, ids, b) in enumerate(LAYERS)],
        "layer_order": [n for n, _, _ in LAYERS],
        "K": 4, "resolution": [512, 512],
        "source_clips": list(SOURCE_CLIPS),
        "depth_ranges": {n: [float(asset["depth"][i][asset["alpha"][i] > 0.05].min()), float(asset["depth"][i][asset["alpha"][i] > 0.05].max())] for i, (n, _, _) in enumerate(LAYERS)},
        "part_ids_present": {n: sorted(set(asset["part"][i][asset["alpha"][i] > 0.05].astype(int).tolist())) for i, (n, _, _) in enumerate(LAYERS)},
        "source_hashes": {
            "head_mesh": _sha(VITA_MESH), "camera_json": _sha(ref_cam_path),
            "control_npz": _sha(VITA_CTRL / REF_CLIP / "control.npz"),
            "labels_npy": _sha(SEG_ROOT / REF_CLIP / "labels.npy"),
        },
        "limitations": [
            "phase-1 depth is base depth + smooth per-layer prior; no full multi-view plane sweep",
            "fusion is weighted mean/alpha-max approximation to a weighted median",
            "body/clothes use chest translation only (no chest rotation)",
        ],
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _warp_layer(asset: dict, k: int, target_c7: np.ndarray, target_cam: dict, target_R: np.ndarray, target_C: np.ndarray,
                ref_cam: dict, ref_R: np.ndarray, ref_C: np.ndarray, c_ref: np.ndarray) -> dict:
    H = W = 512
    alpha = np.asarray(asset["alpha"][k], np.float32)
    m = alpha > 0.02
    out = {"color": np.zeros((H, W, 3), np.float32), "alpha": np.zeros((H, W), np.float32),
           "depth": np.full((H, W), np.inf, np.float32), "part": np.zeros((H, W), np.uint8)}
    if not m.any():
        return out
    world = _unproject(np.asarray(asset["depth"][k], np.float32), ref_cam, ref_R, ref_C)
    R_t, t_t = _rot(target_c7)
    R_r, t_r = _rot(c_ref)
    if k in HEAD_LAYERS:
        rest = (R_r.T @ (world - HEAD_PIVOT - t_r).reshape(-1, 3).T).T.reshape(H, W, 3) + HEAD_PIVOT
        warped = (R_t @ (rest - HEAD_PIVOT).reshape(-1, 3).T).T.reshape(H, W, 3) + HEAD_PIVOT + t_t
    else:
        warped = world + (t_t - t_r)
    u, v, z = _project(warped[m], target_cam, target_R, target_C)
    ui = np.rint(u).astype(np.int64); vi = np.rint(v).astype(np.int64)
    ok = (z > 0) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    if not ok.any():
        return out
    rgba = np.asarray(asset["rgba"][k], np.float32)
    colors = rgba[m][:, :3]
    parts = np.asarray(asset["part"][k], np.uint8)[m]
    zz = z[ok]
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            yy = vi[ok] + dy; xx = ui[ok] + dx
            good = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
            y, x = yy[good], xx[good]
            zc = zz[good]
            sel = zc < out["depth"][y, x]
            out["depth"][y[sel], x[sel]] = zc[sel]
            out["alpha"][y[sel], x[sel]] = alpha[m][ok][good][sel]
            out["color"][y[sel], x[sel]] = colors[ok][good][sel]
            out["part"][y[sel], x[sel]] = parts[ok][good][sel]
    return out


def render_clda(asset: dict, clip_id: str, frame: int, *, size: int = 512, base_mesh: Path = VITA_MESH) -> tuple[np.ndarray, dict]:
    import nru.residual.render as render
    ctrl = np.load(VITA_CTRL / clip_id / "control.npz", allow_pickle=False)
    c7 = np.asarray(ctrl["control7"][frame], np.float32)
    cam_path = VITA_H3 / clip_id / "camera.json"
    camera, R, C = load_camera(cam_path)
    ref_cam, ref_R, ref_C = load_camera(VITA_H3 / REF_CLIP / "camera.json")
    ref_ctrl = np.load(VITA_CTRL / REF_CLIP / "control.npz", allow_pickle=False)
    c_ref = np.asarray(ref_ctrl["control7"][REF_FRAME], np.float32)
    render.CAMERA_PATH = str(cam_path)
    base = render._render_base(size, 0, 1.0, base_mesh=base_mesh, control7=c7, angle_scale=30.0, translation_scale=0.0)
    color = base.color.copy(); alpha = base.alpha.copy(); depth = base.depth.copy()
    layer_buffers = {}
    for k in range(4):
        buf = _warp_layer(asset, k, c7, camera, R, C, ref_cam, ref_R, ref_C, c_ref)
        layer_buffers[k] = buf
        a = buf["alpha"]
        vis = (a > 0.02) & ((base.alpha < 0.5) | (buf["depth"] < depth + 1e-4))
        sa = a[vis]; da = alpha[vis]; oa = sa + da * (1 - sa)
        color[vis] = (buf["color"][vis] * sa[:, None] + color[vis] * da[:, None] * (1 - sa[:, None])) / np.maximum(1e-6, oa[:, None])
        alpha[vis] = oa
        depth[vis] = np.minimum(depth[vis], buf["depth"][vis])
    bg = np.zeros_like(color); bg[:] = [0.06, 0.08, 0.12]
    out = color * alpha[..., None] + bg * (1 - alpha[..., None])
    return (np.clip(out, 0, 1) * 255).astype(np.uint8), {"base": base, "layers": layer_buffers, "color": color, "alpha": alpha, "depth": depth}


def save_preview(asset: dict, clip_id: str, frame: int, path: Path) -> dict:
    img, _ = render_clda(asset, clip_id, frame)
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(path)
    return {"path": str(path), "clip": clip_id, "frame": int(frame)}


def visual_gate_clda(asset: dict, clip_id: str, frame: int, preview_path: Path) -> dict:
    img, bufs = render_clda(asset, clip_id, frame)
    labels = np.load(SEG_ROOT / clip_id / "labels.npy", mmap_mode="r")[frame]
    ctrl = np.load(VITA_CTRL / clip_id / "control.npz", allow_pickle=False)
    base_a = np.asarray(ctrl["alpha"][frame, 0], np.float32) > 0.5
    base_d = np.asarray(ctrl["depth"][frame, 0], np.float32)
    yy, xx = np.mgrid[0:512, 0:512]
    face = labels == 2
    if face.any():
        fy = np.where(face)[0]
        fy0, fy1 = int(fy.min()), int(fy.max())
        lower = face & (yy > fy0 + 0.30 * max(1, fy1 - fy0))
    else:
        fy1 = 0; lower = np.zeros_like(face)
    reasons = []
    checks = {}
    checks["black_face_pixels"] = int((face & (img.max(2) < 25)).sum())
    if checks["black_face_pixels"] > 0.005 * max(1, face.sum()):
        reasons.append(f"black face pixels: {checks['black_face_pixels']}")
    leak = np.zeros((512, 512), bool)
    for k in (2, 3):
        a = bufs["layers"][k]["alpha"]; d = bufs["layers"][k]["depth"]
        leak |= (a > 0.05) & base_a & (d < base_d + 1e-4)
    checks["visible_face_leak"] = float((leak & lower).sum() / max(1, lower.sum()))
    if checks["visible_face_leak"] > 0.02:
        reasons.append(f"visible layer alpha over eye/cheek: {checks['visible_face_leak']:.3f}")
    b = bufs["layers"][1]
    neck = ((labels == 1) | (labels == 2)) & (yy > fy1 - 24)
    covered = (b["alpha"] > 0.5) & neck
    checks["neck_chest_coverage"] = float(covered.sum() / max(1, neck.sum()))
    if checks["neck_chest_coverage"] < 0.55:
        reasons.append("neck/chest is not continuously covered")
    m = b["alpha"] > 0.5
    holes = int(ndi.binary_fill_holes(m).sum() - m.sum()) if m.any() else 0
    checks["body_clothes_holes"] = holes
    if holes > 0.02 * max(1, m.sum()):
        reasons.append(f"transparent holes in body_clothes: {holes}")
    checks["identity_coverage"] = float((bufs["layers"][3]["alpha"] > 0.5).mean())
    if checks["identity_coverage"] < 0.003:
        reasons.append("identity parts missing")
    checks["clothes_width"] = float((np.where(m)[1].max() - np.where(m)[1].min() + 1) / 512) if m.any() else 0.0
    if checks["clothes_width"] < 0.40:
        reasons.append("clothes shoulder coverage too narrow")
    result = {"version": "clda-v6-gate", "clip_id": clip_id, "frame": int(frame), "visual_pass": len(reasons) == 0, "reasons": reasons, "checks": checks}
    Path(preview_path).parent.mkdir(parents=True, exist_ok=True)
    (Path(preview_path).parent / f"visual_gate_clda_{clip_id}_{frame:03d}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
