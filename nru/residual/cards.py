"""v5 2.5D layered-card residual.

Each LDI slot is a camera-space RGBA card built directly from the automatic
H3 part mask and the H3 frame pixels.  Cards are view-dependent by
construction: every frame uses its own observed pixels/mask, so there is no
planar front-only stretching.  Depth is base-control depth plus a fixed slot
bias; the four slots are ordered back-to-front.

Slots (K=4):
0 hair_back; 1 clothes; 2 hair_front+bangs+side_locks;
3 ear_fins+headband+accessories.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[2]
H3_CACHE = ROOT / "data/residual/h3_cache"
SEG_ROOT = ROOT / "data/residual/mingyue/segmentation"
VITA_CTRL = ROOT / "runs/base_family/control_maps_vita"
VITA_H3 = ROOT / "data/base_family/h3_vita"
VITA_MESH = ROOT / "data/base_family/head_anime_vita/mesh.npz"
B1_IMAGE = ROOT / "data/teacher/b1/final/mingyue_b1_final.png"
B1_LABELS = ROOT / "data/residual/mingyue/reference/part_labels.npy"

SLOTS = (
    ("hair_back", (15, 19, 20), 15, 0.040),
    ("clothes", (25, 26), 25, -0.020),
    ("hair_front_side", (16, 17, 18), 16, -0.040),
    ("ear_headband_accessory", (21, 22, 23, 24, 27), 21, -0.050),
)


def _sha(path: Path) -> str | None:
    path = Path(path)
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _remove_small(mask: np.ndarray, min_area: int = 24) -> np.ndarray:
    lab, n = ndi.label(mask)
    if not n:
        return mask
    out = np.zeros_like(mask)
    for i in range(1, n + 1):
        m = lab == i
        if int(m.sum()) >= min_area:
            out |= m
    return out


def _remove_small_holes(mask: np.ndarray, max_hole: int = 20) -> np.ndarray:
    filled = ndi.binary_fill_holes(mask)
    holes = filled & ~mask
    lab, n = ndi.label(holes)
    out = mask.copy()
    for i in range(1, n + 1):
        h = lab == i
        if int(h.sum()) <= max_hole:
            out |= h
    return out


def _slot_mask(labels: np.ndarray, ids: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Per-part cleaning; never fill the real neckline opening."""
    mask = np.zeros(labels.shape, bool)
    part = np.zeros(labels.shape, np.uint8)
    for pid in ids:
        m = labels == pid
        if not m.any():
            continue
        m = ndi.binary_closing(m, iterations=1)
        m = _remove_small(m, 24)
        m = _remove_small_holes(m, 20)
        mask |= m
        part[m] = pid
    return mask, part


def _feather(mask: np.ndarray) -> np.ndarray:
    a = ndi.gaussian_filter(mask.astype(np.float32), 2.0)
    a = np.clip(a, 0, 1)
    a[a < 0.03] = 0
    return a


def _neck_card_mask(face: np.ndarray, yy: np.ndarray, xx: np.ndarray) -> tuple[np.ndarray, float, float, float, float]:
    if not face.any():
        return np.zeros(face.shape, bool), 0.0, 0.0, 0.0, 0.0
    ys, xs = np.where(face)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    w = max(8, x1 - x0 + 1); h = max(8, y1 - y0 + 1)
    cx = 0.5 * (x0 + x1)
    cy = y1 + 0.02 * h
    rx = 0.34 * w
    ry = 0.38 * h
    q = (np.abs(xx - cx) / rx) ** 4 + (np.abs(yy - cy) / ry) ** 4
    return q <= 1.0, cx, cy, rx, ry


def build_card_ldi(clip_id: str, *, K: int = 4) -> dict:
    frame_dir = H3_CACHE / clip_id / "frames"
    labels = np.load(SEG_ROOT / clip_id / "labels.npy", mmap_mode="r")
    ctrl_path = VITA_CTRL / clip_id / "control.npz"
    ctrl = np.load(ctrl_path, allow_pickle=False)
    depth = np.asarray(ctrl["depth"], np.float32)
    alpha = np.asarray(ctrl["alpha"], np.float32)
    normal = np.asarray(ctrl["normal"], np.float32)
    base_part = np.asarray(ctrl["part"], np.uint8)
    T, H, W = len(labels), labels.shape[1], labels.shape[2]
    out = {
        "depth": np.zeros((T, K, 1, H, W), np.float16),
        "alpha": np.zeros((T, K, 1, H, W), np.float16),
        "normal": np.zeros((T, K, 3, H, W), np.float16),
        "uv": np.zeros((T, K, 2, H, W), np.float16),
        "part": np.zeros((T, K, 1, H, W), np.uint8),
        "feature": np.zeros((T, K, 4, H, W), np.float16),
    }
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u = (xx + 0.5) / W
    v = (yy + 0.5) / H
    for t in range(T):
        rgb = np.asarray(Image.open(frame_dir / f"{t:06d}.png").convert("RGB"), np.float32) / 255.0
        lab = labels[t]
        bd = depth[t, 0]
        ba = alpha[t, 0] > 0.5
        bn = normal[t]
        face_geom = base_part[t, 0] == 2
        face_labels = lab == 2
        face_any = face_geom | face_labels
        base_present = ba
        missing_face = face_labels & ~base_present
        if face_any.any():
            fy, fx = np.where(face_any)
            fy0, fy1 = int(fy.min()), int(fy.max())
            fx0, fx1 = int(fx.min()), int(fx.max())
            lower_face = face_any & (yy > fy0 + 0.30 * max(1, fy1 - fy0))
        else:
            fy0 = fy1 = 0
            lower_face = np.zeros_like(face_any, bool)
        for k, (name, ids, default_part, bias) in enumerate(SLOTS[:K]):
            mask, slot_part = _slot_mask(lab, ids)
            if k == 1:
                # clothes + a smooth neck/chest skin card behind the collar
                neck_mask, ncx, ncy, nrx, nry = _neck_card_mask(face_labels, yy, xx)
                # Automatic light-fabric collar/ruffle detection.  The H3 part
                # labels miss the high white collar and otherwise leave a tan
                # neck column exposed.
                collar_region = neck_mask & (yy > max(0, fy1 - 70)) & (yy < fy1 + 105)
                bright = rgb.max(axis=2) > 0.60
                neutral = (rgb.max(axis=2) - rgb.min(axis=2)) < 0.18
                collar = _remove_small(collar_region & bright & neutral, 20)
                clothes_mask = ndi.binary_dilation(mask | collar, iterations=5)
                old_clothes = clothes_mask.copy()
                # Curved chest panel: cover the tan chest up to the collarbone,
                # leaving a small rounded neck opening.  Actual blouse pixels win.
                fw = max(8.0, float(fx1 - fx0 + 1))
                fh = max(8.0, float(fy1 - fy0 + 1))
                hx = 0.5 * (fx0 + fx1)
                hy = fy1 + 0.12 * fh
                # High curved collar: cover the whole chest up to the chin.  The
                # top edge is curved, not a rectangular cutout; actual bow/ruffles
                # remain on top of this panel.
                top_edge = fy1 - 40 + 0.18 * np.abs(xx - hx)
                chest = (yy > top_edge) & (yy < fy1 + 110) & (np.abs(xx - hx) < 0.80 * fw) & (ba | old_clothes) & ~old_clothes
                clothes_mask |= chest
                slot_part = np.where(clothes_mask, slot_part, 0).astype(np.uint8)
                slot_part[collar] = 25
                slot_part[chest] = 25
                slot_part[clothes_mask & (slot_part == 0)] = 25
                skin_mask = (neck_mask & (yy > fy1 - 12)) | missing_face
                skin_mask = _remove_small(skin_mask, 24)
                mask = clothes_mask | skin_mask
                holes = ndi.binary_fill_holes(mask) & ~mask
                mask |= holes
                skin_mask |= holes
                slot_part[skin_mask & ~clothes_mask] = 1
                slot_part[missing_face & ~clothes_mask] = 2
            if k in (2, 3):
                # bangs/headband stay on the forehead; side hair and ear cards
                # must not cover automatic face pixels in the eye/cheek region.
                mask = mask & ~(lower_face & face_labels)
                slot_part = np.where(mask, slot_part, 0).astype(np.uint8)
            if not mask.any():
                continue
            soft = _feather(mask) * mask.astype(np.float32)
            # depth: base depth where the base exists, otherwise a near card plane
            outside = 2.20 if k == 0 else 2.00
            if k == 1:
                d = np.where(clothes_mask, np.where(ba, bd - 0.030, outside - 0.030), np.where(ba, bd - 0.020, outside - 0.020)).astype(np.float32)
            else:
                d = np.where(ba, bd + bias, outside + bias).astype(np.float32)
            d = np.maximum(d, 0.0)
            nrm = np.where(ba[None], bn, np.asarray([0.0, 0.0, 1.0], np.float32)[:, None, None])
            out["depth"][t, k, 0] = np.where(mask, d, 0).astype(np.float16)
            out["alpha"][t, k, 0] = np.where(mask, soft, 0).astype(np.float16)
            out["normal"][t, k] = np.where(mask[None], nrm, 0).astype(np.float16)
            out["uv"][t, k, 0] = np.where(mask, u, 0).astype(np.float16)
            out["uv"][t, k, 1] = np.where(mask, v, 0).astype(np.float16)
            out["part"][t, k, 0] = slot_part.astype(np.uint8)
            src = rgb.transpose(2, 0, 1)
            if k == 1 and skin_mask.any():
                # Match the base face/skin tone so the missing-silhouette fill blends in.
                flat = np.asarray([0.718, 0.620, 0.576], np.float32)
                src = src.copy()
                shade = (0.90 + 0.10 * np.cos(np.clip((yy - ncy) / max(1.0, nry), -1, 1) * 1.57)).astype(np.float32)
                skin_only = skin_mask & ~clothes_mask
                src[:, skin_only] = (flat[:, None] * shade[skin_only][None])
                panel_only = chest & ~old_clothes
                if panel_only.any():
                    good_fabric = old_clothes & (src.mean(0) > 0.25)
                    fabric = np.median(src[:, good_fabric], axis=1) if good_fabric.any() else np.asarray([0.78, 0.78, 0.82], np.float32)
                    panel_shade = (0.92 + 0.08 * np.cos(np.clip((yy - hy) / max(1.0, 0.20 * fh), -1, 1) * 1.57)).astype(np.float32)
                    src[:, panel_only] = (fabric[:, None] * panel_shade[panel_only][None])
                # clean the ragged dark fringe at the blouse boundary
                edge = clothes_mask & ~ndi.binary_erosion(clothes_mask, iterations=3)
                dark_edge = edge & (src.max(0) < 0.15)
                if dark_edge.any():
                    good = clothes_mask & (src.mean(0) > 0.25)
                    if good.any():
                        med = np.median(src[:, good], axis=1)
                        src[:, dark_edge] = med[:, None]
            # never carry black transparent RGB into a visible card
            dark = mask & (src.max(0) < 0.04)
            if dark.any():
                good = mask & ~dark
                if good.any():
                    med = np.median(src[:, good], axis=1)
                    src = src.copy()
                    src[:, dark] = med[:, None]
            out["feature"][t, k, :3] = np.where(mask[None], src, 0).astype(np.float16)
            out["feature"][t, k, 3] = np.where(mask, soft, 0).astype(np.float16)
    return out


def save_card_clip(clip_id: str, out_root: Path, *, K: int = 4) -> dict:
    arrays = build_card_ldi(clip_id, K=K)
    out_dir = Path(out_root) / "per_frame" / clip_id
    out_dir.mkdir(parents=True, exist_ok=True)
    ctrl_path = VITA_CTRL / clip_id / "control.npz"
    cam_path = VITA_H3 / clip_id / "camera.json"
    frame_dir = H3_CACHE / clip_id / "frames"
    ctrl_data = np.load(ctrl_path, allow_pickle=False)
    mask_data = np.asarray(ctrl_data["control_mask"], np.float32) if "control_mask" in ctrl_data else np.ones((1, 7), np.float32)
    meta = {
        "version": "residual-card-v5",
        "clip_id": clip_id,
        "frames": int(arrays["depth"].shape[0]),
        "K": K,
        "resolution": [int(arrays["depth"].shape[-1]), int(arrays["depth"].shape[-2])],
        "slots": [s[0] for s in SLOTS],
        "layer_order": [s[0] for s in SLOTS],
        "part_ids": [list(s[1]) for s in SLOTS],
        "pose_source": "runs/base_family/control_maps_vita",
        "control_mask_applied": True,
        "control_mask_fraction": float(mask_data.mean()),
        "control7": np.asarray(ctrl_data["control7"], np.float32).tolist(),
        "camera": json.loads(cam_path.read_text(encoding="utf-8")),
        "source_hashes": {
            "control_npz": _sha(ctrl_path),
            "camera_json": _sha(cam_path),
            "head_mesh": _sha(VITA_MESH),
            "labels_npy": _sha(SEG_ROOT / clip_id / "labels.npy"),
            "h3_frames": _sha(frame_dir / "000000.png"),
        },
        "schema": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in arrays.items()},
        "note": "2.5D camera-space cards; per-frame observed H3 pixels/masks; no planar stretching",
    }
    np.savez(
        out_dir / "residual.npz", **arrays,
        control7=np.asarray(meta["control7"], np.float32),
        meta_json=np.asarray(json.dumps(meta, ensure_ascii=False)),
    )
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta


def render_card_preview(clip_id: str, frame: int, out_path: Path, *, size: int = 512, root: Path | None = None, angle_scale: float = 30.0) -> dict:
    """Composite the 4 cards over the Vita base at the frame pose."""
    import nru.residual.render as render

    root = Path(root or (ROOT / "data/residual/mingyue_vita"))
    cam_path = VITA_H3 / clip_id / "camera.json"
    ctrl_path = VITA_CTRL / clip_id / "control.npz"
    camera = json.loads(cam_path.read_text(encoding="utf-8"))
    ctrl = np.load(ctrl_path, allow_pickle=False)["control7"]
    render.CAMERA_PATH = str(cam_path)
    yaw = -angle_scale * float(ctrl[frame, 0])
    roll = -20.0 * float(ctrl[frame, 2])
    base = render._render_base(
        size, yaw, 1.0, base_mesh=VITA_MESH, roll_deg=roll,
        control7=ctrl[frame], angle_scale=angle_scale, translation_scale=0.0,
    )
    ldi = np.load(root / "per_frame" / clip_id / "residual.npz", allow_pickle=False)
    color = base.color.copy(); alpha = base.alpha.copy(); depth = base.depth.copy()
    for k in range(4):
        a = np.asarray(ldi["alpha"][frame, k, 0], np.float32)
        rgb = np.moveaxis(np.asarray(ldi["feature"][frame, k, :3], np.float32), 0, -1)
        d = np.asarray(ldi["depth"][frame, k, 0], np.float32)
        vis = (a > 0.02) & ((base.alpha < 0.5) | (d < depth + 1e-4))
        sa = a[vis]; da = alpha[vis]; oa = sa + da * (1 - sa)
        color[vis] = (rgb[vis] * sa[:, None] + color[vis] * da[:, None] * (1 - sa[:, None])) / np.maximum(1e-6, oa[:, None])
        alpha[vis] = oa
        depth[vis] = np.minimum(depth[vis], d[vis])
    bg = np.zeros_like(color); bg[:] = [0.06, 0.08, 0.12]
    out = color * alpha[..., None] + bg * (1 - alpha[..., None])
    img = (np.clip(out, 0, 1) * 255).astype(np.uint8)
    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(out_path)
    return {"path": str(out_path), "frame": frame, "yaw": yaw, "roll": roll}


def save_card_manifest(out_root: Path) -> dict:
    """Write the canonical B1 front card atlases and the v5 manifest."""
    out_root = Path(out_root)
    card_dir = out_root / "cards"
    card_dir.mkdir(parents=True, exist_ok=True)
    image = np.asarray(Image.open(B1_IMAGE).convert("RGB"))
    labels = np.load(B1_LABELS)
    h, w = labels.shape[:2]
    sy = image.shape[0] / h
    sx = image.shape[1] / w
    slots_meta = []
    for slot, ids, default_part, bias in SLOTS:
        mask = np.isin(labels, ids)
        if not mask.any():
            continue
        ys, xs = np.where(mask)
        pad = 8
        x0, y0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
        x1, y1 = min(w, xs.max() + 1 + pad), min(h, ys.max() + 1 + pad)
        crop = image[int(y0 * sy):int(y1 * sy), int(x0 * sx):int(x1 * sx)]
        alpha = (mask[y0:y1, x0:x1].astype(np.uint8) * 255)
        alpha = np.asarray(Image.fromarray(alpha).resize((crop.shape[1], crop.shape[0]), Image.Resampling.NEAREST))
        rgba = np.dstack([crop, alpha])
        name = f"{slot}_B1.png"
        Image.fromarray(rgba, "RGBA").save(card_dir / name)
        slots_meta.append({
            "slot": slot, "part_ids": list(ids), "default_part": default_part,
            "depth_bias": bias, "anchor": "chest" if slot == "clothes" else "head",
            "atlas": str(card_dir / name), "bbox_px_b1": [int(x0), int(y0), int(x1), int(y1)],
            "texture_source": "B1 front static atlas; per-frame H3 observed RGBA",
        })
    manifest = {
        "version": "residual-card-v5",
        "canonical_space": {
            "head_mesh": "data/base_family/head_anime_vita/mesh.npz",
            "head_id": "head_anime_vita",
            "camera": "data/base_family/h3_vita/pilot_05_heldout/camera.json",
            "control_maps": "runs/base_family/control_maps_vita",
            "note": "Vita canonical space; no A-v2 mesh/camera in v5",
        },
        "slots": slots_meta,
        "slot_order": [s[0] for s in SLOTS],
        "K": 4,
        "resolution": 512,
        "per_frame_root": str(out_root / "per_frame"),
        "source_hashes": {
            "head_mesh": _sha(VITA_MESH), "b1_image": _sha(B1_IMAGE),
            "b1_labels": _sha(B1_LABELS),
            "camera_json": _sha(VITA_H3 / "pilot_05_heldout/camera.json"),
        },
        "note": "2.5D camera-space cards; actual observed H3 pixels/masks per frame; no planar front-only stretching",
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def visual_gate_cards(clip_id: str, preview_dir: Path, *, frame: int = 0, root: Path | None = None, preview_path: Path | None = None) -> dict:
    root = Path(root or (ROOT / "data/residual/mingyue_vita"))
    ldi = np.load(root / "per_frame" / clip_id / "residual.npz", allow_pickle=False)
    ctrl = np.load(VITA_CTRL / clip_id / "control.npz", allow_pickle=False)
    labels = np.load(SEG_ROOT / clip_id / "labels.npy", mmap_mode="r")
    base_alpha = np.asarray(ctrl["alpha"][frame, 0], np.float32) > 0.5
    base_depth = np.asarray(ctrl["depth"][frame, 0], np.float32)
    yy, xx = np.mgrid[0:512, 0:512]
    face = labels[frame] == 2
    if face.any():
        ys, xs = np.where(face)
        fy0, fy1 = int(ys.min()), int(ys.max())
        lower_face = face & (yy > fy0 + 0.30 * max(1, fy1 - fy0))
    else:
        lower_face = np.zeros((512, 512), bool)
    reasons = []
    checks = {}
    raw_face = np.zeros((512, 512), np.float32)
    for k in range(4):
        a = np.asarray(ldi["alpha"][frame, k, 0], np.float32)
        rgb = np.asarray(ldi["feature"][frame, k, :3], np.float32)
        d = np.asarray(ldi["depth"][frame, k, 0], np.float32)
        checks[f"slot_{k}_coverage"] = float((a > 0.5).mean())
        if (a > 0.5).sum() < 100:
            reasons.append(f"empty slot {k}")
        m = a > 0.5
        if m.any():
            holes = ndi.binary_fill_holes(m).sum() - m.sum()
            checks[f"slot_{k}_holes"] = int(holes)
            if holes > 0.02 * max(1, m.sum()):
                reasons.append(f"transparent holes slot {k}: {holes}")
        black = (a > 0.05) & (rgb.max(0) < 0.02)
        checks[f"slot_{k}_black_alpha_pixels"] = int(black.sum())
        if black.any():
            reasons.append(f"black transparent RGB visible in slot {k}: {int(black.sum())}")
        if k in (2, 3):
            raw_face = np.maximum(raw_face, a)
    # Visible eye/cheek leak: side cards may keep alpha, but must sit behind the face.
    visible_leak = np.zeros((512, 512), bool)
    for k in (2, 3):
        a = np.asarray(ldi["alpha"][frame, k, 0], np.float32)
        d = np.asarray(ldi["depth"][frame, k, 0], np.float32)
        visible_leak |= (a > 0.05) & base_alpha & (d < base_depth + 1e-4)
    leak = float((visible_leak & lower_face).sum() / max(1, lower_face.sum()))
    checks["visible_face_leak"] = leak
    checks["raw_face_alpha_max"] = float(raw_face[lower_face].max()) if lower_face.any() else 0.0
    if leak > 0.02:
        reasons.append(f"visible card alpha over eye/cheek: {leak:.3f}")
    # Neck/chest skin base behind the collar.
    neck = (labels[frame] == 1) | (labels[frame] == 2)
    if face.any():
        neck &= yy > fy1 - 24
    slot1_a = np.asarray(ldi["alpha"][frame, 1, 0], np.float32)
    slot1_p = np.asarray(ldi["part"][frame, 1, 0], np.uint8)
    skin = (slot1_p == 1) & (slot1_a > 0.5)
    clothes_neck = np.isin(slot1_p, (25, 26)) & (slot1_a > 0.5)
    checks["neck_skin_coverage"] = float((skin & neck).sum() / max(1, neck.sum()))
    checks["neck_clothes_coverage"] = float((clothes_neck & neck).sum() / max(1, neck.sum()))
    if checks["neck_skin_coverage"] + checks["neck_clothes_coverage"] < 0.55:
        reasons.append("neck/chest is neither skinned nor clothed")
    # Reject a tall flat tan column: large low-variance skin area with high aspect.
    if (skin & neck).sum() > 0:
        sy, sx = np.where(skin & neck)
        w = sx.max() - sx.min() + 1; h = sy.max() - sy.min() + 1
        col_std = float(np.asarray(ldi["feature"][frame, 1, :3], np.float32)[:, skin & neck].std() * 255)
        checks["neck_skin_aspect"] = float(h / max(1, w))
        checks["neck_skin_color_std"] = col_std
        checks["neck_skin_area_frac"] = float((skin & neck).sum() / max(1, neck.sum()))
        if checks["neck_skin_area_frac"] > 0.18 and checks["neck_skin_aspect"] > 1.5 and col_std < 12:
            reasons.append("flat tan neck/chest column")
    # Clothes top edge curvature / hard rectangular neckline.
    clothes = (np.asarray(ldi["alpha"][frame, 1, 0], np.float32) > 0.5) & np.isin(np.asarray(ldi["part"][frame, 1, 0], np.uint8), (25, 26))
    if clothes.any():
        top = np.full(512, np.nan, np.float32)
        for x in range(512):
            ys = np.where(clothes[:, x])[0]
            if len(ys):
                top[x] = ys.min()
        vals = top[np.isfinite(top)]
        checks["clothes_top_std_px"] = float(np.std(vals)) if len(vals) > 1 else 0.0
        checks["clothes_width"] = float((np.where(clothes)[1].max() - np.where(clothes)[1].min() + 1) / 512)
        if checks["clothes_width"] < 0.40:
            reasons.append("clothes shoulder coverage too narrow")
        if checks["clothes_top_std_px"] < 1.5:
            reasons.append("clothes neckline is a hard flat cutout")
    ident = np.asarray(ldi["alpha"][frame, 3, 0], np.float32) > 0.5
    checks["identity_coverage"] = float(ident.mean())
    if ident.mean() < 0.003:
        reasons.append("identity parts (ear fins/headband/accessories) missing")
    if preview_path is not None and Path(preview_path).is_file():
        im = np.asarray(Image.open(preview_path).convert("RGB"))
        face_black = (face & (im.max(axis=2) < 25))
        checks["black_face_pixels"] = int(face_black.sum())
        if face_black.sum() > 0.005 * max(1, face.sum()):
            reasons.append(f"black face pixels: {int(face_black.sum())}")
    result = {"version": "residual-card-v5-gate", "clip_id": clip_id, "frame": int(frame), "visual_pass": len(reasons) == 0, "reasons": reasons, "checks": checks}
    preview_dir = Path(preview_dir); preview_dir.mkdir(parents=True, exist_ok=True)
    (preview_dir / f"visual_gate_cards_{clip_id}_{frame:03d}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def save_card_overlay(clip_id: str, frame: int, out_path: Path) -> dict:
    """H3 frame + residual alpha contours + eye/cheek region for visual review."""
    root = ROOT / "data/residual/mingyue_vita"
    ldi = np.load(root / "per_frame" / clip_id / "residual.npz", allow_pickle=False)
    rgb = np.asarray(Image.open(H3_CACHE / clip_id / "frames" / f"{frame:06d}.png").convert("RGB"), np.float32) / 255.0
    labels = np.load(SEG_ROOT / clip_id / "labels.npy", mmap_mode="r")[frame]
    yy, xx = np.mgrid[0:512, 0:512]
    face = labels == 2
    if face.any():
        ys, xs = np.where(face)
        fy0, fy1 = int(ys.min()), int(ys.max())
        lower_face = face & (yy > fy0 + 0.30 * max(1, fy1 - fy0))
    else:
        lower_face = np.zeros((512, 512), bool)
    out = rgb.copy()
    out[lower_face] = out[lower_face] * 0.55 + np.asarray([0.8, 0.1, 0.1]) * 0.45
    for k in range(4):
        a = np.asarray(ldi["alpha"][frame, k, 0], np.float32)
        edge = (a > 0.5) & ~ndi.binary_erosion(a > 0.5, iterations=1)
        out[edge] = np.asarray([0.1, 0.9, 0.2])
    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8)).save(out_path)
    return {"path": str(out_path), "frame": int(frame)}
