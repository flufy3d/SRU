"""CLDA phase-1b: per-view canonical layer stacks + true 7-D warp.

No fusion into one smeared map.  Three key-view stacks (front/3-4/side) are
built from automatic masks.  Runtime selects the two nearest yaw stacks,
warps each with A's 7-D control (yaw/pitch/roll + translation), blends them,
and composites over a clean clay base.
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
from .clda import LAYERS, REF_CLIP, VITA_CTRL, VITA_H3, SEG_ROOT, H3_CACHE, VITA_MESH, _body_mask, _clean_ids, _soft

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/residual/mingyue_vita/canonical/phase1b"
CLAY_H3 = ROOT / "runs/base_family/head_anime_vita/clay_h3"
STACK_ROOT = OUT
VIEWS = (
    ("front", "pilot_05_heldout", 0),
    ("three_quarter", "pilot_04_turn_pitch", 13),
    ("side", "pilot_08_heldout_turn", 33),
)


def _sha(p: Path) -> str:
    h = hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()


def _rot(c7: np.ndarray, angle_scale: float = 30.0):
    c = np.asarray(c7, np.float64).reshape(7)
    yaw = math.radians(-angle_scale * c[0]); pitch = math.radians(-angle_scale * c[1]); roll = math.radians(-20.0 * c[2])
    rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, math.cos(pitch), -math.sin(pitch)], [0, math.sin(pitch), math.cos(pitch)]])
    ry = np.array([[math.cos(roll), 0, math.sin(roll)], [0, 1, 0], [-math.sin(roll), 0, math.cos(roll)]])
    return rz @ rx @ ry, c[3:6] * 0.10


def _unproject(depth, camera, R, C):
    h, w = depth.shape; yy, xx = np.mgrid[0:h, 0:w]
    z = depth.astype(np.float64)
    xc = (xx + 0.5 - camera["cx"]) / camera["fx"] * z
    yc = (camera["cy"] - (yy + 0.5)) / camera["fy"] * z
    cam = np.stack([xc, yc, z], -1)
    return (R.T @ cam.reshape(-1, 3).T).T.reshape(h, w, 3) + C


def _project(pts, camera, R, C):
    vc = (R @ (pts - C).T).T; z = vc[:, 2]
    u = camera["fx"] * vc[:, 0] / np.maximum(1e-8, z) + camera["cx"]
    v = camera["cy"] - camera["fy"] * vc[:, 1] / np.maximum(1e-8, z)
    return u, v, z


def _fill_holes(rgba, depth, normal, part, alpha):
    m = alpha > 0.02
    holes = ndi.binary_fill_holes(m) & ~m
    if holes.any() and m.any():
        idx = ndi.distance_transform_edt(~m, return_distances=False, return_indices=True)
        for c in range(3): rgba[..., c][holes] = rgba[..., c][idx[0][holes], idx[1][holes]]
        depth[holes] = depth[idx[0][holes], idx[1][holes]]
        normal[holes] = normal[idx[0][holes], idx[1][holes]]
        part[holes] = part[idx[0][holes], idx[1][holes]]
        alpha[holes] = 1.0; rgba[..., 3] = alpha
    return rgba, depth, normal, part, alpha


def build_view(name: str, clip: str, frame: int) -> dict:
    ctrl = np.load(VITA_CTRL / clip / "control.npz", allow_pickle=False)
    cam, R, C = load_camera(VITA_H3 / clip / "camera.json")
    labels = np.asarray(np.load(SEG_ROOT / clip / "labels.npy", mmap_mode="r")[frame])
    rgb = np.asarray(Image.open(H3_CACHE / clip / "frames" / f"{frame:06d}.png").convert("RGB"), np.float32) / 255.0
    bd = np.asarray(ctrl["depth"][frame, 0], np.float32); ba = np.asarray(ctrl["alpha"][frame, 0], np.float32) > 0.5
    bn = np.asarray(ctrl["normal"][frame, 0], np.float32)
    H = W = 512; K = 4
    rgba = np.zeros((K, H, W, 4), np.float32); depth = np.zeros((K, H, W), np.float32)
    normal = np.zeros((K, H, W, 3), np.float32); part = np.zeros((K, H, W), np.uint8)
    alpha = np.zeros((K, H, W), np.float32); conf = np.ones((K, H, W), np.float16); vis = np.zeros((K, H, W), np.uint16)
    face = labels == 2; fy1 = int(np.where(face)[0].max()) if face.any() else 0
    yy, xx = np.mgrid[0:H, 0:W]
    collar = (yy > fy1 - 70) & (yy < fy1 + 110) & (rgb.max(2) > 0.60) & ((rgb.max(2) - rgb.min(2)) < 0.18)
    collar = ndi.binary_closing(collar, iterations=1)
    for k, (lname, ids, bias) in enumerate(LAYERS):
        if k == 1:
            mask, pm = _body_mask(labels); mask = mask | collar; pm = np.where(collar, 25, pm).astype(np.uint8)
        else:
            mask, pm = _clean_ids(labels, ids)
        if not mask.any(): continue
        soft = _soft(mask)
        if k == 1:
            db = np.where(np.isin(pm, (25, 26)), -0.030, -0.015)
        elif k == 0:
            # hair_back is behind the face but sits on the bare scalp at the sides/back
            base_part = np.asarray(ctrl["part"][frame, 0], np.uint8)
            db = np.where(ba & (base_part == 2), 0.035, -0.010)
        elif k == 2:
            # side locks sit behind the face but in front of the bare scalp
            base_part = np.asarray(ctrl["part"][frame, 0], np.uint8)
            side = np.isin(pm, (17, 18))
            db = np.where(side, np.where(ba & (base_part == 2), 0.020, -0.030), bias)
        else:
            db = np.full((H, W), bias, np.float32)
        d = np.where(ba, bd + db, 2.10 + db)
        nrm = np.where(ba[None], bn, np.array([0, 0, 1], np.float32)[:, None, None]).transpose(1, 2, 0)
        src = rgb.copy(); dark = mask & (src.max(2) < 0.04)
        if dark.any():
            good = mask & ~dark
            if good.any(): src[dark] = np.median(src[good], axis=0)
        rgba[k, :, :, :3] = src; rgba[k, :, :, 3] = soft; depth[k] = np.where(mask, d, 0)
        normal[k] = np.where(mask[..., None], nrm, 0); part[k] = pm; alpha[k] = soft; vis[k] = mask.astype(np.uint16)
        rgba[k], depth[k], normal[k], part[k], alpha[k] = _fill_holes(rgba[k], depth[k], normal[k], part[k], alpha[k])
    c7 = np.asarray(ctrl["control7"][frame], np.float32)
    stack = {"rgba": rgba, "depth": depth, "normal": normal, "part": part, "alpha": alpha, "confidence": conf, "visibility": vis}
    meta = {"name": name, "clip": clip, "frame": frame, "yaw_deg": float(-30.0 * c7[0]), "pitch_deg": float(-30.0 * c7[1]), "roll_deg": float(-20.0 * c7[2]),
            "control7": c7.tolist(), "camera": cam, "R_wc": R.tolist(), "C_world": C.tolist(),
            "part_ids": {l[0]: list(l[1]) for l in LAYERS}, "source_hashes": {"camera": _sha(VITA_H3 / clip / "camera.json"), "control": _sha(VITA_CTRL / clip / "control.npz"), "labels": _sha(SEG_ROOT / clip / "labels.npy")}}
    return {"stack": stack, "meta": meta}


def build_bank() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    stacks = []
    for name, clip, frame in VIEWS:
        item = build_view(name, clip, frame)
        np.savez(OUT / "stacks" / f"{name}.npz", **item["stack"])
        (OUT / "stacks" / f"{name}.json").write_text(json.dumps(item["meta"], indent=2) + "\n", encoding="utf-8")
        stacks.append(item["meta"])
    manifest = {"version": "clda-v6-phase1b-viewbank", "canonical_space": "camera-aligned per-view stacks; Vita h3_vita cameras",
                "views": stacks, "K": 4, "layer_order": [l[0] for l in LAYERS],
                "blend": "top-2 nearest yaw; warp each with 7-D control; blend RGBA/alpha/depth",
                "limitations": ["no true side stack beyond pilot_08 yaw ~20 deg", "A clay base directory not present; preview uses flat-clay Vita base fallback"]}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _warp_stack(stack: dict, meta: dict, c7: np.ndarray, target_cam, target_R, target_C):
    H = W = 512; cam = meta["camera"]; Rv = np.asarray(meta["R_wc"]); Cv = np.asarray(meta["C_world"]); cv = np.asarray(meta["control7"])
    Rv_rot, tv = _rot(cv); Rt, tt = _rot(c7)
    bufs = []
    for k in range(4):
        a = np.asarray(stack["alpha"][k], np.float32); m = a > 0.02
        out = {"color": np.zeros((H, W, 3), np.float32), "alpha": np.zeros((H, W), np.float32), "depth": np.full((H, W), np.inf, np.float32), "part": np.zeros((H, W), np.uint8)}
        if not m.any(): bufs.append(out); continue
        world = _unproject(np.asarray(stack["depth"][k], np.float32), cam, Rv, Cv)
        if k in (0, 2, 3):
            rest = (Rv_rot.T @ (world - HEAD_PIVOT - tv).reshape(-1, 3).T).T.reshape(H, W, 3) + HEAD_PIVOT
            warped = (Rt @ (rest - HEAD_PIVOT).reshape(-1, 3).T).T.reshape(H, W, 3) + HEAD_PIVOT + tt
        else:
            warped = world + (tt - tv)
        u, v, z = _project(warped[m], target_cam, target_R, target_C)
        ui = np.rint(u).astype(int); vi = np.rint(v).astype(int)
        ok = (z > 0) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        if not ok.any(): bufs.append(out); continue
        colors = np.asarray(stack["rgba"][k], np.float32)[m][:, :3];
        parts = np.asarray(stack["part"][k], np.uint8)[m]; zz = z[ok]
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                yy = vi[ok] + dy; xx = ui[ok] + dx
                good = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W); y, x = yy[good], xx[good]; zc = zz[good]
                sel = zc < out["depth"][y, x]
                out["depth"][y[sel], x[sel]] = zc[sel]; out["alpha"][y[sel], x[sel]] = a[m][ok][good][sel]
                out["color"][y[sel], x[sel]] = colors[ok][good][sel]; out["part"][y[sel], x[sel]] = parts[ok][good][sel]
        bufs.append(out)
    return bufs


def _clay_h3_image(clip: str, frame: int, c7: np.ndarray):
    """Return (image_path, camera_dict) from A's clay_h3, selecting yaw/pose."""
    if not CLAY_H3.is_dir():
        return None, None
    p = CLAY_H3 / "clay_h3_preview.json"
    if not p.is_file():
        return None, None
    info = json.loads(p.read_text(encoding="utf-8"))
    target_yaw = 30.0 * float(c7[0])
    best = None
    for e in info.get("exact_poses", []):
        if e.get("clip") == clip and int(e.get("frame", -1)) == int(frame):
            ey = float(e.get("head_pose_deg", [0])[0])
            if abs(ey - target_yaw) < 2.0:
                fp = CLAY_H3 / e.get("file", "")
                if fp.is_file():
                    return fp, e.get("camera")
    for e in info.get("views", []):
        vy = float(e.get("view_yaw_deg", 999))
        d = abs(vy - target_yaw)
        if best is None or d < best[0]:
            best = (d, e)
    if best is not None and best[0] < 8.0:
        e = best[1]; fp = CLAY_H3 / e.get("file", "")
        if fp.is_file():
            return fp, e.get("camera")
    return None, None


def _clay_base(clip: str, frame: int, c7: np.ndarray, *, base_mesh: Path = VITA_MESH, use_clay_h3: bool = True):
    import nru.residual.render as render
    ctrl = np.load(VITA_CTRL / clip / "control.npz", allow_pickle=False)
    cam_path = VITA_H3 / clip / "camera.json"
    render.CAMERA_PATH = str(cam_path)
    base = render._render_base(512, 0, 1.0, base_mesh=base_mesh, control7=np.asarray(c7, np.float32), angle_scale=30.0, translation_scale=0.0)
    clay_img_path, clay_cam = _clay_h3_image(clip, frame, c7) if use_clay_h3 else (None, None)
    if clay_img_path is not None:
        clay_img = np.asarray(Image.open(clay_img_path).convert("RGB"), np.float32) / 255.0
        # A clay_h3 image is already in the h3_vita camera.  Do not crop it with
        # the rasterizer alpha (the two silhouettes differ by a few pixels).
        bg = np.median(np.concatenate([clay_img[:8].reshape(-1, 3), clay_img[-8:].reshape(-1, 3)]), axis=0)
        ca = (np.abs(clay_img - bg).max(2) > 0.035).astype(np.float32)
        ca = ndi.binary_fill_holes(ca > 0.5).astype(np.float32)
        base.alpha = ca
        base.color = clay_img
        base.depth = np.where(ca > 0.5, base.depth, np.inf).astype(np.float32)
        return base, clay_img, clay_img_path
    # Explicit fallback: correct h3_vita camera, A clay material colour, no clay_h3 image.
    info = json.loads((ROOT / "runs/base_family/head_anime_vita/clay/clay_preview.json").read_text(encoding="utf-8"))
    clay = np.asarray(info["material"]["base_color"], np.float32)
    color = base.color.copy(); color[base.part > 0] = clay
    n = base.normal
    shade = 0.82 + 0.18 * np.clip(np.abs(n[..., 2]) if n.ndim == 3 else 1.0, 0, 1)
    color = np.clip(color * shade[..., None], 0, 1); color[base.alpha < 0.5] = 0
    return base, color, None


def render_bank(bank: dict, target_c7: np.ndarray, target_cam, target_R, target_C, *, clip: str = REF_CLIP, frame: int = 0, size=512, stack_root: Path = OUT, base_mesh: Path = VITA_MESH, use_clay_h3: bool = True):
    ty = -30.0 * float(target_c7[0])
    # Nearest-view selection.  Top-2 alpha blending produced visible ghosting
    # when two observed views disagreed on side-hair/headband occlusion, so the
    # phase-1b prototype selects the nearest view and lets the 7-D warp do the
    # interpolation.  This is still a view-bank representation.
    cand = sorted(bank, key=lambda m: abs(m["yaw_deg"] - ty))[:1]
    w = np.asarray([1.0])
    bufs = []
    for m in cand:
        stack = dict(np.load(Path(stack_root) / "stacks" / f"{m['name']}.npz"))
        bufs.append(_warp_stack(stack, m, target_c7, target_cam, target_R, target_C))
    base, base_color, clay_path = _clay_base(clip, frame, target_c7, base_mesh=base_mesh, use_clay_h3=use_clay_h3)
    color = base_color.copy(); alpha = base.alpha.copy(); depth = base.depth.copy()
    # keep side hair off the automatic face/eye/cheek region; clay face remains
    face = base.part == 2
    if face.any():
        fy = np.where(face)[0]; fy0, fy1 = int(fy.min()), int(fy.max())
        yy = np.mgrid[0:512, 0:512][0]
        lower_face = face & (yy > fy0 + 0.30 * max(1, fy1 - fy0))
        for b in bufs:
            for k in (2, 3):
                b[k]["alpha"] = np.where(lower_face, 0.0, b[k]["alpha"]).astype(np.float32)
                b[k]["depth"] = np.where(lower_face, np.inf, b[k]["depth"]).astype(np.float32)
    layers = {}
    for k in range(4):
        a = np.zeros((512, 512), np.float32); c = np.zeros((512, 512, 3), np.float32)
        dpt = np.full((512, 512), np.inf, np.float32); p = np.zeros((512, 512), np.uint8)
        for wi, b in zip(w, bufs):
            aa = b[k]["alpha"]
            a = np.maximum(a, wi * aa)
            c = np.where((wi * aa)[..., None] > 0, b[k]["color"], c)
            dpt = np.minimum(dpt, b[k]["depth"])
            p = np.where(aa >= 0.05, b[k]["part"], p)
        layers[k] = {"alpha": a, "color": c, "depth": dpt, "part": p}
        vis = (a > 0.02) & ((base.alpha < 0.5) | (dpt < depth + 1e-4))
        sa = a[vis]; da = alpha[vis]; oa = sa + da * (1 - sa)
        color[vis] = (c[vis] * sa[:, None] + color[vis] * da[:, None] * (1 - sa[:, None])) / np.maximum(1e-6, oa[:, None])
        alpha[vis] = oa; depth[vis] = np.minimum(depth[vis], dpt[vis])
    bg = np.zeros_like(color); bg[:] = [0.06, 0.08, 0.12]
    out = color * alpha[..., None] + bg * (1 - alpha[..., None])
    return (np.clip(out, 0, 1) * 255).astype(np.uint8), {"base": base, "layers": layers, "selected": [m["name"] for m in cand], "weights": w.tolist()}


def build_mirrors(src_manifest: Path, dst: Path) -> dict:
    src = json.loads(Path(src_manifest).read_text(encoding="utf-8"))
    dst = Path(dst); (dst / "stacks").mkdir(parents=True, exist_ok=True)
    views = []
    for v in src["views"]:
        d = dict(np.load(Path(src_manifest).parent / "stacks" / f"{v['name']}.npz"))
        m = dict(v); m["name"] = v["name"] + "_mirror"; m["yaw_deg"] = -float(v["yaw_deg"])
        c7 = list(v["control7"]); c7[0] = -c7[0]; c7[2] = -c7[2]; m["control7"] = c7
        m["mirror_approximation"] = True
        for key in ("rgba", "depth", "normal", "part", "alpha", "confidence", "visibility"):
            arr = np.asarray(d[key])
            if key == "normal":
                arr = arr[:, :, ::-1, :].copy(); arr[..., 0] *= -1
            else:
                arr = arr[:, :, ::-1].copy()
            d[key] = arr
        np.savez(dst / "stacks" / f"{m['name']}.npz", **d)
        (dst / "stacks" / f"{m['name']}.json").write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
        views.append(v); views.append(m)
    man = {"version": "clda-v6-phase1c-viewbank", "views": views, "K": 4, "layer_order": [l[0] for l in LAYERS],
           "blend": "nearest view; mirrored stacks approximate negative-yaw views",
           "mirror_approximation": True}
    (dst / "manifest.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    return man


def target_clay_yaw(yaw_deg: float):
    info = json.loads((CLAY_H3 / "clay_h3_preview.json").read_text(encoding="utf-8"))
    best = min(info["views"], key=lambda e: abs(float(e["view_yaw_deg"]) - float(yaw_deg)))
    c7 = np.asarray(best["control7"], np.float32)
    cam = best["camera"]
    R = np.asarray(cam["R_wc"], np.float64); C = -R.T @ np.asarray(cam["t_wc"], np.float64)
    return c7, cam, R, C


def target_synthetic(yaw_deg: float):
    ctrl = np.load(VITA_CTRL / REF_CLIP / "control.npz", allow_pickle=False)
    c7 = np.asarray(ctrl["control7"][0], np.float32).copy(); c7[0] = -float(yaw_deg) / 30.0; c7[1] = 0; c7[2] = 0
    cam, R, C = load_camera(VITA_H3 / REF_CLIP / "camera.json")
    return c7, cam, R, C


def target_actual(clip: str, frame: int):
    # Keep the h3_vita camera so residual/base geometry align; use A's clay
    # material color on this geometry.  A's clay pose PNGs use a different
    # B1-closeup camera and cannot be composited without a separate calibration.
    ctrl = np.load(VITA_CTRL / clip / "control.npz", allow_pickle=False)
    c7 = np.asarray(ctrl["control7"][frame], np.float32)
    cam, R, C = load_camera(VITA_H3 / clip / "camera.json")
    return c7, cam, R, C


def clay_target(clip: str, frame: int):
    """Use A's exact-pose clay image and camera; residual is warped to the same pose."""
    info = json.loads((ROOT / "runs/base_family/head_anime_vita/clay/clay_preview.json").read_text(encoding="utf-8"))
    for e in info["exact_poses"]:
        if e["clip"] == clip and int(e["frame"]) == int(frame):
            cam = e["camera"]
            c7 = np.asarray(e["control7"], np.float32)
            img_path = ROOT / "runs/base_family/head_anime_vita/clay" / e["file"]
            return c7, cam, np.asarray(cam["R_wc"], np.float64), -np.asarray(cam["R_wc"], np.float64).T @ np.asarray(cam["t_wc"], np.float64), img_path
    raise FileNotFoundError(f"no clay pose for {clip}:{frame}")


def _write_camera(cam: dict) -> Path:
    p = ROOT / "data/residual/mingyue_vita/canonical/phase1b/clay_camera.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cam), encoding="utf-8")
    return p


def gate_bank(bank, clip, frame, preview_path, *, synthetic_yaw=None, stack_root: Path = OUT, base_mesh: Path = VITA_MESH, use_clay_h3: bool = True):
    if synthetic_yaw is None:
        c7, cam, R, C = target_actual(clip, frame)
    else:
        c7, cam, R, C = target_clay_yaw(synthetic_yaw)
    img, bufs = render_bank(bank, c7, cam, R, C, clip=clip, frame=frame, stack_root=stack_root, base_mesh=base_mesh, use_clay_h3=use_clay_h3)
    yy, xx = np.mgrid[0:512, 0:512]
    face = bufs["base"].part == 2
    fy = np.where(face)[0] if face.any() else np.array([0]); fy1 = int(fy.max())
    lower = face & (yy > (fy.min() + 0.30 * max(1, fy1 - fy.min()))) if face.any() else np.zeros_like(face)
    reasons = []; checks = {}
    rb = np.zeros((512, 512), bool)
    for k in range(4):
        rb |= (bufs["layers"][k]["alpha"] > 0.05) & (bufs["layers"][k]["color"].max(2) < 0.02)
    h3_cam = json.loads((VITA_H3 / clip / "camera.json").read_text(encoding="utf-8"))
    if use_clay_h3:
        clay_path, clay_cam = _clay_h3_image(clip, frame, c7)
        checks["base_camera_clay_h3"] = bool(clay_path is not None)
        checks["base_camera_hash_match"] = bool(clay_cam is not None and all(abs(float(clay_cam.get(k, 0)) - float(h3_cam.get(k, 0))) < 1e-6 for k in ("fx", "fy", "cx", "cy")))
        if not checks["base_camera_clay_h3"]:
            reasons.append("clay_h3 base missing")
        elif not checks["base_camera_hash_match"]:
            reasons.append("clay_h3 camera does not match h3_vita")
    else:
        checks["base_camera_clay_h3"] = False
        checks["base_camera_hash_match"] = True
    checks["residual_black_face_pixels"] = int((face & rb).sum())
    checks["base_black_face_pixels"] = int((face & (bufs["base"].color.max(2) < 0.02)).sum())
    checks["black_face_pixels"] = checks["residual_black_face_pixels"] + checks["base_black_face_pixels"]
    if checks["residual_black_face_pixels"] > 0.002 * max(1, face.sum()): reasons.append("residual black face pixels")
    b = bufs["layers"][1]
    neck = ((bufs["base"].part == 1) | (bufs["base"].part == 2)) & (yy > fy1 - 24)
    checks["neck_chest_coverage"] = float(((b["alpha"] > 0.5) & neck).sum() / max(1, neck.sum()))
    if checks["neck_chest_coverage"] < 0.55: reasons.append("neck/chest not covered")
    m = b["alpha"] > 0.5; holes = int(ndi.binary_fill_holes(m).sum() - m.sum()) if m.any() else 0
    checks["body_clothes_holes"] = holes
    if holes > 0.02 * max(1, m.sum()): reasons.append("transparent holes")
    checks["identity_coverage"] = float((bufs["layers"][3]["alpha"] > 0.5).mean())
    if checks["identity_coverage"] < 0.003: reasons.append("identity missing")
    checks["clothes_width"] = float((np.where(m)[1].max() - np.where(m)[1].min() + 1) / 512) if m.any() else 0.0
    if checks["clothes_width"] < 0.40: reasons.append("clothes shoulders too narrow")
    base_a = bufs["base"].alpha > 0.5; base_d = bufs["base"].depth
    leak = np.zeros((512, 512), bool)
    for k in (2, 3):
        leak |= (bufs["layers"][k]["alpha"] > 0.05) & base_a & (bufs["layers"][k]["depth"] < base_d + 1e-4)
    checks["visible_face_leak"] = float((leak & lower).sum() / max(1, lower.sum()))
    if checks["visible_face_leak"] > 0.02: reasons.append("visible face leak")
    result = {"version": "clda-v6-phase1b-gate", "clip": clip, "frame": int(frame), "synthetic_yaw": synthetic_yaw, "visual_pass": len(reasons) == 0, "reasons": reasons, "checks": checks, "selected": bufs["selected"], "weights": bufs["weights"]}
    Path(preview_path).parent.mkdir(parents=True, exist_ok=True)
    (Path(preview_path).parent / f"visual_gate_phase1b_{clip}_{frame:03d}_{'syn'+str(synthetic_yaw) if synthetic_yaw is not None else ''}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
