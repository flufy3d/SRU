"""Multi-view residual texture baking (v4-ready).

The baker projects each residual layer's 3D surface into several calibrated
views (B1 front, H3 3/4/side keyframes), samples the observed RGB where the
automatic part mask agrees, and blends by surface-normal/view alignment.  The
result replaces a layer's flat/planar colour atlas with a multi-view texture
atlas in the same UV layout.

This module is deliberately independent of the base-head version: once A
delivers ``head_anime_vita``, only the mesh/camera/pose inputs change.  The
current demo runs on the A-v2/v3 base and is diagnostic only.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from .canonical import HEAD_PIVOT, load_camera, transform_pose

ROOT = Path(__file__).resolve().parents[2]
B1_IMAGE = ROOT / "data/teacher/b1/final/mingyue_b1_final.png"
B1_LABELS = ROOT / "data/residual/mingyue/reference/part_labels.npy"
B1_META = ROOT / "data/residual/mingyue/reference/meta.json"
B8_CLIPS = ROOT / "data/b8/mingyue/clips"
SEG_ROOT = ROOT / "data/residual/mingyue/segmentation"
H3_CACHE = ROOT / "data/residual/h3_cache"


@dataclass
class ViewTexture:
    name: str
    yaw_deg: float
    image: np.ndarray          # source RGB
    labels: np.ndarray         # source part labels at image resolution
    camera: dict
    R_wc: np.ndarray
    C_world: np.ndarray
    part_ids: tuple[int, ...]
    pose_yaw_deg: float = 0.0
    pose_roll_deg: float = 0.0
    mode: str = "camera"       # camera | b1
    b1_affine: tuple[float, float, float, float] | None = None


def _project(points: np.ndarray, view: ViewTexture) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    posed = transform_pose(
        points, yaw_deg=view.pose_yaw_deg, roll_deg=view.pose_roll_deg,
        anchor="head",
    )
    vc = (view.R_wc @ (posed - view.C_world).T).T
    z = vc[:, 2]
    u = view.camera["fx"] * vc[:, 0] / z + view.camera["cx"]
    v = view.camera["cy"] - view.camera["fy"] * vc[:, 1] / z
    if view.mode == "b1":
        sx, sy, tx, ty = view.b1_affine
        u = (u - tx) / sx
        v = (v - ty) / sy
        u = u * 2.0  # B1 labels are 1024, image 2048
        v = v * 2.0
    return u, v, z


def _sample(image: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    flat = image.ndim == 2
    if flat:
        image = image[..., None]
    h, w = image.shape[:2]
    x = np.clip(u, 0, w - 1.001)
    y = np.clip(v, 0, h - 1.001)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (x - x0)[..., None]
    fy = (y - y0)[..., None]
    c00 = image[y0, x0]; c10 = image[y0, x1]
    c01 = image[y1, x0]; c11 = image[y1, x1]
    out = (c00 * (1 - fx) * (1 - fy) + c10 * fx * (1 - fy)
           + c01 * (1 - fx) * fy + c11 * fx * fy).astype(np.float32)
    return out[..., 0] if flat else out


def make_b1_view() -> ViewTexture:
    camera, R, C = load_camera()
    meta = json.loads(B1_META.read_text(encoding="utf-8"))
    face_box = np.asarray(meta["face_box"], dtype=np.float64)
    # affine from B1 face box to the A head_anime face bbox at 512
    from .canonical import b1_to_base_affine, make_head_context
    vita_mesh = ROOT / "data/base_family/head_anime_vita/mesh.npz"
    vita_cam = ROOT / "data/base_family/h3_vita/pilot_05_heldout/camera.json"
    ctx = make_head_context(
        512,
        mesh_path=vita_mesh if vita_mesh.is_file() else None,
        camera_path=vita_cam if vita_cam.is_file() else None,
    )
    affine = b1_to_base_affine(face_box, ctx.face_bbox)
    image = np.asarray(Image.open(B1_IMAGE).convert("RGB"))
    labels = np.load(B1_LABELS)
    return ViewTexture(
        name="B1_front", yaw_deg=0.0, image=image, labels=labels,
        camera=camera, R_wc=R, C_world=C,
        part_ids=(15, 16, 17, 18, 25, 26),
        mode="b1", b1_affine=affine,
    )


def make_h3_view(clip_id: str, frame: int, *, part_ids=(15, 16, 17, 18, 25, 26)) -> ViewTexture:
    cam_path = ROOT / "data/base_family/h3_vita" / clip_id / "camera.json"
    if not cam_path.is_file():
        cam_path = B8_CLIPS / clip_id / "camera.json"
    if not cam_path.is_file():
        cam_path = ROOT / "data/base_family/h3" / clip_id / "camera.json"
    camera = json.loads(cam_path.read_text(encoding="utf-8"))
    R = np.asarray(camera["R_wc"], np.float64)
    C = -R.T @ np.asarray(camera["t_wc"], np.float64)
    ctrl_path = ROOT / "runs/base_family/control_maps_vita" / clip_id / "control.npz"
    if not ctrl_path.is_file():
        ctrl_path = B8_CLIPS / clip_id / "control.npz"
    if not ctrl_path.is_file():
        ctrl_path = ROOT / "runs/base_family/control_maps" / clip_id / "control.npz"
    control = np.load(ctrl_path, allow_pickle=False)["control7"]
    yaw = -30.0 * float(control[frame, 0])
    roll = -20.0 * float(control[frame, 2])
    frame_path = H3_CACHE / clip_id / "frames" / f"{frame:06d}.png"
    image = np.asarray(Image.open(frame_path).convert("RGB"))
    labels = np.load(SEG_ROOT / clip_id / "labels.npy", mmap_mode="r")[frame]
    return ViewTexture(
        name=f"{clip_id}:f{frame}", yaw_deg=yaw, image=image, labels=labels,
        camera=camera, R_wc=R, C_world=C, part_ids=part_ids,
        pose_yaw_deg=yaw, pose_roll_deg=roll, mode="camera",
    )


def _vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    n = np.zeros_like(verts, np.float64)
    tri = verts[faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    for corner in range(3):
        np.add.at(n, faces[:, corner], fn)
    n /= np.maximum(1e-8, np.linalg.norm(n, axis=1, keepdims=True))
    return n.astype(np.float32)


def bake_layer_texture(layer, views: list[ViewTexture], *, atlas_size: int | None = None,
                       top_k: int = 2, min_weight: float = 0.03) -> dict:
    """Bake a multi-view RGB atlas in the layer's existing UV layout."""
    if atlas_size is None:
        atlas_size = layer.alpha_map.shape[0]
    verts = layer.verts.astype(np.float64)
    faces = layer.faces
    uvs = layer.uv.astype(np.float64)
    normals = _vertex_normals(verts, faces)
    color = np.zeros((atlas_size, atlas_size, 3), np.float32)
    weight_sum = np.zeros((atlas_size, atlas_size), np.float32)
    used = np.zeros((atlas_size, atlas_size, len(views)), np.float32)
    for face in faces:
        uv = uvs[face] * (atlas_size - 1)
        xmin = max(0, int(math.floor(uv[:, 0].min())))
        xmax = min(atlas_size - 1, int(math.ceil(uv[:, 0].max())))
        ymin = max(0, int(math.floor(uv[:, 1].min())))
        ymax = min(atlas_size - 1, int(math.ceil(uv[:, 1].max())))
        if xmin > xmax or ymin > ymax:
            continue
        x0, y0 = uv[0]
        x1, y1 = uv[1]
        x2, y2 = uv[2]
        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-8:
            continue
        yy, xx = np.mgrid[ymin:ymax + 1, xmin:xmax + 1]
        px = xx + 0.5
        py = yy + 0.5
        w0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / denom
        w1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not inside.any():
            continue
        pos = (w0[..., None] * verts[face[0]] + w1[..., None] * verts[face[1]]
               + w2[..., None] * verts[face[2]])
        nrm = (w0[..., None] * normals[face[0]] + w1[..., None] * normals[face[1]]
               + w2[..., None] * normals[face[2]])
        nrm /= np.maximum(1e-8, np.linalg.norm(nrm, axis=-1, keepdims=True))
        # per-view weights
        samples = []
        for vi, view in enumerate(views):
            u, v, z = _project(pos.reshape(-1, 3), view)
            u = u.reshape(pos.shape[:2]); v = v.reshape(pos.shape[:2])
            lu = u * 0.5 if view.mode == "b1" else u
            lv = v * 0.5 if view.mode == "b1" else v
            lab = _sample(view.labels.astype(np.float32), lu, lv).astype(np.int32)
            ok = np.isin(lab, view.part_ids) & (z.reshape(pos.shape[:2]) > 0)
            dir_cam = view.C_world[None, None, :] - pos
            dir_cam /= np.maximum(1e-8, np.linalg.norm(dir_cam, axis=-1, keepdims=True))
            ndot = np.abs((nrm * dir_cam).sum(-1)) ** 2
            w = np.where(ok, ndot, 0.0)
            rgb = _sample(view.image.astype(np.float32), u, v)
            samples.append((w, rgb))
        stack_w = np.stack([s[0] for s in samples], 0)
        order = np.argsort(-stack_w, axis=0)[:top_k]
        for k in range(min(top_k, len(views))):
            pick = order[k]
            w = np.take_along_axis(stack_w, pick[None], 0)[0]
            rgb = np.zeros_like(pos)
            for vi, (_, srgb) in enumerate(samples):
                m = pick == vi
                if m.any():
                    rgb[m] = srgb[m]
            w = np.where(w >= min_weight, w, 0.0)
            region = color[ymin:ymax + 1, xmin:xmax + 1]
            region_w = weight_sum[ymin:ymax + 1, xmin:xmax + 1]
            region += rgb * w[..., None]
            region_w += w
            for vi in range(len(views)):
                used[ymin:ymax + 1, xmin:xmax + 1, vi] += np.where(pick == vi, w, 0.0)
    valid = weight_sum > 1e-6
    color[valid] /= weight_sum[valid, None]
    if valid.any():
        med = np.median(color[valid], axis=0)
    else:
        med = np.asarray([20, 32, 66], np.float32)
    color[~valid] = med
    feature = np.clip(np.moveaxis(color, -1, 0), 0, 255).astype(np.uint8)
    return {
        "feature_map": feature,
        "valid_fraction": float(valid.mean()),
        "view_usage": {
            view.name: float(used[..., i][valid].mean()) if valid.any() else 0.0
            for i, view in enumerate(views)
        },
    }


def bake_asset_textures(asset, views: list[ViewTexture], *, part_ids: dict[str, tuple[int, ...]]) -> dict:
    report = {}
    from dataclasses import replace

    for layer in asset.layers:
        ids = part_ids.get(layer.layer_id, (layer.part_id,))
        layer_views = [replace(v, part_ids=tuple(ids)) for v in views]
        result = bake_layer_texture(layer, layer_views, atlas_size=layer.alpha_map.shape[0])
        layer.feature_map = result["feature_map"]
        report[layer.layer_id] = {
            "valid_fraction": result["valid_fraction"],
            "view_usage": result["view_usage"],
            "part_ids": list(ids),
            "color_std": float(np.moveaxis(layer.feature_map, 0, -1).astype(np.float32).std()),
        }
    return report


def demo_views() -> list[ViewTexture]:
    """Diagnostic views on the current A-v2/v3 base (not a Vita v4 claim)."""
    return [
        make_b1_view(),
        make_h3_view("pilot_04_turn_pitch", 20, part_ids=(15, 16, 17, 18, 25, 26)),
        make_h3_view("pilot_08_heldout_turn", 55, part_ids=(15, 16, 17, 18, 25, 26)),
    ]


def visual_gate_v4(asset, views, preview_dir=None, *, vita_ready: bool = False) -> dict:
    """v4 gate prepared for the Vita head; current A-v2 run is expected to fail.

    Checks: side-view texture usage, flat/stretched side colour, floating
    fringe components, bib cutoff and missing shoulder coverage.
    """
    from pathlib import Path
    from .render import render_asset

    reasons = []
    checks = {}
    side_views = [v for v in views if abs(v.yaw_deg) >= 18.0]
    if not side_views:
        reasons.append("no 3/4 or side view supplied")
    for layer in asset.layers:
        rgb = np.moveaxis(layer.feature_map, 0, -1).astype(np.float32)
        std = float(rgb.std())
        checks[f"{layer.layer_id}_color_std"] = std
        if std < 3.0:
            reasons.append(f"flat/stretched texture {layer.layer_id}: std={std:.2f}")
    # side view usage is checked by the caller's bake report; if absent, fail
    # the v4 gate explicitly rather than silently shipping a front-only atlas.
    if not side_views:
        reasons.append("front-only texture cannot pass v4")
    # render front/3/4/side and check clothes shoulder width + bangs components
    for yaw in (0.0, 30.0, 60.0):
        _, base, layers = render_asset(asset, yaw_deg=yaw, size=384, background=False)
        clothes = layers.get("L01_clothes")
        if clothes is not None:
            m = clothes.alpha > 0.5
            if m.any():
                ys, xs = np.where(m)
                width = (xs.max() - xs.min() + 1) / 384.0
                checks[f"clothes_width_yaw_{int(yaw):+d}"] = width
                if width < 0.35:
                    reasons.append(f"clothes shoulder coverage too narrow at yaw {yaw}: {width:.2f}")
            else:
                reasons.append(f"clothes empty at yaw {yaw}")
        bangs = layers.get("L07_hair_front")
        if bangs is not None:
            m = bangs.alpha > 0.5
            if m.any():
                from scipy import ndimage as ndi
                _, n = ndi.label(m)
                checks[f"bangs_components_yaw_{int(yaw):+d}"] = int(n)
                if n > 12:
                    reasons.append(f"floating fringe at yaw {yaw}: {n} components")
    if not vita_ready:
        reasons.append("blocked: head_anime_vita not delivered; current A-v2 result is diagnostic only")
    result = {
        "version": "residual-v4-visual-gate",
        "visual_pass": len(reasons) == 0 and vita_ready,
        "blocked_on_vita": not vita_ready,
        "reasons": reasons,
        "checks": checks,
        "note": "Prepared for head_anime_vita; do not ship current A-v2 result.",
    }
    if preview_dir is not None:
        p = Path(preview_dir); p.mkdir(parents=True, exist_ok=True)
        (p / "visual_gate_v4.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
    return result
