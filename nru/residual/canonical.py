"""Canonical 3D residual construction on A's ``head_anime`` mesh.

The static residual is no longer a stack of image-space cards.  Every layer is
built in the shared head/body canonical space:

* hair cap: continuous shell over A's scalp faces, offset along the radial
  normal, cut by the scalp/hairline boundary;
* bangs / side locks / headband ruffle / clothes front: curved shells whose
  3D positions come from A's rendered head surface (D's rasterizer) or from a
  fitted head/body proxy where the observed mask extends beyond the silhouette;
* ear fins: symmetric 3D fan shells with front/back surfaces and a rim;
* headband: a real ring around the skull plus the ruffle shell;
* clothes: a shoulder/chest shell from A's ``head_real`` body, plus the
  observed blouse shell.

Automatic part masks are used only for alpha/colour and for the observed
hairline/silhouette; no manual mask is read.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from nru.runtime_mesh import Rasterizer, compute_vertex_normals

from .schema import (
    LAYER_ANCHORS,
    LAYER_DEPTH_OFFSET,
    LAYER_ORDER,
    LAYER_PART_IDS,
    LAYER_THICKNESS,
    ResidualLayer,
)

ROOT = Path(__file__).resolve().parents[2]
HEAD_MESH = ROOT / "data/base_family/head_anime/mesh.npz"
HEAD_RIG = ROOT / "data/base_family/head_anime/rig.json"
BODY_MESH = ROOT / "data/base_family/head_real/mesh.npz"
CAMERA = ROOT / "data/base_family/h3/pilot_05_heldout/camera.json"

HEAD_PIVOT = np.asarray([0.0, -0.041473448276519775, 1.3494832515716553], dtype=np.float64)
HEAD_CENTER = np.asarray([0.0, -0.0175, 1.5515], dtype=np.float64)
HEAD_RADII = np.asarray([0.115, 0.115, 0.105], dtype=np.float64)
BODY_CENTER = np.asarray([0.0, 0.0, 1.400], dtype=np.float64)
BODY_RADII = np.asarray([0.195, 0.125, 0.180], dtype=np.float64)


@dataclass
class HeadContext:
    verts: np.ndarray
    faces: np.ndarray
    uvs: np.ndarray
    part_ids: np.ndarray
    camera: dict
    R_wc: np.ndarray
    C_world: np.ndarray
    resolution: int
    rasterizer: Rasterizer
    # derived per-pixel surface map at rest
    depth: np.ndarray
    alpha: np.ndarray
    part: np.ndarray
    world: np.ndarray
    normal: np.ndarray
    face_bbox: tuple[int, int, int, int]
    center: np.ndarray
    radii: np.ndarray


def load_camera(path: Path = CAMERA) -> tuple[dict, np.ndarray, np.ndarray]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    r = np.asarray(data["R_wc"], dtype=np.float64)
    t = np.asarray(data["t_wc"], dtype=np.float64)
    c = -r.T @ t
    return data, r, c


def make_rasterizer(camera: dict, resolution: int = 512) -> Rasterizer:
    return Rasterizer(
        resolution,
        fx=float(camera["fx"]),
        fy=float(camera["fy"]),
        cx=float(camera["cx"]),
        cy=float(camera["cy"]),
        near=float(camera.get("near", 0.1)),
        far=float(camera.get("far", 10.0)),
        aa=1,
        device="cpu",
        validate=False,
    )


def _numpy_asset(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    d = np.load(path, allow_pickle=False)
    return (
        np.asarray(d["verts"], dtype=np.float32),
        np.asarray(d["faces"], dtype=np.int32),
        np.asarray(d["uvs"], dtype=np.float32),
        np.asarray(d["part_id"], dtype=np.uint8),
    )


def _rasterize(
    ctx: HeadContext,
    verts: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    part_ids: np.ndarray,
    *,
    yaw_deg: float = 0.0,
    roll_deg: float = 0.0,
    anchor: str = "head",
) -> dict[str, np.ndarray]:
    posed = transform_pose(verts, yaw_deg=yaw_deg, roll_deg=roll_deg, anchor=anchor)
    vc = (ctx.R_wc @ (posed - ctx.C_world).T).T.astype(np.float32)
    import torch

    out = ctx.rasterizer(
        torch.from_numpy(vc),
        torch.from_numpy(np.asarray(faces, dtype=np.int64)),
        torch.from_numpy(np.asarray(uvs, dtype=np.float32)),
        torch.from_numpy(np.asarray(part_ids, dtype=np.uint8)),
        None,
        aa=1,
    )
    result = {}
    for key, value in out.items():
        arr = value[0].detach().cpu().numpy()
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        result[key] = arr
    return result


def transform_pose(
    verts: np.ndarray, *, yaw_deg: float, roll_deg: float, anchor: str
) -> np.ndarray:
    verts = np.asarray(verts, dtype=np.float64)
    if anchor == "chest" or (abs(yaw_deg) < 1e-6 and abs(roll_deg) < 1e-6):
        return verts.astype(np.float32)
    yaw = math.radians(float(yaw_deg))
    roll = math.radians(float(roll_deg))
    rz = np.asarray(
        [[math.cos(yaw), -math.sin(yaw), 0.0],
         [math.sin(yaw), math.cos(yaw), 0.0],
         [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    rx = np.asarray(
        [[1.0, 0.0, 0.0],
         [0.0, math.cos(roll), -math.sin(roll)],
         [0.0, math.sin(roll), math.cos(roll)]],
        dtype=np.float64,
    )
    rot = rz @ rx
    return ((rot @ (verts - HEAD_PIVOT).T).T + HEAD_PIVOT).astype(np.float32)




def transform_pose_control(
    verts: np.ndarray, control7: np.ndarray, *, angle_scale: float = 30.0,
    translation_scale: float = 0.10,
) -> np.ndarray:
    """Pose the Vita head with A's full 7-D control vector.

    control7 = [yaw, pitch, roll, tx, ty, tz, scale].  The exact angle/translation
    scale is calibrated by silhouette IoU against the Vita control alpha.
    """
    verts = np.asarray(verts, dtype=np.float64)
    c = np.asarray(control7, dtype=np.float64).reshape(7)
    yaw = math.radians(-angle_scale * c[0])
    pitch = math.radians(-angle_scale * c[1])
    roll = math.radians(-20.0 * c[2])
    rz = np.asarray([[math.cos(yaw), -math.sin(yaw), 0.0],
                     [math.sin(yaw), math.cos(yaw), 0.0],
                     [0.0, 0.0, 1.0]], dtype=np.float64)
    rx = np.asarray([[1.0, 0.0, 0.0],
                     [0.0, math.cos(pitch), -math.sin(pitch)],
                     [0.0, math.sin(pitch), math.cos(pitch)]], dtype=np.float64)
    ry = np.asarray([[math.cos(roll), 0.0, math.sin(roll)],
                     [0.0, 1.0, 0.0],
                     [-math.sin(roll), 0.0, math.cos(roll)]], dtype=np.float64)
    rot = rz @ rx @ ry
    out = (rot @ (verts - HEAD_PIVOT).T).T + HEAD_PIVOT
    out = out + np.asarray([c[3], c[4], c[5]], np.float64) * translation_scale
    return out.astype(np.float32)


def _surface_from_depth(ctx: HeadContext) -> tuple[np.ndarray, np.ndarray]:
    h, w = ctx.depth.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    u = xx + 0.5
    v = yy + 0.5
    z = ctx.depth.astype(np.float64)
    xc = (u - ctx.camera["cx"]) / ctx.camera["fx"] * z
    yc = (ctx.camera["cy"] - v) / ctx.camera["fy"] * z
    pc = np.stack([xc, yc, z], axis=-1)
    world = (ctx.R_wc.T @ pc.reshape(-1, 3).T).T.reshape(h, w, 3) + ctx.C_world
    normal = world - HEAD_CENTER
    normal /= np.maximum(1e-8, np.linalg.norm(normal, axis=-1, keepdims=True))
    return world.astype(np.float32), normal.astype(np.float32)


def make_head_context(resolution: int = 512, mesh_path: Path = HEAD_MESH, camera_path: Path | None = None) -> HeadContext:
    verts, faces, uvs, part_ids = _numpy_asset(mesh_path)
    camera, r, c = load_camera(camera_path or CAMERA)
    rasterizer = make_rasterizer(camera, resolution)
    ctx = HeadContext(
        verts=verts,
        faces=faces,
        uvs=uvs,
        part_ids=part_ids,
        camera=camera,
        R_wc=r,
        C_world=c,
        resolution=resolution,
        rasterizer=rasterizer,
        depth=np.zeros((resolution, resolution), np.float32),
        alpha=np.zeros((resolution, resolution), np.float32),
        part=np.zeros((resolution, resolution), np.uint8),
        world=np.zeros((resolution, resolution, 3), np.float32),
        normal=np.zeros((resolution, resolution, 3), np.float32),
        face_bbox=(0, 0, resolution, resolution),
        center=HEAD_CENTER.astype(np.float32),
        radii=HEAD_RADII.astype(np.float32),
    )
    out = _rasterize(ctx, verts, faces, uvs, part_ids)
    ctx.depth = out["depth"]
    ctx.alpha = out["alpha"]
    ctx.part = out["part"]
    ctx.world, ctx.normal = _surface_from_depth(ctx)
    mask = (ctx.alpha > 0.5) & np.isin(ctx.part, [2, 3])
    ys, xs = np.where(mask)
    ctx.face_bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
    head_idx = np.unique(faces[np.isin(part_ids, [2, 3])])
    if len(head_idx):
        vv = verts[head_idx]
        ctx.center = ((vv.min(0) + vv.max(0)) * 0.5).astype(np.float32)
        ctx.radii = ((vv.max(0) - vv.min(0)) * 0.52).astype(np.float32)
    return ctx


def b1_to_base_affine(
    b1_face_box: np.ndarray, base_face_bbox: tuple[int, int, int, int]
) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = [float(v) for v in b1_face_box]
    bx1, by1, bx2, by2 = [float(v) for v in base_face_bbox]
    sx = (bx2 - bx1) / max(1.0, x2 - x1)
    sy = (by2 - by1) / max(1.0, y2 - y1)
    return sx, sy, bx1 - x1 * sx, by1 - y1 * sy


def b1_to_base_points(
    px: np.ndarray, py: np.ndarray, affine: tuple[float, float, float, float]
) -> tuple[np.ndarray, np.ndarray]:
    sx, sy, tx, ty = affine
    return px * sx + tx, py * sy + ty


def _sample_map(image: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return ndi.map_coordinates(
        image,
        [v, u] if image.ndim == 2 else [v, u],
        order=1,
        mode="nearest",
    )


def _proxy_point(
    u: np.ndarray,
    v: np.ndarray,
    ctx: HeadContext,
    *,
    radii: np.ndarray,
    center: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Ray-ellipsoid intersection; falls back to a cylinder below the head."""
    h, w = u.shape
    fx, fy, cx, cy = ctx.camera["fx"], ctx.camera["fy"], ctx.camera["cx"], ctx.camera["cy"]
    xc = (u - cx) / fx
    yc = (cy - v) / fy
    dirs = np.stack([xc, yc, np.ones_like(xc)], axis=-1).reshape(-1, 3)
    dirs = (ctx.R_wc.T @ dirs.T).T
    dirs /= np.maximum(1e-8, np.linalg.norm(dirs, axis=1, keepdims=True))
    origin = ctx.C_world[None, :]
    oc = origin - center[None, :]
    a = (dirs * dirs).sum(1)
    b = 2.0 * (oc * dirs).sum(1)
    c = (oc * oc).sum(1) - 1.0
    # scale to ellipsoid: solve in normalized coordinates
    an = ((dirs / radii) ** 2).sum(1)
    bn = 2.0 * ((oc / radii) * (dirs / radii)).sum(1)
    cn = ((oc / radii) ** 2).sum(1) - 1.0
    disc = bn * bn - 4 * an * cn
    t = (-bn - np.sqrt(np.maximum(disc, 0.0))) / (2 * an)
    hit = disc >= 0
    world = origin + dirs * t[:, None]
    normal = (world - center) / (radii * radii)
    normal /= np.maximum(1e-8, np.linalg.norm(normal, axis=1, keepdims=True))
    if (~hit).any():
        # cylinder around the head/neck for long hair below the ellipsoid
        z = 1.55 - (v.reshape(-1) - cy) / 862.0
        x = (u.reshape(-1) - cx) / 862.0
        radius = float(radii[0] * 1.05)
        x = np.clip(x, -radius, radius)
        y = -np.sqrt(np.maximum(0.0, radius * radius - x * x))
        world[~hit] = np.stack([x, y, z], axis=1)[~hit]
        normal[~hit] = np.stack([x, y, np.zeros_like(x)], axis=1)[~hit]
        normal[~hit] /= np.maximum(1e-8, np.linalg.norm(normal[~hit], axis=1, keepdims=True))
    return world.reshape(h, w, 3).astype(np.float32), normal.reshape(h, w, 3).astype(np.float32)


# ---------------------------------------------------------------------------
# Atlas / mask helpers
# ---------------------------------------------------------------------------


def mask_bbox(mask: np.ndarray, pad: int = 2) -> tuple[int, int, int, int]:
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    y0, y1 = np.where(rows)[0][[0, -1]]
    x0, x1 = np.where(cols)[0][[0, -1]]
    h, w = mask.shape
    return (
        max(0, int(x0) - pad),
        max(0, int(y0) - pad),
        min(w, int(x1) + 1 + pad),
        min(h, int(y1) + 1 + pad),
    )


def atlas_from_mask(
    mask: np.ndarray,
    color: np.ndarray,
    bbox: tuple[int, int, int, int],
    *,
    size: int,
    color_scale: float,
    feather: float = 0.8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x0, y0, x1, y1 = bbox
    crop = mask[y0:y1, x0:x1].astype(np.float32)
    alpha = np.asarray(
        Image.fromarray((crop * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR),
        dtype=np.float32,
    )
    if feather > 0:
        alpha = ndi.gaussian_filter(alpha, feather)
    alpha = np.clip(alpha, 0, 255)
    alpha[alpha < 8] = 0
    cx0, cy0, cx1, cy1 = [int(round(v * color_scale)) for v in bbox]
    color_crop = color[cy0:cy1, cx0:cx1]
    color_atlas = np.asarray(
        Image.fromarray(color_crop).resize((size, size), Image.LANCZOS)
    )
    return alpha.astype(np.uint8), color_atlas.astype(np.uint8), crop


def _grid_faces(rows: int, cols: int) -> np.ndarray:
    faces = []
    for i in range(rows - 1):
        for j in range(cols - 1):
            a = i * cols + j
            faces.append((a, a + 1, a + cols + 1))
            faces.append((a, a + cols + 1, a + cols))
    return np.asarray(faces, dtype=np.int32)


def _sample_vec(image: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    u = np.clip(u, 0, w - 1.001)
    v = np.clip(v, 0, h - 1.001)
    x0 = np.floor(u).astype(np.int32)
    y0 = np.floor(v).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (u - x0)[..., None]
    fy = (v - y0)[..., None]
    c00 = image[y0, x0]
    c10 = image[y0, x1]
    c01 = image[y1, x0]
    c11 = image[y1, x1]
    return (c00 * (1 - fx) * (1 - fy) + c10 * fx * (1 - fy) + c01 * (1 - fx) * fy + c11 * fx * fy)


def _part_for_faces(
    labels: np.ndarray,
    bbox: tuple[int, int, int, int],
    centroids: np.ndarray,
    *,
    allowed: tuple[int, ...],
    default: int,
) -> np.ndarray:
    x0, y0, x1, y1 = bbox
    h, w = labels.shape
    out = np.full(len(centroids), default, dtype=np.uint8)
    for i, (cy, cx) in enumerate(centroids):
        px = int(round(x0 + cx / max(1, (x1 - x0 - 1)) * (x1 - x0 - 1)))
        py = int(round(y0 + cy / max(1, (y1 - y0 - 1)) * (y1 - y0 - 1)))
        px = int(np.clip(px, 0, w - 1))
        py = int(np.clip(py, 0, h - 1))
        centre = int(labels[py, px])
        if centre in allowed:
            out[i] = centre
            continue
        window = labels[max(0, py - 2) : min(h, py + 3), max(0, px - 2) : min(w, px + 3)]
        values, counts = np.unique(window, return_counts=True)
        best, best_count = default, 0
        for value, count in zip(values, counts):
            if int(value) in allowed and count > best_count:
                best, best_count = int(value), int(count)
        out[i] = best
    return out


# ---------------------------------------------------------------------------
# Generic curved shell from an observed mask
# ---------------------------------------------------------------------------


def shell_from_mask(
    *,
    ctx: HeadContext,
    mask: np.ndarray,
    labels: np.ndarray,
    color_full: np.ndarray,
    color_scale: float,
    affine: tuple[float, float, float, float],
    part_ids: tuple[int, ...],
    default_part: int,
    atlas_size: int,
    offset: float,
    thickness: float,
    proxy_center: np.ndarray = HEAD_CENTER,
    proxy_radii: np.ndarray = HEAD_RADII,
    allowed_surface_parts: tuple[int, ...] = (1, 2, 3),
    max_cells: int = 30,
    layer_id: str = "",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    bbox = mask_bbox(mask, pad=3)
    x0, y0, x1, y1 = bbox
    width, height = x1 - x0, y1 - y0
    aspect = width / max(1, height)
    if aspect >= 1:
        cols = min(max_cells, max(10, width // 7))
        rows = max(10, int(round(cols / aspect)))
    else:
        rows = min(max_cells, max(10, height // 7))
        cols = max(10, int(round(rows * aspect)))
    xs = np.linspace(x0, x1 - 1, cols, dtype=np.float32)
    ys = np.linspace(y0, y1 - 1, rows, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    u, v = b1_to_base_points(gx, gy, affine)
    base_alpha = _sample_map(ctx.alpha, u, v)
    base_part = _sample_map(ctx.part.astype(np.float32), u, v).astype(np.int32)
    world = _sample_vec(ctx.world, u, v)
    normal = _sample_vec(ctx.normal, u, v)
    use_base = (base_alpha > 0.5) & np.isin(base_part, allowed_surface_parts)
    if (~use_base).any():
        pw, pn = _proxy_point(u, v, ctx, radii=proxy_radii, center=proxy_center)
        world[~use_base] = pw[~use_base]
        normal[~use_base] = pn[~use_base]
    world = world + normal * float(offset)
    front = world.reshape(-1, 3).astype(np.float32)
    back = (world - normal * float(thickness)).reshape(-1, 3).astype(np.float32)
    uv = np.stack(
        [
            (gx - x0) / max(1.0, x1 - 1 - x0),
            (gy - y0) / max(1.0, y1 - 1 - y0),
        ],
        axis=-1,
    ).reshape(-1, 2).astype(np.float32)
    alpha, color_atlas, crop = atlas_from_mask(
        mask, color_full, bbox, size=atlas_size, color_scale=color_scale
    )
    small = np.asarray(
        Image.fromarray((crop > 0.5).astype(np.uint8) * 255).resize((cols, rows), Image.NEAREST)
    ) > 0
    front_faces = []
    centroids = []
    for i in range(rows - 1):
        for j in range(cols - 1):
            if small[i, j] or small[i + 1, j] or small[i, j + 1] or small[i + 1, j + 1]:
                a = i * cols + j
                front_faces.append((a, a + 1, a + cols + 1))
                front_faces.append((a, a + cols + 1, a + cols))
                centroids.append((i + 0.5, j + 0.5))
                centroids.append((i + 0.5, j + 0.5))
    if not front_faces:
        raise ValueError(f"{layer_id}: empty shell")
    n = len(front)
    front_faces = np.asarray(front_faces, dtype=np.int32)
    back_faces = front_faces[:, ::-1] + n
    faces = np.concatenate([front_faces, back_faces], axis=0)
    verts = np.concatenate([front, back], axis=0)
    uvs = np.concatenate([uv, uv], axis=0)
    face_part = _part_for_faces(
        labels, bbox, np.asarray(centroids), allowed=part_ids, default=default_part
    )
    face_part = np.concatenate([face_part, face_part], axis=0)
    return verts, faces, uvs, alpha, np.moveaxis(color_atlas, -1, 0), bbox, face_part


def make_body_context(resolution: int = 512) -> HeadContext:
    verts, faces, uvs, part_ids = _numpy_asset(BODY_MESH)
    camera, r, c = load_camera()
    rasterizer = make_rasterizer(camera, resolution)
    ctx = HeadContext(
        verts=verts, faces=faces, uvs=uvs, part_ids=part_ids,
        camera=camera, R_wc=r, C_world=c, resolution=resolution,
        rasterizer=rasterizer,
        depth=np.zeros((resolution, resolution), np.float32),
        alpha=np.zeros((resolution, resolution), np.float32),
        part=np.zeros((resolution, resolution), np.uint8),
        world=np.zeros((resolution, resolution, 3), np.float32),
        normal=np.zeros((resolution, resolution, 3), np.float32),
        face_bbox=(0, 0, resolution, resolution),
        center=BODY_CENTER.astype(np.float32),
        radii=BODY_RADII.astype(np.float32),
    )
    out = _rasterize(ctx, verts, faces, uvs, part_ids)
    ctx.depth = out["depth"]
    ctx.alpha = out["alpha"]
    ctx.part = out["part"]
    ctx.world, ctx.normal = _surface_from_depth(ctx)
    mask = (ctx.alpha > 0.5) & np.isin(ctx.part, [1, 2])
    ys, xs = np.where(mask)
    ctx.face_bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
    return ctx


def _solid_atlas(color: tuple[int, int, int], size: int = 8) -> tuple[np.ndarray, np.ndarray]:
    alpha = np.full((size, size), 255, dtype=np.uint8)
    feature = np.zeros((3, size, size), dtype=np.uint8)
    feature[:] = np.asarray(color, dtype=np.uint8)[:, None, None]
    return alpha, feature


def hair_cap(ctx: HeadContext, hair_color: tuple[int, int, int]) -> ResidualLayer:
    """Procedural continuous scalp cap (coarse shell, fast for per-frame LDI)."""
    lat = np.deg2rad(np.linspace(-20.0, 84.0, 18))
    phi = np.deg2rad(np.linspace(0.0, 360.0, 49))
    ph, la = np.meshgrid(phi, lat)
    rx = HEAD_RADII[0] * 1.045
    ry = HEAD_RADII[1] * 1.045
    rz = HEAD_RADII[2] * 1.040
    x = rx * np.cos(la) * np.sin(ph)
    y = HEAD_CENTER[1] + ry * np.cos(la) * np.cos(ph)
    z = HEAD_CENTER[2] + rz * np.sin(la)
    verts = np.stack([x, y, z], axis=-1).reshape(-1, 3).astype(np.float32)
    all_faces = _grid_faces(len(lat), len(phi))
    faces = []
    for face in all_faces:
        c = verts[face].mean(axis=0)
        # keep the face/forehead open; bangs cover it
        if c[1] < 0 and c[2] < HEAD_CENTER[2] + 0.050 and abs(c[0]) < 0.080:
            continue
        faces.append(face)
    faces = np.asarray(faces, np.int32)
    alpha, feature = _solid_atlas(hair_color)
    return ResidualLayer(
        layer_id="L00_hair_back", part_id=15, render_order=LAYER_ORDER.index("L00_hair_back"),
        depth_offset=LAYER_DEPTH_OFFSET["L00_hair_back"], thickness=LAYER_THICKNESS["L00_hair_back"],
        verts=verts, faces=faces, uv=np.zeros((len(verts), 2), np.float32),
        alpha_map=alpha, feature_map=feature,
        face_part=np.full(len(faces), 15, np.uint8), anchor="head",
        anchor_point=HEAD_PIVOT.astype(np.float32), weights=np.ones(len(verts), np.float32),
        bbox_px=None, atlas_name="L00_hair_back.png",
        meta={"mode": "procedural_scalp_cap"},
    )


def ear_fan(
    *,
    ctx: HeadContext,
    labels: np.ndarray,
    color_full: np.ndarray,
    color_scale: float,
    mask: np.ndarray,
    part_id: int,
    side: str,
    atlas_size: int = 256,
) -> ResidualLayer:
    mask = ndi.binary_closing(mask, iterations=2)
    mask = ndi.binary_fill_holes(mask)
    mask = ndi.binary_dilation(mask, iterations=2)
    bbox = mask_bbox(mask, pad=2)
    x0, y0, x1, y1 = bbox
    cols, rows = 28, 22
    xs = np.linspace(x0, x1 - 1, cols)
    ys = np.linspace(y0, y1 - 1, rows)
    gx, gy = np.meshgrid(xs, ys)
    sign = 1.0 if side == "L" else -1.0
    # inner edge is the edge closest to the face centre
    if side == "L":
        t = (gx - x0) / max(1.0, x1 - 1 - x0)
    else:
        t = (x1 - 1 - gx) / max(1.0, x1 - 1 - x0)
    s = (gy - y0) / max(1.0, y1 - 1 - y0)
    anchor = np.asarray([sign * 0.105, -0.120, 1.545], dtype=np.float64)
    outward = np.asarray([sign * 0.92, -0.39, 0.0], dtype=np.float64)
    outward /= np.linalg.norm(outward)
    up = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
    normal = np.cross(up, outward)
    normal /= np.linalg.norm(normal)
    world = (
        anchor[None, None, :]
        + (t[..., None] * 0.160) * outward[None, None, :]
        + ((0.5 - s[..., None]) * 0.115) * up[None, None, :]
        + (-0.018 * t[..., None] ** 2) * np.asarray([0.0, 1.0, 0.0])[None, None, :]
    )
    front = (world + normal[None, None, :] * 0.002).reshape(-1, 3).astype(np.float32)
    back = (world - normal[None, None, :] * 0.002).reshape(-1, 3).astype(np.float32)
    alpha, color_atlas, crop = atlas_from_mask(
        mask, color_full, bbox, size=atlas_size, color_scale=color_scale
    )
    small = np.asarray(
        Image.fromarray((crop > 0.5).astype(np.uint8) * 255).resize((cols, rows), Image.NEAREST)
    ) > 0
    ff, centroids = [], []
    for i in range(rows - 1):
        for j in range(cols - 1):
            if small[i, j] or small[i + 1, j] or small[i, j + 1] or small[i + 1, j + 1]:
                a = i * cols + j
                ff.append((a, a + 1, a + cols + 1))
                ff.append((a, a + cols + 1, a + cols))
                centroids.extend([(i + 0.5, j + 0.5), (i + 0.5, j + 0.5)])
    ff = np.asarray(ff, dtype=np.int32)
    n = len(front)
    faces = np.concatenate([ff, ff[:, ::-1] + n], axis=0)
    verts = np.concatenate([front, back], axis=0)
    uv = np.stack([(gx - x0) / max(1.0, x1 - 1 - x0), (gy - y0) / max(1.0, y1 - 1 - y0)], -1).reshape(-1, 2)
    uv = np.concatenate([uv, uv], axis=0).astype(np.float32)
    face_part = _part_for_faces(labels, bbox, np.asarray(centroids), allowed=(part_id,), default=part_id)
    face_part = np.concatenate([face_part, face_part], axis=0)
    return ResidualLayer(
        layer_id=f"L0{4 if side == 'R' else 5}_ear_fin_{side}",
        part_id=part_id,
        render_order=LAYER_ORDER.index(f"L0{4 if side == 'R' else 5}_ear_fin_{side}"),
        depth_offset=LAYER_DEPTH_OFFSET[f"L0{4 if side == 'R' else 5}_ear_fin_{side}"],
        thickness=LAYER_THICKNESS[f"L0{4 if side == 'R' else 5}_ear_fin_{side}"],
        verts=verts,
        faces=faces,
        uv=uv,
        alpha_map=alpha,
        feature_map=np.moveaxis(color_atlas, -1, 0),
        face_part=face_part,
        anchor="head",
        anchor_point=HEAD_PIVOT.astype(np.float32),
        weights=np.ones(len(verts), np.float32),
        bbox_px=tuple(float(v) for v in bbox),
        atlas_name=f"L0{4 if side == 'R' else 5}_ear_fin_{side}.png",
        meta={"mode": "tilted_fan_shell", "side": side, "thickness": 0.004},
    )


def headband_band(ctx: HeadContext) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    theta = np.linspace(0.0, 2 * np.pi, 65)
    zs = np.asarray([1.600, 1.630, 1.660], dtype=np.float64)
    verts = []
    for z in zs:
        s = math.sqrt(max(0.02, 1.0 - ((z - HEAD_CENTER[2]) / HEAD_RADII[2]) ** 2))
        rx = HEAD_RADII[0] * s * 1.20
        ry = HEAD_RADII[1] * s * 1.20
        for th in theta:
            verts.append([rx * math.sin(th), HEAD_CENTER[1] - ry * math.cos(th), z])
    verts = np.asarray(verts, np.float32)
    faces = []
    for i in range(len(zs) - 1):
        for j in range(len(theta) - 1):
            a = i * len(theta) + j
            b = a + 1
            c = a + len(theta) + 1
            d = a + len(theta)
            faces.append((a, b, c))
            faces.append((a, c, d))
    faces = np.asarray(faces, np.int32)
    uv = np.zeros((len(verts), 2), np.float32)
    return verts, faces, uv


def build_canonical_residual(
    *,
    labels: np.ndarray,
    color_full: np.ndarray,
    b1_face_box: np.ndarray,
    ctx_head: HeadContext,
    ctx_body: HeadContext,
) -> list[ResidualLayer]:
    color_scale = color_full.shape[1] / labels.shape[1]
    affine_head = b1_to_base_affine(b1_face_box, ctx_head.face_bbox)
    affine_body = b1_to_base_affine(b1_face_box, ctx_body.face_bbox)
    hair_pixels = np.isin(labels, [15, 16, 17, 18])
    color_small = np.asarray(
        Image.fromarray(color_full).resize((labels.shape[1], labels.shape[0]), Image.LANCZOS)
    )
    hair_color = tuple(
        int(v) for v in np.median(color_small[hair_pixels], axis=0)
    ) if hair_pixels.any() else (20, 32, 64)

    layers: dict[str, ResidualLayer] = {}
    layers["L00_hair_back"] = hair_cap(ctx_head, hair_color)

    def shell(layer_id: str, part_ids: tuple[int, ...], default: int, mask: np.ndarray,
              ctx: HeadContext, affine, offset: float, thickness: float, atlas_size: int,
              proxy_center, proxy_radii, allowed) -> ResidualLayer:
        v, f, uv, alpha, feat, bbox, fpart = shell_from_mask(
            ctx=ctx, mask=mask, labels=labels, color_full=color_full,
            color_scale=color_scale, affine=affine, part_ids=part_ids,
            default_part=default, atlas_size=atlas_size, offset=offset,
            thickness=thickness, proxy_center=proxy_center, proxy_radii=proxy_radii,
            allowed_surface_parts=allowed, max_cells=30, layer_id=layer_id,
        )
        anchor = LAYER_ANCHORS[layer_id]
        return ResidualLayer(
            layer_id=layer_id, part_id=LAYER_PART_IDS[layer_id],
            render_order=LAYER_ORDER.index(layer_id),
            depth_offset=LAYER_DEPTH_OFFSET[layer_id],
            thickness=LAYER_THICKNESS[layer_id],
            verts=v, faces=f, uv=uv, alpha_map=alpha, feature_map=feat,
            face_part=fpart, anchor=anchor,
            anchor_point=(HEAD_PIVOT if anchor == "head" else BODY_CENTER).astype(np.float32),
            weights=np.ones(len(v), np.float32),
            bbox_px=tuple(float(x) for x in bbox),
            atlas_name=f"{layer_id}.png",
            meta={"mode": "curved_surface_shell", "parts": list(part_ids)},
        )

    layers["L07_hair_front"] = bangs_shell(
        labels=labels, color_full=color_full, color_scale=color_scale,
        mask=labels == 16,
    )
    layers["L02_hair_side_R"] = side_lock_ribbon(
        labels=labels, color_full=color_full, color_scale=color_scale,
        mask=labels == 18, part_id=18, side="R",
    )
    layers["L03_hair_side_L"] = side_lock_ribbon(
        labels=labels, color_full=color_full, color_scale=color_scale,
        mask=labels == 17, part_id=17, side="L",
    )
    layers["L04_ear_fin_R"] = ear_fan(
        ctx=ctx_head, labels=labels, color_full=color_full, color_scale=color_scale,
        mask=labels == 22, part_id=22, side="R",
    )
    layers["L05_ear_fin_L"] = ear_fan(
        ctx=ctx_head, labels=labels, color_full=color_full, color_scale=color_scale,
        mask=labels == 21, part_id=21, side="L",
    )

    hb = headband_ruffle_band(
        labels=labels, color_full=color_full, color_scale=color_scale,
        mask=np.isin(labels, [23, 24, 27]), ctx=ctx_head, affine=affine_head,
    )
    band_v, band_f, band_uv = headband_band(ctx_head)
    band_alpha, band_feat = _solid_atlas((240, 240, 228), size=8)
    hb.alpha_map[:8, :8] = band_alpha[:8, :8]
    hb.feature_map[:, :8, :8] = band_feat[:, :8, :8]
    n0 = len(hb.verts)
    hb.verts = np.concatenate([hb.verts, band_v], axis=0)
    hb.faces = np.concatenate([hb.faces, band_f + n0], axis=0)
    hb.uv = np.concatenate([hb.uv, np.full((len(band_v), 2), [2.0 / hb.alpha_map.shape[1], 2.0 / hb.alpha_map.shape[0]], np.float32)], axis=0)
    hb.face_part = np.concatenate([hb.face_part, np.full(len(band_f), 23, np.uint8)], axis=0)
    hb.weights = np.ones(len(hb.verts), np.float32)
    layers["L06_headband"] = hb

    # Clothes: procedural torso shell with the observed blouse as alpha.
    layers["L01_clothes"] = torso_shell(
        labels=labels, color_full=color_full, color_scale=color_scale,
        mask=np.isin(labels, [25, 26]), part_ids=(25, 26), default_part=25,
        ctx=ctx_body, affine=affine_body,
    )

    _clamp_layer(layers["L07_hair_front"], (1.555, 1.685), (-0.150, 0.030))
    _clamp_layer(layers["L06_headband"], (1.595, 1.690), (-0.150, 0.030))
    _clamp_layer(layers["L01_clothes"], (1.280, 1.485), (-0.210, 0.060))
    _clamp_layer(layers["L04_ear_fin_R"], (1.495, 1.610), (-0.130, 0.020))
    _clamp_layer(layers["L05_ear_fin_L"], (1.495, 1.610), (-0.130, 0.020))
    return [layers[name] for name in LAYER_ORDER]


def side_lock_ribbon(
    *,
    labels: np.ndarray,
    color_full: np.ndarray,
    color_scale: float,
    mask: np.ndarray,
    part_id: int,
    side: str,
    atlas_size: int = 512,
) -> ResidualLayer:
    mask = ndi.binary_closing(mask, iterations=2)
    mask = ndi.binary_fill_holes(mask)
    mask = ndi.binary_dilation(mask, iterations=3)
    bbox = mask_bbox(mask, pad=2)
    x0, y0, x1, y1 = bbox
    rows = 30
    ys = np.linspace(y0, y1 - 1, rows).astype(int)
    left, right = [], []
    for y in ys:
        xs = np.where(mask[y])[0]
        if len(xs) < 2:
            xs = np.where(mask[max(0, y - 3) : y + 4].any(axis=0))[0]
        if len(xs) < 2:
            left.append(np.nan)
            right.append(np.nan)
        else:
            left.append(float(xs.min()))
            right.append(float(xs.max()))
    left = np.asarray(left)
    right = np.asarray(right)
    # fill missing rows
    for arr in (left, right):
        good = np.isfinite(arr)
        if good.sum() >= 2:
            arr[~good] = np.interp(np.where(~good)[0], np.where(good)[0], arr[good])
        else:
            arr[:] = x0 if arr is left else x1
    sign = 1.0 if side == "L" else -1.0
    z_top, z_bottom = 1.625, 1.345
    z = np.linspace(z_top, z_bottom, rows)
    # map observed B1 x extents to a lateral ribbon width in metres
    widths = np.linspace(0.055, 0.014, rows)
    x_center = sign * (0.105 + 0.012 * (1.0 - (z - z_bottom) / (z_top - z_bottom)))
    verts_front, verts_back, uv_rows = [], [], []
    for i in range(rows):
        w = widths[i] * 0.5
        xl, xr = x_center[i] - w, x_center[i] + w
        y = -0.120 - 0.015 * (1.0 - abs(z[i] - 1.48) / 0.15) ** 2
        for x in (xl, xr):
            verts_front.append([x, y, z[i]])
            verts_back.append([x, y + 0.004, z[i]])
            uv_rows.append([(x - (x_center[i] - w)) / max(1e-6, 2 * w), (z_top - z[i]) / (z_top - z_bottom)])
    vf = np.asarray(verts_front, np.float32)
    vb = np.asarray(verts_back, np.float32)
    verts = np.concatenate([vf, vb], axis=0)
    faces = []
    for i in range(rows - 1):
        for j in range(2 - 1):
            a = i * 2 + j
            b = a + 1
            c = a + 2 + 1
            d = a + 2
            faces.append((a, b, c))
            faces.append((a, c, d))
    ff = np.asarray(faces, np.int32)
    n = len(vf)
    faces = np.concatenate([ff, ff[:, ::-1] + n], axis=0)
    uv = np.asarray(uv_rows, np.float32)
    uv = np.concatenate([uv, uv], axis=0)
    alpha, color_atlas, crop = atlas_from_mask(mask, color_full, bbox, size=atlas_size, color_scale=color_scale)
    face_part = np.full(len(faces), part_id, np.uint8)
    layer_id = f"L0{2 if side == 'R' else 3}_hair_side_{side}"
    return ResidualLayer(
        layer_id=layer_id, part_id=part_id, render_order=LAYER_ORDER.index(layer_id),
        depth_offset=LAYER_DEPTH_OFFSET[layer_id], thickness=LAYER_THICKNESS[layer_id],
        verts=verts, faces=faces, uv=uv, alpha_map=alpha,
        feature_map=np.moveaxis(color_atlas, -1, 0),
        face_part=face_part, anchor="head", anchor_point=HEAD_PIVOT.astype(np.float32),
        weights=np.ones(len(verts), np.float32),
        bbox_px=tuple(float(v) for v in bbox), atlas_name=f"{layer_id}.png",
        meta={"mode": "tapered_ribbon", "side": side, "rows": rows},
    )


def _clamp_layer(layer: ResidualLayer, z_range: tuple[float, float], y_range: tuple[float, float], x_range=None):
    layer.verts[:, 2] = np.clip(layer.verts[:, 2], *z_range)
    layer.verts[:, 1] = np.clip(layer.verts[:, 1], *y_range)
    if x_range is not None:
        layer.verts[:, 0] = np.clip(layer.verts[:, 0], *x_range)
    return layer


def torso_shell(
    *,
    labels: np.ndarray,
    color_full: np.ndarray,
    color_scale: float,
    mask: np.ndarray,
    part_ids: tuple[int, ...],
    default_part: int,
    ctx: HeadContext,
    affine,
    atlas_size: int = 512,
) -> ResidualLayer:
    mask = ndi.binary_closing(mask, iterations=3)
    mask = ndi.binary_fill_holes(mask)
    mask = ndi.binary_dilation(mask, iterations=2)
    bbox = mask_bbox(mask, pad=3)
    x0, y0, x1, y1 = bbox
    theta = np.deg2rad(np.linspace(-86.0, 86.0, 48))
    zs = np.linspace(1.280, 1.445, 20)
    tt, zz = np.meshgrid(theta, zs)
    rx, ry = 0.195, 0.118
    xs = rx * np.sin(tt)
    ys = -0.020 - ry * np.cos(tt)
    world = np.stack([xs, ys, zz], axis=-1)
    # Direct bbox mapping: lateral angle -> B1 x, torso z -> B1 y.
    x0b, y0b, x1b, y1b = bbox
    un = (xs / rx + 1.0) * 0.5
    vn = (1.445 - zz) / (1.445 - 1.280)
    bx = x0b + un * max(1, x1b - 1 - x0b)
    by = y0b + vn * max(1, y1b - 1 - y0b)
    lab = _sample_map(
        labels.astype(np.float32),
        np.clip(bx, 0, labels.shape[1] - 1),
        np.clip(by, 0, labels.shape[0] - 1),
    ).astype(int)
    hit = np.isin(lab, part_ids)
    alpha, color_atlas, crop = atlas_from_mask(mask, color_full, bbox, size=atlas_size, color_scale=color_scale, feather=1.6)
    keep = np.asarray(
        Image.fromarray((mask[y0:y1, x0:x1] * 255).astype(np.uint8)).resize(
            (atlas_size, atlas_size), Image.NEAREST
        )
    ) > 0
    color_atlas = color_atlas.copy()
    color_atlas[~keep] = np.asarray([225, 232, 242], dtype=np.uint8)
    alpha = ndi.gaussian_filter(alpha.astype(np.float32), 2.0)
    alpha[alpha < 12] = 0
    alpha = np.clip(alpha, 0, 255).astype(np.uint8)
    uv = np.stack([un, vn], -1)
    front = world.reshape(zz.shape + (3,))
    back = front + np.asarray([0.0, 0.006, 0.0], np.float32)
    verts = np.concatenate([front.reshape(-1, 3), back.reshape(-1, 3)], axis=0).astype(np.float32)
    uv = np.concatenate([uv.reshape(-1, 2), uv.reshape(-1, 2)], axis=0).astype(np.float32)
    ff = []
    centroids = []
    for i in range(len(zs) - 1):
        for j in range(len(theta) - 1):
            a = i * len(theta) + j
            ff.append((a, a + 1, a + len(theta) + 1))
            ff.append((a, a + len(theta) + 1, a + len(theta)))
            centroids.extend([(i + 0.5, j + 0.5), (i + 0.5, j + 0.5)])
    if not ff:
        for i in range(len(zs) - 1):
            for j in range(len(theta) - 1):
                a = i * len(theta) + j
                ff.append((a, a + 1, a + len(theta) + 1))
                ff.append((a, a + len(theta) + 1, a + len(theta)))
                centroids.extend([(i + 0.5, j + 0.5), (i + 0.5, j + 0.5)])
    ff = np.asarray(ff, np.int32)
    n = front.reshape(-1, 3).shape[0]
    faces = np.concatenate([ff, ff[:, ::-1] + n], axis=0)
    face_part = _part_for_faces(labels, bbox, np.asarray(centroids), allowed=part_ids, default=default_part)
    face_part = np.concatenate([face_part, face_part], axis=0)
    return ResidualLayer(
        layer_id="L01_clothes", part_id=25, render_order=LAYER_ORDER.index("L01_clothes"),
        depth_offset=LAYER_DEPTH_OFFSET["L01_clothes"], thickness=LAYER_THICKNESS["L01_clothes"],
        verts=verts, faces=faces, uv=uv, alpha_map=alpha,
        feature_map=np.moveaxis(color_atlas, -1, 0), face_part=face_part,
        anchor="chest", anchor_point=BODY_CENTER.astype(np.float32),
        weights=np.ones(len(verts), np.float32), bbox_px=tuple(float(v) for v in bbox),
        atlas_name="L01_clothes.png", meta={"mode": "torso_shell", "parts": list(part_ids)},
    )


def headband_ruffle_band(
    *,
    labels: np.ndarray,
    color_full: np.ndarray,
    color_scale: float,
    mask: np.ndarray,
    ctx: HeadContext,
    affine,
    atlas_size: int = 512,
) -> ResidualLayer:
    bbox = mask_bbox(mask, pad=3)
    x0, y0, x1, y1 = bbox
    theta = np.deg2rad(np.linspace(-112.0, 112.0, 56))
    zs = np.linspace(1.600, 1.690, 12)
    tt, zz = np.meshgrid(theta, zs)
    s = np.sqrt(np.clip(1.0 - ((zz - HEAD_CENTER[2]) / HEAD_RADII[2]) ** 2, 0.05, 1.0))
    rx = HEAD_RADII[0] * s * 1.16
    ry = HEAD_RADII[1] * s * 1.16
    xs = rx * np.sin(tt)
    ys = HEAD_CENTER[1] - ry * np.cos(tt)
    world = np.stack([xs, ys, zz], axis=-1)
    x0b, y0b, x1b, y1b = bbox
    un = (tt - theta[0]) / (theta[-1] - theta[0])
    vn = (1.690 - zz) / (1.690 - 1.600)
    bx = x0b + un * max(1, x1b - 1 - x0b)
    by = y0b + vn * max(1, y1b - 1 - y0b)
    lab = _sample_map(
        labels.astype(np.float32),
        np.clip(bx, 0, labels.shape[1] - 1),
        np.clip(by, 0, labels.shape[0] - 1),
    ).astype(int)
    hit = np.isin(lab, [23, 24, 27])
    alpha, color_atlas, crop = atlas_from_mask(mask, color_full, bbox, size=atlas_size, color_scale=color_scale, feather=1.6)
    alpha = np.where(alpha > 8, 220, 0).astype(np.uint8)
    uv = np.stack([un, vn], -1)
    front = world.reshape(zz.shape + (3,))
    back = front + np.asarray([0.0, 0.006, 0.0], np.float32)
    verts = np.concatenate([front.reshape(-1, 3), back.reshape(-1, 3)], axis=0).astype(np.float32)
    uv = np.concatenate([uv.reshape(-1, 2), uv.reshape(-1, 2)], axis=0).astype(np.float32)
    ff, centroids = [], []
    for i in range(len(zs) - 1):
        for j in range(len(theta) - 1):
            a = i * len(theta) + j
            ff.append((a, a + 1, a + len(theta) + 1))
            ff.append((a, a + len(theta) + 1, a + len(theta)))
            centroids.extend([(i + 0.5, j + 0.5), (i + 0.5, j + 0.5)])
    if not ff:
        for i in range(len(zs) - 1):
            for j in range(len(theta) - 1):
                a = i * len(theta) + j
                ff.append((a, a + 1, a + len(theta) + 1))
                ff.append((a, a + len(theta) + 1, a + len(theta)))
                centroids.extend([(i + 0.5, j + 0.5), (i + 0.5, j + 0.5)])
    ff = np.asarray(ff, np.int32)
    n = front.reshape(-1, 3).shape[0]
    faces = np.concatenate([ff, ff[:, ::-1] + n], axis=0)
    face_part = _part_for_faces(labels, bbox, np.asarray(centroids), allowed=(23, 24, 27), default=23)
    face_part = np.concatenate([face_part, face_part], axis=0)
    return ResidualLayer(
        layer_id="L06_headband", part_id=23, render_order=LAYER_ORDER.index("L06_headband"),
        depth_offset=LAYER_DEPTH_OFFSET["L06_headband"], thickness=LAYER_THICKNESS["L06_headband"],
        verts=verts, faces=faces, uv=uv, alpha_map=alpha,
        feature_map=np.moveaxis(color_atlas, -1, 0), face_part=face_part,
        anchor="head", anchor_point=HEAD_PIVOT.astype(np.float32),
        weights=np.ones(len(verts), np.float32), bbox_px=tuple(float(v) for v in bbox),
        atlas_name="L06_headband.png", meta={"mode": "ruffle_band"},
    )


def bangs_shell(
    *,
    labels: np.ndarray,
    color_full: np.ndarray,
    color_scale: float,
    mask: np.ndarray,
    atlas_size: int = 512,
) -> ResidualLayer:
    mask = ndi.binary_closing(mask, iterations=2)
    mask = ndi.binary_fill_holes(mask)
    bbox = mask_bbox(mask, pad=2)
    x0, y0, x1, y1 = bbox
    cols, rows = 34, 18
    u = np.linspace(0.0, 1.0, cols)
    v = np.linspace(0.0, 1.0, rows)
    uu, vv = np.meshgrid(u, v)
    x = (uu - 0.5) * 0.245
    z = 1.585 + (1.0 - vv) * 0.090
    y = -0.118 - 0.030 * np.clip(np.abs(x) / 0.1225, 0, 1) ** 2
    front = np.stack([x, y, z], -1).reshape(-1, 3).astype(np.float32)
    back = front + np.asarray([0, 0.005, 0], np.float32)
    verts = np.concatenate([front, back], 0)
    uv = np.stack([uu, vv], -1).reshape(-1, 2).astype(np.float32)
    uv = np.concatenate([uv, uv], 0)
    ff = []
    for i in range(rows - 1):
        for j in range(cols - 1):
            a = i * cols + j
            ff.append((a, a + 1, a + cols + 1))
            ff.append((a, a + cols + 1, a + cols))
    ff = np.asarray(ff, np.int32)
    n = len(front)
    faces = np.concatenate([ff, ff[:, ::-1] + n], 0)
    alpha, color_atlas, crop = atlas_from_mask(mask, color_full, bbox, size=atlas_size, color_scale=color_scale, feather=1.0)
    
    return ResidualLayer(
        layer_id="L07_hair_front", part_id=16, render_order=LAYER_ORDER.index("L07_hair_front"),
        depth_offset=LAYER_DEPTH_OFFSET["L07_hair_front"], thickness=LAYER_THICKNESS["L07_hair_front"],
        verts=verts, faces=faces, uv=uv, alpha_map=alpha,
        feature_map=np.moveaxis(color_atlas, -1, 0),
        face_part=np.full(len(faces), 16, np.uint8), anchor="head",
        anchor_point=HEAD_PIVOT.astype(np.float32), weights=np.ones(len(verts), np.float32),
        bbox_px=tuple(float(v) for v in bbox), atlas_name="L07_hair_front.png",
        meta={"mode": "forehead_fringe_shell"},
    )
