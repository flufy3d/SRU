"""Build a residual-v1 asset (cards + shells) from automatic masks.

The canonical reference is the B1 Mingyue image (``mingyue_b1_final.png``).
It is segmented with the same automatic pipeline as the H3 clips; the
resulting part masks are the only source of layer alpha.  Geometry is a
deliberately simple head/chest proxy: curved shells and cards whose job is to
get layer order, depth, alpha and occlusion right at +/-30 degrees, not final
hair quality.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from nru.segmentation.config import SegmentConfig
from nru.segmentation.face import FaceGeometry, YuNetFaceDetector, sha256_file
from nru.segmentation.foreground import AnimeSegmenter
from nru.segmentation.segmenter import segment_frame

from .canonical import HEAD_PIVOT
from .schema import (
    LAYER_ANCHORS,
    LAYER_DEPTH_OFFSET,
    LAYER_ORDER,
    LAYER_PART_IDS,
    LAYER_THICKNESS,
    LDI_K,
    RESIDUAL_VERSION,
    ResidualAsset,
    ResidualLayer,
)

try:  # shared base constants (agent A); fall back to the same values
    from nru.base.anime_head import HEAD_CENTER, HEAD_RADII
except Exception:  # pragma: no cover
    HEAD_CENTER = np.asarray([0.0, -0.018, 1.556], dtype=np.float64)
    HEAD_RADII = np.asarray([0.096, 0.106, 0.116], dtype=np.float64)

HEAD_CZ = float(HEAD_CENTER[2])
HEAD_RX, HEAD_RY, HEAD_RZ = [float(v) for v in HEAD_RADII]

#: Anchor points in rest-world metres.
ANCHOR_HEAD = np.asarray([0.0, -0.018, 1.556], dtype=np.float32)
ANCHOR_CHEST = np.asarray([0.0, -0.020, 1.400], dtype=np.float32)


@dataclass
class ReferenceSegmentation:
    image: np.ndarray  # RGB uint8 at reference resolution
    labels: np.ndarray  # (H,W) uint8 at reference resolution
    face: FaceGeometry
    fg: np.ndarray  # (H,W) float32
    meta: dict


# ---------------------------------------------------------------------------
# Reference segmentation
# ---------------------------------------------------------------------------


def ensure_reference(
    config: SegmentConfig,
    *,
    out_dir: Path | None = None,
    resolution: int = 1024,
    force: bool = False,
) -> ReferenceSegmentation:
    """Segment the B1 reference automatically and cache it under data/residual."""
    out_dir = out_dir or (config.project_root / "data/residual/mingyue/reference")
    out_dir.mkdir(parents=True, exist_ok=True)
    labels_path = out_dir / "part_labels.npy"
    meta_path = out_dir / "meta.json"
    source = config.project_root / "data/teacher/b1/final/mingyue_b1_final.png"
    if labels_path.is_file() and meta_path.is_file() and not force:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if int(meta.get("resolution", 0)) == resolution:
            image = np.asarray(
                Image.open(source).convert("RGB").resize(
                    (resolution, resolution), Image.LANCZOS
                )
            )
            labels = np.load(labels_path)
            detector = YuNetFaceDetector(config.face_model, config.face_input, config.face_conf)
            detection, _ = detector.detect(Image.fromarray(image))
            if detection is None:
                raise RuntimeError("B1 reference: YuNet lost the cached face")
            geom = FaceGeometry(detection, resolution, resolution)
            fg_path = out_dir / "foreground.npy"
            fg = (
                np.load(fg_path).astype(np.float32)
                if fg_path.is_file()
                else np.ones((resolution, resolution), dtype=np.float32)
            )
            return ReferenceSegmentation(image, labels, geom, fg, meta)

    image_full = Image.open(source).convert("RGB")
    image = np.asarray(image_full.resize((resolution, resolution), Image.LANCZOS))
    detector = YuNetFaceDetector(config.face_model, config.face_input, config.face_conf)
    detection, _ = detector.detect(Image.fromarray(image))
    if detection is None:
        raise RuntimeError("B1 reference: YuNet found no face")
    geom = FaceGeometry(detection, resolution, resolution)
    segmenter = AnimeSegmenter(config.anime_seg_model, config.anime_seg_input)
    fg = segmenter.predict(image)
    segmentation = segment_frame(image, fg, geom, config)
    labels = segmentation.part_map
    np.save(labels_path, labels)
    np.save(out_dir / "foreground.npy", (fg * 255).astype(np.uint8))
    meta = {
        "version": "reference-seg-v1",
        "source": str(source.relative_to(config.project_root)).replace("\\", "/"),
        "source_sha256": sha256_file(source),
        "resolution": resolution,
        "face_box": [float(v) for v in detection.box],
        "yaw_proxy": float(geom.yaw_proxy),
        "roll_deg": float(geom.roll_deg),
        "part_fractions": {
            str(pid): float((labels == pid).mean())
            for pid in np.unique(labels)
            if int(pid) != 0
        },
        "model": {
            "foreground": str(config.anime_seg_model),
            "foreground_sha256": sha256_file(config.anime_seg_model),
            "face": str(config.face_model),
            "face_sha256": sha256_file(config.face_model),
        },
        "no_manual_masks": True,
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return ReferenceSegmentation(image, labels, geom, fg, meta)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def _head_surface_y(x: np.ndarray, z: np.ndarray, *, back: bool) -> np.ndarray:
    nx = x / HEAD_RX
    nz = (z - HEAD_CZ) / HEAD_RZ
    r2 = np.clip(1.0 - nx * nx - nz * nz, 0.02, 1.0)
    y = HEAD_RY * np.sqrt(r2)
    return y if back else -y


def _grid_faces(rows: int, cols: int) -> np.ndarray:
    faces = []
    for i in range(rows - 1):
        for j in range(cols - 1):
            a = i * cols + j
            b = a + 1
            c = a + cols + 1
            d = a + cols
            faces.append((a, b, c))
            faces.append((a, c, d))
    return np.asarray(faces, dtype=np.int32)


def _mask_bbox(mask: np.ndarray, pad: int = 2) -> tuple[int, int, int, int]:
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    y0, y1 = np.where(rows)[0][[0, -1]]
    x0, x1 = np.where(cols)[0][[0, -1]]
    height, width = mask.shape
    return (
        max(0, int(x0) - pad),
        max(0, int(y0) - pad),
        min(width, int(x1) + 1 + pad),
        min(height, int(y1) + 1 + pad),
    )


def _atlas_from_mask(
    mask: np.ndarray,
    color: np.ndarray,
    bbox: tuple[int, int, int, int],
    *,
    size: int,
    color_scale: float,
    feather: float = 0.8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return alpha (uint8), color (3,A,A uint8), and a crop of the label map."""
    x0, y0, x1, y1 = bbox
    crop = mask[y0:y1, x0:x1].astype(np.float32)
    crop_img = Image.fromarray(np.clip(crop * 255, 0, 255).astype(np.uint8))
    alpha = np.asarray(crop_img.resize((size, size), Image.BILINEAR), dtype=np.float32)
    if feather > 0:
        alpha = ndi.gaussian_filter(alpha, feather)
    alpha = np.clip(alpha, 0, 255)
    alpha[alpha < 8] = 0
    # Colour crop from the full-resolution reference; bbox is in the
    # segmentation resolution, so scale the coordinates.
    cx0, cy0, cx1, cy1 = [int(round(v * color_scale)) for v in bbox]
    color_crop = color[cy0:cy1, cx0:cx1]
    color_atlas = np.asarray(
        Image.fromarray(color_crop).resize((size, size), Image.LANCZOS)
    )
    return alpha.astype(np.uint8), color_atlas.astype(np.uint8), (crop * 255.0).astype(np.float32)


def _make_grid_card(
    bbox: tuple[int, int, int, int],
    *,
    ref: ReferenceSegmentation,
    max_cells: int = 40,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
    """Pixel-coordinate grid for a bbox; returns xs, ys, u, v, (rows, cols)."""
    x0, y0, x1, y1 = bbox
    width = max(2, x1 - x0)
    height = max(2, y1 - y0)
    aspect = width / max(1, height)
    if aspect >= 1:
        cols = min(max_cells, max(8, width // 6))
        rows = max(8, int(round(cols / aspect)))
    else:
        rows = min(max_cells, max(8, height // 6))
        cols = max(8, int(round(rows * aspect)))
    xs = np.linspace(x0, x1 - 1, cols, dtype=np.float32)
    ys = np.linspace(y0, y1 - 1, rows, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(xs, ys)
    u = (grid_x - x0) / max(1.0, (x1 - 1 - x0))
    v = (grid_y - y0) / max(1.0, (y1 - 1 - y0))
    return grid_x, grid_y, u, v, (rows, cols)


def _faces_in_mask(
    crop: np.ndarray, rows: int, cols: int, threshold: float = 0.02
) -> tuple[np.ndarray, np.ndarray]:
    """Faces whose four corners intersect the mask; returns faces, face_pixels."""
    mask = crop > threshold * 255.0
    mask_img = Image.fromarray((mask * 255).astype(np.uint8)).resize(
        (cols, rows), Image.NEAREST
    )
    small = np.asarray(mask_img) > 0
    faces = []
    centroids = []
    for i in range(rows - 1):
        for j in range(cols - 1):
            corners = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]
            if any(small[c] for c in corners):
                a = i * cols + j
                b = a + 1
                c = a + cols + 1
                d = a + cols
                faces.append((a, b, c))
                faces.append((a, c, d))
                centroids.append((i + 0.5, j + 0.5))
                centroids.append((i + 0.5, j + 0.5))
    faces_arr = np.asarray(faces, dtype=np.int32)
    centroids_arr = np.asarray(centroids, dtype=np.float32)
    return faces_arr, centroids_arr


def _part_for_faces(
    labels: np.ndarray,
    bbox: tuple[int, int, int, int],
    centroids: np.ndarray,
    *,
    allowed: tuple[int, ...],
    default: int,
) -> np.ndarray:
    x0, y0, x1, y1 = bbox
    height, width = labels.shape
    out = np.full(len(centroids), default, dtype=np.uint8)
    for index, (cy, cx) in enumerate(centroids):
        px = int(round(x0 + cx / max(1, (x1 - x0 - 1)) * (x1 - x0 - 1)))
        py = int(round(y0 + cy / max(1, (y1 - y0 - 1)) * (y1 - y0 - 1)))
        # Prefer the exact face-centre label; fall back to a small window
        # majority when the centre is transparent/unknown.
        centre_label = int(labels[py, px])
        if centre_label in allowed:
            out[index] = centre_label
            continue
        window = labels[max(0, py - 2) : min(height, py + 3), max(0, px - 2) : min(width, px + 3)]
        values, counts = np.unique(window, return_counts=True)
        best, best_count = default, 0
        for value, count in zip(values, counts):
            if int(value) in allowed and count > best_count:
                best = int(value)
                best_count = int(count)
        out[index] = best
    return out


# ---------------------------------------------------------------------------
# Layer builders
# ---------------------------------------------------------------------------


def _world_xy(
    ref: ReferenceSegmentation, px: np.ndarray, py: np.ndarray, *, scale: float
) -> tuple[np.ndarray, np.ndarray]:
    x = (px - ref.face.fcx) * scale
    z = HEAD_CZ + (ref.face.fcy - py) * scale
    return x.astype(np.float32), z.astype(np.float32)


def _layer_from_shell(
    *,
    layer_id: str,
    part_id: int,
    render_order: int,
    ref: ReferenceSegmentation,
    labels: np.ndarray,
    part_ids: tuple[int, ...],
    color: np.ndarray,
    color_scale: float,
    mode: str,
    atlas_size: int,
    scale: float,
    depth_offset: float,
    thickness: float,
    anchor: str,
) -> ResidualLayer:
    mask = np.isin(labels, part_ids)
    if not mask.any():
        raise ValueError(f"{layer_id}: empty mask for parts {part_ids}")
    bbox = _mask_bbox(mask, pad=3)
    alpha, color_atlas, crop = _atlas_from_mask(
        mask, color, bbox, size=atlas_size, color_scale=color_scale
    )
    grid_x, grid_y, u, v, (rows, cols) = _make_grid_card(
        bbox, ref=ref, max_cells=30 if atlas_size >= 512 else 22
    )
    x, z = _world_xy(ref, grid_x, grid_y, scale=scale)
    if mode == "back":
        # Hair volume is larger than the skull; scale the shell outwards so the
        # base head cannot poke through at 3/4.
        x = x * 1.085
        z = HEAD_CZ + (z - HEAD_CZ) * 1.055
        y = _head_surface_y(x, z, back=True) + 0.030
    elif mode in ("front", "front_flat"):
        if mode == "front":
            x = x * 1.035
            z = HEAD_CZ + (z - HEAD_CZ) * 1.020
            y = _head_surface_y(x, z, back=False) - 0.008
        else:
            if layer_id == "L06_headband":
                # Lower the B1-sized band onto the proxy skull; B1 framing is
                # tighter than the shared head, so the raw z would float.
                x = x * 0.96
                z = HEAD_CZ + (z - HEAD_CZ) * 0.86
            y = np.full_like(x, -0.130, dtype=np.float32)
    elif mode == "side":
        # Side locks sit in front of the chest but outside the face.
        y = np.full_like(x, -0.085, dtype=np.float32)
        y -= 0.015 * np.clip(np.abs(x) / HEAD_RX, 0, 1.2)
    elif mode == "ear":
        y = np.full_like(x, -0.050, dtype=np.float32)
        x = x + np.sign(x) * 0.010
    else:
        raise ValueError(f"unknown shell mode {mode}")
    verts = np.stack([x, y, z], axis=-1).reshape(-1, 3).astype(np.float32)
    uv = np.stack([u, v], axis=-1).reshape(-1, 2).astype(np.float32)
    faces, centroids = _faces_in_mask(crop, rows, cols)
    if len(faces) == 0:
        raise ValueError(f"{layer_id}: no faces")
    face_part = _part_for_faces(
        labels, bbox, centroids, allowed=part_ids, default=part_id
    )
    weights = np.ones(len(verts), dtype=np.float32)
    anchor_point = ANCHOR_HEAD if anchor == "head" else ANCHOR_CHEST
    return ResidualLayer(
        layer_id=layer_id,
        part_id=part_id,
        render_order=render_order,
        depth_offset=depth_offset,
        thickness=thickness,
        verts=verts,
        faces=faces,
        uv=uv,
        alpha_map=alpha,
        feature_map=np.moveaxis(color_atlas, -1, 0).astype(np.uint8),
        face_part=face_part,
        anchor=anchor,
        anchor_point=anchor_point,
        weights=weights,
        bbox_px=tuple(float(v) for v in bbox),
        atlas_name=f"{layer_id}.png",
        meta={
            "mode": mode,
            "parts": list(part_ids),
            "bbox_px": [int(v) for v in bbox],
            "grid": [int(rows), int(cols)],
            "coverage": float(mask.mean()),
        },
    )


def _make_ear_layer(
    *,
    layer_id: str,
    part_id: int,
    render_order: int,
    ref: ReferenceSegmentation,
    labels: np.ndarray,
    part_ids: tuple[int, ...],
    color: np.ndarray,
    color_scale: float,
    atlas_size: int,
    scale: float,
    depth_offset: float,
    thickness: float,
    side: str,
) -> ResidualLayer:
    mask = np.isin(labels, part_ids)
    if not mask.any():
        raise ValueError(f"{layer_id}: empty ear mask")
    bbox = _mask_bbox(mask, pad=3)
    alpha, color_atlas, crop = _atlas_from_mask(
        mask, color, bbox, size=atlas_size, color_scale=color_scale
    )
    grid_x, grid_y, u, v, (rows, cols) = _make_grid_card(bbox, ref=ref, max_cells=22)
    x, z = _world_xy(ref, grid_x, grid_y, scale=scale)
    sign = 1.0 if side == "L" else -1.0
    # A fin card tilted outward/forward so it is visible at 0 and +/-30 deg.
    center = np.asarray([sign * 0.105, -0.115, HEAD_CZ + 0.015], dtype=np.float32)
    right = np.asarray([sign * 0.86, -0.51, 0.0], dtype=np.float32)
    right /= np.linalg.norm(right)
    up = np.asarray([0.0, 0.0, 1.0], dtype=np.float32)
    width = 0.120
    height = 0.082
    # local coordinates from the mask bbox so the texture is not stretched
    lu = (grid_x - grid_x.min()) / max(1e-6, grid_x.max() - grid_x.min())
    lv = (grid_y - grid_y.min()) / max(1e-6, grid_y.max() - grid_y.min())
    verts = (
        center[None, None, :]
        + (lu[..., None] - 0.5) * width * right[None, None, :]
        + (0.5 - lv[..., None]) * height * up[None, None, :]
    ).reshape(-1, 3)
    uv = np.stack([u, v], axis=-1).reshape(-1, 2).astype(np.float32)
    faces, centroids = _faces_in_mask(crop, rows, cols)
    face_part = _part_for_faces(labels, bbox, centroids, allowed=part_ids, default=part_id)
    return ResidualLayer(
        layer_id=layer_id,
        part_id=part_id,
        render_order=render_order,
        depth_offset=depth_offset,
        thickness=thickness,
        verts=verts.astype(np.float32),
        faces=faces,
        uv=uv,
        alpha_map=alpha,
        feature_map=np.moveaxis(color_atlas, -1, 0).astype(np.uint8),
        face_part=face_part,
        anchor="head",
        anchor_point=ANCHOR_HEAD,
        weights=np.ones(len(verts), dtype=np.float32),
        bbox_px=tuple(float(v) for v in bbox),
        atlas_name=f"{layer_id}.png",
        meta={"mode": "ear_tilted_card", "parts": list(part_ids), "side": side},
    )


def _make_headband_layer(
    *,
    ref: ReferenceSegmentation,
    labels: np.ndarray,
    color: np.ndarray,
    color_scale: float,
    atlas_size: int,
    scale: float,
) -> ResidualLayer:
    part_ids = (23, 24, 27)
    mask = np.isin(labels, part_ids)
    if not mask.any():
        raise ValueError("headband layer: empty mask")
    bbox = _mask_bbox(mask, pad=3)
    alpha, color_atlas, crop = _atlas_from_mask(
        mask, color, bbox, size=atlas_size, color_scale=color_scale
    )
    x0, y0, x1, y1 = bbox
    # Band: cylindrical strip around the upper head, front half.
    theta = np.deg2rad(np.linspace(-105.0, 105.0, 48))
    zs = np.linspace(
        HEAD_CZ + (ref.face.fcy - (y0 + 0.15 * (y1 - y0))) * scale,
        HEAD_CZ + (ref.face.fcy - (y0 + 0.95 * (y1 - y0))) * scale,
        12,
    )
    tt, zz = np.meshgrid(theta, zs)
    rx = HEAD_RX * 1.045
    ry = HEAD_RY * 1.045
    band_x = rx * np.sin(tt)
    band_y = -ry * np.cos(tt)
    band_z = zz
    # UV via the B1 pixel projection.
    px = ref.face.fcx + band_x / scale
    py = ref.face.fcy - (band_z - HEAD_CZ) / scale
    u = (px - x0) / max(1.0, x1 - 1 - x0)
    v = (py - y0) / max(1.0, y1 - 1 - y0)
    band_verts = np.stack([band_x, band_y, band_z], axis=-1).reshape(-1, 3)
    band_uv = np.stack([u, v], axis=-1).reshape(-1, 2)
    band_faces = _grid_faces(len(zs), len(theta))
    # Keep only faces whose UV centre lies inside the alpha atlas.
    valid = []
    for face in band_faces:
        uu = band_uv[face, 0].mean()
        vv = band_uv[face, 1].mean()
        if 0 <= uu < 1 and 0 <= vv < 1:
            if alpha[
                min(alpha.shape[0] - 1, int(vv * alpha.shape[0])),
                min(alpha.shape[1] - 1, int(uu * alpha.shape[1])),
            ] > 12:
                valid.append(face)
    if not valid:
        raise ValueError("headband layer: band produced no valid faces")
    band_faces = np.asarray(valid, dtype=np.int32)
    # Ruffle: a second, slightly forward shell with the same UVs, offset in y.
    ruffle_verts = band_verts.copy()
    ruffle_verts[:, 1] -= 0.008
    ruffle_verts[:, 2] += 0.002 * np.sin(18.0 * band_uv[:, 0] * np.pi)
    verts = np.concatenate([band_verts, ruffle_verts], axis=0).astype(np.float32)
    uv = np.concatenate([band_uv, band_uv], axis=0).astype(np.float32)
    faces = np.concatenate([band_faces, band_faces + len(band_verts)], axis=0)
    face_part = np.full(len(faces), 23, dtype=np.uint8)
    # Assign trim/accessory faces by the label under the UV.
    for index, face in enumerate(faces):
        uu = float(np.clip(uv[face, 0].mean(), 0, 0.999))
        vv = float(np.clip(uv[face, 1].mean(), 0, 0.999))
        px_i = int(round(x0 + uu * (x1 - 1 - x0)))
        py_i = int(round(y0 + vv * (y1 - 1 - y0)))
        window = labels[
            max(0, py_i - 2) : min(labels.shape[0], py_i + 3),
            max(0, px_i - 2) : min(labels.shape[1], px_i + 3),
        ]
        values, counts = np.unique(window, return_counts=True)
        best, best_count = 23, 0
        for value, count in zip(values, counts):
            if int(value) in part_ids and count > best_count:
                best, best_count = int(value), int(count)
        face_part[index] = best
    return ResidualLayer(
        layer_id="L06_headband",
        part_id=23,
        render_order=LAYER_ORDER.index("L06_headband"),
        depth_offset=LAYER_DEPTH_OFFSET["L06_headband"],
        thickness=LAYER_THICKNESS["L06_headband"],
        verts=verts,
        faces=faces.astype(np.int32),
        uv=uv,
        alpha_map=alpha,
        feature_map=np.moveaxis(color_atlas, -1, 0).astype(np.uint8),
        face_part=face_part,
        anchor="head",
        anchor_point=ANCHOR_HEAD,
        weights=np.ones(len(verts), dtype=np.float32),
        bbox_px=tuple(float(v) for v in bbox),
        atlas_name="L06_headband.png",
        meta={"mode": "band_plus_ruffle", "parts": list(part_ids)},
    )


def _make_clothes_layer(
    *,
    ref: ReferenceSegmentation,
    labels: np.ndarray,
    color: np.ndarray,
    color_scale: float,
    atlas_size: int,
    scale: float,
) -> ResidualLayer:
    part_ids = (25, 26)
    mask = np.isin(labels, part_ids)
    if not mask.any():
        raise ValueError("clothes layer: empty mask")
    bbox = _mask_bbox(mask, pad=3)
    alpha, color_atlas, crop = _atlas_from_mask(
        mask, color, bbox, size=atlas_size, color_scale=color_scale
    )
    x0, y0, x1, y1 = bbox
    # Coarse shoulder/chest shell: cylindrical front around the torso.
    theta = np.deg2rad(np.linspace(-98.0, 98.0, 44))
    z_top = HEAD_CZ + (ref.face.fcy - y0) * scale
    z_bottom = HEAD_CZ + (ref.face.fcy - y1) * scale
    # Keep the collar below the chin; the B1 crop includes the high ruffled
    # collar, but the shared proxy chin sits slightly higher.
    z_top = min(z_top, HEAD_CZ - 0.078)
    zs = np.linspace(z_top, z_bottom, 18)
    tt, zz = np.meshgrid(theta, zs)
    rx = 0.185
    ry = 0.115
    xs = rx * np.sin(tt)
    ys = -0.020 - ry * np.cos(tt)
    verts = np.stack([xs, ys, zz], axis=-1).reshape(-1, 3)
    px = ref.face.fcx + xs / scale
    py = ref.face.fcy - (zz - HEAD_CZ) / scale
    u = (px - x0) / max(1.0, x1 - 1 - x0)
    v = (py - y0) / max(1.0, y1 - 1 - y0)
    uv = np.stack([u, v], axis=-1).reshape(-1, 2)
    faces = _grid_faces(len(zs), len(theta))
    valid = []
    for face in faces:
        uu = float(uv[face, 0].mean())
        vv = float(uv[face, 1].mean())
        if 0 <= uu < 1 and 0 <= vv < 1:
            if alpha[
                min(alpha.shape[0] - 1, int(vv * alpha.shape[0])),
                min(alpha.shape[1] - 1, int(uu * alpha.shape[1])),
            ] > 10:
                valid.append(face)
    faces = np.asarray(valid, dtype=np.int32)
    if len(faces) == 0:
        raise ValueError("clothes layer: no faces")
    face_part = np.full(len(faces), 25, dtype=np.uint8)
    for index, face in enumerate(faces):
        uu = float(np.clip(uv[face, 0].mean(), 0, 0.999))
        vv = float(np.clip(uv[face, 1].mean(), 0, 0.999))
        px_i = int(round(x0 + uu * (x1 - 1 - x0)))
        py_i = int(round(y0 + vv * (y1 - 1 - y0)))
        window = labels[
            max(0, py_i - 2) : min(labels.shape[0], py_i + 3),
            max(0, px_i - 2) : min(labels.shape[1], px_i + 3),
        ]
        values, counts = np.unique(window, return_counts=True)
        best, best_count = 25, 0
        for value, count in zip(values, counts):
            if int(value) in part_ids and count > best_count:
                best, best_count = int(value), int(count)
        face_part[index] = best
    return ResidualLayer(
        layer_id="L01_clothes",
        part_id=25,
        render_order=LAYER_ORDER.index("L01_clothes"),
        depth_offset=LAYER_DEPTH_OFFSET["L01_clothes"],
        thickness=LAYER_THICKNESS["L01_clothes"],
        verts=verts.astype(np.float32),
        faces=faces.astype(np.int32),
        uv=uv.astype(np.float32),
        alpha_map=alpha,
        feature_map=np.moveaxis(color_atlas, -1, 0).astype(np.uint8),
        face_part=face_part,
        anchor="chest",
        anchor_point=ANCHOR_CHEST,
        weights=np.ones(len(verts), dtype=np.float32),
        bbox_px=tuple(float(v) for v in bbox),
        atlas_name="L01_clothes.png",
        meta={"mode": "torso_shell", "parts": list(part_ids)},
    )


# ---------------------------------------------------------------------------
# Assembly / metrics
# ---------------------------------------------------------------------------


def _resampled_layer_mask(layer: ResidualLayer, bbox: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = [int(round(v)) for v in bbox]
    width = max(1, x1 - x0)
    height = max(1, y1 - y0)
    alpha = np.asarray(
        Image.fromarray(layer.alpha_map).resize((width, height), Image.BILINEAR),
        dtype=np.float32,
    )
    return alpha > 127.0


def coverage_metrics(
    ref: ReferenceSegmentation, asset: ResidualAsset
) -> dict:
    labels = ref.labels
    face = labels == 2
    face_area = max(1, int(face.sum()))
    per_layer = {}
    union_res = np.zeros_like(labels, dtype=bool)
    union_ref = np.zeros_like(labels, dtype=bool)
    face_occlusion = 0
    for layer in asset.layers:
        if layer.bbox_px is None:
            continue
        bbox = tuple(int(round(v)) for v in layer.bbox_px)
        x0, y0, x1, y1 = bbox
        pred = _resampled_layer_mask(layer, bbox)
        ref_mask = np.isin(labels[y0:y1, x0:x1], layer.meta.get("parts", [layer.part_id]))
        inter = np.logical_and(pred, ref_mask).sum()
        union = np.logical_or(pred, ref_mask).sum()
        iou = float(inter / union) if union else 1.0
        per_layer[layer.layer_id] = {
            "iou": iou,
            "pred_pixels": int(pred.sum()),
            "ref_pixels": int(ref_mask.sum()),
        }
        if layer.layer_id not in ("L07_hair_front", "L01_clothes"):
            occl = np.zeros_like(labels, dtype=bool)
            occl[y0:y1, x0:x1] = pred & face[y0:y1, x0:x1]
            face_occlusion += int(occl.sum())
        if layer.layer_id in (
            "L00_hair_back",
            "L02_hair_side_R",
            "L03_hair_side_L",
            "L04_ear_fin_R",
            "L05_ear_fin_L",
            "L06_headband",
        ):
            union_res[y0:y1, x0:x1] |= pred
            union_ref[y0:y1, x0:x1] |= ref_mask
    group_inter = np.logical_and(union_res, union_ref).sum()
    group_union = np.logical_or(union_res, union_ref).sum()
    group_iou = float(group_inter / group_union) if group_union else 1.0
    return {
        "per_layer": per_layer,
        "hair_ear_headband_iou": group_iou,
        "face_occlusion_fp": float(face_occlusion / face_area),
        "face_pixels": int(face_area),
        "face_occluded_pixels": int(face_occlusion),
    }


def _make_hair_back_layer(
    *,
    ref: ReferenceSegmentation,
    labels: np.ndarray,
    color: np.ndarray,
    color_scale: float,
    scale: float,
    atlas_size: int,
) -> ResidualLayer:
    """Back shell + crown cap in one layer (hair must not expose the scalp)."""
    back = _layer_from_shell(
        layer_id="L00_hair_back",
        part_id=15,
        render_order=LAYER_ORDER.index("L00_hair_back"),
        ref=ref,
        labels=labels,
        part_ids=(15,),
        color=color,
        color_scale=color_scale,
        mode="back",
        atlas_size=atlas_size,
        scale=scale,
        depth_offset=0.0,
        thickness=LAYER_THICKNESS["L00_hair_back"],
        anchor="head",
    )
    cap = _layer_from_shell(
        layer_id="L00_hair_back",
        part_id=15,
        render_order=LAYER_ORDER.index("L00_hair_back"),
        ref=ref,
        labels=labels,
        part_ids=(15,),
        color=color,
        color_scale=color_scale,
        mode="front",
        atlas_size=atlas_size,
        scale=scale,
        depth_offset=0.0,
        thickness=LAYER_THICKNESS["L00_hair_back"],
        anchor="head",
    )
    back.verts[:, 1] += 0.034
    # The crown cap must not wrap down over the forehead/eyes.  Keep only the
    # upper part of the hair_back shell; the bangs layer owns the forehead.
    if len(cap.faces):
        centroid_z = cap.verts[cap.faces].mean(axis=1)[:, 2]
        keep = centroid_z > (HEAD_CZ + 0.055)
        cap.faces = cap.faces[keep]
        cap.face_part = cap.face_part[keep]
    # A solid procedural back-of-head shell.  B1 is a frontal image, so the
    # 2D hair_back mask cannot contain the unseen rear surface; this backing
    # prevents the base scalp from showing at 3/4 while remaining behind the
    # head at 0 deg.  It samples a small opaque hair patch in the atlas.
    theta = np.deg2rad(np.linspace(-62.0, 62.0, 25))
    phi = np.deg2rad(np.linspace(25.0, 155.0, 25))
    pp, tt = np.meshgrid(phi, theta)
    bx = HEAD_RX * 1.12 * np.cos(tt) * np.sin(pp)
    by = HEAD_RY * 1.12 * np.cos(tt) * np.cos(pp)
    bz = HEAD_CZ + HEAD_RZ * 1.10 * np.sin(tt)
    backing_verts = np.stack([bx, by, bz], axis=-1).reshape(-1, 3)
    backing_faces = _grid_faces(len(theta), len(phi))
    patch_u = 1.5 / back.alpha_map.shape[1]
    patch_v = 1.5 / back.alpha_map.shape[0]
    backing_uv = np.full((len(backing_verts), 2), [patch_u, patch_v], dtype=np.float32)
    back.alpha_map[:4, :4] = 255
    back.feature_map[:, :4, :4] = np.asarray([20, 32, 64], dtype=np.uint8)[:, None, None]
    n_back = len(back.verts)
    n_cap = len(cap.verts)
    verts = np.concatenate([back.verts, cap.verts, backing_verts], axis=0)
    faces = np.concatenate(
        [back.faces, cap.faces + n_back, backing_faces + n_back + n_cap], axis=0
    )
    uv = np.concatenate([back.uv, cap.uv, backing_uv], axis=0)
    face_part = np.concatenate(
        [
            back.face_part,
            cap.face_part,
            np.full(len(backing_faces), 15, dtype=np.uint8),
        ],
        axis=0,
    )
    return ResidualLayer(
        layer_id="L00_hair_back",
        part_id=15,
        render_order=LAYER_ORDER.index("L00_hair_back"),
        depth_offset=0.0,
        thickness=LAYER_THICKNESS["L00_hair_back"],
        verts=verts,
        faces=faces,
        uv=uv,
        alpha_map=back.alpha_map,
        feature_map=back.feature_map,
        face_part=face_part,
        anchor="head",
        anchor_point=ANCHOR_HEAD,
        weights=np.ones(len(verts), dtype=np.float32),
        bbox_px=back.bbox_px,
        atlas_name="L00_hair_back.png",
        meta={
            "mode": "back_shell_plus_crown_cap",
            "parts": [15],
            "component_offsets": {"back": 0.034, "cap": 0.0},
            "bbox_px": list(back.bbox_px) if back.bbox_px else None,
        },
    )


def _build_residual_legacy(
    config: SegmentConfig,
    *,
    out_dir: Path | None = None,
    reference_dir: Path | None = None,
    force_reference: bool = False,
    preview: bool = True,
) -> ResidualAsset:
    out_dir = out_dir or (config.project_root / "data/residual/mingyue")
    reference_dir = reference_dir or (out_dir / "reference")
    out_dir.mkdir(parents=True, exist_ok=True)
    ref = ensure_reference(config, out_dir=reference_dir, force=force_reference)
    labels = ref.labels
    color_full = np.asarray(
        Image.open(config.project_root / "data/teacher/b1/final/mingyue_b1_final.png").convert("RGB")
    )
    color_scale = color_full.shape[1] / labels.shape[1]
    scale = 0.140 / max(8.0, ref.face.fw)

    layer_specs = [
        dict(
            layer_id="L02_hair_side_R",
            part_id=18,
            render_order=LAYER_ORDER.index("L02_hair_side_R"),
            part_ids=(18,),
            mode="side",
            atlas_size=512,
        ),
        dict(
            layer_id="L03_hair_side_L",
            part_id=17,
            render_order=LAYER_ORDER.index("L03_hair_side_L"),
            part_ids=(17,),
            mode="side",
            atlas_size=512,
        ),
        dict(
            layer_id="L07_hair_front",
            part_id=16,
            render_order=LAYER_ORDER.index("L07_hair_front"),
            part_ids=(16,),
            mode="front_flat",
            atlas_size=512,
        ),
    ]
    layers: list[ResidualLayer] = []
    by_id: dict[str, ResidualLayer] = {}
    for spec in layer_specs:
        layer = _layer_from_shell(
            ref=ref,
            labels=labels,
            color=color_full,
            color_scale=color_scale,
            scale=scale,
            depth_offset=LAYER_DEPTH_OFFSET[spec["layer_id"]],
            thickness=LAYER_THICKNESS[spec["layer_id"]],
            anchor=LAYER_ANCHORS[spec["layer_id"]],
            **spec,
        )
        by_id[layer.layer_id] = layer
    by_id["L00_hair_back"] = _make_hair_back_layer(
        ref=ref,
        labels=labels,
        color=color_full,
        color_scale=color_scale,
        scale=scale,
        atlas_size=512,
    )
    by_id["L01_clothes"] = _make_clothes_layer(
        ref=ref,
        labels=labels,
        color=color_full,
        color_scale=color_scale,
        atlas_size=512,
        scale=scale,
    )
    by_id["L04_ear_fin_R"] = _make_ear_layer(
        layer_id="L04_ear_fin_R",
        part_id=22,
        render_order=LAYER_ORDER.index("L04_ear_fin_R"),
        ref=ref,
        labels=labels,
        part_ids=(22,),
        color=color_full,
        color_scale=color_scale,
        atlas_size=256,
        scale=scale,
        depth_offset=LAYER_DEPTH_OFFSET["L04_ear_fin_R"],
        thickness=LAYER_THICKNESS["L04_ear_fin_R"],
        side="R",
    )
    by_id["L05_ear_fin_L"] = _make_ear_layer(
        layer_id="L05_ear_fin_L",
        part_id=21,
        render_order=LAYER_ORDER.index("L05_ear_fin_L"),
        ref=ref,
        labels=labels,
        part_ids=(21,),
        color=color_full,
        color_scale=color_scale,
        atlas_size=256,
        scale=scale,
        depth_offset=LAYER_DEPTH_OFFSET["L05_ear_fin_L"],
        thickness=LAYER_THICKNESS["L05_ear_fin_L"],
        side="L",
    )
    by_id["L06_headband"] = _layer_from_shell(
        layer_id="L06_headband",
        part_id=23,
        render_order=LAYER_ORDER.index("L06_headband"),
        ref=ref,
        labels=labels,
        part_ids=(23, 24, 27),
        color=color_full,
        color_scale=color_scale,
        mode="front_flat",
        atlas_size=512,
        scale=scale,
        depth_offset=LAYER_DEPTH_OFFSET["L06_headband"],
        thickness=LAYER_THICKNESS["L06_headband"],
        anchor="head",
    )
    for layer_id in LAYER_ORDER:
        if layer_id not in by_id:
            raise RuntimeError(f"missing layer {layer_id}")
        by_id[layer_id].render_order = LAYER_ORDER.index(layer_id)
        layers.append(by_id[layer_id])

    asset = ResidualAsset(
        character="mingyue",
        layers=layers,
        anchors={"head": ANCHOR_HEAD, "chest": ANCHOR_CHEST},
        meta={
            "version": RESIDUAL_VERSION,
            "character": "mingyue",
            "reference": {
                "source": ref.meta.get("source"),
                "sha256": ref.meta.get("source_sha256"),
                "resolution": ref.meta.get("resolution"),
                "face_box": ref.meta.get("face_box"),
            },
            "scale_m_per_px": float(scale),
            "no_manual_masks": True,
            "limitations": (
                "Cards/shells on a simple head/chest proxy; hair silhouette is "
                "front-view alpha, not a 3D hair simulation. Layer order, depth, "
                "alpha and occlusion at +/-30 deg are the v1 target."
            ),
        },
    )
    coverage = coverage_metrics(ref, asset)
    from .render import (
        PREVIEW_SIZE,
        face_occlusion_metric,
        layer_inversion_metric,
        render_ldi,
        save_previews,
    )

    inversion = {
        f"yaw_{int(yaw):+d}": layer_inversion_metric(asset, yaw_deg=yaw, size=160)
        for yaw in (-30, 0, 30)
    }
    ldi_rgba, ldi_depth = render_ldi(asset, size=128, k=LDI_K)
    asset.ldi_rgba = ldi_rgba
    asset.ldi_depth = ldi_depth
    face_turn = face_occlusion_metric(
        asset,
        ref.labels,
        ref.face.fcx,
        ref.face.fcy,
        scale,
        yaws=(-30.0, 0.0, 30.0),
        size=384,
    )
    inversion_max = max(
        values["inversion_fraction"] for values in inversion.values()
    )
    metrics = {
        **coverage,
        "layer_inversion": inversion,
        "layer_inversion_max": float(inversion_max),
        "face_occlusion_turn": face_turn,
        "face_occlusion_turn_max": face_turn["max"],
        "ldi_k": LDI_K,
        "passes": {
            "hair_ear_headband_coverage": coverage["hair_ear_headband_iou"] >= 0.80,
            "face_occlusion_fp": coverage["face_occlusion_fp"] < 0.05,
            "face_occlusion_turn": (
                face_turn["max"] is not None and face_turn["max"] < 0.05
            ),
            "no_layer_inversion": inversion_max <= 0.02,
        },
    }
    metrics["passes"]["overall"] = all(metrics["passes"].values())
    asset.metrics = metrics
    if preview:
        metrics["previews"] = save_previews(asset, out_dir / "previews", size=384)
    return asset


def build_residual(
    config: SegmentConfig,
    *,
    out_dir: Path | None = None,
    reference_dir: Path | None = None,
    force_reference: bool = False,
    preview: bool = True,
) -> ResidualAsset:
    """Build the minimal smooth residual v3 (4 layers) on A's head_anime mesh."""
    from .v3 import build_v3_layers, visual_gate_v3

    out_dir = out_dir or (config.project_root / "data/residual/mingyue")
    reference_dir = reference_dir or (out_dir / "reference")
    out_dir.mkdir(parents=True, exist_ok=True)
    ref = ensure_reference(config, out_dir=reference_dir, force=force_reference)
    color_full = np.asarray(
        Image.open(config.project_root / "data/teacher/b1/final/mingyue_b1_final.png").convert("RGB")
    )
    vita_mesh = config.project_root / "data/base_family/head_anime_vita/mesh.npz"
    vita_camera = config.project_root / "data/base_family/h3_vita/pilot_05_heldout/camera.json"
    base_mesh = vita_mesh if vita_mesh.is_file() else None
    camera_path = vita_camera if vita_camera.is_file() else None
    if camera_path is not None:
        import nru.residual.render as render_mod

        render_mod.CAMERA_PATH = str(camera_path)
    layers = build_v3_layers(
        labels=ref.labels,
        b1_face_box=np.asarray(ref.meta["face_box"], dtype=np.float64),
        color_full=color_full,
        mesh_path=base_mesh if base_mesh is not None else __import__("nru.residual.canonical", fromlist=["HEAD_MESH"]).HEAD_MESH,
        camera_path=camera_path,
    )
    asset = ResidualAsset(
        character="mingyue",
        layers=layers,
        anchors={
            "head": np.asarray([0.0, -0.041473448276519775, 1.3494832515716553], np.float32),
            "chest": np.asarray([0.0, 0.0, 1.40], np.float32),
        },
        meta={
            "version": RESIDUAL_VERSION,
            "character": "mingyue",
            "reference": {
                "source": ref.meta.get("source"),
                "sha256": ref.meta.get("source_sha256"),
                "resolution": ref.meta.get("resolution"),
                "face_box": ref.meta.get("face_box"),
            },
            "canonical_space": {
                "head_mesh": "data/base_family/head_anime/mesh.npz",
                "body_mesh": "data/base_family/head_real/mesh.npz",
                "camera": "data/base_family/h3/pilot_05_heldout/camera.json",
                "head_pivot": [float(v) for v in HEAD_PIVOT],
                "note": "A's head_anime rest space; previews use A's production mesh",
            },
            "no_manual_masks": True,
            "limitations": (
                "Minimal smooth v3: hair cap/bangs/side locks/clothes only; ear fins, "
                "headband and accessories are deliberately absent."
            ),
        },
    )
    coverage = coverage_metrics(ref, asset)
    from .render import (
        PREVIEW_SIZE,
        face_occlusion_metric,
        layer_inversion_metric,
        render_ldi,
        save_previews,
    )

    inversion = {
        f"yaw_{int(yaw):+d}": layer_inversion_metric(asset, yaw_deg=yaw, size=192)
        for yaw in (-30, 0, 30)
    }
    face_turn = face_occlusion_metric(asset, yaws=(-30.0, 0.0, 30.0), size=384)
    ldi_rgba, ldi_depth = render_ldi(asset, size=256, k=LDI_K)
    asset.ldi_rgba = ldi_rgba
    asset.ldi_depth = ldi_depth
    inversion_max = max(v["inversion_fraction"] for v in inversion.values())
    metrics = {
        "layer_inversion": inversion,
        "layer_inversion_max": float(inversion_max),
        "face_occlusion_turn": face_turn,
        "face_occlusion_turn_max": face_turn["max"],
        "ldi_k": LDI_K,
        "passes": {
            "face_occlusion_turn": face_turn["max"] is not None and face_turn["max"] < 0.05,
            "no_layer_inversion": inversion_max <= 0.01,
        },
    }
    metrics["passes"]["overall"] = all(metrics["passes"].values())
    asset.metrics = metrics
    if preview:
        metrics["previews"] = save_previews(
            asset, out_dir / "previews", size=PREVIEW_SIZE,
            base_mesh=base_mesh if base_mesh is not None else __import__("nru.residual.canonical", fromlist=["HEAD_MESH"]).HEAD_MESH,
        )
        visual = visual_gate_v3(
            asset, out_dir / "previews", size=PREVIEW_SIZE,
            base_mesh=base_mesh if base_mesh is not None else __import__("nru.residual.canonical", fromlist=["HEAD_MESH"]).HEAD_MESH,
        )
        metrics["visual_gate"] = visual
        metrics["passes"]["visual_gate"] = bool(visual["visual_pass"])
        metrics["passes"]["overall"] = all(metrics["passes"].values())
        from .v3 import save_h3_comparisons

        metrics["h3_comparisons"] = save_h3_comparisons(
            asset, out_dir / "previews", size=PREVIEW_SIZE,
            base_mesh=base_mesh if base_mesh is not None else __import__("nru.residual.canonical", fromlist=["HEAD_MESH"]).HEAD_MESH,
        )
    return asset
