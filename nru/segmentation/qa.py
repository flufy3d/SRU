"""Automatic QA for part segmentation (no human ground truth).

Metrics
-------
* adjacent-frame IoU under a face-pose similarity warp;
* left/right symmetry on near-frontal frames;
* boundary alignment with image gradients;
* coverage agreement with the automatic foreground and face/head boxes;
* canonical re-projection consistency (pose-normalised part atlas).

The numbers are reported, never silently corrected.  Contact sheets are for
human visual QA only and are not used as masks.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

from . import color
from .face import FaceGeometry
from .parts import NUM_PARTS, PARTS, SEGMENTED_PARTS, debug_palette
from .warp import face_points, similarity_from_points, warp_labels

CANON = 256
CANON_EYES = np.asarray([[0.36 * CANON, 0.43 * CANON], [0.64 * CANON, 0.43 * CANON]])
CANON_FOREHEAD = np.asarray([0.50 * CANON, 0.28 * CANON])
CANON_POINTS = np.asarray([CANON_EYES[0], CANON_EYES[1], CANON_FOREHEAD])
CANON_FACE_WIDTH = 110.0
CANON_CENTER = np.asarray([0.50 * CANON, 0.52 * CANON])


def canonical_matrix(geom: FaceGeometry) -> np.ndarray:
    """Rigid 2D normalisation using the face *box* (not eye distance).

    The face width shrinks as the head yaws, whereas the box height is much
    more stable.  We use width for near-frontal frames because it preserves
    the face aspect ratio, and report the full-turn atlas separately as a
    diagnostic.  A 2D similarity cannot invert true 3D yaw; that limitation is
    documented rather than hidden.
    """
    scale = CANON_FACE_WIDTH / max(8.0, geom.fw)
    theta = np.deg2rad(geom.roll_deg)
    c, sn = float(np.cos(theta)), float(np.sin(theta))
    rotate = np.asarray([[c, sn, 0.0], [-sn, c, 0.0], [0.0, 0.0, 1.0]])
    translate_in = np.asarray(
        [[1.0, 0.0, -geom.fcx], [0.0, 1.0, -geom.fcy], [0.0, 0.0, 1.0]]
    )
    scale_m = np.asarray([[scale, 0.0, 0.0], [0.0, scale, 0.0], [0.0, 0.0, 1.0]])
    translate_out = np.asarray(
        [[1.0, 0.0, CANON_CENTER[0]], [0.0, 1.0, CANON_CENTER[1]], [0.0, 0.0, 1.0]]
    )
    return translate_out @ scale_m @ rotate @ translate_in


def _name(part_id: int) -> str:
    return PARTS[int(part_id)][0]


def _foreground(label_map: np.ndarray) -> np.ndarray:
    return label_map > 0


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(a, b).sum() / union)


def adjacent_pose_iou(
    labels: list[np.ndarray], geometries: list[FaceGeometry]
) -> dict:
    fg_values: list[float] = []
    part_values: dict[int, list[float]] = {pid: [] for pid in SEGMENTED_PARTS}
    skipped = 0
    for index in range(1, len(labels)):
        matrix = similarity_from_points(
            face_points(geometries[index - 1]), face_points(geometries[index])
        )
        if matrix is None:
            skipped += 1
            continue
        scale = float(np.hypot(matrix[0, 0], matrix[1, 0]))
        if not (0.75 <= scale <= 1.33):
            skipped += 1
            continue
        warped = warp_labels(labels[index - 1], matrix, labels[index].shape)
        fg_values.append(_iou(warped > 0, labels[index] > 0))
        for pid in SEGMENTED_PARTS:
            a = warped == pid
            b = labels[index] == pid
            if a.sum() + b.sum() < 40:
                continue
            part_values[pid].append(_iou(a, b))
    fg_arr = np.asarray(fg_values, dtype=np.float32)
    parts = {}
    for pid, values in part_values.items():
        arr = np.asarray(values, dtype=np.float32)
        parts[_name(pid)] = {
            "mean": float(arr.mean()) if len(arr) else None,
            "median": float(np.median(arr)) if len(arr) else None,
            "n": int(len(arr)),
        }
    return {
        "frames": len(labels),
        "pairs": len(fg_values),
        "skipped": skipped,
        "fg_iou_mean": float(fg_arr.mean()) if len(fg_arr) else None,
        "fg_iou_median": float(np.median(fg_arr)) if len(fg_arr) else None,
        "fg_iou_min": float(fg_arr.min()) if len(fg_arr) else None,
        "parts": parts,
    }


def symmetry_metrics(
    labels: list[np.ndarray], geometries: list[FaceGeometry]
) -> dict:
    pairs = [(21, 22), (17, 18)]
    values: dict[tuple[int, int], list[float]] = {pair: [] for pair in pairs}
    fg_values: list[float] = []
    used = 0
    for label, geom in zip(labels, geometries):
        if geom.frontal_weight() < 0.60:
            continue
        mirror = np.asarray(
            [[-1.0, 0.0, 2.0 * geom.fcx], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        warped = warp_labels(label, mirror, label.shape)
        fg_values.append(_iou(warped > 0, label > 0))
        for left, right in pairs:
            a = warped == left
            b = label == right
            if a.sum() + b.sum() < 40:
                continue
            values[(left, right)].append(_iou(a, b))
        used += 1
    result = {
        "frontal_frames": used,
        "fg_iou": float(np.mean(fg_values)) if fg_values else None,
        "pairs": {},
    }
    for (left, right), vals in values.items():
        arr = np.asarray(vals, dtype=np.float32)
        result["pairs"][f"{_name(left)}__{_name(right)}"] = {
            "mean": float(arr.mean()) if len(arr) else None,
            "n": int(len(arr)),
        }
    return result


def edge_alignment(
    frames: list[np.ndarray], labels: list[np.ndarray]
) -> dict:
    values: dict[int, list[tuple[float, float]]] = {pid: [] for pid in SEGMENTED_PARTS}
    for rgb, label in zip(frames, labels):
        gray = rgb.astype(np.float32).mean(axis=2) / 255.0
        gx = ndi.sobel(gray, axis=1)
        gy = ndi.sobel(gray, axis=0)
        grad = np.hypot(gx, gy)
        fg = label > 0
        if fg.sum() < 100:
            continue
        threshold = float(np.percentile(grad[fg], 75.0))
        base = float(grad[fg].mean()) + 1e-6
        for pid in SEGMENTED_PARTS:
            mask = label == pid
            if mask.sum() < 80:
                continue
            border = color.boundary(mask, width=1)
            if not border.any():
                continue
            mean_grad = float(grad[border].mean())
            precision = float((grad[border] >= threshold).mean())
            values[pid].append((mean_grad / base, precision))
    parts = {}
    for pid, vals in values.items():
        if not vals:
            parts[_name(pid)] = {"lift": None, "precision": None, "n": 0}
            continue
        arr = np.asarray(vals, dtype=np.float32)
        parts[_name(pid)] = {
            "lift": float(arr[:, 0].mean()),
            "precision": float(arr[:, 1].mean()),
            "n": int(len(arr)),
        }
    lifts = [v["lift"] for v in parts.values() if v["lift"] is not None]
    precisions = [v["precision"] for v in parts.values() if v["precision"] is not None]
    return {
        "parts": parts,
        "lift_mean": float(np.mean(lifts)) if lifts else None,
        "precision_mean": float(np.mean(precisions)) if precisions else None,
    }


def coverage_agreement(
    labels: list[np.ndarray],
    geometries: list[FaceGeometry],
    fg_alpha: np.ndarray,
) -> dict:
    fg_ious: list[float] = []
    face_recall: list[float] = []
    face_fill: list[float] = []
    head_cover: list[float] = []
    clothes_below: list[float] = []
    for label, geom, alpha in zip(labels, geometries, fg_alpha):
        fg = alpha >= 0.5
        union = label > 0
        fg_ious.append(_iou(union, fg))
        face_box = geom.face_box(label.shape)
        x1, y1, x2, y2 = [int(round(v)) for v in face_box]
        face = label == 2
        if face.any():
            inside = face[y1:y2, x1:x2].sum()
            face_recall.append(float(inside / max(1, face.sum())))
            face_fill.append(float(face[y1:y2, x1:x2].mean()))
        head_box = geom.head_box(label.shape)
        hx1, hy1, hx2, hy2 = [int(round(v)) for v in head_box]
        head_parts = np.isin(label, [15, 16, 17, 18, 21, 22, 23, 24])
        head_cover.append(float(head_parts[hy1:hy2, hx1:hx2].mean()))
        clothes = np.isin(label, [25, 26])
        if clothes.any():
            yy = np.mgrid[0 : label.shape[0], 0 : label.shape[1]][0]
            below = clothes & (yy > geom.chin - 0.12 * geom.fh)
            clothes_below.append(float(below.sum() / max(1, clothes.sum())))

    def mean(values):
        return float(np.mean(values)) if values else None

    return {
        "fg_iou_mean": mean(fg_ious),
        "fg_iou_min": float(np.min(fg_ious)) if fg_ious else None,
        "face_box_recall_mean": mean(face_recall),
        "face_box_fill_mean": mean(face_fill),
        "head_box_coverage_mean": mean(head_cover),
        "clothes_below_chin_mean": mean(clothes_below),
    }


def _canonical_atlas(
    labels: list[np.ndarray],
    geometries: list[FaceGeometry],
    indices: list[int] | None = None,
) -> tuple[np.ndarray, dict[int, dict], int]:
    if indices is None:
        indices = list(range(len(labels)))
    counts = np.zeros((NUM_PARTS, CANON, CANON), dtype=np.float32)
    areas: dict[int, list[float]] = {pid: [] for pid in SEGMENTED_PARTS}
    centroids: dict[int, list[np.ndarray]] = {pid: [] for pid in SEGMENTED_PARTS}
    used = 0
    for index in indices:
        label = labels[int(index)]
        geom = geometries[int(index)]
        matrix = canonical_matrix(geom)
        warped = warp_labels(label, matrix, (CANON, CANON))
        used += 1
        for pid in SEGMENTED_PARTS:
            mask = warped == pid
            if mask.sum() < 10:
                continue
            counts[pid] += mask.astype(np.float32)
            areas[pid].append(float(mask.sum() / (CANON * CANON)))
            ys, xs = np.where(mask)
            centroids[pid].append(
                np.asarray([float(xs.mean()), float(ys.mean())], dtype=np.float32)
            )
    stats: dict[int, dict] = {}
    for pid in SEGMENTED_PARTS:
        arr = np.asarray(areas[pid], dtype=np.float32)
        cent = np.asarray(centroids[pid], dtype=np.float32)
        stats[pid] = {
            "area_mean": float(arr.mean()) if len(arr) else None,
            "area_cv": float(arr.std() / max(1e-6, arr.mean())) if len(arr) else None,
            "centroid_std_px": float(cent.std(axis=0).mean()) if len(cent) else None,
            "frames": int(len(arr)),
        }
    return counts / max(1, used), stats, used


def _atlas_iou(
    labels: list[np.ndarray],
    geometries: list[FaceGeometry],
    atlas: np.ndarray,
    indices: list[int],
    *,
    threshold: float = 0.30,
) -> dict[int, list[float]]:
    values = {pid: [] for pid in SEGMENTED_PARTS}
    for index in indices:
        geom = geometries[int(index)]
        inverse = np.linalg.inv(canonical_matrix(geom))
        for pid in SEGMENTED_PARTS:
            predicted = warp_labels(
                (atlas[pid] >= threshold).astype(np.uint8),
                inverse,
                labels[int(index)].shape,
            )
            observed = labels[int(index)] == pid
            if predicted.sum() + observed.sum() < 80:
                continue
            values[pid].append(_iou(predicted > 0, observed))
    return values


def reprojection_consistency(
    labels: list[np.ndarray], geometries: list[FaceGeometry]
) -> dict:
    all_indices = list(range(len(labels)))
    frontal_indices = [
        i for i, geom in enumerate(geometries) if geom.frontal_weight() >= 0.60
    ]
    # Diagnostic: all frames (2D atlas under true 3D yaw is necessarily soft).
    atlas_all, _, used_all = _canonical_atlas(labels, geometries, all_indices)
    sample_all = all_indices[:: max(1, len(all_indices) // 16)]
    values_all = _atlas_iou(labels, geometries, atlas_all, sample_all)
    # Gate metric: near-frontal frames, where a 2D rigid normalisation is valid.
    atlas_front, stats_front, used_front = _canonical_atlas(
        labels, geometries, frontal_indices
    )
    sample_front = frontal_indices[:: max(1, len(frontal_indices) // 16)]
    values_front = _atlas_iou(labels, geometries, atlas_front, sample_front)
    parts = {}
    for pid in SEGMENTED_PARTS:
        arr_front = np.asarray(values_front[pid], dtype=np.float32)
        arr_all = np.asarray(values_all[pid], dtype=np.float32)
        parts[_name(pid)] = {
            "atlas_iou_frontal": float(arr_front.mean()) if len(arr_front) else None,
            "atlas_iou_all": float(arr_all.mean()) if len(arr_all) else None,
            "area_cv_frontal": stats_front[pid]["area_cv"],
            "centroid_std_px_frontal": stats_front[pid]["centroid_std_px"],
            "frontal_frames": used_front,
            "all_frames": used_all,
        }
    frontal_values = [
        v["atlas_iou_frontal"]
        for v in parts.values()
        if v["atlas_iou_frontal"] is not None
    ]
    all_values = [
        v["atlas_iou_all"] for v in parts.values() if v["atlas_iou_all"] is not None
    ]
    return {
        "atlas_iou_frontal_mean": float(np.mean(frontal_values))
        if frontal_values
        else None,
        "atlas_iou_all_mean": float(np.mean(all_values)) if all_values else None,
        "atlas_iou_mean": float(np.mean(frontal_values))
        if frontal_values
        else None,  # backwards-compatible key
        "frontal_frames": len(frontal_indices),
        "parts": parts,
    }


def contact_sheet(
    frames: list[np.ndarray],
    labels: list[np.ndarray],
    geometries: list[FaceGeometry],
    path: Path,
    *,
    title: str,
    count: int = 12,
) -> None:
    palette = debug_palette()
    indices = np.linspace(0, len(frames) - 1, min(count, len(frames))).astype(int)
    tile = 256
    cols = 4
    rows = int(math.ceil(len(indices) / cols))
    legend_rows = 7
    header = 34
    legend_h = 20 * legend_rows + 12
    canvas = Image.new(
        "RGB", (cols * tile, header + rows * tile + legend_h), (18, 18, 22)
    )
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), title, fill=(240, 240, 240))
    for slot, index in enumerate(indices):
        rgb = frames[int(index)]
        label = labels[int(index)]
        overlay = palette[label]
        blend = (rgb.astype(np.float32) * 0.45 + overlay.astype(np.float32) * 0.55)
        # thin white boundary on part edges
        edge = np.zeros(label.shape, dtype=bool)
        for pid in SEGMENTED_PARTS:
            mask = label == pid
            if mask.any():
                edge |= color.boundary(mask, width=1)
        blend[edge] = 235.0
        image = Image.fromarray(np.clip(blend, 0, 255).astype(np.uint8)).resize(
            (tile, tile), Image.BILINEAR
        )
        draw_tile = ImageDraw.Draw(image)
        geom = geometries[int(index)]
        x1, y1, x2, y2 = geom.face_box(label.shape)
        scale = tile / label.shape[1]
        draw_tile.rectangle(
            [x1 * scale, y1 * scale, x2 * scale, y2 * scale],
            outline=(255, 220, 90),
            width=1,
        )
        hx1, hy1, hx2, hy2 = geom.head_box(label.shape)
        draw_tile.rectangle(
            [hx1 * scale, hy1 * scale, hx2 * scale, hy2 * scale],
            outline=(90, 200, 255),
            width=1,
        )
        draw_tile.text(
            (4, 4),
            f"f{int(index):03d} yaw={geom.yaw_proxy:+.2f}",
            fill=(255, 255, 255),
        )
        x = (slot % cols) * tile
        y = header + (slot // cols) * tile
        canvas.paste(image, (x, y))
    # legend
    legend_ids = [2, 1, 15, 16, 17, 18, 21, 22, 23, 24, 25, 26, 27]
    x0 = 8
    y0 = header + rows * tile + 6
    for i, pid in enumerate(legend_ids):
        col = i % 7
        row = i // 7
        x = x0 + col * 145
        y = y0 + row * 20
        draw.rectangle([x, y + 3, x + 10, y + 13], fill=tuple(int(v) for v in palette[pid]))
        draw.text((x + 15, y), PARTS[pid][0], fill=(220, 220, 220))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def evaluate_clip(
    clip_id: str,
    frames: list[np.ndarray],
    labels: list[np.ndarray],
    geometries: list[FaceGeometry],
    fg_alpha: np.ndarray,
    *,
    contact_path: Path | None = None,
    contact_frames: int = 12,
) -> dict:
    metrics = {
        "version": "seg-qa-v1",
        "clip_id": clip_id,
        "frames": len(labels),
        "method": {
            "temporal": "adjacent-frame face-pose similarity warp (eye/mouth points)",
            "symmetry": "frontal frames only (|yaw proxy| <= 0.18)",
            "edge": "Sobel gradient lift at part boundary vs foreground mean",
            "coverage": "parts vs automatic foreground / face box / head box",
            "reprojection": "canonical 256x256 face-normalised part atlas",
        },
    }
    metrics["adjacent"] = adjacent_pose_iou(labels, geometries)
    metrics["symmetry"] = symmetry_metrics(labels, geometries)
    metrics["edge"] = edge_alignment(frames, labels)
    metrics["coverage"] = coverage_agreement(labels, geometries, fg_alpha)
    metrics["reprojection"] = reprojection_consistency(labels, geometries)

    adjacent_fg = metrics["adjacent"]["fg_iou_mean"]
    symmetry_pairs = metrics["symmetry"]["pairs"]
    ear_sym = symmetry_pairs.get("ear_fin_L__ear_fin_R", {}).get("mean")
    hair_sym = symmetry_pairs.get("hair_side_L__hair_side_R", {}).get("mean")
    lift = metrics["edge"]["lift_mean"]
    coverage = metrics["coverage"]
    passes = {
        "temporal": bool(adjacent_fg is not None and adjacent_fg >= 0.90),
        "symmetry": bool(ear_sym is not None and ear_sym >= 0.85)
        if metrics["symmetry"]["frontal_frames"] >= 6
        else None,
        "edge": bool(lift is not None and lift >= 1.25),
        "coverage": bool(
            coverage["fg_iou_mean"] is not None
            and coverage["fg_iou_mean"] >= 0.90
            and coverage["face_box_recall_mean"] is not None
            and coverage["face_box_recall_mean"] >= 0.90
        ),
        "reprojection": bool(
            metrics["reprojection"]["atlas_iou_frontal_mean"] is not None
            and metrics["reprojection"]["atlas_iou_frontal_mean"] >= 0.85
        ),
    }
    checked = [v for v in passes.values() if v is not None]
    passes["overall"] = bool(checked) and all(checked)
    metrics["passes"] = passes

    if contact_path is not None:
        contact_sheet(
            frames,
            labels,
            geometries,
            contact_path,
            title=f"{clip_id}  automatic part segmentation  (parts-v1)",
            count=contact_frames,
        )
        metrics["contact_sheet"] = str(contact_path)
    return metrics


def write_metrics(metrics: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
