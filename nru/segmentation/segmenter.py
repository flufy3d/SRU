"""Rule-based automatic part segmentation on top of an automatic foreground.

The design is intentionally conservative:

* every pixel must be inside the automatic foreground mask;
* colour models provide a *score*, never a hard semantic label on their own;
* spatial priors relative to the automatically detected face box resolve the
  ambiguity between navy hair / navy clothes and between cream headband /
  cream clothes;
* every part is cleaned with deterministic morphology and (optionally)
  temporally smoothed under a face-pose warp;
* no manual mask path is accepted anywhere in this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi

from . import color
from .config import SegmentConfig
from .face import FaceGeometry
from .parts import NUM_PARTS
from .warp import face_points, similarity_from_points, warp_labels

# Parts that receive a hard label from the rules.  Background is 0.
_CLAIM_ORDER = (
    2,   # face skin
    1,   # body skin
    23,  # headband
    24,  # headband trim
    27,  # accessory
    22,  # ear fin R (viewer left)
    21,  # ear fin L (viewer right)
    16,  # hair front
    17,  # hair side L
    18,  # hair side R
    15,  # hair back
    26,  # clothes trim
    25,  # clothes
)


@dataclass
class FrameSegmentation:
    part_map: np.ndarray  # (H,W) uint8, 0 = background/unlabelled
    confidence: np.ndarray  # (32,) float32
    scores: dict[str, np.ndarray] = field(default_factory=dict)
    areas: np.ndarray = field(default_factory=lambda: np.zeros(NUM_PARTS, np.float32))
    diagnostics: dict = field(default_factory=dict)


def _score_mean(score: np.ndarray, mask: np.ndarray) -> float:
    if not mask.any():
        return 0.0
    return float(np.clip(score[mask].mean(), 0.0, 1.0))


def _nearest_fill(
    labels: np.ndarray, valid: np.ndarray, limit: float = 10.0
) -> np.ndarray:
    """Fill ``valid`` pixels from the nearest valid label within ``limit`` px."""
    labels = labels.copy()
    if not valid.any():
        return labels
    invalid = ~valid
    if not invalid.any():
        return labels
    distance, indices = ndi.distance_transform_edt(
        invalid, return_distances=True, return_indices=True
    )
    nearest = labels[tuple(indices)]
    fill = invalid & (distance <= limit)
    labels[fill] = nearest[fill]
    return labels


def _ear_mask(
    geom: FaceGeometry,
    shape: tuple[int, int],
    side: str,
    cream: np.ndarray,
    light: np.ndarray,
    fg: np.ndarray,
    config: SegmentConfig,
) -> np.ndarray:
    height, width = shape
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    u = (xx - geom.fcx) / geom.fw
    v = (yy - geom.fcy) / geom.fh
    sign = 1.0 if side == "L" else -1.0
    # In profile the face box narrows, so the fin protrudes far beyond the
    # frontal range in face-width units.  Widen the lateral search with yaw.
    yaw = abs(float(geom.yaw_proxy))
    u_max = config.ear_u[1] + min(1.45, 0.80 * yaw)
    v_min = config.ear_v[0] - min(0.22, 0.12 * yaw)
    zone = (
        (sign * u >= config.ear_u[0])
        & (sign * u <= u_max)
        & (v >= v_min)
        & (v <= config.ear_v[1])
    )
    seed = (cream > 0.45) | light
    seed = seed & zone & fg
    seed = ndi.binary_closing(seed, structure=np.ones((5, 5), dtype=bool))
    seed = color.clean_mask(seed, min_pixels=40, fill=True)
    if not seed.any():
        return np.zeros(shape, dtype=bool)
    hull = color.convex_hull_full(seed)
    hull = ndi.binary_dilation(hull, iterations=int(config.ear_hull_dilate))
    ear = hull & zone & fg
    if not ear.any():
        return ear
    # Trim the thin vertical ribbon / hair highlight that can attach to the
    # white membrane: keep the fan around the seed centroid.
    ys = np.where(seed)[0]
    cy = float(ys.mean()) if len(ys) else geom.eye_y
    ear &= np.abs(yy - cy) <= (0.40 + min(0.18, 0.10 * yaw)) * geom.fh
    ear = color.clean_mask(ear, closing=1, opening=0, fill=True, min_pixels=30)
    return ear


def split_hair(
    hair: np.ndarray, geom: FaceGeometry
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split total hair into back / front / side L / side R.

    Character left is ``+X`` (viewer right), matching the scene contract.
    The split is a 2D layering heuristic, not a claim about hidden geometry:
    bangs over the forehead become ``hair_front``; lateral locks become
    ``hair_side_*``; the crown and rear mass become ``hair_back``.
    """
    height, width = hair.shape
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    u = (xx - geom.fcx) / geom.fw
    v = (yy - geom.fcy) / geom.fh
    eye_v = (geom.eye_y - geom.fcy) / geom.fh
    front_zone = (
        (np.abs(u) < 0.62)
        & (v > -0.62)
        & (v < eye_v - 0.02)
        & (yy > geom.y1 - 0.12 * geom.fh)
    )
    front = hair & front_zone
    side_zone = (np.abs(u) >= 0.56) & (v >= -0.68) & (v < 1.60)
    side = hair & side_zone & ~front
    back = hair & ~front & ~side
    side_l = side & (xx >= geom.fcx)
    side_r = side & (xx < geom.fcx)
    return back, front, side_l, side_r


def segment_frame(
    rgb: np.ndarray,
    fg_alpha: np.ndarray,
    geom: FaceGeometry,
    config: SegmentConfig,
) -> FrameSegmentation:
    height, width = fg_alpha.shape
    lab = color.rgb_to_lab(rgb)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]

    skin = color.skin_score(lab)
    cream = color.cream_score(lab)
    navy = color.navy_score(lab)
    highlight = color.hair_highlight_score(lab)
    tan = color.tan_score(lab)

    fg = fg_alpha >= config.fg_threshold
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    u = (xx - geom.fcx) / geom.fw
    v = (yy - geom.fcy) / geom.fh
    eye_v = (geom.eye_y - geom.fcy) / geom.fh

    labels = np.zeros((height, width), dtype=np.uint8)
    claimed = np.zeros((height, width), dtype=bool)
    scores: dict[str, np.ndarray] = {
        "skin": skin,
        "cream": cream,
        "navy": navy,
        "highlight": highlight,
        "tan": tan,
    }

    def claim(part_id: int, mask: np.ndarray) -> None:
        nonlocal claimed
        mask = mask & fg & ~claimed
        labels[mask] = np.uint8(part_id)
        claimed |= mask

    # -- face skin -------------------------------------------------------
    face_ellipse = geom.ellipse(
        (height, width), ru=config.face_ellipse[0], rv=config.face_ellipse[1]
    )
    face_skin = (skin > 0.50) & face_ellipse & fg
    face_skin = ndi.binary_closing(face_skin, iterations=2)
    face_skin = ndi.binary_fill_holes(face_skin) & face_ellipse
    face_fallback = bool(face_skin.sum() < 0.02 * face_ellipse.sum())
    # Protect eyes and mouth from the hair colour model.  These are still
    # automatic face landmarks (YuNet), never manual annotations.
    lm = np.asarray(geom.detection.landmarks, dtype=np.float32)
    eye_r = 0.27 * geom.eye_distance
    yy_grid, xx_grid = np.mgrid[0:height, 0:width].astype(np.float32)
    for eye in lm[:2]:
        face_skin |= (
            (xx_grid - eye[0]) ** 2 + (yy_grid - eye[1]) ** 2 <= eye_r**2
        ) & fg
    mouth_r = 0.20 * geom.eye_distance
    mouth = lm[3:5].mean(axis=0)
    face_skin |= (
        (xx_grid - mouth[0]) ** 2 + (yy_grid - mouth[1]) ** 2 <= mouth_r**2
    ) & fg
    if face_fallback:
        # fallback: the face box is still an automatic prior, never a manual
        # annotation.  Mark the frame as low-confidence in diagnostics.
        face_skin = face_ellipse & fg
    claim(2, face_skin)

    # -- body skin (neck / chest V) -------------------------------------
    body_zone = (
        (yy > geom.chin - 0.04 * geom.fh)
        & (yy < geom.chin + config.body_height * geom.fh)
        & (np.abs(u) < config.body_u)
    )
    body_skin = (skin > 0.50) & body_zone & fg & ~claimed
    body_skin = ndi.binary_closing(body_skin, iterations=2)
    body_skin = ndi.binary_fill_holes(body_skin) & body_zone
    claim(1, body_skin)

    # -- headband (white ruffle + gold trim) ----------------------------
    yaw = abs(float(geom.yaw_proxy))
    headband_u = config.headband_u + min(0.65, 0.35 * yaw)
    headband_zone = (
        (v > config.headband_v[0])
        & (v < config.headband_v[1])
        & (np.abs(u) < headband_u)
    )
    headband = (cream > 0.45) & headband_zone & fg
    headband = color.clean_mask(
        headband, min_pixels=80, closing=2, fill=True, keep_largest=False
    )
    claim(23, headband)
    hb_trim = (tan > 0.55) & ndi.binary_dilation(headband, iterations=4) & (
        v < -0.28
    ) & fg
    hb_trim = color.clean_mask(hb_trim, min_pixels=8, closing=1, fill=True)
    claim(24, hb_trim)

    # -- accessory: small clasp on the headband / upper hair ------------
    acc_zone = (
        (u > -0.82)
        & (u < -0.28)
        & (v > -1.00)
        & (v < -0.48)
    )
    accessory = ((L < 30) | (tan > 0.60)) & acc_zone & fg
    accessory = color.clean_mask(accessory, min_pixels=10, closing=1, fill=True)
    # Only keep compact components; this avoids eating a dark hair lock.
    if accessory.any():
        acc_labels, acc_count = ndi.label(accessory)
        keep_acc = np.zeros_like(accessory)
        for index in range(1, acc_count + 1):
            component = acc_labels == index
            size = int(component.sum())
            if 10 <= size <= 900:
                keep_acc |= component
        accessory = keep_acc
    claim(27, accessory)

    # -- ear fins --------------------------------------------------------
    light = (L > 47.0) & (b > -34.0) & (b < -14.0) & (a < 5.0)
    ear_l = _ear_mask(geom, (height, width), "L", cream, light, fg, config)
    ear_r = _ear_mask(geom, (height, width), "R", cream, light, fg, config)
    # Symmetry prior: when both fins are visible in a near-frontal frame, the
    # two masks should describe the same fan shape.  Take the union of each
    # mask with the mirrored other mask.  This recovers stripes that one side
    # lost to shading without inventing a fin when the other side is hidden.
    if geom.frontal_weight() > 0.60 and ear_l.any() and ear_r.any():
        mirror = np.asarray(
            [[-1.0, 0.0, 2.0 * geom.fcx], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        ear_l_m = warp_labels(ear_r.astype(np.uint8), mirror, (height, width)).astype(bool)
        ear_r_m = warp_labels(ear_l.astype(np.uint8), mirror, (height, width)).astype(bool)
        ear_l = color.clean_mask(ear_l | ear_l_m, closing=1, fill=True, min_pixels=30)
        ear_r = color.clean_mask(ear_r | ear_r_m, closing=1, fill=True, min_pixels=30)
    claim(22, ear_r)
    claim(21, ear_l)

    # -- hair ------------------------------------------------------------
    hair = ((navy > 0.40) | (highlight > 0.40)) & fg & ~claimed
    # The central chest bow / corset is clothes trim, not a hair lock.
    hair &= ~((yy > geom.chin + 0.02 * geom.fh) & (np.abs(u) < 0.56))
    hair = ndi.binary_closing(hair, iterations=2)
    hair = color.clean_mask(hair, min_pixels=config.hair_min_pixels, closing=0, fill=True)
    hair = ndi.binary_fill_holes(hair) & fg & ~claimed
    back, front, side_l, side_r = split_hair(hair, geom)
    claim(16, front)
    claim(17, side_l)
    claim(18, side_r)
    claim(15, back)
    # Any remaining hair-like pixels above the chin fall back to hair_back.
    residual_hair = (
        ((navy > 0.30) | (highlight > 0.30))
        & fg
        & ~claimed
        & (yy <= geom.chin)
    )
    claim(15, residual_hair)

    # -- clothes ---------------------------------------------------------
    below = yy > geom.chin - 0.12 * geom.fh
    remaining = fg & below & ~claimed
    # Navy corset/bow: warm-red bias separates it from cyan cloth shadows.
    cloth_trim = (
        remaining
        & (np.abs(u) < 0.52)
        & (((navy > 0.50) & (L < 36.0) & (b < -18.0) & (a > 1.0)) | (tan > 0.70))
    )
    cloth_trim = color.clean_mask(cloth_trim, min_pixels=120, closing=2, fill=True)
    claim(26, cloth_trim)
    claim(25, fg & below & ~claimed)

    # -- fill any leftover foreground from the nearest label ------------
    labels = _nearest_fill(labels, claimed, limit=8.0)
    # Everything still unlabelled inside the foreground is background-like
    # noise; leave it 0 (background) rather than inventing a part.
    labels[~fg] = 0

    # -- confidence ------------------------------------------------------
    confidence = np.zeros(NUM_PARTS, dtype=np.float32)
    areas = np.zeros(NUM_PARTS, dtype=np.float32)
    for part_id in range(NUM_PARTS):
        mask = labels == part_id
        areas[part_id] = float(mask.mean())
        if not mask.any():
            continue
        if part_id in (1, 2):
            confidence[part_id] = _score_mean(skin, mask)
        elif part_id == 23:
            confidence[part_id] = _score_mean(cream, mask)
        elif part_id == 24:
            confidence[part_id] = _score_mean(np.maximum(tan, navy), mask)
        elif part_id in (21, 22):
            confidence[part_id] = _score_mean(np.maximum(cream, np.maximum(navy, highlight)), mask)
        elif part_id in (15, 16, 17, 18):
            confidence[part_id] = _score_mean(np.maximum(navy, highlight), mask)
        elif part_id == 26:
            confidence[part_id] = _score_mean(np.maximum(navy, tan), mask)
        elif part_id == 25:
            confidence[part_id] = _score_mean(np.maximum(cream, np.maximum(skin, navy)), mask)
        elif part_id == 27:
            confidence[part_id] = 0.55
        else:
            confidence[part_id] = 0.5
    confidence[0] = float(np.clip(1.0 - fg_alpha.mean(), 0.0, 1.0))
    # Frames where the face rule fell back to the whole ellipse are lower
    # confidence even if the colour score is high.
    if face_fallback:
        confidence[2] *= 0.5

    diagnostics = {
        "face_fallback": face_fallback,
        "fg_fraction": float(fg.mean()),
        "labeled_fraction": float((labels > 0).mean()),
        "unlabeled_fg": int((fg & (labels == 0)).sum()),
        "yaw_proxy": float(geom.yaw_proxy),
        "roll_deg": float(geom.roll_deg),
    }
    return FrameSegmentation(
        part_map=labels,
        confidence=confidence,
        scores=scores,
        areas=areas,
        diagnostics=diagnostics,
    )


# ---------------------------------------------------------------------------
# Pose-aware temporal smoothing
# ---------------------------------------------------------------------------


def _face_points(geom: FaceGeometry) -> np.ndarray:
    return face_points(geom)


def temporal_smooth_labels(
    labels: list[np.ndarray],
    geometries: list[FaceGeometry],
    *,
    enabled: bool = True,
) -> list[np.ndarray]:
    """Pose-aware 3-frame majority filter.

    Neighbouring label maps are warped into the current frame using the
    automatically detected eye/mouth landmarks.  The filter is only applied
    when the warp is plausible (scale 0.75..1.33, residual < 4 px); otherwise
    the raw frame is kept.  This removes single-frame flicker without blurring
    genuine yaw motion.
    """
    if not enabled or len(labels) < 3:
        return labels
    out: list[np.ndarray] = []
    for index, current in enumerate(labels):
        stack = [current]
        current_pts = _face_points(geometries[index])
        for neighbour in (index - 1, index + 1):
            if neighbour < 0 or neighbour >= len(labels):
                continue
            matrix = similarity_from_points(
                _face_points(geometries[neighbour]), current_pts
            )
            if matrix is None:
                continue
            scale = float(np.hypot(matrix[0, 0], matrix[1, 0]))
            if not (0.75 <= scale <= 1.33):
                continue
            warped = warp_labels(labels[neighbour], matrix, current.shape)
            # Reject warps with a large landmark residual.
            pred = matrix[:2, :2] @ _face_points(geometries[neighbour]).T + matrix[
                :2, 2:3
            ]
            residual = float(
                np.linalg.norm(pred.T - current_pts, axis=1).mean()
            )
            if residual > 4.0:
                continue
            # Reject if the neighbour disagrees with the current frame almost
            # everywhere (usually a hard cut / profile change).
            fg_current = current > 0
            fg_warped = warped > 0
            if color.iou(fg_current, fg_warped) < 0.55:
                continue
            stack.append(warped)
        if len(stack) == 1:
            out.append(current)
            continue
        stack_arr = np.stack(stack, axis=0)
        # Majority vote per pixel; ties resolve to the current frame.
        candidate = np.zeros_like(current)
        for y in range(0, current.shape[0], 64):
            block = stack_arr[:, y : y + 64]
            for label in np.unique(block):
                if label == 0:
                    continue
                count = (block == label).sum(axis=0)
                candidate[y : y + 64][count >= 2] = label
        # Only replace pixels where the current label is 0 or the majority is
        # a different *foreground* label; keep the current silhouette.
        replaced = current.copy()
        change = (candidate > 0) & (candidate != current)
        replaced[change] = candidate[change]
        out.append(replaced)
    return out
