"""Small 2D similarity-warp utilities used for temporal and QA metrics."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def similarity_from_points(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    """Least-squares 2D similarity mapping ``src`` -> ``dst`` (3x3)."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if len(src) < 2:
        return None
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean
    denom = float((src_c**2).sum())
    if denom < 1e-8:
        return None
    a = float((src_c * dst_c).sum() / denom)
    b = float((src_c[:, 0] * dst_c[:, 1] - src_c[:, 1] * dst_c[:, 0]).sum() / denom)
    scale = float(np.hypot(a, b))
    if not np.isfinite(scale) or scale < 0.4 or scale > 2.5:
        return None
    return np.asarray(
        [
            [a, -b, dst_mean[0] - (a * src_mean[0] - b * src_mean[1])],
            [b, a, dst_mean[1] - (b * src_mean[0] + a * src_mean[1])],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def face_points(geom) -> np.ndarray:
    """Stable three-point face frame: eye centres + a synthetic forehead point.

    The mouth corners move with expression, so they are deliberately *not*
    used for pose normalisation.  The forehead point is constructed from the
    eye vector and therefore follows head roll.
    """
    lm = np.asarray(geom.detection.landmarks, dtype=np.float64)
    eye = lm[:2]
    mid = eye.mean(axis=0)
    direction = eye[1] - eye[0]
    norm = float(np.linalg.norm(direction))
    if norm < 1e-6:
        return np.asarray([eye[0], eye[1], mid + np.asarray([0.0, -20.0])])
    normal = np.asarray([-direction[1], direction[0]], dtype=np.float64) / norm
    if normal[1] > 0:  # make it point "up" in image coordinates
        normal = -normal
    return np.asarray([eye[0], eye[1], mid + normal * norm * 0.9])


_XY_TO_RC = np.asarray([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def warp_labels(
    labels: np.ndarray,
    matrix: np.ndarray,
    shape: tuple[int, int],
    *,
    order: int = 0,
) -> np.ndarray:
    """Warp a label/image array with a similarity matrix mapping src->dst.

    ``matrix`` is expressed in image ``(x, y)`` coordinates.  scipy's
    ``affine_transform`` uses ``(row, col)`` order, so the matrix is conjugated
    by a swap matrix before use.
    """
    inv = np.linalg.inv(_XY_TO_RC @ matrix @ _XY_TO_RC)
    warped = ndi.affine_transform(
        labels.astype(np.float32),
        inv[:2, :2],
        offset=inv[:2, 2],
        output_shape=shape,
        order=order,
        mode="constant",
        cval=0.0,
        prefilter=False,
    )
    if order == 0:
        return warped.astype(np.uint8)
    return warped.astype(np.float32)


def warp_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    hom = np.concatenate([points, np.ones((len(points), 1))], axis=1)
    return (matrix @ hom.T).T[:, :2]
