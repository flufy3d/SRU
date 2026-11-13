"""Geometry and control metrics for the Base Family v2 pipeline.

Pure NumPy helpers so the same code can be used from tests, Blender-side QA and
the main evaluation CLI.  Definitions follow ``docs/spec/base_family_v1.md``:

* silhouette IoU: ``alpha > threshold`` vs ``mask > 0.5``;
* landmark RMSE: Euclidean distance in pixels (caller passes normalized
  coordinates and ``scale`` = image size);
* part IoU: per-part intersection/union on the visible part map;
* depth edge MAE: depth error on the target depth-edge band;
* layer inversion: LDI layers must be front-to-back (depth increasing);
* neutral consistency: per-dimension std over neutral frames;
* flicker ratio: prediction temporal MAD / target temporal MAD;
* cross-talk: normalized response matrix for controlled 7D sweeps.

The module intentionally has no torch dependency.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

__all__ = [
    "silhouette_iou",
    "landmark_rmse",
    "part_iou",
    "depth_edge_mae",
    "layer_inversion_rate",
    "neutral_consistency",
    "flicker_ratio",
    "cross_talk_matrix",
    "summary_from_arrays",
]


def _np(value) -> np.ndarray:
    return np.asarray(value, dtype=np.float64)


def _binary(value, threshold: float) -> np.ndarray:
    return _np(value) > float(threshold)


def silhouette_iou(
    pred_alpha,
    target_mask,
    *,
    threshold: float = 0.5,
    valid: np.ndarray | None = None,
) -> float:
    """Intersection-over-union of two binary silhouettes."""
    pred = _binary(pred_alpha, threshold)
    target = _binary(target_mask, 0.5)
    if valid is not None:
        m = _np(valid).astype(bool)
        if m.shape != pred.shape:
            raise ValueError(f"valid shape {m.shape} != {pred.shape}")
        pred = pred & m
        target = target & m
    inter = np.logical_and(pred, target).sum()
    union = np.logical_or(pred, target).sum()
    if union == 0:
        return 1.0
    return float(inter / union)


def landmark_rmse(
    pred,
    target,
    *,
    valid: np.ndarray | None = None,
    scale: float = 1.0,
) -> float:
    """RMSE of 2D/3D landmark positions.

    ``pred``/``target`` shape ``(K,2)`` or ``(K,3)``; the returned value is in
    the caller's units multiplied by ``scale`` (e.g. normalized -> pixels).
    """
    pred = _np(pred)
    target = _np(target)
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch {pred.shape} vs {target.shape}")
    if pred.shape[-1] not in (2, 3):
        raise ValueError("landmarks must end in 2 or 3 coordinates")
    d = np.linalg.norm(pred - target, axis=-1)
    if valid is not None:
        m = _np(valid).astype(bool).reshape(-1)
        if m.shape[0] != d.shape[0]:
            raise ValueError("valid length mismatch")
        d = d[m]
    if d.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean(d * d)) * float(scale))


def part_iou(
    pred_part,
    target_part,
    *,
    part_ids: Iterable[int] | None = None,
    ignore: int | None = 0,
) -> tuple[float, dict[int, float]]:
    """Mean IoU over parts, plus per-part IoU.

    ``pred_part`` / ``target_part`` are integer maps of the same shape.  Parts
    absent from both are skipped.  ``ignore`` (default background=0) is skipped.
    """
    pred = _np(pred_part).astype(np.int64)
    target = _np(target_part).astype(np.int64)
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch {pred.shape} vs {target.shape}")
    if part_ids is None:
        ids = sorted(set(np.unique(pred).tolist()) | set(np.unique(target).tolist()))
    else:
        ids = [int(i) for i in part_ids]
    if ignore is not None:
        ids = [i for i in ids if i != int(ignore)]
    per: dict[int, float] = {}
    for part_id in ids:
        p = pred == part_id
        t = target == part_id
        union = np.logical_or(p, t).sum()
        if union == 0:
            continue
        per[int(part_id)] = float(np.logical_and(p, t).sum() / union)
    if not per:
        return float("nan"), per
    return float(np.mean(list(per.values()))), per


def depth_edge_mae(
    pred_depth,
    target_depth,
    *,
    mask: np.ndarray | None = None,
    edge_threshold: float = 0.02,
    band: int = 1,
) -> tuple[float, float]:
    """Return (all-pixel depth MAE, depth-edge-band MAE).

    Edges are max(|dI/dx|, |dI/dy|) > ``edge_threshold`` on the target depth;
    the edge band is dilated by ``band`` pixels.  Only pixels with
    ``target_depth > 0`` participate.
    """
    pred = _np(pred_depth)
    target = _np(target_depth)
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch {pred.shape} vs {target.shape}")
    valid = target > 0
    if mask is not None:
        valid &= _np(mask).astype(bool)
    if valid.sum() == 0:
        return float("nan"), float("nan")

    # Finite differences without scipy.
    gx = np.zeros_like(target)
    gy = np.zeros_like(target)
    gx[:, 1:] = np.abs(target[:, 1:] - target[:, :-1])
    gy[1:, :] = np.abs(target[1:, :] - target[:-1, :])
    edge = np.maximum(gx, gy) > float(edge_threshold)
    if band > 0:
        dil = edge.copy()
        for _ in range(int(band)):
            e = dil.copy()
            e[1:, :] |= dil[:-1, :]
            e[:-1, :] |= dil[1:, :]
            e[:, 1:] |= dil[:, :-1]
            e[:, :-1] |= dil[:, 1:]
            dil = e
        edge = dil

    err = np.abs(pred - target)
    all_mae = float(err[valid].mean())
    edge_mask = valid & edge
    edge_mae = float(err[edge_mask].mean()) if edge_mask.any() else float("nan")
    return all_mae, edge_mae


def layer_inversion_rate(
    layer_depth,
    layer_alpha,
    *,
    alpha_threshold: float = 0.5,
) -> float:
    """Fraction of pixels whose visible LDI layers are not front-to-back.

    ``layer_depth`` and ``layer_alpha`` are ``(K,H,W)``; layers are expected in
    front-to-back order, so depth must be non-decreasing where alpha is visible.
    Pixels with fewer than two visible layers are skipped.
    """
    depth = _np(layer_depth)
    alpha = _np(layer_alpha)
    if depth.shape != alpha.shape or depth.ndim != 3:
        raise ValueError("expected matching (K,H,W) arrays")
    visible = alpha > float(alpha_threshold)
    counts = visible.sum(axis=0)
    pairs = 0
    inversions = 0
    k = depth.shape[0]
    for i in range(k - 1):
        for j in range(i + 1, k):
            both = visible[i] & visible[j]
            if not both.any():
                continue
            pairs += int(both.sum())
            inversions += int((depth[j][both] + 1e-9 < depth[i][both]).sum())
    if pairs == 0:
        return 0.0
    return float(inversions / pairs)


def neutral_consistency(
    controls,
    *,
    neutral_mask: np.ndarray | None = None,
    dim_names: Sequence[str] | None = None,
) -> dict[str, float]:
    """Per-dimension standard deviation over neutral frames.

    ``controls`` is ``(T,7)``.  If ``neutral_mask`` is None, frames whose
    absolute values are all below 0.05 are treated as neutral.  Returns both
    per-dimension std and the mean absolute control (neutral offset).
    """
    c = _np(controls)
    if c.ndim != 2:
        raise ValueError("controls must be (T,D)")
    if neutral_mask is None:
        neutral_mask = np.max(np.abs(c), axis=1) < 0.05
    m = _np(neutral_mask).astype(bool)
    if m.sum() == 0:
        return {"count": 0.0, "std_mean": float("nan"), "abs_mean": float("nan")}
    names = list(dim_names) if dim_names is not None else [f"d{i}" for i in range(c.shape[1])]
    out: dict[str, float] = {"count": float(m.sum())}
    for i, name in enumerate(names):
        out[f"std_{name}"] = float(np.std(c[m, i]))
        out[f"abs_{name}"] = float(np.mean(np.abs(c[m, i])))
    out["std_mean"] = float(np.mean([out[f"std_{n}"] for n in names]))
    out["abs_mean"] = float(np.mean([out[f"abs_{n}"] for n in names]))
    return out


def flicker_ratio(
    pred_frames,
    target_frames,
    *,
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Temporal MAD of prediction divided by target temporal MAD.

    ``pred_frames`` / ``target_frames`` are ``(T,H,W)`` or ``(T,C,H,W)``.
    A ratio < 1 means the prediction moves less than the target; > 1 means
    flicker/jitter.  Ideal is near 1.
    """
    p = _np(pred_frames)
    t = _np(target_frames)
    if p.shape != t.shape:
        raise ValueError(f"shape mismatch {p.shape} vs {t.shape}")
    if p.shape[0] < 2:
        return {"pred_mad": 0.0, "target_mad": 0.0, "ratio": float("nan")}
    if p.ndim == 3:
        pd = np.abs(np.diff(p, axis=0))
        td = np.abs(np.diff(t, axis=0))
        if mask is not None:
            m = _np(mask).astype(bool)
            if m.ndim == 3 and m.shape[0] == p.shape[0]:
                m = m[1:]
            elif m.ndim == 2:
                m = np.broadcast_to(m, p.shape[1:])[None]
            else:
                raise ValueError("mask must be (H,W) or (T,H,W)")
            pd = np.where(m, pd, 0.0)
            td = np.where(m, td, 0.0)
            denom = max(m.sum(), 1)
            pred_mad = float(pd.sum() / denom)
            target_mad = float(td.sum() / denom)
        else:
            pred_mad = float(pd.mean())
            target_mad = float(td.mean())
    else:
        pd = np.abs(np.diff(p, axis=0))
        td = np.abs(np.diff(t, axis=0))
        pred_mad = float(pd.mean())
        target_mad = float(td.mean())
    ratio = pred_mad / target_mad if target_mad > 1e-12 else float("nan")
    return {"pred_mad": pred_mad, "target_mad": target_mad, "ratio": float(ratio)}


def cross_talk_matrix(
    responses,
    *,
    dim_names: Sequence[str] | None = None,
    metric_names: Sequence[str] | None = None,
    eps: float = 1e-9,
) -> dict:
    """Normalize a controlled-response matrix and summarize cross-talk.

    ``responses`` shape ``(D,M)``: moving control dim ``d`` produces measured
    change ``responses[d,m]`` in metric ``m``.  The intended metric for dim d is
    the diagonal; the normalized off-diagonal max is the cross-talk score.
    Returns the normalized matrix, per-dim crosstalk and the max.
    """
    r = _np(responses)
    if r.ndim != 2:
        raise ValueError("responses must be (D,M)")
    d, m = r.shape
    dims = list(dim_names) if dim_names is not None else [f"d{i}" for i in range(d)]
    metrics = list(metric_names) if metric_names is not None else [f"m{i}" for i in range(m)]
    if len(dims) != d or len(metrics) != m:
        raise ValueError("names do not match response shape")
    mag = np.abs(r)
    row = mag.max(axis=1, keepdims=True)
    norm = mag / np.maximum(row, eps)
    per_dim: dict[str, float] = {}
    for i, name in enumerate(dims):
        off = np.delete(norm[i], i % m)
        per_dim[name] = float(off.max()) if off.size else 0.0
    return {
        "matrix": norm.tolist(),
        "dim_names": dims,
        "metric_names": metrics,
        "per_dim": per_dim,
        "max": float(max(per_dim.values())) if per_dim else 0.0,
        "diagonal": [float(norm[i, i % m]) for i in range(d)],
    }


def summary_from_arrays(
    *,
    pred_alpha=None,
    target_mask=None,
    pred_landmark=None,
    target_landmark=None,
    landmark_valid=None,
    landmark_scale: float = 1.0,
    pred_part=None,
    target_part=None,
    pred_depth=None,
    target_depth=None,
    depth_mask=None,
    layer_depth=None,
    layer_alpha=None,
    controls=None,
    neutral_mask=None,
    pred_frames=None,
    target_frames=None,
    flicker_mask=None,
) -> dict:
    """Convenience wrapper used by the CLI and QA scripts."""
    out: dict = {}
    if pred_alpha is not None and target_mask is not None:
        out["silhouette_iou"] = silhouette_iou(pred_alpha, target_mask)
    if pred_landmark is not None and target_landmark is not None:
        out["landmark_rmse"] = landmark_rmse(
            pred_landmark,
            target_landmark,
            valid=landmark_valid,
            scale=landmark_scale,
        )
    if pred_part is not None and target_part is not None:
        mean, per = part_iou(pred_part, target_part)
        out["part_iou_mean"] = mean
        out["part_iou"] = {str(k): v for k, v in per.items()}
    if pred_depth is not None and target_depth is not None:
        mae, edge = depth_edge_mae(pred_depth, target_depth, mask=depth_mask)
        out["depth_mae"] = mae
        out["depth_edge_mae"] = edge
    if layer_depth is not None and layer_alpha is not None:
        out["layer_inversion_rate"] = layer_inversion_rate(layer_depth, layer_alpha)
    if controls is not None:
        out["neutral"] = neutral_consistency(controls, neutral_mask=neutral_mask)
    if pred_frames is not None and target_frames is not None:
        out["flicker"] = flicker_ratio(pred_frames, target_frames, mask=flicker_mask)
    return out


def _load_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Geometry/control metrics for Base Family v2")
    parser.add_argument("--pred", type=Path, help="npz with alpha/landmark/part/depth/layers/controls/frames")
    parser.add_argument("--target", type=Path, help="npz with mask/landmark/part/depth/layers/frames")
    parser.add_argument("--landmark-scale", type=float, default=1.0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.pred is None or args.target is None:
        parser.error("--pred and --target are required (or use the Python API)")

    pred = _load_npz(args.pred)
    target = _load_npz(args.target)
    result = summary_from_arrays(
        pred_alpha=pred.get("alpha"),
        target_mask=target.get("mask"),
        pred_landmark=pred.get("landmark"),
        target_landmark=target.get("landmark"),
        landmark_valid=target.get("landmark_valid"),
        landmark_scale=args.landmark_scale,
        pred_part=pred.get("part"),
        target_part=target.get("part"),
        pred_depth=pred.get("depth"),
        target_depth=target.get("depth"),
        depth_mask=target.get("mask"),
        layer_depth=pred.get("layer_depth"),
        layer_alpha=pred.get("layer_alpha"),
        controls=pred.get("controls"),
        neutral_mask=pred.get("neutral_mask"),
        pred_frames=pred.get("frames"),
        target_frames=target.get("frames"),
        flicker_mask=target.get("mask"),
    )
    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
