"""Per-dimension regression metrics for the W2 18D label regressor."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from nru.motion import DIM_NAMES

__all__ = [
    "per_dim_metrics",
    "group_rms",
    "KEY_DIMS",
    "GROUP_NAMES",
    "format_table",
]

KEY_DIMS: tuple[str, ...] = (
    "head_yaw",
    "head_pitch",
    "head_roll",
    "eye_blink_l",
    "eye_blink_r",
    "eye_gaze_x",
    "eye_gaze_y",
    "mouth_open",
    "mouth_smile",
    "mouth_o",
    "mouth_u",
)

GROUP_NAMES: dict[str, tuple[str, ...]] = {
    "head": ("head_yaw", "head_pitch", "head_roll"),
    "eyes": ("eye_blink_l", "eye_blink_r", "eye_gaze_x", "eye_gaze_y"),
    "brows": ("brow_raise", "brow_furrow"),
    "mouth": (
        "mouth_open",
        "mouth_smile",
        "mouth_frown",
        "mouth_o",
        "mouth_u",
        "mouth_close",
    ),
    "face15": tuple(DIM_NAMES[:15]),
    "camera": tuple(DIM_NAMES[15:]),
}


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or float(a.std()) < 1e-9 or float(b.std()) < 1e-9:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def per_dim_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, dict[str, float]]:
    """Per-dim RMS/MAE/Pearson.

    ``pred``/``target`` are ``(N, 18)``; ``mask`` is ``(N, 3)`` for the three
    head dims (1 = supervised / valid).  Expression and camera dims ignore the
    mask.  Dims with fewer than two valid samples get ``count=0`` and NaN
    metrics.
    """
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if pred.shape != target.shape or pred.ndim != 2:
        raise ValueError(f"pred/target must match (N,18), got {pred.shape} vs {target.shape}")
    if mask is None:
        mask = np.ones((len(pred), 3), dtype=np.float64)
    mask = np.asarray(mask, dtype=np.float64)
    if mask.shape != (len(pred), 3):
        raise ValueError(f"mask must be (N,3), got {mask.shape}")

    out: dict[str, dict[str, float]] = {}
    for index, name in enumerate(DIM_NAMES):
        if index < 3:
            valid = mask[:, index] > 0.5
        else:
            valid = np.ones(len(pred), dtype=bool)
        count = int(valid.sum())
        if count < 2:
            out[name] = {
                "count": count,
                "rms": float("nan"),
                "mae": float("nan"),
                "corr": float("nan"),
                "target_std": float("nan"),
                "pred_std": float("nan"),
                "bias": float("nan"),
            }
            continue
        error = pred[valid, index] - target[valid, index]
        out[name] = {
            "count": count,
            "rms": float(np.sqrt(np.mean(error**2))),
            "mae": float(np.mean(np.abs(error))),
            "corr": _pearson(pred[valid, index], target[valid, index]),
            "target_std": float(target[valid, index].std()),
            "pred_std": float(pred[valid, index].std()),
            "bias": float(error.mean()),
        }
    return out


def group_rms(metrics: Mapping[str, Mapping[str, float]], names: Sequence[str]) -> float:
    """RMS over a group, weighting each dim by its valid sample count."""
    total_sq = 0.0
    total_n = 0.0
    for name in names:
        item = metrics.get(name)
        if not item or not np.isfinite(item.get("rms", float("nan"))):
            continue
        count = float(item.get("count", 0))
        total_sq += float(item["rms"]) ** 2 * count
        total_n += count
    if total_n <= 0:
        return float("nan")
    return float(np.sqrt(total_sq / total_n))


def format_table(
    metrics: Mapping[str, Mapping[str, float]],
    names: Sequence[str] = KEY_DIMS,
) -> str:
    lines = ["| dim | RMS | MAE | r | target std |", "|---|---:|---:|---:|---:|"]
    for name in names:
        item = metrics.get(name, {})
        lines.append(
            "| `{}` | {:.4f} | {:.4f} | {:+.3f} | {:.3f} |".format(
                name,
                float(item.get("rms", float("nan"))),
                float(item.get("mae", float("nan"))),
                float(item.get("corr", float("nan"))),
                float(item.get("target_std", float("nan"))),
            )
        )
    return "\n".join(lines)


def metrics_payload(
    metrics: Mapping[str, Mapping[str, float]],
    *,
    groups: Mapping[str, Sequence[str]] = GROUP_NAMES,
) -> dict[str, Any]:
    """JSON-friendly payload with per-group RMS."""
    return {
        "dims": {name: dict(values) for name, values in metrics.items()},
        "groups": {group: group_rms(metrics, names) for group, names in groups.items()},
    }
