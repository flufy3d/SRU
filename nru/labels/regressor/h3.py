"""H3-domain evaluation for the W2 18D label regressor.

H3 free-performance clips have no frame-accurate ground truth.  This module
feeds the regressor the same face crop family it saw in training and compares
the output curves with the W1 MediaPipe 18D labels (``tmp/verify/labels18``):

* distributions (min/max/std) and per-dim Pearson correlation / MAE;
* both curves are neutral-calibrated: the median of the first jointly-detected
  frames is removed from the 15 supervised dims, matching W1's
  ``pose_baseline='first'`` + ``blendshape_baseline='first'`` behaviour;
* the least-squares slope vs MediaPipe is reported as an amplitude diagnostic
  (the regressor can under-shoot on stylised faces);
* contact sheets for side face, blink, open mouth, O/U and the largest
  disagreements.

Nothing here claims frame-accurate truth on H3.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from nru.motion import DIM_INDEX, DIM_NAMES

from .dataset import denormalize, save_contact_sheet
from .eval import predict_batch
from .metrics import KEY_DIMS

__all__ = [
    "read_video_rgb",
    "load_boxes",
    "load_labels",
    "predict_video",
    "compare_curves",
    "evaluate_h3",
]


def read_video_rgb(path: str | Path) -> tuple[list[np.ndarray], float]:
    """Read RGB uint8 frames with imageio (ffmpeg backend)."""
    import imageio.v2 as iio

    reader = iio.get_reader(str(path))
    try:
        meta = reader.get_meta_data()
        fps = float(meta.get("fps", 24.0) or 24.0)
        frames = [np.asarray(frame)[..., :3] for frame in reader]
    finally:
        reader.close()
    if not frames:
        raise ValueError(f"no frames in {path}")
    return frames, fps


def load_boxes(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as data:
        boxes = np.asarray(data["boxes"], dtype=np.float32)
        detected = np.asarray(data["detected"], dtype=bool)
    return boxes, detected


def load_labels(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as data:
        return {
            "motion": np.asarray(data["motion"], dtype=np.float32),
            "detected": np.asarray(data["detected"], dtype=bool),
            "head_deg": np.asarray(data["head_deg"], dtype=np.float32),
            "meta": np.array(data["meta_json"]).item() if "meta_json" in data else {},
        }


@torch.no_grad()
def predict_video(
    model: torch.nn.Module,
    frames: Sequence[np.ndarray],
    boxes: np.ndarray,
    detected: np.ndarray,
    *,
    device: torch.device,
    pad: float = 0.30,
    size: int = 256,
    batch_size: int = 32,
    amp: str = "bf16",
    mean: Sequence[float] = (0.485, 0.456, 0.406),
    std: Sequence[float] = (0.229, 0.224, 0.225),
) -> dict[str, np.ndarray]:
    """Crop/predict every detected frame; undetected frames hold the last value."""
    from PIL import Image

    from .dataset import crop_image

    count = min(len(frames), len(boxes), len(detected))
    motion = np.zeros((count, 18), dtype=np.float32)
    crops: dict[int, torch.Tensor] = {}
    valid = np.zeros(count, dtype=bool)
    pending: list[torch.Tensor] = []
    pending_indices: list[int] = []
    mean_t = torch.tensor(list(mean), dtype=torch.float32).view(3, 1, 1)
    std_t = torch.tensor(list(std), dtype=torch.float32).view(3, 1, 1)

    def flush() -> None:
        nonlocal pending, pending_indices
        if not pending:
            return
        batch = torch.stack(pending)
        pred = predict_batch(model, batch, device, amp=amp)
        for row, index in enumerate(pending_indices):
            motion[index] = pred[row]
            valid[index] = True
        pending, pending_indices = [], []

    for index in range(count):
        if not bool(detected[index]):
            continue
        crop = crop_image(Image.fromarray(frames[index]), boxes[index], pad=pad, size=size)
        tensor = torch.from_numpy(np.array(crop, dtype=np.uint8).transpose(2, 0, 1)).float().div_(255.0)
        normalized = (tensor - mean_t) / std_t
        crops[index] = normalized
        pending.append(normalized)
        pending_indices.append(index)
        if len(pending) >= batch_size:
            flush()
    flush()

    # Hold the last valid prediction for undetected frames (curves stay dense).
    last = np.zeros(18, dtype=np.float32)
    for index in range(count):
        if valid[index]:
            last = motion[index].copy()
        else:
            motion[index] = last
    return {"motion": motion, "valid": valid, "crops": crops}


def _align_neutral(pred: np.ndarray, valid: np.ndarray, frames: int = 3, dims: int = 15) -> np.ndarray:
    """Remove the per-video neutral offset from the first valid frames.

    Mirrors W1's ``pose_baseline='first'`` + ``blendshape_baseline='first'``
    calibration: a new character's neutral face can sit far from the grey
    mannequin's zero, and both MediaPipe and the regressor need that offset
    removed before comparing curves.
    """
    out = pred.copy()
    indices = np.nonzero(valid)[0][: max(1, int(frames))]
    if len(indices) == 0:
        return out
    offset = np.median(out[indices, : int(dims)], axis=0)
    out[:, : int(dims)] -= offset
    return out


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or float(a.std()) < 1e-9 or float(b.std()) < 1e-9:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def compare_curves(
    pred: np.ndarray,
    pred_valid: np.ndarray,
    labels: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Compare regressor curves with W1 MediaPipe labels on jointly valid frames."""
    w1 = labels["motion"]
    count = min(len(pred), len(w1))
    pred = pred[:count]
    pred_valid = pred_valid[:count]
    w1_valid = np.asarray(labels["detected"], dtype=bool)[:count]
    valid = pred_valid & w1_valid & np.isfinite(w1).all(axis=1)

    aligned = _align_neutral(pred, valid)
    valid_indices = np.nonzero(valid)[0]
    even = valid_indices[::2]
    odd = valid_indices[1::2]
    dims: dict[str, Any] = {}
    for index, name in enumerate(DIM_NAMES):
        a = aligned[valid, index]
        b = w1[valid, index]
        if len(a) < 3:
            dims[name] = {"count": int(len(a)), "corr": float("nan")}
            continue
        # Least-squares slope of our curve vs MediaPipe (amplitude diagnostic).
        slope = float("nan")
        if float(b.std()) > 1e-6:
            slope = float(np.polyfit(b, a, 1)[0])
        # Split-half per-character linear calibration: fit even frames, score
        # odd frames.  Shows how much of the error is amplitude vs shape.
        calib_corr = float("nan")
        calib_mae = float("nan")
        if len(even) >= 4 and len(odd) >= 4 and float(w1[even, index].std()) > 1e-6:
            coeff = np.polyfit(w1[even, index], aligned[even, index], 1)
            fitted = np.polyval(coeff, w1[odd, index])
            calib_corr = _pearson(fitted, aligned[odd, index])
            calib_mae = float(np.mean(np.abs(fitted - aligned[odd, index])))
        dims[name] = {
            "count": int(len(a)),
            "corr": _pearson(a, b),
            "mae": float(np.mean(np.abs(a - b))),
            "bias": float(np.mean(a - b)),
            "slope": slope,
            "calib_corr": calib_corr,
            "calib_mae": calib_mae,
            "calib_frames": int(len(odd)),
            "pred_mean": float(a.mean()),
            "pred_std": float(a.std()),
            "pred_min": float(a.min()),
            "pred_max": float(a.max()),
            "w1_mean": float(b.mean()),
            "w1_std": float(b.std()),
            "w1_min": float(b.min()),
            "w1_max": float(b.max()),
        }

    # Head pose in degrees is easier to read for the H3 report.
    degrees = {}
    for index, name in enumerate(("head_yaw", "head_pitch", "head_roll")):
        scale = (30.0, 20.0, 20.0)[index]
        a = aligned[valid, index] * scale
        b = w1[valid, index] * scale
        degrees[name] = {
            "corr": _pearson(a, b),
            "mae_deg": float(np.mean(np.abs(a - b))),
            "pred_range_deg": [float(a.min()), float(a.max())],
            "w1_range_deg": [float(b.min()), float(b.max())],
        }

    return {
        "num_joint_frames": int(valid.sum()),
        "num_frames": int(count),
        "dims": dims,
        "head_deg": degrees,
        "head_alignment_frames": int(min(3, max(1, valid.sum()))),
    }


def _tile_caption(name: str, index: int, pred: np.ndarray, w1: np.ndarray) -> str:
    return (
        f"f{index} yaw {w1[index, 0] * 30:+.0f}/{pred[index, 0] * 30:+.0f}deg\n"
        f"blink {w1[index, 3]:.2f}/{pred[index, 3]:.2f} "
        f"open {w1[index, 9]:.2f}/{pred[index, 9]:.2f}\n"
        f"o/u {w1[index, 12]:.2f}/{pred[index, 12]:.2f} "
        f"{w1[index, 13]:.2f}/{pred[index, 13]:.2f}"
    )


def evaluate_h3(
    model: torch.nn.Module,
    video: str | Path,
    boxes_path: str | Path,
    labels_path: str | Path | None,
    out_dir: str | Path,
    *,
    name: str | None = None,
    device: str | torch.device = "cpu",
    pad: float = 0.30,
    size: int = 256,
    amp: str = "bf16",
) -> dict[str, Any]:
    """Run one H3 pilot video through the regressor and compare to W1 labels."""
    device = torch.device(device)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = name or Path(video).stem

    frames, fps = read_video_rgb(video)
    boxes, detected = load_boxes(boxes_path)
    result = predict_video(
        model,
        frames,
        boxes,
        detected,
        device=device,
        pad=pad,
        size=size,
        amp=amp,
    )
    motion = result["motion"]
    valid = result["valid"]
    aligned = _align_neutral(motion, valid)

    np.savez(
        out_dir / f"{name}_pred.npz",
        motion=motion.astype(np.float32),
        motion_aligned=aligned.astype(np.float32),
        valid=valid,
        boxes=boxes[: len(motion)],
        detected=detected[: len(motion)],
        dim_names=np.array(DIM_NAMES),
        fps=np.array([fps], dtype=np.float32),
        video=np.array(str(video)),
        boxes_source=np.array(str(boxes_path)),
    )

    summary: dict[str, Any] = {
        "video": str(video),
        "name": name,
        "fps": fps,
        "num_frames": int(len(motion)),
        "face_boxes_detected": int(detected[: len(motion)].sum()),
        "pred_valid_frames": int(valid.sum()),
    }
    if labels_path is not None and Path(labels_path).exists():
        labels = load_labels(labels_path)
        summary["labels_source"] = str(labels_path)
        summary["w1_detected_frames"] = int(np.asarray(labels["detected"]).sum())
        summary["comparison"] = compare_curves(motion, valid, labels)

    # Curves JSON for the report / viewer inspection.
    curves = {
        "dim_names": list(DIM_NAMES),
        "motion": {name_: motion[:, i].round(6).tolist() for i, name_ in enumerate(DIM_NAMES)},
        "motion_aligned": {
            name_: aligned[:, i].round(6).tolist() for i, name_ in enumerate(DIM_NAMES)
        },
        "valid": valid.astype(bool).tolist(),
        "time": (np.arange(len(motion)) / max(fps, 1e-6)).round(6).tolist(),
    }
    (out_dir / f"{name}_curves.json").write_text(json.dumps(curves, indent=2) + "\n", encoding="utf-8")

    # Contact sheets ------------------------------------------------------
    crops = result["crops"]
    if crops:
        w1 = None
        if labels_path is not None and Path(labels_path).exists():
            w1 = load_labels(labels_path)["motion"]
        valid_indices = sorted(crops)
        # Evenly spaced overview.
        picks = [valid_indices[int(round(i))] for i in np.linspace(0, len(valid_indices) - 1, min(18, len(valid_indices)))]
        tiles = [
            (
                denormalize(crops[index]),
                (
                    _tile_caption("h3", index, aligned, w1)
                    if w1 is not None and index < len(w1)
                    else f"f{index}"
                ),
            )
            for index in picks
        ]
        summary["contact_sheet"] = str(
            save_contact_sheet(tiles, out_dir / f"{name}_sheet.png", columns=6, title=f"H3 {name} (mp/pred)")
        )

        # Failure-focused picks.
        if w1 is not None and len(w1) >= len(motion):
            categories = {
                "side_face": int(np.argmax(np.abs(w1[: len(motion), 0]))),
                "blink": int(np.argmax(w1[: len(motion), 3])),
                "mouth_open": int(np.argmax(w1[: len(motion), 9])),
                "mouth_o": int(np.argmax(w1[: len(motion), 12])),
                "mouth_u": int(np.argmax(w1[: len(motion), 13])),
                "disagreement": int(np.argmax(np.abs(aligned[:, 0] - w1[: len(motion), 0]))),
            }
            tiles = [
                (denormalize(crops[index]), _tile_caption(label, index, aligned, w1))
                for label, index in categories.items()
                if index in crops
            ]
            summary["failure_sheet"] = str(
                save_contact_sheet(
                    tiles,
                    out_dir / f"{name}_failures.png",
                    columns=3,
                    title=f"H3 {name} hard cases (mp/pred)",
                )
            )

    (out_dir / f"{name}_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary
