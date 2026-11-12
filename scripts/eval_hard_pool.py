"""Evaluate the E2 hard-pool regressor on val / combo_test / hard-val.

The evaluation protocol mirrors the W2 diagnostics:

* **val_main** -- the original 30 held-out clips (3600 frames).  Head dims use
  the camera-compensated output exactly like ``scripts/eval_label_regressor.py``.
* **combo_test** -- 40 unseen-combination clips (4800 frames).
* **hard_val** -- the 10 hard clips held out from E2 training (2 per category).

Calibration is always per-dim affine and **never fitted on the evaluation
frame**:

* val_main and hard_val use 5-fold cross-fitting by clip;
* combo_test uses the full val_main fit (transfer, matching C0), with an
  additional combo-internal 5-fold number for reference.

Reports per-dim RMS / Pearson r, group RMS, blink event F1 at a 0.5 closed
threshold, mouth viseme accuracy (dominant mouth dim, neutral if max <0.2),
and per-clip top-3 MSE concentration.  ``--contact-sheet`` writes the hard
failure/spot-check sheet to ``runs/label_regressor_hard/contact_sheet.png``.

Usage::

    .venv/Scripts/python.exe scripts/eval_hard_pool.py \
        --ckpt runs/label_regressor_hard/best.pth \
        --out-dir runs/label_regressor_hard/eval --contact-sheet

    # W2 baseline through the exact same code
    .venv/Scripts/python.exe scripts/eval_hard_pool.py \
        --ckpt runs/label_regressor/best.pth \
        --out-dir runs/label_regressor_hard/eval_w2
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nru.labels.regressor.dataset import (  # noqa: E402
    FaceCropDataset,
    build_cache,
    save_contact_sheet,
    scan_clip_records,
)
from nru.labels.regressor.eval import evaluate_split, load_checkpoint  # noqa: E402
from nru.labels.regressor.metrics import (  # noqa: E402
    GROUP_NAMES,
    group_rms,
    per_dim_metrics,
)
from nru.labels.regressor.train import load_config, resolve_device  # noqa: E402
from nru.motion import DIM_NAMES  # noqa: E402
from nru.regions import REGION_INDEX, box_is_valid, load_regions_file  # noqa: E402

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
    "mouth_frown",
    "mouth_o",
    "mouth_u",
    "mouth_close",
)
VISEME_NAMES: tuple[str, ...] = ("open", "smile", "frown", "o", "u", "close", "neutral")
MOUTH_SLICE = slice(9, 15)
CLOSED_THRESHOLD = 0.5
VISEME_THRESHOLD = 0.2
CAL_FOLDS = 5


# ---------------------------------------------------------------------------
# Small numerical helpers
# ---------------------------------------------------------------------------


def _rms(error: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(error)))) if error.size else float("nan")


def _fit(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Least-squares ``pred = a * target + b`` (same as C0)."""
    if float(np.std(target)) < 1e-8:
        return np.array([0.0, float(np.mean(pred))], dtype=np.float64)
    return np.polyfit(target, pred, 1)


def _fit_full(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.stack([_fit(pred[:, j], target[:, j]) for j in range(pred.shape[1])])


def _apply(coeff: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.stack(
        [np.polyval(coeff[j], target[:, j]) for j in range(target.shape[1])], axis=1
    )


def _cross_fit(
    pred: np.ndarray,
    target: np.ndarray,
    clip_of: np.ndarray,
    *,
    folds: int = CAL_FOLDS,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """5-fold clip-level cross-fitted calibration; returns (calibrated, folds)."""
    clips = sorted(set(clip_of.tolist()))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(clips))
    split = np.array_split(order, int(folds))
    calibrated = np.zeros_like(pred, dtype=np.float64)
    fold_of: dict[str, int] = {}
    for fold_index, fold in enumerate(split):
        held = {clips[int(i)] for i in fold}
        for clip in held:
            fold_of[clip] = fold_index
        test = np.array([clip in held for clip in clip_of])
        train = ~test
        for j in range(pred.shape[1]):
            coeff = _fit(pred[train, j], target[train, j])
            calibrated[test, j] = np.polyval(coeff, target[test, j])
    return calibrated, fold_of


def _as18(values15: np.ndarray) -> np.ndarray:
    return np.concatenate(
        [values15, np.zeros((len(values15), 3), dtype=values15.dtype)], axis=1
    )


def _dims_and_groups(
    pred15: np.ndarray, target18: np.ndarray, mask: np.ndarray
) -> tuple[dict[str, Any], dict[str, float]]:
    dims = per_dim_metrics(_as18(pred15), target18, mask)
    groups = {group: group_rms(dims, names) for group, names in GROUP_NAMES.items()}
    return dims, groups


def _clean(value: Any) -> Any:
    """JSON-safe copy: NaN/Inf -> None, numpy scalars -> Python scalars."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return None if not math.isfinite(number) else number
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def _clip_of(dataset: FaceCropDataset) -> np.ndarray:
    out: list[str] = []
    for clip in dataset.clips:
        out.extend([clip.clip_id] * int(clip.num_frames))
    return np.asarray(out)


# ---------------------------------------------------------------------------
# Event / viseme metrics
# ---------------------------------------------------------------------------


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    events: list[tuple[int, int]] = []
    start = None
    for index, value in enumerate(mask):
        if value and start is None:
            start = index
        elif not value and start is not None:
            events.append((start, index))
            start = None
    if start is not None:
        events.append((start, len(mask)))
    return events


def blink_event_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    clip_of: np.ndarray,
    *,
    only_clips: Sequence[str] | None = None,
    threshold: float = CLOSED_THRESHOLD,
) -> dict[str, Any]:
    """Event-level blink precision/recall/F1 (per eye, overlap matching)."""
    clips = sorted(set(clip_of.tolist()))
    if only_clips is not None:
        wanted = set(only_clips)
        clips = [clip for clip in clips if clip in wanted]
    true_positive = false_positive = false_negative = 0
    target_events = pred_events = 0
    per_clip: dict[str, Any] = {}
    for clip in clips:
        selector = clip_of == clip
        clip_tp = clip_fp = clip_fn = 0
        for eye, dim in (("l", 3), ("r", 4)):
            truth = _runs(target[selector, dim] >= threshold)
            guess = _runs(pred[selector, dim] >= threshold)
            used: set[int] = set()
            matched = 0
            for t_start, t_end in truth:
                for index, (p_start, p_end) in enumerate(guess):
                    if index in used:
                        continue
                    if p_start < t_end and t_start < p_end:
                        used.add(index)
                        matched += 1
                        break
            clip_tp += matched
            clip_fn += len(truth) - matched
            clip_fp += len(guess) - len(used)
            target_events += len(truth)
            pred_events += len(guess)
        true_positive += clip_tp
        false_negative += clip_fn
        false_positive += clip_fp
        if clip_tp or clip_fp or clip_fn:
            per_clip[clip] = {
                "tp": clip_tp,
                "fp": clip_fp,
                "fn": clip_fn,
                "target_events": clip_tp + clip_fn,
                "pred_events": clip_tp + clip_fp,
            }
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else float("nan")
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else float("nan")
    )
    f1 = (
        2 * true_positive / (2 * true_positive + false_positive + false_negative)
        if true_positive or false_positive or false_negative
        else float("nan")
    )
    return {
        "threshold": float(threshold),
        "frames": int(len(pred)),
        "clips": len(clips),
        "target_events": int(target_events),
        "pred_events": int(pred_events),
        "tp": int(true_positive),
        "fp": int(false_positive),
        "fn": int(false_negative),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "per_clip": per_clip,
    }


def _viseme(values: np.ndarray, threshold: float = VISEME_THRESHOLD) -> np.ndarray:
    mouth = values[:, MOUTH_SLICE]
    classes = np.full(len(values), 6, dtype=np.int64)  # neutral
    active = mouth.max(axis=1) >= threshold
    classes[active] = mouth[active].argmax(axis=1)
    return classes


def viseme_metrics(
    pred: np.ndarray, target: np.ndarray, *, threshold: float = VISEME_THRESHOLD
) -> dict[str, Any]:
    target_class = _viseme(target, threshold)
    pred_class = _viseme(pred, threshold)
    active = target_class != 6
    confusion = np.zeros((7, 7), dtype=np.int64)
    for truth, guess in zip(target_class, pred_class):
        confusion[int(truth), int(guess)] += 1
    per_class = {}
    for index, name in enumerate(VISEME_NAMES):
        selected = target_class == index
        per_class[name] = {
            "support": int(selected.sum()),
            "recall": float((pred_class[selected] == index).mean()) if selected.any() else None,
        }
    return {
        "threshold": float(threshold),
        "frames": int(len(target)),
        "accuracy": float((pred_class == target_class).mean()),
        "active_frames": int(active.sum()),
        "active_accuracy": float((pred_class[active] == target_class[active]).mean())
        if active.any()
        else None,
        "per_class": per_class,
        "confusion": confusion.tolist(),
        "classes": list(VISEME_NAMES),
    }


# ---------------------------------------------------------------------------
# Concentration
# ---------------------------------------------------------------------------


def top3_concentration(
    pred: np.ndarray, target: np.ndarray, clip_of: np.ndarray
) -> dict[str, Any]:
    clips = sorted(set(clip_of.tolist()))
    if len(clips) < 3:
        return {"clips": len(clips), "dims": {}, "face15": None}
    per_dim: dict[str, Any] = {}
    mse_matrix = []
    for dim, name in enumerate(DIM_NAMES[:15]):
        mse = np.array(
            [
                float(np.mean(np.square(pred[clip_of == clip, dim] - target[clip_of == clip, dim])))
                for clip in clips
            ]
        )
        mse_matrix.append(mse)
        total = float(mse.sum())
        order = np.argsort(-mse)
        per_dim[name] = {
            "clip_mse": {clip: float(mse[i]) for i, clip in enumerate(clips)},
            "top3_share": float(mse[order[:3]].sum() / total) if total > 0 else None,
            "top3_clips": [
                {"clip": clips[int(i)], "mse": float(mse[int(i)])} for i in order[:3]
            ],
        }
    matrix = np.stack(mse_matrix, axis=1)  # (clips, 15)
    face_mse = matrix.mean(axis=1)
    order = np.argsort(-face_mse)
    total = float(face_mse.sum())
    return {
        "clips": len(clips),
        "dims": per_dim,
        "face15": {
            "clip_mse": {clip: float(face_mse[i]) for i, clip in enumerate(clips)},
            "top3_share": float(face_mse[order[:3]].sum() / total) if total > 0 else None,
            "top3_clips": [
                {"clip": clips[int(i)], "mse": float(face_mse[int(i)])} for i in order[:3]
            ],
        },
    }


# ---------------------------------------------------------------------------
# Bucket slices (same questions as the W2 diagnosis)
# ---------------------------------------------------------------------------


def bucket_slices(
    pred: np.ndarray, target: np.ndarray, mask: np.ndarray
) -> dict[str, Any]:
    active = target[:, 9:15] > 0.3
    gaze = np.abs(target[:, 5:7]).max(axis=1)
    selectors = {
        "gaze_center_lt02": gaze < 0.2,
        "gaze_extreme_ge06": gaze >= 0.6,
        "mouth_le1_active": active.sum(axis=1) <= 1,
        "mouth_ge2_active": active.sum(axis=1) >= 2,
        "blink_closed": (target[:, 3] >= 0.5) | (target[:, 4] >= 0.5),
        "head_yaw_extreme_ge06": np.abs(target[:, 0]) >= 0.6,
        "neutral": np.all(target[:, 3:15] < 0.10, axis=1),
    }
    out: dict[str, Any] = {}
    for name, selector in selectors.items():
        count = int(selector.sum())
        if count < 2:
            out[name] = {"count": count}
            continue
        dims, groups = _dims_and_groups(pred[selector], target[selector], mask[selector])
        out[name] = {
            "count": count,
            "groups": groups,
            "dims": dims,
        }
    return out


# ---------------------------------------------------------------------------
# Evaluation set
# ---------------------------------------------------------------------------


def evaluate_set(
    model: torch.nn.Module,
    dataset: FaceCropDataset,
    device: torch.device,
    *,
    amp: str,
    batch_size: int,
    num_workers: int,
    calibration: str,
    transfer_coeff: np.ndarray | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = evaluate_split(
        model,
        dataset,
        device,
        batch_size=batch_size,
        num_workers=num_workers,
        amp=amp,
    )
    pred = np.asarray(payload["pred"], dtype=np.float64)
    target = np.asarray(payload["target"], dtype=np.float64)
    mask = np.asarray(payload["mask"], dtype=np.float64)
    clip_of = _clip_of(dataset)
    if len(clip_of) != len(pred):
        raise ValueError(f"clip/frame mismatch: {len(clip_of)} vs {len(pred)}")

    dims_raw, groups_raw = _dims_and_groups(pred[:, :15], target, mask)
    summary: dict[str, Any] = {
        "num_frames": int(len(pred)),
        "num_clips": int(len(dataset.clips)),
        "clips": [clip.clip_id for clip in dataset.clips],
        "groups": groups_raw,
        "dims": dims_raw,
        "blink_event": {
            "raw": blink_event_metrics(pred[:, :15], target, clip_of),
        },
        "viseme": {
            "raw": viseme_metrics(pred[:, :15], target),
        },
        "top3": top3_concentration(pred[:, :15], target[:, :15], clip_of),
        "buckets": {"raw": bucket_slices(pred[:, :15], target, mask)},
    }

    if calibration == "cross_fit":
        calibrated, fold_of = _cross_fit(pred[:, :15], target[:, :15], clip_of)
        coeff = _fit_full(pred[:, :15], target[:, :15])
        summary["calibration"] = {
            "mode": "5-fold cross-fit by clip",
            "folds": CAL_FOLDS,
            "fold_of_clip": fold_of,
            "coeff": {
                name: {"slope": float(coeff[j, 0]), "intercept": float(coeff[j, 1])}
                for j, name in enumerate(DIM_NAMES[:15])
            },
        }
    elif calibration == "transfer":
        if transfer_coeff is None:
            raise ValueError("transfer calibration needs coefficients")
        calibrated = _apply(transfer_coeff, target[:, :15])
        summary["calibration"] = {
            "mode": "transfer: full affine fitted on val_main (30 clips), applied to target",
            "coeff": {
                name: {"slope": float(transfer_coeff[j, 0]), "intercept": float(transfer_coeff[j, 1])}
                for j, name in enumerate(DIM_NAMES[:15])
            },
        }
    else:
        raise ValueError(f"unknown calibration mode {calibration!r}")

    dims_cal, groups_cal = _dims_and_groups(calibrated, target, mask)
    summary["calibration"]["dims"] = dims_cal
    summary["calibration"]["groups"] = groups_cal
    summary["buckets"]["calibrated"] = bucket_slices(calibrated, target, mask)
    summary["blink_event"]["calibrated"] = blink_event_metrics(
        np.clip(calibrated, 0.0, 1.0), target, clip_of
    )
    summary["viseme"]["calibrated"] = viseme_metrics(
        np.clip(calibrated, 0.0, 1.0), target
    )

    # Supplemental in-domain cross-fit (combo_test keeps transfer as primary
    # because that is the C0 protocol on unseen combinations).
    if calibration == "transfer":
        internal, _ = _cross_fit(pred[:, :15], target[:, :15], clip_of)
        dims_internal, groups_internal = _dims_and_groups(internal, target, mask)
        summary["calibration_internal"] = {
            "mode": "5-fold cross-fit by clip (supplemental; clips are unseen combos)",
            "dims": dims_internal,
            "groups": groups_internal,
            "blink_event": blink_event_metrics(
                np.clip(internal, 0.0, 1.0), target, clip_of
            ),
            "viseme": viseme_metrics(np.clip(internal, 0.0, 1.0), target),
        }

    context = {
        "pred": pred,
        "pred_apparent": np.asarray(payload["pred_apparent"], dtype=np.float64),
        "target": target,
        "target_apparent": np.asarray(payload["target_apparent"], dtype=np.float64),
        "mask": mask,
        "indices": np.asarray(payload["indices"], dtype=np.int64),
        "clip_of": clip_of,
        "calibrated": calibrated,
    }
    return summary, context


def hard_category_report(
    summary: dict[str, Any],
    context: dict[str, Any],
    manifest: dict[str, Any],
) -> dict[str, Any]:
    clip_of = context["clip_of"]
    category_of = {
        item["clip_id"]: item["category"] for item in manifest["clips"]
    }
    target = context["target"]
    mask = context["mask"]
    raw = context["pred"][:, :15]
    calibrated = context["calibrated"]
    out: dict[str, Any] = {}
    for category in ("blink", "mouth", "gaze", "head", "neutral"):
        ids = sorted(
            {clip for clip, cat in category_of.items() if cat == category and clip in set(clip_of.tolist())}
        )
        selector = np.isin(clip_of, ids)
        if not selector.any():
            continue
        dims_raw, groups_raw = _dims_and_groups(raw[selector], target[selector], mask[selector])
        dims_cal, groups_cal = _dims_and_groups(
            calibrated[selector], target[selector], mask[selector]
        )
        out[category] = {
            "clips": ids,
            "num_frames": int(selector.sum()),
            "groups": groups_raw,
            "groups_calibrated": groups_cal,
            "dims": dims_raw,
            "dims_calibrated": dims_cal,
            "blink_event_raw": blink_event_metrics(
                raw[selector], target[selector], clip_of[selector]
            ),
            "blink_event_calibrated": blink_event_metrics(
                np.clip(calibrated[selector], 0.0, 1.0), target[selector], clip_of[selector]
            ),
            "viseme_raw": viseme_metrics(raw[selector], target[selector]),
            "viseme_calibrated": viseme_metrics(
                np.clip(calibrated[selector], 0.0, 1.0), target[selector]
            ),
        }
    return out


# ---------------------------------------------------------------------------
# Contact sheet
# ---------------------------------------------------------------------------


def _zoom(image: Image.Image, box: Sequence[float], pad: float, size: int) -> Image.Image:
    x0, y0, x1, y1 = (float(v) for v in box)
    width, height = image.size
    bw = max(x1 - x0, 1e-3) * width
    bh = max(y1 - y0, 1e-3) * height
    px, py = pad * bw, pad * bh
    left = max(0.0, x0 * width - px)
    top = max(0.0, y0 * height - py)
    right = min(float(width), x1 * width + px)
    bottom = min(float(height), y1 * height + py)
    return image.crop((left, top, right, bottom)).resize((size, size), Image.Resampling.BICUBIC)


def _dataset_index(dataset: FaceCropDataset, clip_id: str, frame: int) -> int:
    """Global dataset index of ``(clip_id, frame)`` for FaceCropDataset."""
    offset = 0
    for clip in dataset.clips:
        if clip.clip_id == clip_id:
            matches = np.nonzero(np.asarray(clip.frame_ids) == int(frame))[0]
            if len(matches) == 0:
                raise KeyError(f"{clip_id}: no frame {frame}")
            return offset + int(matches[0])
        offset += int(clip.num_frames)
    raise KeyError(f"unknown clip_id {clip_id!r}")


def write_contact_sheet(
    dataset: FaceCropDataset,
    context: dict[str, Any],
    manifest: dict[str, Any],
    out_path: Path,
    *,
    size: int = 210,
) -> Path:
    category_of = {item["clip_id"]: item for item in manifest["clips"]}
    by_name = {item["name"]: item for item in manifest["clips"]}
    # 12 frames across all five hard categories, 2-3 per category.
    picks: list[tuple[str, str]] = [
        ("hard_blink_half_02", "peak_blink"),
        ("hard_blink_double_02", "blink1"),
        ("hard_blink_double_02", "blink2"),
        ("hard_mouth_u_01", "peak_mouth"),
        ("hard_mouth_pair_openu_01", "peak_mouth"),
        ("hard_mouth_pair_openu_01", "second_mouth"),
        ("hard_gaze_diag_pm", "peak_gaze"),
        ("hard_gaze_yaw_03", "peak_yaw"),
        ("hard_head_combo_06", "peak_head"),
        ("hard_head_combo_10", "peak_head"),
        ("hard_neutral_01", "mid"),
        ("hard_neutral_03", "mid"),
    ]
    index_to_row = {int(index): row for row, index in enumerate(context["indices"])}
    tiles: list[tuple[Any, str]] = []
    for name, mode in picks:
        clip_id = f"train/{name}"
        info = by_name[name]
        clip_dir = ROOT / "data" / "pool512" / "train" / name
        motion = np.load(clip_dir / "params.npz", allow_pickle=False)["motion"]
        if mode == "peak_blink":
            frame = int(np.argmax(motion[:, 3] + motion[:, 4]))
        elif mode == "blink1":
            frames = np.nonzero(motion[:, 3] >= 0.5)[0]
            frame = int(frames[0])
        elif mode == "blink2":
            frames = np.nonzero(motion[:, 3] >= 0.5)[0]
            frame = int(frames[-1])
        elif mode == "peak_mouth":
            frame = int(np.argmax(motion[:, 9:15].max(axis=1)))
        elif mode == "second_mouth":
            frame = int(np.argsort(-motion[:, 9:15].max(axis=1))[5])
        elif mode == "peak_gaze":
            frame = int(np.argmax(np.abs(motion[:, 5:7]).max(axis=1)))
        elif mode == "peak_yaw":
            frame = int(np.argmax(np.abs(motion[:, 5:7]).max(axis=1) * (np.abs(motion[:, 0]) > 0.3)))
        elif mode == "peak_head":
            frame = int(np.argmax(np.abs(motion[:, :3]).sum(axis=1)))
        else:
            frame = 60

        dataset_index = _dataset_index(dataset, clip_id, frame)
        row = index_to_row.get(int(dataset_index))
        if row is None:
            continue
        target = context["target"][row]
        pred = context["pred"][row]
        face = dataset[dataset_index]["image"]

        source = Image.open(clip_dir / "frames" / f"{frame:06d}.png").convert("RGB")
        regions = load_regions_file(clip_dir / "regions.npz", num_frames=len(motion))[frame]
        eye_l = regions[REGION_INDEX["eye_l"]]
        eye_r = regions[REGION_INDEX["eye_r"]]
        if box_is_valid(eye_l) and box_is_valid(eye_r):
            eye_box = [
                min(eye_l[0], eye_r[0]),
                min(eye_l[1], eye_r[1]),
                max(eye_l[2], eye_r[2]),
                max(eye_l[3], eye_r[3]),
            ]
        else:
            eye_box = regions[REGION_INDEX["face"]]
        mouth_box = regions[REGION_INDEX["mouth"]]
        if not box_is_valid(mouth_box):
            mouth_box = regions[REGION_INDEX["face"]]
        eyes = _zoom(source, eye_box, pad=0.65, size=size)
        mouth = _zoom(source, mouth_box, pad=0.55, size=size)

        face_caption = (
            f"{info['category']}/{info['archetype']}  f{frame}\n"
            f"yaw {target[0]:+.2f}/{pred[0]:+.2f}  "
            f"blink {target[3]:.2f}/{pred[3]:.2f}\n"
            f"gaze {target[5]:+.2f}/{pred[5]:+.2f} {target[6]:+.2f}/{pred[6]:+.2f}"
        )
        eye_caption = (
            f"eyes  blink l {target[3]:.2f}/{pred[3]:.2f}  r {target[4]:.2f}/{pred[4]:.2f}\n"
            f"gaze x {target[5]:+.2f}/{pred[5]:+.2f}  y {target[6]:+.2f}/{pred[6]:+.2f}"
        )
        mouth_caption = (
            f"mouth  open {target[9]:.2f}/{pred[9]:.2f}  smile {target[10]:.2f}/{pred[10]:.2f}\n"
            f"O {target[12]:.2f}/{pred[12]:.2f}  U {target[13]:.2f}/{pred[13]:.2f}  "
            f"close {target[14]:.2f}/{pred[14]:.2f}"
        )
        tiles.extend([(face, face_caption), (np.asarray(eyes), eye_caption), (np.asarray(mouth), mouth_caption)])

    path = save_contact_sheet(
        tiles,
        out_path,
        columns=3,
        tile_size=size,
        title="E2 hard-val spot check (target/pred raw; face 256 + eye/mouth zoom from 512)",
    )
    return path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _print_table(summary: dict[str, Any], label: str) -> None:
    print(f"\n## {label} ({summary['num_clips']} clips, {summary['num_frames']} frames)")
    print("| dim | raw RMS | r | cal RMS | cal r |")
    print("|---|---:|---:|---:|---:|")
    for name in KEY_DIMS:
        raw = summary["dims"][name]
        cal = summary["calibration"]["dims"][name]
        print(
            f"| `{name}` | {raw['rms']:.4f} | {raw['corr']:+.3f} | "
            f"{cal['rms']:.4f} | {cal['corr']:+.3f} |"
        )
    print("\n| group | raw | calibrated |")
    print("|---|---:|---:|")
    for name in ("head", "eyes", "brows", "mouth", "face15"):
        print(
            f"| {name} | {summary['groups'][name]:.4f} | "
            f"{summary['calibration']['groups'][name]:.4f} |"
        )
    print(
        f"\nblink event F1 raw {summary['blink_event']['raw']['f1']:.3f} "
        f"(P {summary['blink_event']['raw']['precision']:.3f}, R {summary['blink_event']['raw']['recall']:.3f})"
        f" -> cal {summary['blink_event']['calibrated']['f1']:.3f}"
    )
    print(
        f"viseme accuracy raw {summary['viseme']['raw']['accuracy']:.3f} "
        f"(active {summary['viseme']['raw']['active_accuracy']}) "
        f"-> cal {summary['viseme']['calibrated']['accuracy']:.3f}"
    )
    print(f"top-3 clip share face15: {summary['top3']['face15']['top3_share']:.3f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs" / "label_regressor_hard.yaml"
    )
    parser.add_argument(
        "--ckpt", type=Path, default=ROOT / "runs" / "label_regressor_hard" / "best.pth"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=ROOT / "runs" / "label_regressor_hard" / "eval"
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--contact-sheet", action="store_true")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "runs" / "label_regressor_hard" / "hard_manifest.json",
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    data = config["data"]
    device = resolve_device(args.device or "auto")
    model, _, payload = load_checkpoint(args.ckpt, device=device)
    print(f"[eval] ckpt={args.ckpt} epoch={payload.get('epoch')} device={device}")

    root = ROOT / data["root"]
    cache = ROOT / data["cache_dir"]
    split = json.loads((ROOT / data["split_file"]).read_text(encoding="utf-8"))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if "val_main" not in split:
        split["val_main"] = [clip for clip in split["val"] if "/hard_" not in clip]
    if "hard_val" not in split:
        split["hard_val"] = [clip for clip in split["val"] if "/hard_" in clip]
    val_main_ids = list(split["val_main"])
    hard_val_ids = list(split["hard_val"])

    combo_meta = cache / "combo_test" / "cache_meta.json"
    if not combo_meta.exists():
        print("[cache] building combo_test")
        build_cache(
            root,
            "combo_test",
            cache,
            pad=float(data.get("crop_pad", 0.30)),
            size=int(data.get("cache_size", 256)),
            quality=95,
            workers=int(args.num_workers),
        )
    combo_records = scan_clip_records(root, split="combo_test")
    combo_ids = [record.clip_id for record in combo_records]
    if not combo_ids:
        raise SystemExit("no combo_test clips found")

    def make_dataset(clip_ids: Sequence[str], split_name: str) -> FaceCropDataset:
        for clip_id in clip_ids:
            cache_path = cache / split_name / clip_id.split("/")[-1] / "000000.jpg"
            if not cache_path.exists():
                raise SystemExit(
                    f"missing crop cache {cache_path}; run "
                    f"scripts/train_label_regressor.py --config {args.config} --build-cache"
                )
        return FaceCropDataset(
            root,
            split_name,
            cache,
            clip_ids=list(clip_ids),
            size=int(data.get("cache_size", 256)),
            pad=float(data.get("crop_pad", 0.30)),
            train=False,
            augment=False,
            head_cam_threshold=float(data.get("head_cam_threshold", 0.15)),
            apparent_head=bool(data.get("apparent_head", True)),
            seed=int(config.get("seed", 0)),
        )

    amp = str(config.get("train", {}).get("amp", "bf16"))
    val_dataset = make_dataset(val_main_ids, "train")
    hard_dataset = make_dataset(hard_val_ids, "train")
    combo_dataset = make_dataset(combo_ids, "combo_test")

    val_summary, val_context = evaluate_set(
        model,
        val_dataset,
        device,
        amp=amp,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        calibration="cross_fit",
    )
    # Full val fit for transfer to unseen sets.
    transfer = _fit_full(val_context["pred"][:, :15], val_context["target"][:, :15])

    combo_summary, combo_context = evaluate_set(
        model,
        combo_dataset,
        device,
        amp=amp,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        calibration="transfer",
        transfer_coeff=transfer,
    )
    hard_summary, hard_context = evaluate_set(
        model,
        hard_dataset,
        device,
        amp=amp,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        calibration="cross_fit",
    )
    # Out-of-domain calibration transfer for hard-val: val_main coefficients.
    hard_transfer = _apply(transfer, hard_context["target"][:, :15])
    dims_transfer, groups_transfer = _dims_and_groups(
        hard_transfer, hard_context["target"], hard_context["mask"]
    )
    hard_summary["calibration_transfer_val_main"] = {
        "mode": "transfer: full affine fitted on val_main (30 clips)",
        "dims": dims_transfer,
        "groups": groups_transfer,
        "blink_event": blink_event_metrics(
            np.clip(hard_transfer, 0.0, 1.0), hard_context["target"], hard_context["clip_of"]
        ),
        "viseme": viseme_metrics(
            np.clip(hard_transfer, 0.0, 1.0), hard_context["target"]
        ),
        "buckets": bucket_slices(
            hard_transfer,
            hard_context["target"],
            hard_context["mask"],
        ),
    }
    hard_summary["by_category"] = hard_category_report(hard_summary, hard_context, manifest)

    result = {
        "ckpt": str(args.ckpt),
        "epoch": payload.get("epoch"),
        "config": str(args.config),
        "split_file": data["split_file"],
        "cache_dir": data["cache_dir"],
        "sets": {
            "val_main": val_summary,
            "combo_test": combo_summary,
            "hard_val": hard_summary,
        },
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "eval_hard_pool.json").write_text(
        json.dumps(_clean(result), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    np.savez_compressed(
        args.out_dir / "val_main_curves.npz",
        pred=val_context["pred"].astype(np.float32),
        pred_apparent=val_context["pred_apparent"].astype(np.float32),
        target=val_context["target"].astype(np.float32),
        target_apparent=val_context["target_apparent"].astype(np.float32),
        mask=val_context["mask"].astype(np.float32),
        indices=val_context["indices"].astype(np.int64),
        calibrated=val_context["calibrated"].astype(np.float32),
    )
    np.savez_compressed(
        args.out_dir / "combo_test_curves.npz",
        pred=combo_context["pred"].astype(np.float32),
        pred_apparent=combo_context["pred_apparent"].astype(np.float32),
        target=combo_context["target"].astype(np.float32),
        target_apparent=combo_context["target_apparent"].astype(np.float32),
        mask=combo_context["mask"].astype(np.float32),
        indices=combo_context["indices"].astype(np.int64),
        calibrated=combo_context["calibrated"].astype(np.float32),
    )
    np.savez_compressed(
        args.out_dir / "hard_val_curves.npz",
        pred=hard_context["pred"].astype(np.float32),
        pred_apparent=hard_context["pred_apparent"].astype(np.float32),
        target=hard_context["target"].astype(np.float32),
        target_apparent=hard_context["target_apparent"].astype(np.float32),
        mask=hard_context["mask"].astype(np.float32),
        indices=hard_context["indices"].astype(np.int64),
        calibrated=hard_context["calibrated"].astype(np.float32),
    )

    _print_table(val_summary, "val_main (original 30 clips)")
    _print_table(combo_summary, "combo_test (40 unseen combinations)")
    _print_table(hard_summary, "hard_val (10 hard clips)")
    print("\n## hard_val by category (raw -> calibrated group RMS)")
    print("| category | n | face15 | eyes | mouth | head |")
    print("|---|---:|---:|---:|---:|---:|")
    for category, item in hard_summary["by_category"].items():
        groups = item["groups"]
        calibrated = item["groups_calibrated"]
        print(
            f"| {category} | {item['num_frames']} | "
            f"{groups['face15']:.4f} -> {calibrated['face15']:.4f} | "
            f"{groups['eyes']:.4f} -> {calibrated['eyes']:.4f} | "
            f"{groups['mouth']:.4f} -> {calibrated['mouth']:.4f} | "
            f"{groups['head']:.4f} -> {calibrated['head']:.4f} |"
        )

    if args.contact_sheet:
        sheet = write_contact_sheet(
            hard_dataset,
            hard_context,
            manifest,
            args.out_dir.parent / "contact_sheet.png",
        )
        print(f"\n[contact] {sheet}")

    print(f"\n-> {args.out_dir / 'eval_hard_pool.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
