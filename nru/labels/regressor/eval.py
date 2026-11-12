"""Evaluation utilities for the W2 18D label regressor.

Two evaluation layers:

* grey held-out clips (exact labels): per-dim RMS/MAE/Pearson, error buckets
  (side face, closed eyes, open mouth, O/U, extreme gaze) and contact sheets;
* H3 fixed-camera pilots (pseudo labels, see :mod:`nru.labels.regressor.h3`):
  distribution + correlation against the W1 MediaPipe 18D labels.

Metrics for ``head_yaw``/``head_pitch`` always use the dataset's camera mask:
the A1 pool contains real camera orbits which are indistinguishable from head
rotation inside a tight face crop, so those two dims are only scored on frames
whose camera orbit is near zero.  ``head_roll`` and all expression dims use
every frame.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from nru.motion import DIM_INDEX, DIM_NAMES

from .dataset import (
    FaceCropDataset,
    camera_compensate,
    head_mask_from_motion,
    normalize_uint8,
    save_contact_sheet,
)
from .metrics import GROUP_NAMES, group_rms, metrics_payload, per_dim_metrics
from .model import build_model

__all__ = [
    "load_checkpoint",
    "evaluate_split",
    "bucket_report",
    "failure_contact_sheets",
    "occlusion_report",
    "summarize_metrics",
    "predict_batch",
    "compare_with_mp",
    "plot_history",
    "write_json",
]


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[torch.nn.Module, dict, dict]:
    """Load ``best.pth`` written by :func:`nru.labels.regressor.train.run_training`."""
    payload = torch.load(Path(path), map_location=str(device), weights_only=False)
    config = payload.get("config", {})
    model = build_model(config.get("model", {}))
    state = payload.get("model") or payload.get("state_dict")
    if state is None:
        raise ValueError(f"{path}: checkpoint has no model weights")
    model.load_state_dict(state)
    model.to(device).eval()
    return model, config, payload


@torch.no_grad()
def predict_batch(
    model: torch.nn.Module,
    images: torch.Tensor,
    device: torch.device,
    *,
    amp: str = "bf16",
) -> np.ndarray:
    use_amp = amp in ("bf16", "fp16") and device.type == "cuda"
    model.eval()
    if images.dtype == torch.uint8:
        images = normalize_uint8(images)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
        output = model(images.to(device, non_blocking=True))
    return output["motion"].float().cpu().numpy()


@torch.no_grad()
def evaluate_split(
    model: torch.nn.Module,
    dataset: FaceCropDataset,
    device: torch.device,
    *,
    batch_size: int = 128,
    num_workers: int = 4,
    amp: str = "bf16",
    max_frames: int | None = None,
) -> dict[str, Any]:
    """Run one dataset and return predictions plus three metric views.

    * ``dims``: camera-compensated prediction vs true labels (all frames); this
      isolates head-estimation quality from the known camera orbit and is the
      primary grey held-out metric.
    * ``dims_apparent``: raw output vs apparent (image-space) labels.
    * ``dims_still``: raw output vs true labels on near-zero-camera frames, the
      closest grey analogue of the fixed-camera H3 domain.
    """
    loader = DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=True,
        drop_last=False,
    )
    preds: list[np.ndarray] = []
    target_apparent: list[np.ndarray] = []
    target_true: list[np.ndarray] = []
    head_masks: list[np.ndarray] = []
    train_masks: list[np.ndarray] = []
    indices: list[np.ndarray] = []
    total = 0
    for batch in loader:
        pred = predict_batch(model, batch["image"], device, amp=amp)
        preds.append(pred)
        target_apparent.append(batch["motion"].numpy())
        target_true.append(batch["motion_true"].numpy())
        head_masks.append(batch["head_mask"].numpy())
        train_masks.append(batch["train_mask"].numpy())
        indices.append(batch["index"].numpy())
        total += len(pred)
        if max_frames is not None and total >= int(max_frames):
            break
    if not preds:
        raise ValueError("evaluate_split: empty dataset")
    pred_np = np.concatenate(preds)[:max_frames]
    apparent_np = np.concatenate(target_apparent)[:max_frames]
    true_np = np.concatenate(target_true)[:max_frames]
    head_mask_np = np.concatenate(head_masks)[:max_frames]
    train_mask_np = np.concatenate(train_masks)[:max_frames]
    index_np = np.concatenate(indices)[:max_frames]

    compensated = camera_compensate(pred_np, true_np[:, 15:18])
    dims = per_dim_metrics(compensated, true_np, train_mask_np)
    dims_apparent = per_dim_metrics(pred_np, apparent_np, train_mask_np)
    dims_still = per_dim_metrics(pred_np, true_np, head_mask_np)
    payload = {
        "num_frames": int(len(pred_np)),
        "dims": dims,
        "groups": {group: group_rms(dims, names) for group, names in GROUP_NAMES.items()},
        "dims_apparent": dims_apparent,
        "groups_apparent": {
            group: group_rms(dims_apparent, names) for group, names in GROUP_NAMES.items()
        },
        "dims_still": dims_still,
        "groups_still": {
            group: group_rms(dims_still, names) for group, names in GROUP_NAMES.items()
        },
        "pred": compensated,
        "pred_apparent": pred_np,
        "target": true_np,
        "target_apparent": apparent_np,
        "mask": train_mask_np,
        "head_mask_still": head_mask_np,
        "indices": index_np,
    }
    return payload


def summarize_metrics(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "num_frames": int(payload["num_frames"]),
        "groups": payload["groups"],
        "groups_apparent": payload["groups_apparent"],
        "groups_still": payload["groups_still"],
        "dims": payload["dims"],
        "dims_apparent": payload["dims_apparent"],
        "dims_still": payload["dims_still"],
    }


def _select_error(
    pred: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    dim: int,
    selector: np.ndarray,
    *,
    top: int,
) -> np.ndarray:
    if dim < 3:
        selector = selector & (mask[:, dim] > 0.5)
    candidates = np.nonzero(selector)[0]
    if len(candidates) == 0:
        return candidates
    error = np.abs(pred[candidates, dim] - target[candidates, dim])
    order = np.argsort(-error)
    return candidates[order[:top]]


BUCKETS: dict[str, tuple[int, float, bool]] = {
    # name: (dim, threshold, use_abs)
    "side_face": (DIM_INDEX["head_yaw"], 0.50, True),
    "closed_eyes": (DIM_INDEX["eye_blink_l"], 0.60, False),
    "open_mouth": (DIM_INDEX["mouth_open"], 0.50, False),
    "mouth_o": (DIM_INDEX["mouth_o"], 0.50, False),
    "mouth_u": (DIM_INDEX["mouth_u"], 0.50, False),
    "extreme_gaze": (DIM_INDEX["eye_gaze_x"], 0.60, True),
    "neutral": (-1, 0.0, False),
}


def _bucket_selector(target: np.ndarray, mask: np.ndarray, name: str) -> np.ndarray:
    dim, threshold, use_abs = BUCKETS[name]
    if name == "neutral":
        expr = target[:, 3:15]
        return np.all(expr < 0.10, axis=1)
    values = target[:, dim]
    if use_abs:
        return np.abs(values) >= threshold
    return values >= threshold


def bucket_report(payload: dict[str, Any]) -> dict[str, Any]:
    """Error slices for known hard cases (target achieved by the bucket)."""
    pred = payload["pred"]
    target = payload["target"]
    mask = payload["mask"]
    out: dict[str, Any] = {}
    for name in BUCKETS:
        selector = _bucket_selector(target, mask, name)
        count = int(selector.sum())
        if count < 2:
            out[name] = {"count": count}
            continue
        sub_mask = mask[selector]
        dims = per_dim_metrics(pred[selector], target[selector], sub_mask)
        out[name] = {
            "count": count,
            "groups": {group: group_rms(dims, names) for group, names in GROUP_NAMES.items()},
            "key_dims": {
                key: dims[key]
                for key in (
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
            },
        }
    return out


def failure_contact_sheets(
    dataset: FaceCropDataset,
    payload: dict[str, Any],
    out_dir: str | Path,
    *,
    top: int = 6,
    columns: int = 4,
    categories: Iterable[str] = ("side_face", "closed_eyes", "open_mouth", "mouth_o", "mouth_u"),
) -> dict[str, str]:
    """Write one contact sheet per failure bucket plus a combined sheet."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred = payload["pred"]
    target = payload["target"]
    mask = payload["mask"]
    indices = payload["indices"]
    written: dict[str, str] = {}
    combined: list[tuple[torch.Tensor, str]] = []

    for name in categories:
        dim, _, _ = BUCKETS[name]
        selector = _bucket_selector(target, mask, name)
        if dim >= 0:
            chosen = _select_error(pred, target, mask, dim, selector, top=top)
        else:
            chosen = np.nonzero(selector)[0][:top]
        tiles: list[tuple[torch.Tensor, str]] = []
        for row in chosen:
            dataset_index = int(indices[row])
            image = dataset[dataset_index]["image"]
            caption = (
                f"yaw {target[row, 0]:+.2f}/{pred[row, 0]:+.2f} "
                f"blink {target[row, 3]:.2f}/{pred[row, 3]:.2f}\n"
                f"mouth {target[row, 9]:.2f}/{pred[row, 9]:.2f} "
                f"o/u {target[row, 12]:.2f}/{pred[row, 12]:.2f} "
                f"{target[row, 13]:.2f}/{pred[row, 13]:.2f}"
            )
            tiles.append((image, caption))
        if tiles:
            path = save_contact_sheet(tiles, out_dir / f"failure_{name}.png", columns=columns, title=f"grey failure: {name}")
            written[name] = str(path)
            combined.extend(tiles[:2])

    if combined:
        written["combined"] = str(
            save_contact_sheet(
                combined,
                out_dir / "failures_grey.png",
                columns=4,
                title="grey held-out failure cases (target/pred)",
            )
        )
    return written


@torch.no_grad()
def occlusion_report(
    model: torch.nn.Module,
    dataset: FaceCropDataset,
    device: torch.device,
    *,
    frames: int = 512,
    batch_size: int = 64,
    amp: str = "bf16",
    fraction: float = 0.18,
) -> dict[str, Any]:
    """RMS with a synthetic occluder (hair/hand/microphone robustness probe).

    A square covering ``fraction`` of the crop area is painted mid-grey at a
    fixed position (upper-left, lower-right and centre in three passes).
    """
    frames = min(int(frames), len(dataset))
    indices = np.linspace(0, len(dataset) - 1, frames).astype(np.int64)
    images = torch.stack([dataset[int(i)]["image"] for i in indices])
    targets = np.stack([dataset[int(i)]["motion"].numpy() for i in indices])
    masks = np.stack([dataset[int(i)]["head_mask"].numpy() for i in indices])
    size = images.shape[-1]
    side = max(4, int(round(size * float(np.sqrt(fraction)))))
    positions = {
        "clean": None,
        "occlude_tl": (4, 4),
        "occlude_center": ((size - side) // 2, (size - side) // 2),
        "occlude_br": (size - side - 4, size - side - 4),
    }
    out: dict[str, Any] = {}
    clean_dims = None
    for name, position in positions.items():
        batch = images.clone()
        if position is not None:
            x, y = position
            batch[:, :, y : y + side, x : x + side] = 90
        preds = []
        for start in range(0, len(batch), batch_size):
            preds.append(predict_batch(model, batch[start : start + batch_size], device, amp=amp))
        pred = np.concatenate(preds)
        dims = per_dim_metrics(pred, targets, masks)
        payload = {"dims": dims, "groups": {g: group_rms(dims, n) for g, n in GROUP_NAMES.items()}}
        if clean_dims is None:
            clean_dims = payload["groups"]
        payload["delta_face15"] = payload["groups"]["face15"] - clean_dims["face15"]
        out[name] = payload
    return out


def write_json(path: str | Path, payload: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def plot_history(history_json: str | Path, out_png: str | Path) -> Path:
    """Training-curve PNG from ``runs/<run>/history.json``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    payload = json.loads(Path(history_json).read_text(encoding="utf-8"))
    rows = payload.get("history", payload if isinstance(payload, list) else [])
    epochs = [int(row["epoch"]) for row in rows]
    figure, axes = plt.subplots(2, 2, figsize=(10.5, 6.5), dpi=120)
    panels = [
        ("train_loss", "train loss (weighted MSE + BCE)", True),
        ("val_rms_head", "val RMS: head", False),
        ("val_rms_mouth", "val RMS: mouth", False),
        ("val_rms_face15", "val RMS: face 15D", False),
    ]
    for axis, (key, label, logy) in zip(axes.reshape(-1), panels):
        values = [float(row[key]) for row in rows]
        axis.plot(epochs, values, marker="o", markersize=3, linewidth=1.5)
        axis.set_xlabel("epoch")
        axis.set_title(label, fontsize=10)
        axis.grid(alpha=0.3)
        if logy:
            axis.set_yscale("log")
    figure.suptitle("W2 18D label regressor", fontsize=12)
    figure.tight_layout()
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_png)
    plt.close(figure)
    return out_png


def compare_with_mp(
    mp_npz: str | Path,
    curves_npz: str | Path,
    root: str | Path,
    *,
    clip_ids: Sequence[str],
) -> dict[str, Any]:
    """Head-to-head W1 MediaPipe vs W2 regressor on the same grey frames.

    Both sides are scored only on frames where MediaPipe detected a face, so
    the comparison is not diluted by MediaPipe's missing frames.  Head yaw and
    pitch are camera-compensated (the grey pool has real camera orbits, and
    both predictors output image-space head pose); expression dims are compared
    directly.  A camera-still subset is reported separately.
    """
    mp = np.load(Path(mp_npz), allow_pickle=False)
    curves = np.load(Path(curves_npz), allow_pickle=False)
    mp_motion = np.asarray(mp["motion"], dtype=np.float32)
    detected = np.asarray(mp["detected"], dtype=bool)
    pred = np.asarray(curves["pred_apparent"], dtype=np.float32)
    if len(mp_motion) != len(pred):
        raise ValueError(f"frame count mismatch: mp {len(mp_motion)} vs regressor {len(pred)}")

    root = Path(root)
    truths = []
    for clip_id in clip_ids:
        with np.load(root / clip_id.split("/")[-1] / "params.npz", allow_pickle=False) as data:
            truths.append(np.asarray(data["motion"], dtype=np.float32))
    truth = np.concatenate(truths)
    if len(truth) != len(pred):
        raise ValueError(f"frame count mismatch: truth {len(truth)} vs regressor {len(pred)}")
    valid = detected & np.isfinite(mp_motion).all(axis=1)
    camera = truth[:, 15:18]
    still = head_mask_from_motion(truth)  # (N,3) camera-still mask
    ones = np.ones((int(valid.sum()), 3), dtype=np.float32)

    mp_comp = camera_compensate(mp_motion, camera)
    reg_comp = camera_compensate(pred, camera)

    def metrics(candidate: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
        dims = per_dim_metrics(candidate[valid], truth[valid], mask)
        return {
            "dims": dims,
            "groups": {group: group_rms(dims, names) for group, names in GROUP_NAMES.items()},
        }

    mp_comp_metrics = metrics(mp_comp, ones)
    reg_comp_metrics = metrics(reg_comp, ones)
    mp_apparent_metrics = metrics(mp_motion, ones)
    reg_apparent_metrics = metrics(pred, ones)
    mp_still_metrics = metrics(mp_motion, still[valid])
    reg_still_metrics = metrics(pred, still[valid])

    comparison = {
        "frames_total": int(len(pred)),
        "frames_detected": int(valid.sum()),
        "detection_rate": float(valid.mean()),
        "mediapipe": mp_comp_metrics,
        "regressor": reg_comp_metrics,
        "mediapipe_apparent": mp_apparent_metrics,
        "regressor_apparent": reg_apparent_metrics,
        "mediapipe_still": mp_still_metrics,
        "regressor_still": reg_still_metrics,
        "delta_face15": mp_comp_metrics["groups"]["face15"] - reg_comp_metrics["groups"]["face15"],
        "per_dim": {
            name: {
                "mp_rms": mp_comp_metrics["dims"][name]["rms"],
                "reg_rms": reg_comp_metrics["dims"][name]["rms"],
                "mp_corr": mp_comp_metrics["dims"][name]["corr"],
                "reg_corr": reg_comp_metrics["dims"][name]["corr"],
            }
            for name in DIM_NAMES[:15]
        },
    }
    return comparison
