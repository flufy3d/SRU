"""Measure the iris aligner's screen-space eye-box error.

The aligner is supervised by ``regions.npz`` during training; this tool reports
the held-out error in normalised units and in 512-pixel units:

    python scripts/a2p_align_metrics.py \
        --checkpoint runs/a2p_512_iris_align/best.pth \
        --data-root data/pool512 --split combo_test --max-samples 240

For each eye it reports corner L1, centre error, size error and IoU.  The
baseline (no iris layer) has no aligner, so this script only applies to
checkpoints with ``iris_layer: true``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nru.data import ClipDataset, build_dataloader  # noqa: E402
from nru.evaluate import load_checkpoint_model  # noqa: E402
from nru.regions import REGION_INDEX  # noqa: E402

SIDES = ("eye_l", "eye_r")


def _even_subset(dataset, max_samples: int | None):
    if max_samples is None or max_samples >= len(dataset):
        return dataset
    picks = np.linspace(0, len(dataset) - 1, int(max_samples))
    return torch.utils.data.Subset(dataset, sorted({int(round(float(v))) for v in picks}))


def _box_metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    pw = np.maximum(pred[:, 2] - pred[:, 0], 1e-6)
    ph = np.maximum(pred[:, 3] - pred[:, 1], 1e-6)
    tw = np.maximum(target[:, 2] - target[:, 0], 1e-6)
    th = np.maximum(target[:, 3] - target[:, 1], 1e-6)
    ix = np.maximum(0.0, np.minimum(pred[:, 2], target[:, 2]) - np.maximum(pred[:, 0], target[:, 0]))
    iy = np.maximum(0.0, np.minimum(pred[:, 3], target[:, 3]) - np.maximum(pred[:, 1], target[:, 1]))
    inter = ix * iy
    union = pw * ph + tw * th - inter
    pcx, pcy = (pred[:, 0] + pred[:, 2]) * 0.5, (pred[:, 1] + pred[:, 3]) * 0.5
    tcx, tcy = (target[:, 0] + target[:, 2]) * 0.5, (target[:, 1] + target[:, 3]) * 0.5
    return {
        "corner_l1": float(np.abs(pred - target).mean()),
        "center_l1": float((np.abs(pcx - tcx) + np.abs(pcy - tcy)).mean() * 0.5),
        "size_l1": float((np.abs(pw - tw) + np.abs(ph - th)).mean() * 0.5),
        "iou": float((inter / np.maximum(union, 1e-9)).mean()),
    }


def measure(args) -> dict[str, Any]:
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    model, _config, _ = load_checkpoint_model(args.checkpoint, device=device)
    if getattr(model, "iris", None) is None:
        raise ValueError("checkpoint has no iris layer / aligner")
    resolution = tuple(model.resolution)
    dataset = ClipDataset(args.data_root, split=args.split, resolution=resolution, load_mask=False)
    dataset = _even_subset(dataset, args.max_samples)
    loader = build_dataloader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, seed=0
    )
    preds: dict[str, list[np.ndarray]] = {side: [] for side in SIDES}
    targets: dict[str, list[np.ndarray]] = {side: [] for side in SIDES}
    model.eval()
    with torch.no_grad():
        for batch in loader:
            motion = torch.cat([batch["motion"], batch["velocity"]], dim=1).to(device)
            out = model(motion, resolution=resolution)
            boxes = out.get("eye_boxes")
            regions = batch.get("regions")
            has = batch.get("has_regions")
            if boxes is None or regions is None or has is None:
                continue
            boxes = boxes.float().cpu().numpy()
            regions = regions.float().numpy()
            valid = has.cpu().numpy().astype(bool)
            for index in range(len(boxes)):
                if not valid[index]:
                    continue
                for eye, side in enumerate(SIDES):
                    preds[side].append(boxes[index, eye])
                    targets[side].append(regions[index, REGION_INDEX[side]])
    result: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "split": str(args.split),
        "resolution": list(resolution),
        "eyes": {},
    }
    all_pred = np.concatenate([np.stack(preds[s]) for s in SIDES], axis=0)
    all_target = np.concatenate([np.stack(targets[s]) for s in SIDES], axis=0)
    overall = _box_metrics(all_pred, all_target)
    scale = float(resolution[0])
    result["overall"] = {
        **overall,
        "center_px": overall["center_l1"] * scale,
        "size_px": overall["size_l1"] * scale,
        "corner_px": overall["corner_l1"] * scale,
        "frames": int(len(all_pred)),
    }
    for side in SIDES:
        metrics = _box_metrics(np.stack(preds[side]), np.stack(targets[side]))
        result["eyes"][side] = {
            **metrics,
            "center_px": metrics["center_l1"] * scale,
            "size_px": metrics["size_l1"] * scale,
            "corner_px": metrics["corner_l1"] * scale,
        }
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Eye-box alignment error of the iris aligner")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "pool512")
    parser.add_argument("--split", default="combo_test")
    parser.add_argument("--max-samples", type=int, default=240)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    result = measure(args)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
