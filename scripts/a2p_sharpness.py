"""Measure high-frequency energy (Laplacian variance) of a student checkpoint.

The PSNR/SSIM gates do not say whether an image is *sharp*: a slightly blurred
face can still score >36 dB.  This tool compares the model's face/eye crops with
the ground truth on the same native pixel grid:

    python scripts/a2p_sharpness.py --checkpoint runs/a2p_512_final/best.pth \
        --data-root data/pool512 --split combo_test --resolution 512 --max-samples 48

It reports PSNR, face PSNR, and the mean Laplacian variance of the luma channel
inside the face and the two eye boxes (``regions.npz``), plus ``pred/gt``.
A ratio of 1.0 means the model preserves the ground truth's high-frequency
energy; <1 means it is softer.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nru.data import ClipDataset, build_dataloader  # noqa: E402
from nru.evaluate import load_checkpoint_model  # noqa: E402
from nru.metrics import psnr  # noqa: E402
from nru.regions import REGION_INDEX, box_to_pixels  # noqa: E402

_LAPLACE = torch.tensor(
    [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32
).view(1, 1, 3, 3)


def _even_subset(dataset, max_samples: int | None):
    if max_samples is None or max_samples >= len(dataset):
        return dataset
    picks = np.linspace(0, len(dataset) - 1, int(max_samples))
    return torch.utils.data.Subset(dataset, sorted({int(round(float(v))) for v in picks}))


def _laplacian_var(crop: torch.Tensor) -> float:
    """``crop`` is (3,H,W) in 0..1; returns the variance of the luma Laplacian."""
    if crop.shape[1] < 3 or crop.shape[2] < 3:
        return float("nan")
    luma = crop[0] * 0.299 + crop[1] * 0.587 + crop[2] * 0.114
    # No padding: zero padding at the crop border would dominate the variance.
    lap = F.conv2d(luma[None, None], _LAPLACE.to(luma.device), padding=0)
    return float(lap.var(unbiased=False))


def _crop(image: torch.Tensor, box: tuple[int, int, int, int]) -> torch.Tensor:
    y0, y1, x0, x1 = box
    return image[:, y0:y1, x0:x1]


def measure(args) -> dict[str, Any]:
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    model, _config, _ = load_checkpoint_model(args.checkpoint, device=device)
    resolution = (int(args.resolution), int(args.resolution)) if args.resolution else tuple(model.resolution)
    dataset = ClipDataset(args.data_root, split=args.split, resolution=resolution, load_mask=False)
    dataset = _even_subset(dataset, args.max_samples)
    loader = build_dataloader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, seed=0
    )

    psnrs: list[float] = []
    face_psnrs: list[float] = []
    face_gt: list[float] = []
    face_pred: list[float] = []
    eye_gt: list[float] = []
    eye_pred: list[float] = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            motion = torch.cat([batch["motion"], batch["velocity"]], dim=1).to(device)
            target = batch["image"].to(device)
            pred = model(motion, resolution=resolution)["image"].float().clamp(0.0, 1.0)
            height, width = target.shape[-2:]
            psnrs.extend(float(v) for v in psnr(pred.cpu().numpy(), target.cpu().numpy()))
            regions = batch.get("regions")
            has = batch.get("has_regions")
            if regions is None or has is None:
                continue
            for index in range(len(pred)):
                if not bool(has[index]):
                    continue
                boxes = regions[index].cpu().numpy()
                face = box_to_pixels(boxes[REGION_INDEX["face"]], height, width)
                if face is not None:
                    face_psnrs.append(
                        float(psnr(_crop(pred[index], face).cpu().numpy()[None],
                                   _crop(target[index], face).cpu().numpy()[None])[0])
                    )
                    face_gt.append(_laplacian_var(_crop(target[index], face)))
                    face_pred.append(_laplacian_var(_crop(pred[index], face)))
                for side in ("eye_l", "eye_r"):
                    box = box_to_pixels(boxes[REGION_INDEX[side]], height, width)
                    if box is not None:
                        eye_gt.append(_laplacian_var(_crop(target[index], box)))
                        eye_pred.append(_laplacian_var(_crop(pred[index], box)))

    def _mean(values: list[float]) -> float | None:
        return float(np.mean(values)) if values else None

    out = {
        "checkpoint": str(args.checkpoint),
        "split": str(args.split),
        "resolution": list(resolution),
        "num_frames": len(psnrs),
        "psnr": _mean(psnrs),
        "face_psnr": _mean(face_psnrs),
        "laplacian": {
            "face": {
                "gt": _mean(face_gt),
                "pred": _mean(face_pred),
                "ratio": (_mean(face_pred) / _mean(face_gt)) if face_gt and _mean(face_gt) else None,
                "frames": len(face_gt),
            },
            "eye": {
                "gt": _mean(eye_gt),
                "pred": _mean(eye_pred),
                "ratio": (_mean(eye_pred) / _mean(eye_gt)) if eye_gt and _mean(eye_gt) else None,
                "frames": len(eye_gt),
            },
        },
    }
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Face/eye high-frequency energy of a student checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "pool512")
    parser.add_argument("--split", default="combo_test")
    parser.add_argument("--resolution", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", type=Path, default=None, help="optional JSON path")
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
