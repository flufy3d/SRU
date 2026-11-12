"""Evaluate the A3 INT8 model against one or more float checkpoints.

Runs three things on the same frames:

1. the float ``best.pth`` checkpoint(s) (PSNR / SSIM / mask IoU),
2. the quantized model through :class:`nru.quantized_torch.QuantizedTorchModel`
   (integer pipeline, same metrics),
3. a bit-exact comparison of every intermediate tensor between the PyTorch
   integer simulation and the pure-NumPy reference.

CLI::

    python -m nru.evaluate_int --int8 runs/<run>/int8 --split combo_test \
        --float-checkpoint runs/<run>/best.pth

    # two floats + int8 in one report/grid
    python -m nru.evaluate_int --int8 runs/<run>/int8 --split combo_test \
        --float-checkpoint runs/<a>/best.pth runs/<b>/best.pth \
        --float-labels baseline candidate --out tmp/compare

The JSON report contains ``float`` (first checkpoint, legacy keys),
``floats`` (one entry per checkpoint), ``int8``, ``delta_db`` and
``bitwise.layers`` with ``max_abs_diff`` per layer.  The grid is
``target | float(s) | int8 | |int8-float|``.
When the split has ``regions.npz`` (``data/pool512``) it also has
``float.face_psnr`` / ``int8.face_psnr`` / ``delta_face_db`` and eye / mouth MAE.
A non-zero bitwise difference raises ``RuntimeError``: the acceptance contract
is 0 error, not "close enough".
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset, Subset

from .data import ClipDataset, SyntheticDataset, build_dataloader
from .evaluate import _boxes_mae, _crop_psnr, load_checkpoint_model
from .metrics import mask_iou, psnr, ssim
from .quantized_torch import QuantizedTorchModel
from .reference_int import Int8Reference, load_int8
from .regions import REGION_INDEX, box_to_pixels

__all__ = ["evaluate_int8", "main"]


def _subset(dataset: Dataset, max_samples: int | None) -> Dataset:
    if max_samples is None or int(max_samples) <= 0 or len(dataset) <= int(max_samples):
        return dataset
    count = int(max_samples)
    picks = np.linspace(0, len(dataset) - 1, count)
    indices = sorted({int(round(float(p))) for p in picks})
    return Subset(dataset, indices)


def _to_u8(array: np.ndarray) -> np.ndarray:
    return np.clip(array * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)


def _heatmap(error: np.ndarray) -> np.ndarray:
    scaled = np.clip(error / 0.10, 0.0, 1.0)
    try:
        import matplotlib

        rgb = (matplotlib.colormaps["inferno"](scaled)[..., :3] * 255.0 + 0.5).astype(np.uint8)
    except Exception:  # pragma: no cover
        rgb = np.repeat((scaled * 255.0).astype(np.uint8)[..., None], 3, axis=-1)
    return rgb


def _compare_grid(
    target: np.ndarray,
    float_pred: np.ndarray | Sequence[np.ndarray],
    int_pred: np.ndarray,
    label: str,
    float_labels: Sequence[str] | None = None,
) -> Image.Image:
    """target | float(s) | int8 | |int8-float| heatmap(s)."""
    if isinstance(float_pred, np.ndarray):
        float_preds = [float_pred]
    else:
        float_preds = [np.asarray(pred) for pred in float_pred]
    if not float_preds:
        raise ValueError("at least one float prediction is required")
    if float_labels is None:
        float_labels = (
            ["float"]
            if len(float_preds) == 1
            else [f"float{index + 1}" for index in range(len(float_preds))]
        )
    if len(float_labels) != len(float_preds):
        raise ValueError(
            f"{len(float_labels)} float labels for {len(float_preds)} predictions"
        )
    target_u8 = _to_u8(np.transpose(target, (1, 2, 0)))
    float_u8 = [_to_u8(np.transpose(pred, (1, 2, 0))) for pred in float_preds]
    int_u8 = _to_u8(np.transpose(int_pred, (1, 2, 0)))
    errors = [_heatmap(np.abs(int_pred - pred).mean(axis=0)) for pred in float_preds]
    panels = [target_u8, *float_u8, int_u8, *errors]
    names = [
        "target",
        *float_labels,
        "int8",
        *(f"|int8-{name}|" for name in float_labels),
    ]
    height, width = target_u8.shape[:2]
    bar = 18
    canvas = Image.new("RGB", (width * len(panels), height + bar), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    for index, panel in enumerate(panels):
        canvas.paste(Image.fromarray(panel, mode="RGB"), (index * width, bar))
        draw.text((index * width + 4, 3), f"{label} {names[index]}", fill=(230, 230, 230))
    return canvas


def _build_dataset(args) -> tuple[Dataset, str]:
    resolution = args.resolution
    clip_ids = args.clip_ids or None
    if not args.synthetic:
        dataset = ClipDataset(
            args.data_root,
            split=args.split,
            resolution=resolution,
            load_mask=True,
            clip_ids=clip_ids,
        )
        if len(dataset) > 0:
            return dataset, str(args.split)
        print(
            f"[evaluate_int] no clips under {args.data_root} split={args.split!r}; "
            "falling back to SyntheticDataset (same behaviour as nru.evaluate)"
        )
    dataset = SyntheticDataset(
        split=str(args.split or "combo_test"),
        resolution=resolution,
        num_clips=int(args.synthetic_clips),
        num_frames=int(args.synthetic_frames),
        seed=int(args.seed),
        load_mask=True,
    )
    return dataset, f"synthetic/{args.split}"


def _bitwise_compare(
    reference: Int8Reference,
    simulation: QuantizedTorchModel,
    dataset: Dataset,
    *,
    frames: int,
    resolution: Sequence[int],
) -> dict[str, Any]:
    """Compare every collected intermediate tensor + the final image."""
    count = min(int(frames), len(dataset))
    rows: dict[str, dict[str, Any]] = {}
    frames_checked = 0
    for index in range(count):
        sample = dataset[index]
        motion = sample["motion"].numpy()[None]
        velocity = sample["velocity"].numpy()[None]
        ref = reference.forward(motion, velocity, resolution=resolution, collect=True)
        sim = simulation.forward(
            torch.from_numpy(motion), torch.from_numpy(velocity), resolution=resolution, collect=True
        )
        for name, ref_value in ref["layers"].items():
            if name not in sim["layers"]:
                raise KeyError(f"torch simulation did not collect layer {name!r}")
            sim_value = sim["layers"][name].detach().cpu().numpy()
            if ref_value.shape != sim_value.shape:
                raise RuntimeError(
                    f"{name}: shape {ref_value.shape} vs {sim_value.shape}"
                )
            diff = int(np.max(np.abs(ref_value.astype(np.int64) - sim_value.astype(np.int64))))
            row = rows.setdefault(
                name,
                {"name": name, "shape": list(ref_value.shape), "max_abs_diff": 0, "frames": 0},
            )
            row["max_abs_diff"] = max(int(row["max_abs_diff"]), diff)
            row["frames"] += 1
        final_diff = int(
            np.max(
                np.abs(
                    ref["image_q"].astype(np.int64)
                    - sim["image_q"].detach().cpu().numpy().astype(np.int64)
                )
            )
        )
        rows.setdefault(
            "image.q",
            {"name": "image.q", "shape": list(ref["image_q"].shape), "max_abs_diff": 0, "frames": 0},
        )
        rows["image.q"]["max_abs_diff"] = max(int(rows["image.q"]["max_abs_diff"]), final_diff)
        rows["image.q"]["frames"] += 1
        frames_checked += 1

    layers = [rows[name] for name in sorted(rows)]
    max_diff = max((int(row["max_abs_diff"]) for row in layers), default=0)
    result = {
        "frames": frames_checked,
        "all_equal": max_diff == 0,
        "max_abs_diff": max_diff,
        "layers": layers,
    }
    if max_diff != 0:
        bad = [row for row in layers if row["max_abs_diff"]]
        raise RuntimeError(f"reference/int8 mismatch (max_abs_diff={max_diff}): {bad[:5]}")
    return result


@torch.no_grad()
def evaluate_int8(
    float_model: torch.nn.Module | Sequence[torch.nn.Module],
    simulation: QuantizedTorchModel,
    dataset: Dataset,
    *,
    split_name: str,
    float_labels: Sequence[str] | None = None,
    device: torch.device | str = "cpu",
    batch_size: int = 8,
    num_workers: int = 0,
    max_samples: int | None = None,
    ssim_max_samples: int | None = 256,
    grid_dir: str | Path | None = None,
    num_grids: int = 4,
    seed: int = 0,
    progress: bool = False,
) -> dict[str, Any]:
    device = torch.device(device)
    if isinstance(float_model, (list, tuple)):
        float_models = list(float_model)
    else:
        float_models = [float_model]
    if not float_models:
        raise ValueError("at least one float model is required")
    if float_labels is None:
        float_labels = (
            ["float"]
            if len(float_models) == 1
            else [f"float{index + 1}" for index in range(len(float_models))]
        )
    if len(float_labels) != len(float_models):
        raise ValueError(
            f"{len(float_labels)} float labels for {len(float_models)} models"
        )
    dataset = _subset(dataset, max_samples)
    loader = build_dataloader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        seed=seed,
        pin_memory=device.type == "cuda",
    )
    for model in float_models:
        model.eval()

    float_stats = [
        {
            "label": str(label),
            "psnr": [],
            "ssim": [],
            "iou": [],
            "face": [],
            "eye": [],
            "mouth": [],
            "max_diff": 0.0,
            "squared_error": 0.0,
            "compared_values": 0,
        }
        for label in float_labels
    ]
    int_psnr: list[float] = []
    int_ssim: list[float] = []
    int_iou: list[float] = []
    # Face-region metrics (only when the split has regions.npz).
    int_face: list[float] = []
    int_eye: list[float] = []
    int_mouth: list[float] = []
    grid_count = 0
    ssim_limit = len(dataset) if ssim_max_samples is None else int(ssim_max_samples)
    count = 0

    iterator = loader
    if progress:
        try:
            from tqdm import tqdm

            iterator = tqdm(loader, desc=f"eval_int {split_name}", leave=False)
        except Exception:
            pass

    for batch in iterator:
        image = batch["image"].to(device=device, dtype=torch.float32)
        mask = batch["mask"].to(device=device, dtype=torch.float32)
        motion = batch["motion"].to(device=device, dtype=torch.float32)
        velocity = batch["velocity"].to(device=device, dtype=torch.float32)
        height, width = image.shape[-2:]

        float_outs = []
        for model in float_models:
            float_out = model(
                torch.cat([motion, velocity], dim=1), resolution=(height, width)
            )
            float_outs.append(
                (
                    float_out["image"].float().clamp(0.0, 1.0),
                    float_out["alpha"].float().clamp(0.0, 1.0),
                )
            )

        int_out = simulation.forward(motion, velocity, resolution=(height, width))
        int_pred = int_out["image"].to(device=device, dtype=torch.float32)
        int_alpha = int_out["alpha"].to(device=device, dtype=torch.float32)

        int_np = int_pred.cpu().numpy()
        target_np = image.cpu().numpy()
        int_alpha_np = int_alpha.cpu().numpy()
        mask_np = mask.cpu().numpy()

        int_psnr.extend(float(v) for v in psnr(int_np, target_np))
        if count < ssim_limit:
            int_ssim.extend(float(v) for v in ssim(int_np, target_np))

        has_mask = batch.get("has_mask")
        if has_mask is None:
            valid = np.ones(len(int_np), dtype=bool)
        else:
            valid = has_mask.cpu().numpy().astype(bool)
        if valid.any():
            int_iou.extend(float(v) for v in mask_iou(int_alpha_np[valid], mask_np[valid]))

        has_regions = batch.get("has_regions")
        regions = batch.get("regions")
        regions_np = None
        region_indices: list[int] = []
        if has_regions is not None and regions is not None and bool(has_regions.any()):
            regions_np = regions.cpu().numpy().astype(np.float32)
            region_indices = [
                int(i) for i in np.nonzero(has_regions.cpu().numpy().astype(bool))[0]
            ]
            for i in region_indices:
                boxes = regions_np[i]
                face_px = box_to_pixels(boxes[REGION_INDEX["face"]], height, width)
                if face_px is not None:
                    int_face.append(_crop_psnr(int_np[i], target_np[i], face_px))
                eyes = [boxes[REGION_INDEX["eye_l"]], boxes[REGION_INDEX["eye_r"]]]
                mouth = [boxes[REGION_INDEX["mouth"]]]
                for name, group in (("eye", eyes), ("mouth", mouth)):
                    int_mae = _boxes_mae(int_np[i], target_np[i], group)
                    if int_mae is not None:
                        (int_eye if name == "eye" else int_mouth).append(int_mae)

        float_pred_nps = []
        for stat, (float_pred, float_alpha) in zip(float_stats, float_outs):
            pred_np = float_pred.cpu().numpy()
            alpha_np = float_alpha.cpu().numpy()
            float_pred_nps.append(pred_np)
            stat["psnr"].extend(float(v) for v in psnr(pred_np, target_np))
            if count < ssim_limit:
                stat["ssim"].extend(float(v) for v in ssim(pred_np, target_np))
            if valid.any():
                stat["iou"].extend(float(v) for v in mask_iou(alpha_np[valid], mask_np[valid]))
            if regions_np is not None:
                for i in region_indices:
                    boxes = regions_np[i]
                    face_px = box_to_pixels(boxes[REGION_INDEX["face"]], height, width)
                    if face_px is not None:
                        stat["face"].append(_crop_psnr(pred_np[i], target_np[i], face_px))
                    eyes = [boxes[REGION_INDEX["eye_l"]], boxes[REGION_INDEX["eye_r"]]]
                    mouth = [boxes[REGION_INDEX["mouth"]]]
                    for name, group in (("eye", eyes), ("mouth", mouth)):
                        float_mae = _boxes_mae(pred_np[i], target_np[i], group)
                        if float_mae is not None:
                            (stat["eye"] if name == "eye" else stat["mouth"]).append(float_mae)
            diff = np.abs(int_np - pred_np)
            stat["max_diff"] = max(float(stat["max_diff"]), float(diff.max()))
            stat["squared_error"] += float((diff.astype(np.float64) ** 2).sum())
            stat["compared_values"] += int(diff.size)

        if grid_dir is not None and grid_count < num_grids:
            grid_path = Path(grid_dir)
            grid_path.mkdir(parents=True, exist_ok=True)
            take = min(num_grids - grid_count, len(int_np))
            for i in range(take):
                label = f"{batch['clip_id'][i]} f{int(batch['frame'][i])}"
                grid = _compare_grid(
                    target_np[i],
                    [pred_np[i] for pred_np in float_pred_nps],
                    int_np[i],
                    label,
                    float_labels=[stat["label"] for stat in float_stats],
                )
                grid.save(grid_path / f"int8_grid_{grid_count:03d}.png")
                grid_count += 1

        count += len(int_np)

    def _mean(values: list[float]) -> float | None:
        return float(np.mean(values)) if values else None

    def _p10(values: list[float]) -> float | None:
        return float(np.percentile(values, 10)) if values else None

    def _summary(stat: dict[str, Any]) -> dict[str, Any]:
        return {
            "psnr": _mean(stat["psnr"]),
            "ssim": _mean(stat["ssim"]),
            "mask_iou": _mean(stat["iou"]),
            "psnr_p10": _p10(stat["psnr"]),
            "face_psnr": _mean(stat["face"]),
            "face_psnr_p10": _p10(stat["face"]),
            "eye_mae": _mean(stat["eye"]),
            "mouth_mae": _mean(stat["mouth"]),
        }

    int_mean = _mean(int_psnr)
    int_face_mean = _mean(int_face)
    int8_metrics = {
        "psnr": int_mean,
        "ssim": _mean(int_ssim),
        "mask_iou": _mean(int_iou),
        "psnr_p10": _p10(int_psnr),
        "face_psnr": int_face_mean,
        "face_psnr_p10": _p10(int_face),
        "eye_mae": _mean(int_eye),
        "mouth_mae": _mean(int_mouth),
    }

    floats = []
    for stat in float_stats:
        summary = _summary(stat)
        summary["label"] = stat["label"]
        summary["delta_db"] = summary["psnr"] - int_mean
        summary["delta_face_db"] = (
            None
            if summary["face_psnr"] is None or int_face_mean is None
            else summary["face_psnr"] - int_face_mean
        )
        summary["within_target"] = bool(summary["psnr"] - int_mean <= 1.0)
        summary["int8_max_abs_diff"] = float(stat["max_diff"])
        if stat["compared_values"]:
            mse = stat["squared_error"] / stat["compared_values"]
            summary["int8_psnr"] = float(10.0 * np.log10(1.0 / max(mse, 1e-12)))
        floats.append(summary)

    first = _summary(float_stats[0])
    result = {
        "split": split_name,
        "num_samples": int(count),
        "resolution": list(dataset[0]["image"].shape[-2:]) if len(dataset) else None,
        "float": first,
        "floats": floats,
        "int8": int8_metrics,
        "delta_face_db": (
            None
            if first["face_psnr"] is None or int_face_mean is None
            else first["face_psnr"] - int_face_mean
        ),
        "num_region_frames": len(int_face),
        "delta_db": first["psnr"] - int_mean,
        "target_db": 1.0,
        "within_target": bool(first["psnr"] - int_mean <= 1.0),
        "num_masked": len(int_iou),
        "grids": sorted(str(p) for p in Path(grid_dir).glob("int8_grid_*.png"))
        if grid_dir is not None
        else [],
    }
    if float_stats[0]["compared_values"]:
        result["float_int8_max_abs_diff"] = float(float_stats[0]["max_diff"])
        result["float_int8_psnr"] = floats[0]["int8_psnr"]
    return result


def _default_float_labels(checkpoints: Sequence[Path]) -> list[str]:
    if len(checkpoints) == 1:
        return ["float"]
    labels: list[str] = []
    for index, checkpoint in enumerate(checkpoints):
        label = checkpoint.parent.name or checkpoint.stem
        if label in labels:
            label = f"{label}#{index + 1}"
        labels.append(label)
    return labels


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate an NRU INT8 export")
    parser.add_argument("--int8", type=Path, required=True, help="int8 directory or int8.npz")
    parser.add_argument(
        "--float-checkpoint",
        type=Path,
        required=True,
        nargs="+",
        help="one or more float checkpoints; the first is the reference for legacy JSON keys",
    )
    parser.add_argument(
        "--float-labels",
        nargs="+",
        default=None,
        help="display labels for --float-checkpoint (default: run directory names)",
    )
    parser.add_argument("--split", type=str, default="combo_test")
    parser.add_argument("--data-root", type=Path, default=Path("data/pool"))
    parser.add_argument("--clip-ids", nargs="*", default=None)
    parser.add_argument("--resolution", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--ssim-samples", type=int, default=256)
    parser.add_argument("--compare-frames", type=int, default=8)
    parser.add_argument("--num-grids", type=int, default=4)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--int-device",
        type=str,
        default="auto",
        help="integer simulation device; CUDA is bit-identical to CPU (TF32 disabled)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--synthetic-clips", type=int, default=2)
    parser.add_argument("--synthetic-frames", type=int, default=32)
    args = parser.parse_args(argv)

    int8_dir = args.int8 if args.int8.is_dir() else args.int8.parent
    npz_path = int8_dir / "int8.npz" if args.int8.is_dir() else args.int8
    manifest_path = int8_dir / "int8.json"
    if not npz_path.exists():
        raise SystemExit(f"missing {npz_path}")

    float_device_name = args.device
    if float_device_name == "auto":
        float_device_name = "cuda" if torch.cuda.is_available() else "cpu"
    float_device = torch.device(float_device_name)

    checkpoints = [Path(checkpoint) for checkpoint in args.float_checkpoint]
    if args.float_labels is not None and len(args.float_labels) != len(checkpoints):
        raise SystemExit(
            f"--float-labels has {len(args.float_labels)} entries for "
            f"{len(checkpoints)} --float-checkpoint values"
        )
    float_labels = (
        list(args.float_labels)
        if args.float_labels is not None
        else _default_float_labels(checkpoints)
    )
    float_models = []
    for checkpoint in checkpoints:
        model, _config, _payload = load_checkpoint_model(checkpoint, device=float_device)
        float_models.append(model)
    if args.resolution is None:
        args.resolution = int(float_models[0].resolution[0])
    native_resolutions = {tuple(int(v) for v in model.resolution) for model in float_models}
    if len(native_resolutions) > 1:
        print(
            f"[evaluate_int] warning: checkpoints have different native resolutions "
            f"{sorted(native_resolutions)}; rendering at {args.resolution}"
        )

    int_device_name = args.int_device
    if int_device_name == "auto":
        int_device_name = "cuda" if torch.cuda.is_available() else "cpu"
    simulation = QuantizedTorchModel(npz_path, device=int_device_name)
    reference = Int8Reference(*load_int8(npz_path))
    dataset, split_name = _build_dataset(args)
    if len(dataset) == 0:
        raise SystemExit(f"empty dataset for split={args.split!r}")

    out_dir = args.out
    if out_dir is None:
        out_dir = int8_dir / f"eval_{split_name.replace('/', '_')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[evaluate_int] split={split_name} frames={len(dataset)} "
        f"resolution={args.resolution} float_device={float_device} "
        f"int_device={simulation.device} floats={float_labels}"
    )
    result = evaluate_int8(
        float_models,
        simulation,
        dataset,
        split_name=split_name,
        float_labels=float_labels,
        device=float_device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_samples=args.max_samples,
        ssim_max_samples=args.ssim_samples,
        grid_dir=out_dir,
        num_grids=args.num_grids,
        seed=args.seed,
        progress=True,
    )
    bitwise = _bitwise_compare(
        reference,
        simulation,
        dataset,
        frames=args.compare_frames,
        resolution=(args.resolution, args.resolution),
    )
    result["bitwise"] = bitwise
    result["int8_path"] = str(npz_path)
    result["float_checkpoint"] = str(checkpoints[0])
    result["float_checkpoints"] = [str(checkpoint) for checkpoint in checkpoints]
    result["float_labels"] = float_labels
    result["float_device"] = str(float_device)
    result["int_device"] = str(simulation.device)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        result["calibration"] = manifest.get("calibration")
        result["manifest_summary"] = manifest.get("summary")
        result["model_config"] = manifest.get("model_config")

    report_path = out_dir / "metrics_int8.json"
    report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "split": split_name,
                "num_samples": result["num_samples"],
                "float_psnr": round(result["float"]["psnr"], 4),
                "int8_psnr": round(result["int8"]["psnr"], 4),
                "delta_db": round(result["delta_db"], 4),
                "float_face_psnr": result["float"]["face_psnr"],
                "int8_face_psnr": result["int8"]["face_psnr"],
                "delta_face_db": result["delta_face_db"],
                "within_target": result["within_target"],
                "float_iou": result["float"]["mask_iou"],
                "int8_iou": result["int8"]["mask_iou"],
                "floats": [
                    {
                        "label": item["label"],
                        "psnr": round(item["psnr"], 4),
                        "face_psnr": item["face_psnr"],
                        "delta_db": round(item["delta_db"], 4),
                        "delta_face_db": item["delta_face_db"],
                        "within_target": item["within_target"],
                        "int8_max_abs_diff": item["int8_max_abs_diff"],
                        "int8_psnr": item.get("int8_psnr"),
                    }
                    for item in result["floats"]
                ],
                "bitwise_max_abs_diff": bitwise["max_abs_diff"],
                "bitwise_frames": bitwise["frames"],
                "bitwise_layers": len(bitwise["layers"]),
                "report": str(report_path),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
