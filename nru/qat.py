"""Quantization-aware fine-tuning (QAT) for the NRU student (A3 final).

Fake-quantizes weights (per-output-channel), activations (per-tensor), the
feature tables and the sampled table output, using the same round-half-away
rule as the integer reference.  Scales are frozen from a PTQ calibration pass;
only the float weights are trained.  The resulting checkpoint is exported with
``nru.quantize`` and must still pass the 0-error reference/simulation tests.

CLI::

    python -m nru.qat --checkpoint runs/<run>/best.pth \
        --out runs/<run>/int8_qat/qat_model.pth \
        --steps 1600 --lr 1e-4 --batch-size 16

This module deliberately does not touch ``nru/models/student.py``: modules are
wrapped at runtime with a fake-quant forward, and the feature table is
fake-quantized by wrapping ``grid_sample_deterministic``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import ClipDataset, build_dataloader
from .evaluate import load_checkpoint_model
from .losses import LossWeights, reconstruction_loss
from .quantize import _layer_specs, calibrate, _iter_calibration_batches

__all__ = ["run_qat", "main"]


def _round_away(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.floor(torch.abs(x) + 0.5)


def _fake_quant(x: torch.Tensor, scale: float | torch.Tensor) -> torch.Tensor:
    """Round/clamp with a straight-through gradient."""
    q = _round_away(x / scale).clamp(-127, 127) * scale
    return x + (q - x).detach()


def _per_channel_weight_scale(weight: torch.Tensor) -> torch.Tensor:
    shape = (weight.shape[0],) + (1,) * (weight.dim() - 1)
    absmax = weight.detach().abs().amax(dim=tuple(range(1, weight.dim())))
    scale = (absmax / 127.0).clamp_min(1e-8)
    return scale.reshape(shape)


def _wrap_linear(module: nn.Linear, in_scale: float, out_scale: float) -> None:
    def forward(x: torch.Tensor) -> torch.Tensor:
        weight = module.weight
        w_scale = _per_channel_weight_scale(weight)
        weight_q = _fake_quant(weight, w_scale)
        if module.bias is not None:
            bias_scale = in_scale * w_scale.reshape(-1)
            bias_q = _fake_quant(module.bias, bias_scale)
        else:
            bias_q = None
        x_q = _fake_quant(x, in_scale)
        out = F.linear(x_q, weight_q, bias_q)
        return _fake_quant(out, out_scale)

    module.forward = forward  # type: ignore[method-assign]


def _wrap_conv1x1(module: nn.Conv2d, in_scale: float, out_scale: float) -> None:
    def forward(x: torch.Tensor) -> torch.Tensor:
        weight = module.weight
        w_scale = _per_channel_weight_scale(weight)
        weight_q = _fake_quant(weight, w_scale)
        if module.bias is not None:
            bias_scale = in_scale * w_scale.reshape(-1)
            bias_q = _fake_quant(module.bias, bias_scale)
        else:
            bias_q = None
        x_q = _fake_quant(x, in_scale)
        out = F.conv2d(
            x_q,
            weight_q,
            bias_q,
            stride=module.stride,
            padding=module.padding,
            dilation=module.dilation,
            groups=module.groups,
        )
        return _fake_quant(out, out_scale)

    module.forward = forward  # type: ignore[method-assign]


def _wrap_feature_tables(model: nn.Module, calibration: dict) -> None:
    import nru.models.student as student

    renderer = model.renderer
    char_shape = tuple(renderer.char_table_size)
    scene_shape = tuple(renderer.scene_table_size)
    char_scale = float(renderer.char_feature_table.detach().abs().max().item()) / 127.0
    scene_scale = float(renderer.scene_feature_table.detach().abs().max().item()) / 127.0
    char_scale = max(char_scale, 1e-8)
    scene_scale = max(scene_scale, 1e-8)
    print(f"[qat] table scales char={char_scale:.6f} scene={scene_scale:.6f}")
    original = student.grid_sample_deterministic

    def wrapper(table: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        shape = tuple(table.shape[-2:])
        if shape == char_shape:
            scale = char_scale
        elif shape == scene_shape:
            scale = scene_scale
        else:
            return original(table, grid)
        table_q = _fake_quant(table, scale)
        out = original(table_q, grid)
        return _fake_quant(out, scale)

    student.grid_sample_deterministic = wrapper


def prepare_qat(model: nn.Module, calibration: dict) -> nn.Module:
    scales = calibration["scales"]
    modules = dict(model.named_modules())
    count = 0
    for spec in _layer_specs(model.to_config()):
        module_name = spec.weight_key[: -len(".weight")]
        module = modules.get(module_name)
        if module is None:
            raise KeyError(f"module {module_name!r} not found")
        in_scale = float(scales[spec.in_scale_key])
        out_scale = float(scales[spec.out_scale_key])
        if isinstance(module, nn.Linear):
            _wrap_linear(module, in_scale, out_scale)
        elif isinstance(module, nn.Conv2d):
            _wrap_conv1x1(module, in_scale, out_scale)
        else:
            raise TypeError(f"unsupported layer {module_name!r}: {type(module)}")
        count += 1
    _wrap_feature_tables(model, calibration)
    print(f"[qat] wrapped {count} matmul layers + 2 feature-table samplers")
    return model


def freeze_qat(model: nn.Module, calibration: dict) -> None:
    """Snap weights/bias/tables to their fake-quantized values before saving.

    Without this step the optimizer can leave huge float weights that are only
    usable through the clamp; a fresh float load would then be broken.
    """
    scales = calibration["scales"]
    modules = dict(model.named_modules())
    for spec in _layer_specs(model.to_config()):
        module = modules[spec.weight_key[: -len(".weight")]]
        in_scale = float(scales[spec.in_scale_key])
        w_scale = _per_channel_weight_scale(module.weight)
        module.weight.data.copy_(
            (_round_away(module.weight.data / w_scale).clamp(-127, 127) * w_scale)
        )
        if module.bias is not None:
            bias_scale = in_scale * w_scale.reshape(-1)
            module.bias.data.copy_(
                (
                    _round_away(module.bias.data / bias_scale).clamp(
                        -(2**31), 2**31 - 1
                    )
                    * bias_scale
                )
            )
    renderer = model.renderer
    for name, table in (
        ("char", renderer.char_feature_table),
        ("scene", renderer.scene_feature_table),
    ):
        scale = max(float(table.detach().abs().max().item()) / 127.0, 1e-8)
        table.data.copy_((_round_away(table.data / scale).clamp(-127, 127) * scale))
    print("[qat] frozen weights/bias/tables to their INT8 grid")


def run_qat(
    model: nn.Module,
    dataset,
    calibration: dict,
    *,
    out_path: Path,
    steps: int = 1600,
    epochs: int = 1,
    batch_size: int = 16,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    num_workers: int = 4,
    seed: int = 0,
    device: torch.device | str = "cuda",
) -> dict:
    device = torch.device(device)
    prepare_qat(model, calibration)
    model.to(device)
    model.train()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    loss_weights = LossWeights(mse=1.0, l1=0.5, bce=0.1, composite=0.0)
    total_steps = min(int(steps), int(epochs) * max(1, len(dataset) // max(1, batch_size)))
    print(
        f"[qat] frames={len(dataset)} batch={batch_size} steps={total_steps} "
        f"lr={lr} device={device}"
    )
    started = time.time()
    step = 0
    running: list[float] = []
    for epoch in range(int(epochs)):
        loader = build_dataloader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            seed=seed + epoch * 1_000_003,
            pin_memory=device.type == "cuda",
        )
        for batch in loader:
            if step >= total_steps:
                break
            image = batch["image"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            motion = batch["motion"].to(device, non_blocking=True)
            velocity = batch["velocity"].to(device, non_blocking=True)
            has_mask = batch.get("has_mask")
            if has_mask is not None:
                has_mask = has_mask.to(device, non_blocking=True)
            out = model(torch.cat([motion, velocity], dim=1), resolution=image.shape[-2:])
            loss, parts = reconstruction_loss(
                out["image"],
                image,
                alpha=out["alpha"],
                mask=mask,
                has_mask=has_mask,
                char_rgb=out.get("char_rgb"),
                weights=loss_weights,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running.append(float(loss.detach()))
            step += 1
            if step % 250 == 0:
                torch.save(
                    {
                        "version": 1,
                        "kind": "nru-qat",
                        "model_config": model.to_config(),
                        "model": model.state_dict(),
                        "qat": {
                            "steps": step,
                            "lr": float(lr),
                            "batch_size": int(batch_size),
                            "elapsed_s": round(time.time() - started, 2),
                            "calibration": {k: v for k, v in calibration.items() if k != "acts"},
                        },
                    },
                    out_path.with_name("qat_last.pth"),
                )
            if step % 50 == 0:
                recent = sum(running[-50:]) / len(running[-50:])
                print(
                    f"[qat] step {step}/{total_steps} loss={recent:.6f} "
                    f"mse={parts['mse']:.6f} l1={parts['l1']:.6f} "
                    f"bce={parts['bce']:.6f} elapsed={time.time()-started:.1f}s",
                    flush=True,
                )
        if step >= total_steps:
            break

    elapsed = time.time() - started
    freeze_qat(model, calibration)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "kind": "nru-qat",
        "model_config": model.to_config(),
        "model": model.state_dict(),
        "qat": {
            "steps": step,
            "epochs": int(epochs),
            "lr": float(lr),
            "batch_size": int(batch_size),
            "elapsed_s": round(elapsed, 2),
            "calibration": {k: v for k, v in calibration.items() if k != "acts"},
        },
    }
    torch.save(payload, out_path)
    print(f"[qat] saved {out_path} ({elapsed:.1f}s, {step} steps)")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="QAT fine-tuning for the NRU student")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data/pool"))
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--calib-samples", type=int, default=256)
    parser.add_argument("--calib-method", choices=("max-abs", "percentile"), default="percentile")
    parser.add_argument("--calib-percentile", type=float, default=99.99)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args(argv)

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    model, _config, _payload = load_checkpoint_model(args.checkpoint, device=device)
    dataset = ClipDataset(
        args.data_root,
        split=args.split,
        resolution=args.resolution,
        load_mask=True,
    )
    if len(dataset) == 0:
        raise SystemExit(f"no clips under {args.data_root} split={args.split!r}")
    calibration = calibrate(
        model,
        _iter_calibration_batches(dataset, num_samples=args.calib_samples, batch_size=8),
        resolution=args.resolution,
        method=args.calib_method,
        percentile=args.calib_percentile,
        device=device,
    )
    calibration["dataset"] = args.split
    calibration["num_samples"] = args.calib_samples
    run_qat(
        model,
        dataset,
        calibration,
        out_path=args.out,
        steps=args.steps,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        seed=args.seed,
        device=device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
