"""Latency / throughput benchmark for the exported student on CPU and DirectML.

The benchmark drives a **fixed** 18-dim Motion State sequence (deterministic,
seeded, every dimension exercised) at 24 fps.  For each provider it reports
median / p95 wall-clock latency, session-only latency and FPS.

CLI::

    python -m nru.deploy.bench --model runs/onnx/a2p_512_final/model.onnx \
        --frames 120 --providers both

    # Intel iGPU on a machine that also has a dGPU (adapter order: 0=dGPU, 1=iGPU)
    python -m nru.deploy.bench --model ... --provider dml --dml-device-id 1

    # parity against the checkpoint while benchmarking
    python -m nru.deploy.bench --model ... --checkpoint runs/a2p_512_final/best.pth
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..motion import DIM_NAMES, DIM_RANGES, NUM_DIMS, clamp_motion, velocity_from_motion
from .onnx_runtime import DML, OnnxRenderer, available_providers

__all__ = ["build_sequence", "benchmark_provider", "run_benchmark", "main"]


def build_sequence(frames: int = 120, fps: float = 24.0, seed: int = 17) -> tuple[np.ndarray, np.ndarray]:
    """A smooth, deterministic ``(frames, 18)`` motion sequence + velocity.

    Each dimension gets its own low-frequency sinusoid inside its declared
    range, so all 18 inputs (including camera and negative head dims) move.
    """
    frames = max(int(frames), 1)
    rng = np.random.default_rng(int(seed))
    t = np.arange(frames, dtype=np.float32) / float(fps)
    motion = np.zeros((frames, NUM_DIMS), dtype=np.float32)
    for i, name in enumerate(DIM_NAMES):
        lo, hi = DIM_RANGES[name]
        freq = float(rng.uniform(0.35, 1.6))
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        amplitude = float(rng.uniform(0.55, 0.95))
        u = 0.5 + 0.5 * amplitude * np.sin(2.0 * np.pi * freq * t + phase)
        motion[:, i] = lo + (hi - lo) * np.clip(u, 0.0, 1.0)
    motion = clamp_motion(motion)
    velocity = velocity_from_motion(motion, fps)
    return motion, velocity


def _percentiles(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "median_ms": float(np.median(array)),
        "p95_ms": float(np.percentile(array, 95)),
        "mean_ms": float(array.mean()),
        "min_ms": float(array.min()),
        "max_ms": float(array.max()),
    }


def benchmark_provider(
    model: str | Path,
    motion: np.ndarray,
    velocity: np.ndarray,
    *,
    provider: str = "dml",
    dml_device_id: int | None = None,
    require_dml: bool = False,
    warmup: int = 10,
) -> dict[str, Any]:
    """Benchmark one provider; returns timings plus the actual active provider."""
    renderer = OnnxRenderer(
        model,
        providers=provider,
        dml_device_id=dml_device_id,
        require_dml=require_dml,
    )
    frames = len(motion)
    warmup = max(0, min(int(warmup), frames - 1))
    for index in range(warmup):
        renderer.render(motion[index], velocity[index])
    renderer.reset_latency()

    wall_ms: list[float] = []
    start = time.perf_counter()
    for index in range(frames):
        t0 = time.perf_counter()
        renderer.render(motion[index], velocity[index])
        wall_ms.append(1000.0 * (time.perf_counter() - t0))
    elapsed = time.perf_counter() - start
    session = renderer.latency_ms()
    result = {
        "requested_provider": provider,
        "provider": renderer.provider,
        "providers": renderer.providers,
        "dml_device_id": dml_device_id,
        "fallback_reason": renderer.fallback_reason,
        "resolution": renderer.resolution,
        "frames": frames,
        "warmup": warmup,
        **{f"wall_{key}": value for key, value in _percentiles(wall_ms).items()},
        "fps": float(frames / elapsed),
        "session_median_ms": session["median"],
        "session_p95_ms": session["p95"],
    }
    return result


def _parity(
    model: str | Path,
    checkpoint: str | Path,
    motion: np.ndarray,
    velocity: np.ndarray,
    *,
    providers: Sequence[str],
    dml_device_id: int | None = None,
    frames: int = 4,
) -> dict[str, Any]:
    import torch

    from .export_onnx import load_checkpoint_model

    torch_model, _cfg, _ckpt, _box = load_checkpoint_model(checkpoint)
    count = min(int(frames), len(motion))
    x = np.concatenate([motion[:count], velocity[:count]], axis=1).astype(np.float32)
    report: dict[str, Any] = {"frames": count, "resolution": None, "results": {}}
    ref_image = ref_alpha = None
    for provider in providers:
        if provider == "dml" and DML not in available_providers():
            report["results"][provider] = {"available": False}
            continue
        renderer = OnnxRenderer(model, providers=provider, dml_device_id=dml_device_id)
        if ref_image is None:
            with torch.inference_mode():
                ref = torch_model(torch.from_numpy(x), resolution=renderer.resolution)
            ref_image = ref["image"].clamp(0.0, 1.0).numpy()
            ref_alpha = ref["alpha"].clamp(0.0, 1.0).numpy()
            report["resolution"] = renderer.resolution
        elif renderer.resolution != report["resolution"]:
            report["results"][provider] = {"available": False, "reason": "resolution mismatch"}
            continue
        out = renderer.render_batch(motion[:count], velocity[:count])
        report["results"][provider] = {
            "available": True,
            "provider": renderer.provider,
            "image_max_abs_diff": float(np.abs(out["image"] - ref_image).max()),
            "image_mean_abs_diff": float(np.abs(out["image"] - ref_image).mean()),
            "alpha_max_abs_diff": float(np.abs(out["alpha"] - ref_alpha).max()),
            "alpha_mean_abs_diff": float(np.abs(out["alpha"] - ref_alpha).mean()),
        }
    return report


def run_benchmark(
    model: str | Path,
    *,
    frames: int = 120,
    warmup: int = 10,
    providers: str = "both",
    dml_device_id: int | None = None,
    seed: int = 17,
    checkpoint: str | Path | None = None,
    parity_frames: int = 4,
) -> dict[str, Any]:
    motion, velocity = build_sequence(frames, seed=seed)
    if providers == "both":
        requested = ["dml", "cpu"]
    elif providers in ("dml", "cpu"):
        requested = [providers]
    else:
        raise ValueError(f"unknown providers {providers!r}")
    rows = []
    for provider in requested:
        if provider == "dml" and DML not in available_providers():
            rows.append({"requested_provider": "dml", "available": False})
            continue
        rows.append(
            benchmark_provider(
                model,
                motion,
                velocity,
                provider=provider,
                dml_device_id=dml_device_id,
                warmup=warmup,
            )
        )
    report: dict[str, Any] = {
        "model": str(model),
        "sequence": {"frames": len(motion), "fps": 24.0, "seed": int(seed)},
        "results": rows,
    }
    if checkpoint is not None:
        report["parity"] = _parity(
            model,
            checkpoint,
            motion,
            velocity,
            providers=[row["requested_provider"] for row in rows if row.get("provider")],
            dml_device_id=dml_device_id,
            frames=parity_frames,
        )
    return report


def format_table(report: dict[str, Any]) -> str:
    header = f"{'provider':<10} {'active':<22} {'median':>9} {'p95':>9} {'fps':>7}  note"
    lines = [header, "-" * len(header)]
    for row in report["results"]:
        if not row.get("provider"):
            lines.append(f"{row['requested_provider']:<10} {'unavailable':<22} {'-':>9} {'-':>9} {'-':>7}")
            continue
        note = row.get("fallback_reason") or ""
        if row.get("dml_device_id") is not None:
            note = f"dml device_id={row['dml_device_id']} {note}".strip()
        lines.append(
            f"{row['requested_provider']:<10} {row['provider']:<22} "
            f"{row['wall_median_ms']:9.2f} {row['wall_p95_ms']:9.2f} {row['fps']:7.1f}  {note}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark an exported NRU student ONNX model")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--providers", choices=["both", "dml", "cpu"], default="both")
    parser.add_argument("--dml-device-id", type=int, default=None, help="DirectML adapter index (0 = first)")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--checkpoint", type=Path, default=None, help="also report PyTorch-vs-ONNX parity")
    parser.add_argument("--parity-frames", type=int, default=4)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    report = run_benchmark(
        args.model,
        frames=args.frames,
        warmup=args.warmup,
        providers=args.providers,
        dml_device_id=args.dml_device_id,
        seed=args.seed,
        checkpoint=args.checkpoint,
        parity_frames=args.parity_frames,
    )
    print(format_table(report))
    print()
    print(json.dumps(report, indent=2))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
