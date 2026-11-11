"""A4 label/conditioning noise experiment.

Two modes:

``--mode eval`` (default, the original A4 experiment)
    Inference-time sensitivity of a trained student: PSNR drop when its Motion
    State input is noisy, delayed or jittery, and the (trivial) PSNR against
    noisy / shifted teacher frames.  No training.

``--mode finetune`` (A2+ protocol, training-label noise)
    What B2/B3 actually need to know: how much does the student lose when it is
    *trained* on imperfect labels?  Every condition starts from the same
    checkpoint and is trained for the same small step budget on the same clip
    subset with the same batch order, differing only in the corruption applied
    to the training labels:

    * ``motion``   - Gaussian noise (sigma per normalised dim) on the Motion
      State labels, fixed per frame; velocity is recomputed from the noisy
      motion (as a tracker would), or kept clean with ``--velocity-from clean``
    * ``jitter``   - the same with temporally low-passed noise
    * ``pixel``    - Gaussian noise (sigma in 8-bit levels) on the teacher images
    * ``misalign`` - teacher image / mask / regions taken ``k`` frames later
      than the Motion State (``k`` may be negative)

    plus a ``clean`` control under the identical budget.  All conditions are
    evaluated on *clean* held-out frames (``combo_test`` / ``mocap_test``):
    full-frame PSNR and face-crop PSNR; the table reports the drop relative to
    the clean control.  Training is fp32 only (bf16 autocast rounds the
    sampling grid and the tables overfit to it).

    The model is built from the checkpoint's own ``model_config`` (so
    ``dyn_basis`` etc. work) and the loss weights come from the checkpoint's
    training config (``--loss-config`` overrides).  Frames are preloaded into
    memory at ``--resolution`` so one condition costs only GPU steps.

CLI::

    python -m nru.noise_experiment --mode finetune \
        --checkpoint runs/a2p_512_final/best.pth --data-root data/pool512 \
        --resolution 256 --train-clips 48 --steps 400 --batch-size 16 \
        --out-dir runs/a2p_noise_final
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .metrics import psnr
from .motion import NUM_DIMS, clamp_motion, velocity_from_motion
from .runtime import NeuralRenderer


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _face_box_pixels(regions: np.ndarray | None, frame: int, height: int, width: int):
    """Pixel box ``(y0, y1, x0, x1)`` of the face region of one frame, or None."""
    if regions is None:
        return None
    from .regions import REGION_INDEX, box_to_pixels

    return box_to_pixels(regions[frame][REGION_INDEX["face"]], height, width)


def _face_psnr(pred: np.ndarray, target: np.ndarray, regions: np.ndarray | None) -> list[float]:
    """Face-crop PSNR for every frame of ``(T, 3, H, W)`` that has a face box."""
    values: list[float] = []
    if regions is None:
        return values
    height, width = pred.shape[-2:]
    for frame in range(len(pred)):
        box = _face_box_pixels(regions, frame, height, width)
        if box is None:
            continue
        y0, y1, x0, x1 = box
        diff = pred[frame, :, y0:y1, x0:x1].astype(np.float64) - target[frame, :, y0:y1, x0:x1]
        values.append(float(10.0 * np.log10(1.0 / max(float(np.mean(diff * diff)), 1e-12))))
    return values


def load_clip(clip_dir: Path, resolution: int) -> dict:
    from PIL import Image

    data = np.load(clip_dir / "params.npz")
    motion = np.asarray(data["motion"], dtype=np.float32)
    frame_paths = sorted((clip_dir / "frames").glob("*.png"))
    images = []
    for p in frame_paths:
        im = Image.open(p).convert("RGB").resize((resolution, resolution), Image.BILINEAR)
        images.append(np.asarray(im, dtype=np.float32) / 255.0)
    target = np.stack(images).transpose(0, 3, 1, 2)
    regions = None
    regions_path = clip_dir / "regions.npz"
    if regions_path.exists():
        from .regions import load_regions_file

        try:
            regions = load_regions_file(regions_path, num_frames=len(motion))
        except (ValueError, OSError, KeyError):
            regions = None
    return {"motion": motion, "target": target, "clip_id": clip_dir.name, "regions": regions}


def lowpass_noise(rng: np.random.Generator, shape: tuple[int, int], sigma: float, kernel: int = 9) -> np.ndarray:
    raw = rng.normal(0.0, 1.0, shape).astype(np.float32)
    if kernel > 1:
        k = np.ones(kernel, dtype=np.float32) / kernel
        for d in range(shape[1]):
            raw[:, d] = np.convolve(raw[:, d], k, mode="same")
    std = raw.std() or 1.0
    return raw / std * sigma


# ---------------------------------------------------------------------------
# Mode "eval": inference-time sensitivity (original A4)
# ---------------------------------------------------------------------------


def _render_clip(renderer: NeuralRenderer, motion: np.ndarray, use_velocity: bool) -> np.ndarray:
    velocity = velocity_from_motion(motion) if use_velocity else None
    frames = []
    for index, m in enumerate(motion):
        v = None if velocity is None else velocity[index]
        frames.append(renderer.render(m, v)["image"].transpose(2, 0, 1))
    return np.stack(frames)


def evaluate_condition(
    renderer: NeuralRenderer,
    clip: dict,
    motion: np.ndarray,
    target: np.ndarray,
    *,
    use_velocity: bool = False,
    regions: np.ndarray | None = None,
    with_face: bool = False,
):
    """Mean PSNR of ``render(motion)`` against ``target``.

    Returns a float (original behaviour) or ``(psnr, face_psnr | None)`` when
    ``with_face`` is set.
    """
    pred = _render_clip(renderer, motion, use_velocity)
    value = float(np.mean(psnr(pred, target)))
    if not with_face:
        return value
    face = _face_psnr(pred, target, regions)
    return value, (float(np.mean(face)) if face else None)


def run(args) -> dict:
    renderer = NeuralRenderer(args.checkpoint, device=args.device, resolution=args.resolution)
    clip_dirs = sorted(p.parent for p in Path(args.root).rglob("params.npz"))
    if args.max_clips:
        clip_dirs = clip_dirs[: args.max_clips]
    if not clip_dirs:
        raise SystemExit(f"no clips under {args.root}")
    clips = [load_clip(d, args.resolution) for d in clip_dirs]
    rng = np.random.default_rng(args.seed)
    use_velocity = getattr(args, "velocity", "zero") == "finite-diff"
    conditions: dict[str, list[dict]] = {
        "param_gauss": [],
        "param_delay": [],
        "param_jitter": [],
        "label_gauss": [],
        "label_delay": [],
    }
    clean_psnrs = []
    clean_faces = []

    def measure(clip, motion, target, regions):
        value, face = evaluate_condition(
            renderer, clip, motion, target,
            use_velocity=use_velocity, regions=regions, with_face=True,
        )
        return {"psnr": value, "face_psnr": face}

    for clip in clips:
        motion, target = clip["motion"], clip["target"]
        T = min(len(motion), len(target))
        motion, target = motion[:T], target[:T]
        regions = clip.get("regions")
        regions = None if regions is None else regions[:T]
        clean = measure(clip, motion, target, regions)
        clean_psnrs.append(clean["psnr"])
        if clean["face_psnr"] is not None:
            clean_faces.append(clean["face_psnr"])

        for sigma in (0.01, 0.02, 0.05, 0.1, 0.2):
            noisy = clamp_motion(motion + rng.normal(0.0, sigma, motion.shape).astype(np.float32))
            conditions["param_gauss"].append({"sigma": sigma, **measure(clip, noisy, target, regions)})

        for k in (1, 2, 4, 8):
            delayed = np.concatenate([np.repeat(motion[:1], k, axis=0), motion[:-k]], axis=0)
            conditions["param_delay"].append({"frames": k, **measure(clip, delayed, target, regions)})

        for sigma in (0.01, 0.02, 0.05, 0.1):
            jitter = lowpass_noise(rng, motion.shape, sigma)
            conditions["param_jitter"].append(
                {"sigma": sigma, **measure(clip, clamp_motion(motion + jitter), target, regions)}
            )

        for sigma in (1 / 255, 2 / 255, 4 / 255, 8 / 255):
            noisy_target = np.clip(target + rng.normal(0.0, sigma, target.shape), 0, 1)
            conditions["label_gauss"].append(
                {
                    "sigma": sigma,
                    **measure(clip, motion, noisy_target, regions),
                    "target_ceiling": float(np.mean(psnr(noisy_target, target))),
                }
            )

        for k in (1, 2, 4, 8):
            shifted = np.concatenate([np.repeat(target[:1], k, axis=0), target[:-k]], axis=0)
            shifted_regions = (
                None
                if regions is None
                else np.concatenate([np.repeat(regions[:1], k, axis=0), regions[:-k]], axis=0)
            )
            conditions["label_delay"].append({"frames": k, **measure(clip, motion, shifted, shifted_regions)})

    clean = float(np.mean(clean_psnrs))
    clean_face = float(np.mean(clean_faces)) if clean_faces else None
    summary: dict[str, list[dict]] = {}
    for name, rows in conditions.items():
        keys = [k for k in rows[0] if k not in ("psnr", "face_psnr", "target_ceiling")]
        grouped = []
        for value in sorted({row[keys[0]] for row in rows}):
            subset = [r for r in rows if r[keys[0]] == value]
            entry = {keys[0]: value, "psnr": float(np.mean([r["psnr"] for r in subset])), "drop": clean - float(np.mean([r["psnr"] for r in subset]))}
            faces = [r["face_psnr"] for r in subset if r.get("face_psnr") is not None]
            if faces and clean_face is not None:
                entry["face_psnr"] = float(np.mean(faces))
                entry["face_drop"] = clean_face - entry["face_psnr"]
            if "target_ceiling" in subset[0]:
                entry["target_ceiling"] = float(np.mean([r["target_ceiling"] for r in subset]))
            grouped.append(entry)
        summary[name] = grouped

    result = {
        "mode": "eval",
        "checkpoint": str(args.checkpoint),
        "root": str(args.root),
        "num_clips": len(clips),
        "resolution": args.resolution,
        "velocity": "finite-diff" if use_velocity else "zero",
        "clean_psnr": clean,
        "clean_face_psnr": clean_face,
        "conditions": summary,
    }
    return result


def write_markdown(result: dict, path: Path) -> None:
    has_face = result.get("clean_face_psnr") is not None
    face_clean = f"，脸部 **{result['clean_face_psnr']:.2f} dB**" if has_face else ""
    face_head = " 脸部 PSNR (dB) | 脸部下降 (dB) |" if has_face else ""
    face_rule = "---:|---:|" if has_face else ""

    def face_cells(row: dict) -> str:
        if not has_face:
            return ""
        if "face_psnr" not in row:
            return " - | - |"
        return f" {row['face_psnr']:.2f} | {row['face_drop']:.2f} |"

    lines = [
        "# A4 标签噪声实验",
        "",
        f"checkpoint: `{result['checkpoint']}`  ",
        f"测试集: `{result['root']}`（{result['num_clips']} 段，{result['resolution']}×{result['resolution']}）  ",
        f"干净条件 PSNR: **{result['clean_psnr']:.2f} dB**{face_clean}",
        "",
        "## 条件噪声（Motion State 被扰动，教师画面不变）",
        "",
        "| 条件 | 幅度 | PSNR (dB) | 下降 (dB) |" + face_head,
        "|---|---:|---:|---:|" + face_rule,
    ]
    labels = {
        "param_gauss": "高斯噪声 σ",
        "param_delay": "延迟（帧）",
        "param_jitter": "平滑抖动 σ",
    }
    for name, label in labels.items():
        for row in result["conditions"][name]:
            key = list(row)[0]
            lines.append(
                f"| {label} | {row[key]:g} | {row['psnr']:.2f} | {row['drop']:.2f} |" + face_cells(row)
            )
    lines += [
        "",
        "## 标签噪声（教师标签被扰动，Motion State 不变）",
        "",
        "| 条件 | 幅度 | PSNR (dB) | 下降 (dB) | 教师上限 (dB) |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, label in (("label_gauss", "像素高斯 σ"), ("label_delay", "标签错位（帧）")):
        for row in result["conditions"][name]:
            key = list(row)[0]
            ceiling = row.get("target_ceiling")
            lines.append(
                f"| {label} | {row[key]:g} | {row['psnr']:.2f} | {row['drop']:.2f} | "
                f"{ceiling:.2f} |" if ceiling is not None else
                f"| {label} | {row[key]:g} | {row['psnr']:.2f} | {row['drop']:.2f} | - |"
            )
    lines += [
        "",
        "## 结论（供 B2/B3）",
        "",
        "- 用“下降 1dB”为容忍阈值，从表中取最大幅度。",
        "- B2 的姿态/表情误差应不超过该幅度；B3 的 Motion State 反推误差同样。",
        "- 标签错位 1 帧的下降若明显，B3 必须做时间对齐；像素噪声上限用于判断 H3 压缩/闪烁的可接受程度。",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Mode "finetune": training-label noise under a fixed budget
# ---------------------------------------------------------------------------


def _even_pick(length: int, count: int) -> list[int]:
    count = max(1, min(int(count), int(length)))
    if count >= length:
        return list(range(length))
    return sorted({int(round(float(p))) for p in np.linspace(0, length - 1, count)})


def _load_frame(args) -> np.ndarray:
    from PIL import Image

    path, size, mode, resample = args
    with Image.open(path) as image:
        image = image.convert(mode)
        if image.size != (size, size):
            image = image.resize((size, size), resample)
        return np.asarray(image, dtype=np.uint8)


def preload_clips(
    root: Path,
    split: str,
    resolution: int,
    *,
    max_clips: int | None = None,
    frame_stride: int = 1,
    workers: int = 8,
) -> list[dict[str, Any]]:
    """Load (a subset of) a split into memory as uint8 arrays, one dict per clip.

    Uses the same decode / resize as ``ClipDataset`` (bilinear RGB, nearest
    mask).  ``frame_stride`` keeps every n-th frame (evaluation only; training
    needs consecutive frames for the misalignment condition).
    """
    from PIL import Image

    from .data.dataset import discover_clips

    entries = discover_clips(root, split=split)
    if not entries:
        raise SystemExit(f"no clips under {root} split={split!r}")
    if max_clips:
        entries = [entries[i] for i in _even_pick(len(entries), int(max_clips))]
    clips: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        for entry in entries:
            picks = list(range(0, entry.num_frames, max(1, int(frame_stride))))
            images = list(
                pool.map(
                    _load_frame,
                    [(entry.frame_files[i], resolution, "RGB", Image.Resampling.BILINEAR) for i in picks],
                )
            )
            if entry.mask_files is not None:
                masks = list(
                    pool.map(
                        _load_frame,
                        [(entry.mask_files[i], resolution, "L", Image.Resampling.NEAREST) for i in picks],
                    )
                )
                mask = np.stack(masks)[:, None]
            else:
                mask = None
            clips.append(
                {
                    "clip_id": entry.clip_id,
                    "image": np.ascontiguousarray(np.stack(images).transpose(0, 3, 1, 2)),
                    "mask": mask,
                    "motion": np.array(entry.motion[picks], dtype=np.float32),
                    "velocity": np.array(entry.velocity[picks], dtype=np.float32),
                    "regions": None if entry.regions is None else np.array(entry.regions[picks], dtype=np.float32),
                    "fps": float(entry.meta.get("fps") or 24.0),
                }
            )
    return clips


def default_conditions(
    motion_sigmas: Sequence[float],
    jitter_sigmas: Sequence[float],
    pixel_sigmas: Sequence[float],
    misalign_frames: Sequence[int],
) -> list[dict[str, Any]]:
    conditions: list[dict[str, Any]] = [{"name": "clean", "kind": "clean", "value": 0.0}]
    conditions += [{"name": f"motion_{s:g}", "kind": "motion", "value": float(s)} for s in motion_sigmas]
    conditions += [{"name": f"jitter_{s:g}", "kind": "jitter", "value": float(s)} for s in jitter_sigmas]
    conditions += [{"name": f"pixel_{s:g}", "kind": "pixel", "value": float(s)} for s in pixel_sigmas]
    conditions += [{"name": f"misalign_{int(k):+d}", "kind": "misalign", "value": int(k)} for k in misalign_frames]
    return conditions


def corrupt_labels(
    clips: Sequence[dict[str, Any]],
    condition: dict[str, Any],
    *,
    seed: int,
    velocity_from: str = "noisy",
) -> dict[str, Any]:
    """Flat training arrays for one condition.

    Returns ``motion`` / ``velocity`` ``(N, 18)`` (possibly noisy) and
    ``source`` ``(N,)``: the index of the frame whose image / mask / regions
    are paired with each label (differs from ``arange`` only for ``misalign``).
    Pixel noise is added on the GPU per step, not here.
    """
    kind, value = condition["kind"], condition["value"]
    rng = np.random.default_rng(int(seed))
    motions, velocities, sources = [], [], []
    offset = 0
    for clip in clips:
        motion = clip["motion"]
        velocity = clip["velocity"]
        count = len(motion)
        index = np.arange(count)
        if kind in ("motion", "jitter") and float(value) > 0.0:
            if kind == "motion":
                noise = rng.normal(0.0, float(value), motion.shape).astype(np.float32)
            else:
                noise = lowpass_noise(rng, motion.shape, float(value))
            motion = clamp_motion(motion + noise)
            if velocity_from == "noisy":
                velocity = velocity_from_motion(motion, clip["fps"])
        elif kind == "misalign":
            index = np.clip(index + int(value), 0, count - 1)
        motions.append(motion)
        velocities.append(velocity)
        sources.append(index + offset)
        offset += count
    return {
        "motion": np.concatenate(motions).astype(np.float32),
        "velocity": np.concatenate(velocities).astype(np.float32),
        "source": np.concatenate(sources).astype(np.int64),
    }


def _stack_clips(clips: Sequence[dict[str, Any]], device) -> dict[str, Any]:
    """Concatenate preloaded clips into device tensors (images stay uint8)."""
    import torch

    from .regions import NUM_REGIONS

    image = torch.from_numpy(np.concatenate([clip["image"] for clip in clips])).to(device)
    height, width = image.shape[-2:]
    masks, has_mask, regions, has_regions = [], [], [], []
    for clip in clips:
        count = len(clip["image"])
        if clip["mask"] is not None:
            masks.append(clip["mask"])
            has_mask.append(np.ones(count, dtype=bool))
        else:
            masks.append(np.full((count, 1, height, width), 255, dtype=np.uint8))
            has_mask.append(np.zeros(count, dtype=bool))
        if clip["regions"] is not None:
            regions.append(clip["regions"])
            has_regions.append(np.ones(count, dtype=bool))
        else:
            regions.append(np.zeros((count, NUM_REGIONS, 4), dtype=np.float32))
            has_regions.append(np.zeros(count, dtype=bool))
    return {
        "image": image,
        "mask": torch.from_numpy(np.concatenate(masks)).to(device),
        "has_mask": torch.from_numpy(np.concatenate(has_mask)).to(device),
        "regions": torch.from_numpy(np.concatenate(regions)).to(device),
        "has_regions": torch.from_numpy(np.concatenate(has_regions)).to(device),
        "motion": torch.from_numpy(np.concatenate([clip["motion"] for clip in clips])).to(device),
        "velocity": torch.from_numpy(np.concatenate([clip["velocity"] for clip in clips])).to(device),
    }


def evaluate_clean(model, data: dict[str, Any], *, batch_size: int = 16) -> dict[str, Any]:
    """Full-frame and face-crop PSNR of ``model`` on clean preloaded frames."""
    import torch

    from .regions import REGION_INDEX, box_to_pixels

    model.eval()
    values: list[float] = []
    faces: list[float] = []
    count = data["image"].shape[0]
    height, width = data["image"].shape[-2:]
    regions = data["regions"].cpu().numpy()
    has_regions = data["has_regions"].cpu().numpy()
    with torch.no_grad():
        for start in range(0, count, int(batch_size)):
            rows = slice(start, min(count, start + int(batch_size)))
            target = data["image"][rows].float() / 255.0
            out = model(
                torch.cat([data["motion"][rows], data["velocity"][rows]], dim=1),
                resolution=(height, width),
            )
            pred = out["image"].float().clamp(0.0, 1.0)
            error = (pred - target).double().pow(2)
            mse = error.mean(dim=(1, 2, 3)).clamp_min(1e-12)
            values.extend((10.0 * torch.log10(1.0 / mse)).cpu().tolist())
            for i in range(pred.shape[0]):
                if not has_regions[start + i]:
                    continue
                box = box_to_pixels(regions[start + i][REGION_INDEX["face"]], height, width)
                if box is None:
                    continue
                y0, y1, x0, x1 = box
                face_mse = max(float(error[i, :, y0:y1, x0:x1].mean()), 1e-12)
                faces.append(10.0 * math.log10(1.0 / face_mse))
    return {
        "psnr": float(np.mean(values)),
        "face_psnr": float(np.mean(faces)) if faces else None,
        "num_frames": int(count),
        "num_face_frames": len(faces),
    }


def _loss_weights(checkpoint_config: dict, override: Path | None):
    from .losses import LossWeights

    train_cfg = dict((checkpoint_config or {}).get("train") or {})
    if override is not None:
        import yaml

        loaded = yaml.safe_load(Path(override).read_text(encoding="utf-8")) or {}
        train_cfg = dict(loaded.get("train") or loaded)
    loss_cfg = dict(train_cfg.get("loss") or {})
    fields = LossWeights.__dataclass_fields__
    weights = LossWeights(**{k: type(fields[k].default)(v) for k, v in loss_cfg.items() if k in fields})
    return weights, float(train_cfg.get("warp_smooth", 0.0) or 0.0)


def finetune_condition(
    checkpoint: Path,
    train: dict[str, Any],
    labels: dict[str, Any],
    condition: dict[str, Any],
    *,
    device,
    steps: int,
    batch_size: int,
    lr: float,
    warmup_steps: int,
    min_lr_ratio: float,
    weight_decay: float,
    seed: int,
    loss_weights,
    warp_smooth: float,
    log_every: int = 0,
):
    """Train one condition from ``checkpoint`` for ``steps`` fp32 steps."""
    import torch

    from .evaluate import load_checkpoint_model
    from .losses import reconstruction_loss
    from .train import lr_at_step, warp_smoothness

    model, _config, _payload = load_checkpoint_model(checkpoint, device=device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, foreach=False)
    motion = torch.from_numpy(labels["motion"]).to(device)
    velocity = torch.from_numpy(labels["velocity"]).to(device)
    source = torch.from_numpy(labels["source"]).to(device)
    count = motion.shape[0]
    height, width = train["image"].shape[-2:]
    use_regions = loss_weights.region_weighted or loss_weights.ssim > 0.0
    pixel_sigma = float(condition["value"]) / 255.0 if condition["kind"] == "pixel" else 0.0

    # The batch order depends only on the seed, so every condition sees the
    # same frames in the same order; the pixel noise has its own stream.
    order = torch.Generator().manual_seed(int(seed))
    noise_gen = torch.Generator(device=device).manual_seed(int(seed) + 7919)
    losses: list[float] = []
    for step in range(int(steps)):
        for group in optimizer.param_groups:
            group["lr"] = lr_at_step(
                step, base_lr=lr, warmup_steps=warmup_steps, total_steps=int(steps),
                min_lr_ratio=min_lr_ratio,
            )
        rows = torch.randint(0, count, (int(batch_size),), generator=order).to(device)
        frames = source[rows]
        target = train["image"][frames].float() / 255.0
        if pixel_sigma > 0.0:
            noise = torch.randn(target.shape, generator=noise_gen, device=device) * pixel_sigma
            target = (target + noise).clamp(0.0, 1.0)
        mask = train["mask"][frames].float() / 255.0
        out = model(torch.cat([motion[rows], velocity[rows]], dim=1), resolution=(height, width))
        loss, parts = reconstruction_loss(
            out["image"],
            target,
            alpha=out["alpha"],
            mask=mask,
            has_mask=train["has_mask"][frames],
            char_rgb=out["char_rgb"],
            weights=loss_weights,
            regions=train["regions"][frames] if use_regions else None,
            has_regions=train["has_regions"][frames] if use_regions else None,
        )
        if warp_smooth > 0.0:
            loss = loss + warp_smooth * (
                warp_smoothness(out["char_warp"].float()) + warp_smoothness(out["scene_warp"].float())
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(parts["loss"]))
        if log_every and (step + 1) % int(log_every) == 0:
            print(f"    [{condition['name']}] step {step + 1}/{steps} loss {np.mean(losses[-int(log_every):]):.5f}")
    tail = losses[-max(1, len(losses) // 10):]
    return model, {"final_loss": float(np.mean(tail)), "first_loss": float(losses[0]) if losses else None}


def run_finetune(args) -> dict:
    import torch

    from .evaluate import load_checkpoint_model

    if not args.deterministic:
        os.environ["NRU_FAST_GRID_SAMPLE"] = "1"
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "noise.json"

    model, checkpoint_config, _payload = load_checkpoint_model(args.checkpoint, device=device)
    model_config = model.to_config()
    resolution = int(args.resolution or model.resolution[0])
    loss_weights, warp_smooth = _loss_weights(checkpoint_config, args.loss_config)

    started = time.time()
    train_clips = preload_clips(
        args.data_root, args.train_split, resolution, max_clips=args.train_clips, workers=args.workers
    )
    train = _stack_clips(train_clips, device)
    eval_sets: dict[str, dict[str, Any]] = {}
    for split in args.eval_splits:
        clips = preload_clips(
            args.data_root, split, resolution,
            max_clips=args.eval_clips or None, frame_stride=args.eval_frame_stride, workers=args.workers,
        )
        eval_sets[split] = _stack_clips(clips, device)
    load_seconds = time.time() - started
    print(
        f"[noise] train: {len(train_clips)} clips / {train['image'].shape[0]} frames @ {resolution};"
        f" eval: { {k: int(v['image'].shape[0]) for k, v in eval_sets.items()} };"
        f" loaded in {load_seconds:.1f}s; device={device}"
    )

    conditions = default_conditions(
        args.motion_sigmas, args.jitter_sigmas, args.pixel_sigmas, args.misalign_frames
    )
    result: dict[str, Any] = {
        "mode": "finetune",
        "checkpoint": str(args.checkpoint),
        "data_root": str(args.data_root),
        "model_config": model_config,
        "resolution": resolution,
        "protocol": {
            "train_split": args.train_split,
            "train_clips": len(train_clips),
            "train_frames": int(train["image"].shape[0]),
            "eval_frames": {k: int(v["image"].shape[0]) for k, v in eval_sets.items()},
            "steps": int(args.steps),
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "warmup_steps": int(args.warmup_steps),
            "min_lr_ratio": float(args.min_lr_ratio),
            "weight_decay": float(args.weight_decay),
            "precision": "fp32",
            "seed": int(args.seed),
            "velocity_from": args.velocity_from,
            "loss": {k: getattr(loss_weights, k) for k in loss_weights.__dataclass_fields__},
            "warp_smooth": warp_smooth,
            "table_pyramid": "not used (plain tables)",
        },
        "init": {split: evaluate_clean(model, data, batch_size=args.eval_batch_size) for split, data in eval_sets.items()},
        "conditions": [],
    }
    del model
    if args.resume and json_path.exists():
        previous = json.loads(json_path.read_text(encoding="utf-8"))
        if previous.get("protocol") == result["protocol"] and previous.get("checkpoint") == result["checkpoint"]:
            result["conditions"] = previous.get("conditions", [])
            print(f"[noise] resuming: {len(result['conditions'])} conditions already done")
        else:
            print("[noise] --resume ignored: protocol or checkpoint changed")
    done = {row["name"] for row in result["conditions"]}

    for condition in conditions:
        if condition["name"] in done:
            continue
        tick = time.time()
        labels = corrupt_labels(
            train_clips, condition, seed=args.seed + 101, velocity_from=args.velocity_from
        )
        tuned, info = finetune_condition(
            args.checkpoint, train, labels, condition,
            device=device, steps=args.steps, batch_size=args.batch_size, lr=args.lr,
            warmup_steps=args.warmup_steps, min_lr_ratio=args.min_lr_ratio,
            weight_decay=args.weight_decay, seed=args.seed, loss_weights=loss_weights,
            warp_smooth=warp_smooth, log_every=args.log_every,
        )
        row = dict(condition)
        row.update(info)
        row["eval"] = {
            split: evaluate_clean(tuned, data, batch_size=args.eval_batch_size)
            for split, data in eval_sets.items()
        }
        row["seconds"] = round(time.time() - tick, 1)
        result["conditions"].append(row)
        del tuned
        if device.type == "cuda":
            torch.cuda.empty_cache()
        _finalise_finetune(result)
        json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        summary = " | ".join(
            f"{split} {metrics['psnr']:.2f}"
            + (f" face {metrics['face_psnr']:.2f}" if metrics["face_psnr"] is not None else "")
            for split, metrics in row["eval"].items()
        )
        print(f"[noise] {condition['name']:>14s}: {summary} | {row['seconds']:.0f}s")

    _finalise_finetune(result)
    result["elapsed_s"] = round(time.time() - started, 1)
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_finetune_markdown(result, out_dir / "noise.md")
    return result


def _finalise_finetune(result: dict) -> None:
    """Add ``drop`` / ``face_drop`` relative to the clean control to every row."""
    clean = next((row for row in result["conditions"] if row["kind"] == "clean"), None)
    if clean is None:
        return
    for row in result["conditions"]:
        for split, metrics in row["eval"].items():
            base = clean["eval"][split]
            metrics["drop"] = base["psnr"] - metrics["psnr"]
            if metrics.get("face_psnr") is not None and base.get("face_psnr") is not None:
                metrics["face_drop"] = base["face_psnr"] - metrics["face_psnr"]


_KIND_LABELS = {
    "clean": "clean control",
    "motion": "motion label noise, sigma",
    "jitter": "motion label smooth jitter, sigma",
    "pixel": "pixel label noise, sigma (/255)",
    "misalign": "temporal misalignment (frames)",
}


def write_finetune_markdown(result: dict, path: Path) -> None:
    protocol = result["protocol"]
    splits = list(protocol["eval_frames"])
    lines = [
        "# A4 label-noise experiment (fine-tune protocol)",
        "",
        f"checkpoint: `{result['checkpoint']}`  ",
        f"data: `{result['data_root']}`, {result['resolution']}x{result['resolution']}, "
        f"{protocol['train_clips']} train clips / {protocol['train_frames']} frames  ",
        f"budget per condition: {protocol['steps']} steps, batch {protocol['batch_size']}, "
        f"lr {protocol['lr']:g}, fp32, seed {protocol['seed']} (identical batch order)  ",
        f"evaluation: clean frames, {', '.join(f'{k} {v}' for k, v in protocol['eval_frames'].items())}  ",
        "",
        "Drops are relative to the clean control trained under the identical budget "
        "(positive = worse).",
        "",
    ]
    header = "| condition | level |"
    rule = "|---|---:|"
    for split in splits:
        header += f" {split} PSNR | drop | face PSNR | face drop |"
        rule += "---:|---:|---:|---:|"
    lines += [header, rule]

    def cells(metrics: dict, with_drop: bool = True) -> str:
        face = metrics.get("face_psnr")
        drop = f"{metrics.get('drop', 0.0):+.2f}" if with_drop and "drop" in metrics else "-"
        face_drop = f"{metrics['face_drop']:+.2f}" if with_drop and "face_drop" in metrics else "-"
        return f" {metrics['psnr']:.2f} | {drop} | {face:.2f} | {face_drop} |" if face is not None else (
            f" {metrics['psnr']:.2f} | {drop} | - | - |"
        )

    lines.append("| checkpoint as loaded (no training) | - |" + "".join(cells(result["init"][s], False) for s in splits))
    for row in result["conditions"]:
        level = "-" if row["kind"] == "clean" else f"{row['value']:g}"
        lines.append(
            f"| {_KIND_LABELS.get(row['kind'], row['kind'])} | {level} |"
            + "".join(cells(row["eval"][s]) for s in splits)
        )
    lines += [
        "",
        "Notes: motion noise is Gaussian per normalised Motion State dim, fixed per frame, "
        f"velocity taken from the {protocol['velocity_from']} motion; pixel noise is fresh Gaussian "
        "noise on the teacher image each step; misalignment pairs the Motion State of frame t "
        "with the teacher image/mask/regions of frame t+k.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="A4 label noise experiment")
    parser.add_argument("--mode", choices=("eval", "finetune"), default="eval")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=2026)
    # -- eval mode (original experiment) --
    parser.add_argument("--root", type=Path, default=Path("data/pool/combo_test"))
    parser.add_argument("--max-clips", type=int, default=8)
    parser.add_argument(
        "--velocity", choices=("zero", "finite-diff"), default="zero",
        help="eval mode: velocity input (zero = original behaviour; finite-diff = from the"
        " possibly noisy motion)",
    )
    parser.add_argument("--out", type=Path, default=Path("docs/results/a4_noise.md"))
    parser.add_argument("--json-out", type=Path, default=Path("docs/results/a4_noise.json"))
    # -- finetune mode --
    parser.add_argument("--data-root", type=Path, default=Path("data/pool512"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/a2p_noise"))
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--train-clips", type=int, default=48, help="evenly spaced clip subset")
    parser.add_argument("--eval-splits", nargs="+", default=["combo_test", "mocap_test"])
    parser.add_argument("--eval-clips", type=int, default=0, help="0 = all clips of each eval split")
    parser.add_argument("--eval-frame-stride", type=int, default=10)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--motion-sigmas", type=float, nargs="*", default=[0.01, 0.02, 0.05, 0.1])
    parser.add_argument("--jitter-sigmas", type=float, nargs="*", default=[])
    parser.add_argument("--pixel-sigmas", type=float, nargs="*", default=[2.0, 4.0, 8.0, 16.0],
                        help="in 8-bit levels (x/255)")
    parser.add_argument("--misalign-frames", type=int, nargs="*", default=[1, 2, 4])
    parser.add_argument("--velocity-from", choices=("noisy", "clean"), default="noisy")
    parser.add_argument("--loss-config", type=Path, default=None,
                        help="YAML with train.loss (default: the checkpoint's training config)")
    parser.add_argument("--workers", type=int, default=8, help="image decode threads")
    parser.add_argument("--log-every", type=int, default=0)
    parser.add_argument("--resume", action="store_true", help="skip conditions already in noise.json")
    parser.add_argument("--deterministic", action="store_true",
                        help="use the deterministic grid_sample backward (slower)")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.mode == "finetune":
        result = run_finetune(args)
        print(f"wrote {Path(args.out_dir) / 'noise.json'} and {Path(args.out_dir) / 'noise.md'}"
              f" ({result['elapsed_s']:.0f}s)")
        return 0
    result = run(args)
    write_markdown(result, args.out)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("num_clips", "clean_psnr")}, indent=2))
    print(f"wrote {args.out} and {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
