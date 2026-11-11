"""A6: train the Gaussian feature splatting model on the 360-degree orbit.

Example (the run reported in docs/results/a6_gauss.md):

    python -m nru.gauss.train --out runs/a6_gauss \
        --data data/gauss/orbit --num-gaussians 20000 \
        --feature-res 128 --steps 2000 --batch-size 2

The pixel decoder is loaded from the newest A2 ``runs/*/best.pth`` when one is
available (``runs/train_256/best.pth`` preferred) and fine-tuned; otherwise a
random, identically structured decoder is trained from scratch.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from nru.metrics import ssim as ssim_np

from .data import load_orbit
from .init import init_gaussians
from .model import (
    GaussianFeatureModel,
    find_a2_checkpoint,
    load_a2_decoder,
    make_pixel_decoder,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/a6_gauss"))
    p.add_argument("--data", type=Path, default=Path("data/gauss/orbit"))
    p.add_argument("--num-gaussians", type=int, default=20000)
    p.add_argument("--feature-res", type=int, default=128)
    p.add_argument("--output-res", type=int, default=256)
    p.add_argument("--window-radius", type=int, default=4)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--val-every", type=int, default=100)
    p.add_argument("--lr-means", type=float, default=1e-4)
    p.add_argument("--lr-scales", type=float, default=5e-3)
    p.add_argument("--lr-quats", type=float, default=1e-3)
    p.add_argument("--lr-opacity", type=float, default=5e-3)
    p.add_argument("--lr-features", type=float, default=5e-3)
    p.add_argument("--lr-decoder", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--min-lr-ratio", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--bce-weight", type=float, default=0.1)
    p.add_argument("--splat-bce-weight", type=float, default=0.05)
    p.add_argument("--scale-mult", type=float, default=1.0,
                   help="tangent sigma as a multiple of the sampled surface spacing")
    p.add_argument("--normal-scale", type=float, default=0.2)
    p.add_argument("--opacity-logit", type=float, default=2.0)
    p.add_argument("--a2-checkpoint", type=Path, default=None)
    p.add_argument("--freeze-decoder", action="store_true")
    p.add_argument("--no-backface-cull", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--frame-time-runs", type=int, default=50)
    p.add_argument("--train-eval-views", type=int, default=24)
    return p.parse_args()


def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def psnr_from_mse(mse: torch.Tensor | float) -> float:
    mse = max(float(mse), 1e-12)
    return float(10.0 * math.log10(1.0 / mse))


@torch.no_grad()
def evaluate(model: GaussianFeatureModel, data, indices: list[int]) -> dict:
    model.eval()
    psnrs, char_psnrs, ious, splat_ious = [], [], [], []
    preds, targets, alphas = [], [], []
    for i in indices:
        out = model([data.cameras[i]])
        pred = out["image"][0]
        target = data.images[i]
        mask = data.masks[i]
        mse = ((pred - target) ** 2).mean()
        psnrs.append(psnr_from_mse(mse))
        char_mse = (((pred - target) ** 2) * mask).sum() / (mask.sum() * 3.0).clamp_min(1e-6)
        char_psnrs.append(psnr_from_mse(char_mse))
        alpha = out["alpha"][0, 0]
        splat = out["splat_alpha"][0, 0]
        m = mask[0]
        ious.append(float(((alpha > 0.5) & (m > 0.5)).sum() / ((alpha > 0.5) | (m > 0.5)).sum().clamp_min(1)))
        splat_ious.append(float(((splat > 0.5) & (m > 0.5)).sum() / ((splat > 0.5) | (m > 0.5)).sum().clamp_min(1)))
        preds.append(pred.cpu())
        targets.append(target.cpu())
        alphas.append(alpha.cpu())
    model.train()
    return {
        "psnr": float(np.mean(psnrs)),
        "char_psnr": float(np.mean(char_psnrs)),
        "mask_iou": float(np.mean(ious)),
        "splat_mask_iou": float(np.mean(splat_ious)),
        "preds": preds,
        "targets": targets,
        "alphas": alphas,
    }


def compute_ssim(preds: list[torch.Tensor], targets: list[torch.Tensor]) -> float:
    if not preds:
        return float("nan")
    p = torch.stack(preds, 0).numpy()
    t = torch.stack(targets, 0).numpy()
    return float(np.mean(ssim_np(p, t)))


def save_comparison(path: Path, pred: torch.Tensor, target: torch.Tensor,
                    alpha: torch.Tensor, index: int) -> None:
    """target | pred | alpha | abs-error heatmap, one row."""
    import matplotlib.cm as cm

    pred_np = pred.permute(1, 2, 0).numpy()
    tgt_np = target.permute(1, 2, 0).numpy()
    alpha_np = alpha.numpy()
    err = np.abs(pred_np - tgt_np).mean(axis=2)
    err = np.clip(err / 0.25, 0.0, 1.0)
    err_rgb = cm.inferno(err)[..., :3]
    panels = [tgt_np, pred_np, np.repeat(alpha_np[..., None], 3, axis=2), err_rgb]
    strip = np.concatenate(panels, axis=1)
    Image.fromarray(np.clip(strip * 255.0, 0, 255).astype(np.uint8)).save(path)


def save_contact_sheet(path: Path, images: list[torch.Tensor], cols: int = 4) -> None:
    rows = []
    for start in range(0, len(images), cols):
        chunk = images[start:start + cols]
        chunk = chunk + [torch.zeros_like(chunk[0])] * (cols - len(chunk))
        rows.append(torch.cat([im.permute(1, 2, 0) for im in chunk], dim=1))
    sheet = torch.cat(rows, dim=0).numpy()
    Image.fromarray(np.clip(sheet * 255.0, 0, 255).astype(np.uint8)).save(path)


def plot_curve(path: Path, rows: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [r["step"] for r in rows if r.get("val_psnr") is not None]
    psnr = [r["val_psnr"] for r in rows if r.get("val_psnr") is not None]
    loss_steps = [r["step"] for r in rows]
    loss = [r["loss"] for r in rows]
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(loss_steps, loss, color="tab:blue", alpha=0.5, label="train loss")
    ax1.set_xlabel("step")
    ax1.set_ylabel("train loss", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(steps, psnr, color="tab:orange", label="val PSNR")
    ax2.set_ylabel("val PSNR (dB)", color="tab:orange")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def frame_time_ms(model: GaussianFeatureModel, cam, runs: int = 50) -> dict:
    model.eval()
    use_cuda = model.means.device.type == "cuda"
    with torch.no_grad():
        for _ in range(10):
            model([cam])
        if use_cuda:
            torch.cuda.synchronize()
        times = []
        for _ in range(int(runs)):
            if use_cuda:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                model([cam])
                end.record()
                torch.cuda.synchronize()
                times.append(start.elapsed_time(end))
            else:
                t0 = time.perf_counter()
                model([cam])
                times.append((time.perf_counter() - t0) * 1000.0)
    model.train()
    times = np.asarray(times, dtype=np.float64)
    return {
        "mean_ms": float(times.mean()),
        "median_ms": float(np.median(times)),
        "min_ms": float(times.min()),
        "max_ms": float(times.max()),
        "runs": int(runs),
    }


def main() -> int:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)
    out_dir = args.out if args.out.is_absolute() else PROJECT_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval").mkdir(exist_ok=True)

    data = load_orbit(args.data, feature_res=args.feature_res, device=device)
    init = init_gaussians(
        Path(args.data) / "mesh.npz",
        args.num_gaussians,
        seed=args.seed,
        scale_mult=args.scale_mult,
        normal_scale=args.normal_scale,
        channels=16,
        opacity_logit=args.opacity_logit,
    )

    decoder = make_pixel_decoder(16, 32).to(device)
    ckpt = args.a2_checkpoint
    if ckpt is None:
        ckpt = find_a2_checkpoint(["runs/train_256/best.pth"])
    elif not Path(ckpt).exists():
        raise FileNotFoundError(f"--a2-checkpoint does not exist: {ckpt}")
    if ckpt is not None and Path(ckpt).exists():
        a2_info = load_a2_decoder(decoder, ckpt)
        a2_info["fine_tuned"] = not args.freeze_decoder
    else:
        a2_info = {"checkpoint": None, "fine_tuned": not args.freeze_decoder}
    if args.freeze_decoder:
        a2_info["frozen"] = True

    model = GaussianFeatureModel(
        means=torch.from_numpy(init["positions"]).to(device),
        scales=torch.from_numpy(init["scales"]).to(device),
        quats=torch.from_numpy(init["quats"]).to(device),
        opacity_logits=torch.from_numpy(init["opacity_logits"]).to(device),
        features=torch.from_numpy(init["features"]).to(device),
        decoder=decoder,
        feature_dim=16,
        feature_res=args.feature_res,
        output_res=args.output_res,
        background=data.background.detach().cpu().tolist(),
        backface_cull=not args.no_backface_cull,
        window_radius=args.window_radius,
    ).to(device)

    if args.freeze_decoder:
        for p in model.decoder.parameters():
            p.requires_grad_(False)

    groups = [
        {"params": [model.means], "lr": args.lr_means, "name": "means"},
        {"params": [model.log_scales], "lr": args.lr_scales, "name": "log_scales"},
        {"params": [model.quats], "lr": args.lr_quats, "name": "quats"},
        {"params": [model.opacity_logits], "lr": args.lr_opacity, "name": "opacity"},
        {"params": [model.features], "lr": args.lr_features, "name": "features"},
    ]
    if not args.freeze_decoder:
        groups.append({"params": list(model.decoder.parameters()), "lr": args.lr_decoder, "name": "decoder"})
    optimizer = torch.optim.Adam(groups, lr=args.lr_features, weight_decay=args.weight_decay)
    base_lrs = [g["lr"] for g in optimizer.param_groups]

    def lr_lambda(step: int) -> float:
        if step < args.warmup:
            return (step + 1) / max(1, args.warmup)
        t = (step - args.warmup) / max(1, args.steps - args.warmup)
        t = min(max(t, 0.0), 1.0)
        return args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * t))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    config = {
        "run_name": out_dir.name,
        "seed": args.seed,
        "device": str(device),
        "data": {
            "root": str(args.data).replace("\\", "/"),
            "feature_res": args.feature_res,
            "output_res": args.output_res,
            "train_views": len(data.train_indices),
            "val_views": len(data.val_indices),
        },
        "gaussians": {
            "num": args.num_gaussians,
            "feature_dim": 16,
            "tangent_scale_m": init["tangent_scale_m"],
            "normal_scale_m": init["normal_scale_m"],
            "opacity_logit": args.opacity_logit,
            "backface_cull": not args.no_backface_cull,
            "window_radius": args.window_radius,
            "sampled_area_m2": init["sampled_area_m2"],
            "spacing_median_m": init["spacing_median_m"],
        },
        "train": {
            "steps": args.steps,
            "batch_size": args.batch_size,
            "lr": {g["name"]: g["lr"] for g in optimizer.param_groups},
            "warmup": args.warmup,
            "min_lr_ratio": args.min_lr_ratio,
            "grad_clip": args.grad_clip,
            "loss": {"mse": 1.0, "bce": args.bce_weight, "splat_bce": args.splat_bce_weight},
        },
        "a2_decoder": a2_info,
        "initialisation": {
            "sampled_area_m2": init["sampled_area_m2"],
            "spacing_mean_m": init["spacing_mean_m"],
            "spacing_median_m": init["spacing_median_m"],
            "num_triangles_used": init["num_triangles_used"],
            "excluded_objects": init["excluded_objects"],
        },
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print("nru a6 train:", json.dumps({k: v for k, v in config.items() if k != "initialisation"}, ensure_ascii=False))
    print(f"nru a6 train: {args.num_gaussians} gaussians, tangent={init['tangent_scale_m']*1000:.2f} mm, "
          f"normal={init['normal_scale_m']*1000:.2f} mm, bg={data.background.cpu().tolist()}")
    print(f"nru a6 train: decoder init = {a2_info.get('checkpoint')}")

    rng = torch.Generator(device="cpu").manual_seed(args.seed + 123)
    rows: list[dict] = []
    best_psnr = -float("inf")
    best_step = -1
    t_train0 = time.perf_counter()
    step_times: list[float] = []

    for step in range(1, args.steps + 1):
        pick = torch.randint(0, len(data.train_indices), (args.batch_size,), generator=rng).tolist()
        indices = [data.train_indices[i] for i in pick]
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        out = model([data.cameras[i] for i in indices])
        target = data.images[indices]
        mask = data.masks[indices]
        mse = F.mse_loss(out["image"], target)
        bce = F.binary_cross_entropy(out["alpha"].clamp(1e-6, 1.0 - 1e-6), mask)
        splat_bce = F.binary_cross_entropy(out["splat_alpha"].clamp(1e-6, 1.0 - 1e-6), mask)
        loss = mse + args.bce_weight * bce + args.splat_bce_weight * splat_bce
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], args.grad_clip
            )
        optimizer.step()
        scheduler.step()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        step_ms = (time.perf_counter() - t0) * 1000.0
        step_times.append(step_ms)

        row = {
            "step": step,
            "lr": float(optimizer.param_groups[-1]["lr"]),
            "loss": float(loss.item()),
            "mse": float(mse.item()),
            "bce": float(bce.item()),
            "bce_splat": float(splat_bce.item()),
            "val_psnr": None,
            "val_psnr_char": None,
            "val_iou": None,
            "val_splat_iou": None,
            "step_ms": float(step_ms),
        }

        if step % args.val_every == 0 or step == args.steps:
            val = evaluate(model, data, data.val_indices)
            row.update({
                "val_psnr": val["psnr"],
                "val_psnr_char": val["char_psnr"],
                "val_iou": val["mask_iou"],
                "val_splat_iou": val["splat_mask_iou"],
            })
            if val["psnr"] > best_psnr:
                best_psnr = val["psnr"]
                best_step = step
                torch.save({
                    "version": 1,
                    "model_config": {
                        "num_gaussians": args.num_gaussians,
                        "feature_dim": 16,
                        "feature_res": args.feature_res,
                        "output_res": args.output_res,
                        "window_radius": args.window_radius,
                        "backface_cull": not args.no_backface_cull,
                    },
                    "gaussians": {
                        "means": model.means.detach().cpu(),
                        "log_scales": model.log_scales.detach().cpu(),
                        "quats": model.quats.detach().cpu(),
                        "opacity_logits": model.opacity_logits.detach().cpu(),
                        "features": model.features.detach().cpu(),
                    },
                    "decoder": {k: v.detach().cpu() for k, v in model.decoder.state_dict().items()},
                    "background": model.background.detach().cpu(),
                    "config": config,
                    "global_step": step,
                    "best_val_psnr": best_psnr,
                }, out_dir / "best.pth")
            print(f"[{step:5d}] loss={row['loss']:.5f} mse={row['mse']:.5f} bce={row['bce']:.4f} "
                  f"val_psnr={val['psnr']:.2f} char={val['char_psnr']:.2f} iou={val['mask_iou']:.3f} "
                  f"splat_iou={val['splat_mask_iou']:.3f} step={step_ms:.0f}ms", flush=True)
        elif step % 50 == 0:
            print(f"[{step:5d}] loss={row['loss']:.5f} mse={row['mse']:.5f} "
                  f"bce={row['bce']:.4f} step={step_ms:.0f}ms", flush=True)

        rows.append(row)
        if step % 100 == 0 or step == args.steps:
            with open(out_dir / "metrics.csv", "w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            torch.save({
                "version": 1,
                "model_config": {
                    "num_gaussians": args.num_gaussians,
                    "feature_dim": 16,
                    "feature_res": args.feature_res,
                    "output_res": args.output_res,
                    "window_radius": args.window_radius,
                    "backface_cull": not args.no_backface_cull,
                },
                "gaussians": {
                    "means": model.means.detach().cpu(),
                    "log_scales": model.log_scales.detach().cpu(),
                    "quats": model.quats.detach().cpu(),
                    "opacity_logits": model.opacity_logits.detach().cpu(),
                    "features": model.features.detach().cpu(),
                },
                "decoder": {k: v.detach().cpu() for k, v in model.decoder.state_dict().items()},
                "background": model.background.detach().cpu(),
                "config": config,
                "global_step": step,
                "best_val_psnr": best_psnr,
            }, out_dir / "last.pth")

    train_wall = time.perf_counter() - t_train0
    with open(out_dir / "metrics.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Reload the best checkpoint and evaluate it.
    best = torch.load(out_dir / "best.pth", map_location=device, weights_only=False)
    model.load_state_dict({
        "means": best["gaussians"]["means"],
        "log_scales": best["gaussians"]["log_scales"],
        "quats": best["gaussians"]["quats"],
        "opacity_logits": best["gaussians"]["opacity_logits"],
        "features": best["gaussians"]["features"],
    }, strict=False)
    model.decoder.load_state_dict(best["decoder"])

    train_eval_idx = data.train_indices[: args.train_eval_views]
    val = evaluate(model, data, data.val_indices)
    tr = evaluate(model, data, train_eval_idx)
    for name, res, idxs in (("val", val, data.val_indices), ("train", tr, train_eval_idx)):
        ssim_value = compute_ssim(res["preds"], res["targets"])
        res["ssim"] = ssim_value
        res.pop("preds", None)
        res.pop("targets", None)
        res.pop("alphas", None)
        print(f"nru a6 train: {name} views={len(idxs)} psnr={res['psnr']:.3f} "
              f"char_psnr={res['char_psnr']:.3f} ssim={ssim_value:.4f} "
              f"iou={res['mask_iou']:.4f} splat_iou={res['splat_mask_iou']:.4f}")

    # Visual comparison grids for 8 evenly spread validation views.
    grid_indices = data.val_indices[:: max(1, len(data.val_indices) // 8)][:8]
    for k, i in enumerate(grid_indices):
        out = model([data.cameras[i]])
        save_comparison(out_dir / "eval" / f"grid_{k:03d}.png",
                        out["image"][0].detach().cpu(),
                        data.images[i].cpu(),
                        out["alpha"][0, 0].detach().cpu(),
                        i)
    contact_dir = out_dir / "eval" / "val_predictions"
    contact_dir.mkdir(exist_ok=True)
    contact_imgs = []
    for k, i in enumerate(data.val_indices):
        out = model([data.cameras[i]])
        im = out["image"][0].detach().cpu()
        contact_imgs.append(im)
        Image.fromarray(np.clip(im.permute(1, 2, 0).numpy() * 255.0, 0, 255).astype(np.uint8)).save(
            contact_dir / f"{i:06d}.png"
        )
    save_contact_sheet(out_dir / "eval" / "contact_sheet.png", contact_imgs, cols=4)

    # Compute accounting on validation views.
    stats = [model.coverage_stats(data.cameras[i]) for i in data.val_indices]
    avg_contrib = float(np.mean([s["contributions"] for s in stats]))
    avg_visible = float(np.mean([s["visible_gaussians"] for s in stats]))
    macs = model.frame_macs(data.cameras[data.val_indices[0]])
    n = args.num_gaussians
    proj_macs_per_gauss = 120
    splat_macs_per_contrib = 24
    decoder_macs = (16 * 32 + 32 * 32 + 32 * 4) * args.output_res * args.output_res
    up_macs = 4 * 16 * args.output_res * args.output_res + 4 * args.output_res * args.output_res
    total_macs = n * proj_macs_per_gauss + avg_contrib * splat_macs_per_contrib + decoder_macs + up_macs
    scale_200k = (200000 * proj_macs_per_gauss + avg_contrib * (200000 / n) * splat_macs_per_contrib
                  + decoder_macs + up_macs)
    compute = {
        "num_gaussians": n,
        "avg_visible_gaussians": avg_visible,
        "avg_effective_contributions": avg_contrib,
        "window_contributions_per_frame": n * (2 * args.window_radius + 1) ** 2,
        "projection_macs_per_gaussian": proj_macs_per_gauss,
        "splat_macs_per_contribution": splat_macs_per_contrib,
        "decoder_macs_per_pixel": 16 * 32 + 32 * 32 + 32 * 4,
        "gaussian_macs": int(n * proj_macs_per_gauss),
        "splat_macs": int(avg_contrib * splat_macs_per_contrib),
        "upsample_macs": int(up_macs),
        "decoder_macs": int(decoder_macs),
        "total_macs": int(total_macs),
        "gmacs_per_frame": total_macs / 1e9,
        "gmacs_per_second_60fps": total_macs * 60.0 / 1e9,
        "scaled_to_200k": {
            "total_macs": int(scale_200k),
            "gmacs_per_frame": scale_200k / 1e9,
            "gmacs_per_second_60fps": scale_200k * 60.0 / 1e9,
        },
        "macs_definition": "1 MAC = one multiply-accumulate; projection cost is a fixed 120 MAC/Gaussian estimate, "
                           "splat 24 MAC per covered (Gaussian,pixel) pair including 16-channel feature accumulation, "
                           "decoder 1664 MAC/pixel at 256x256.",
    }
    timing = frame_time_ms(model, data.cameras[data.val_indices[0]], args.frame_time_runs)
    fps = 1000.0 / timing["median_ms"] if timing["median_ms"] > 0 else float("nan")

    metrics = {
        "run": out_dir.name,
        "gaussians": n,
        "feature_dim": 16,
        "feature_resolution": args.feature_res,
        "output_resolution": args.output_res,
        "window_radius": args.window_radius,
        "backface_cull": not args.no_backface_cull,
        "train_views": len(data.train_indices),
        "val_views": len(data.val_indices),
        "steps": args.steps,
        "batch_size": args.batch_size,
        "best_step": best_step,
        "best_val_psnr": best["best_val_psnr"],
        "train_wall_s": float(train_wall),
        "step_ms_mean": float(np.mean(step_times)),
        "step_ms_median": float(np.median(step_times)),
        "step_ms_last100_mean": float(np.mean(step_times[-100:])),
        "val": {k: v for k, v in val.items() if k != "preds"},
        "train_eval": {k: v for k, v in tr.items() if k != "preds"},
        "a2_decoder": a2_info,
        "frame_time": timing,
        "frame_fps_equivalent": float(fps),
        "compute": compute,
        "initialisation": config["initialisation"],
        "checkpoint": str((out_dir / "best.pth").relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "metrics_csv": str((out_dir / "metrics.csv").relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "notes": [
            "Features are rasterised at 128x128 and bilinearly upsampled to 256 before the A2 pixel decoder.",
            "Splat compositing is order-independent soft-depth weighted averaging (no depth sort).",
            "Back-face culling uses the Gaussian local +Z axis as a surfel normal.",
            "Frame time was measured on a shared RTX 5080 laptop GPU; other processes were active.",
        ],
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    curve_rows = rows
    plot_curve(out_dir / "eval" / "curve.png", curve_rows)
    print("nru a6 train: metrics=" + json.dumps({k: metrics[k] for k in (
        "gaussians", "steps", "best_step", "best_val_psnr", "train_wall_s",
        "step_ms_mean", "step_ms_median", "frame_fps_equivalent")}, indent=2))
    print("nru a6 train: compute=" + json.dumps(compute, indent=2))
    print(f"nru a6 train: out={out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
