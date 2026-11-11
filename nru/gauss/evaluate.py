"""A6: reload a trained Gaussian splatting checkpoint and evaluate it.

    python -m nru.gauss.evaluate --checkpoint runs/a6_gauss/best.pth \
        --split val --save-images

Outputs (under ``--out``, default: the checkpoint's directory):

    eval_reload/metrics.json
    eval_reload/per_view.csv
    eval_reload/pred_000001.png, alpha_000001.png, ...   (with --save-images)
    eval_reload/contact_sheet.png
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from nru.metrics import ssim as ssim_np

from .data import load_orbit
from .model import GaussianFeatureModel, make_pixel_decoder
from .train import frame_time_ms, psnr_from_mse

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=Path("runs/a6_gauss/best.pth"))
    p.add_argument("--data", type=Path, default=Path("data/gauss/orbit"))
    p.add_argument("--split", choices=("val", "train", "all"), default="val")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--save-images", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--frame-time-runs", type=int, default=50)
    return p.parse_args()


def build_model(ckpt: dict, device: torch.device) -> GaussianFeatureModel:
    g = ckpt["gaussians"]
    cfg = ckpt.get("model_config", {})
    decoder = make_pixel_decoder(16, 32).to(device)
    decoder.load_state_dict(ckpt["decoder"])
    model = GaussianFeatureModel(
        means=g["means"],
        scales=torch.exp(g["log_scales"]),
        quats=g["quats"],
        opacity_logits=g["opacity_logits"],
        features=g["features"],
        decoder=decoder,
        feature_dim=16,
        feature_res=int(cfg.get("feature_res", 128)),
        output_res=int(cfg.get("output_res", 256)),
        background=ckpt.get("background", torch.tensor([0.35, 0.35, 0.35])).tolist(),
        backface_cull=bool(cfg.get("backface_cull", True)),
        window_radius=int(cfg.get("window_radius", 4)),
    ).to(device)
    model.load_state_dict({
        "means": g["means"],
        "log_scales": g["log_scales"],
        "quats": g["quats"],
        "opacity_logits": g["opacity_logits"],
        "features": g["features"],
    }, strict=False)
    model.eval()
    return model


def main() -> int:
    args = parse_args()
    ckpt_path = args.checkpoint if args.checkpoint.is_absolute() else PROJECT_ROOT / args.checkpoint
    out_dir = args.out
    if out_dir is None:
        out_dir = ckpt_path.parent / "eval_reload"
    elif not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    device = torch.device(args.device)
    model = build_model(ckpt, device)
    data = load_orbit(args.data, feature_res=model.feature_res, device=device)

    if args.split == "val":
        indices = data.val_indices
    elif args.split == "train":
        indices = data.train_indices
    else:
        indices = list(range(data.num_views))

    rows = []
    psnrs, char_psnrs, ious, splat_ious = [], [], [], []
    preds, targets = [], []
    for i in indices:
        with torch.no_grad():
            out = model([data.cameras[i]])
        pred = out["image"][0]
        target = data.images[i]
        mask = data.masks[i]
        alpha = out["alpha"][0, 0]
        splat = out["splat_alpha"][0, 0]
        m = mask[0]
        psnr = psnr_from_mse(((pred - target) ** 2).mean())
        char_mse = (((pred - target) ** 2) * mask).sum() / (mask.sum() * 3.0).clamp_min(1e-6)
        char_psnr = psnr_from_mse(char_mse)
        iou = float(((alpha > 0.5) & (m > 0.5)).sum() / ((alpha > 0.5) | (m > 0.5)).sum().clamp_min(1))
        splat_iou = float(((splat > 0.5) & (m > 0.5)).sum() / ((splat > 0.5) | (m > 0.5)).sum().clamp_min(1))
        psnrs.append(psnr)
        char_psnrs.append(char_psnr)
        ious.append(iou)
        splat_ious.append(splat_iou)
        preds.append(pred.cpu())
        targets.append(target.cpu())
        view = data.meta["views"][i]
        rows.append({
            "index": i,
            "azimuth_deg": view["azimuth_deg"],
            "elevation_deg": view["elevation_deg"],
            "psnr": psnr,
            "char_psnr": char_psnr,
            "mask_iou": iou,
            "splat_mask_iou": splat_iou,
        })
        if args.save_images:
            pred_np = pred.permute(1, 2, 0).detach().cpu().numpy()
            Image.fromarray(np.clip(pred_np * 255, 0, 255).astype(np.uint8)).save(out_dir / f"pred_{i:06d}.png")
            Image.fromarray(np.clip(alpha.detach().cpu().numpy() * 255, 0, 255).astype(np.uint8)).save(
                out_dir / f"alpha_{i:06d}.png"
            )

    p = torch.stack(preds).numpy()
    t = torch.stack(targets).numpy()
    ssim_value = float(np.mean(ssim_np(p, t)))
    timing = frame_time_ms(model, data.cameras[indices[0]], args.frame_time_runs) if torch.cuda.is_available() else None
    stats = [model.coverage_stats(data.cameras[i]) for i in indices]
    avg_contrib = float(np.mean([s["contributions"] for s in stats]))
    avg_visible = float(np.mean([s["visible_gaussians"] for s in stats]))

    metrics = {
        "checkpoint": str(ckpt_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "split": args.split,
        "views": len(indices),
        "psnr": float(np.mean(psnrs)),
        "char_psnr": float(np.mean(char_psnrs)),
        "ssim": ssim_value,
        "mask_iou": float(np.mean(ious)),
        "splat_mask_iou": float(np.mean(splat_ious)),
        "frame_time": timing,
        "avg_visible_gaussians": avg_visible,
        "avg_effective_contributions": avg_contrib,
        "gaussians": model.num_gaussians,
        "feature_resolution": model.feature_res,
        "output_resolution": model.output_res,
        "global_step": int(ckpt.get("global_step", -1)),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    with open(out_dir / "per_view.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    if args.save_images and len(preds) > 1:
        cols = 4
        sheet_rows = []
        for start in range(0, len(preds), cols):
            chunk = preds[start:start + cols]
            chunk = chunk + [torch.zeros_like(chunk[0])] * (cols - len(chunk))
            sheet_rows.append(torch.cat([im.permute(1, 2, 0) for im in chunk], dim=1))
        sheet = torch.cat(sheet_rows, dim=0).numpy()
        Image.fromarray(np.clip(sheet * 255, 0, 255).astype(np.uint8)).save(out_dir / "contact_sheet.png")

    print("nru a6 eval: " + json.dumps(metrics, indent=2))
    print(f"nru a6 eval: out={out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
