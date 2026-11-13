"""Export shader predictions/targets for visual and metric review.

Loads a C shader checkpoint, builds the BaseFamilyShaderDataset for a split,
runs a small frame subset, saves PNG panels and a metrics npz.

Usage::

    .venv/Scripts/python.exe scripts/export_shader_predictions.py \
        --checkpoint runs/neural_shader/mingyue_pilot/best.pth \
        --out runs/neural_shader/mingyue_pilot/previews \
        --frames 0 20 40 60 80 100 120
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from nru.evaluate_shader import summarize_sequence
from nru.shader.data import BaseFamilyShaderDataset
from nru.shader.model import NeuralShader

ROOT = Path(__file__).resolve().parents[1]


def _to_uint8(image: torch.Tensor) -> np.ndarray:
    array = image.detach().float().cpu().clamp(0, 1).numpy()
    if array.ndim == 3 and array.shape[0] in (1, 3):
        array = np.moveaxis(array, 0, -1)
    if array.ndim == 3 and array.shape[2] == 1:
        array = array[..., 0]
    return np.clip(np.rint(array * 255.0), 0, 255).astype(np.uint8)


def _panel(target, pred, alpha, error) -> np.ndarray:
    target_u8 = _to_uint8(target)
    pred_u8 = _to_uint8(pred)
    alpha_u8 = _to_uint8(alpha)
    if alpha_u8.ndim == 2:
        alpha_u8 = np.repeat(alpha_u8[..., None], 3, axis=2)
    error_u8 = _to_uint8(error)
    if error_u8.ndim == 2:
        error_u8 = np.repeat(error_u8[..., None], 3, axis=2)
    return np.concatenate([target_u8, pred_u8, alpha_u8, error_u8], axis=1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=ROOT / "data/b8/mingyue")
    parser.add_argument("--split", default="val")
    parser.add_argument("--style-code", type=Path, default=ROOT / "data/b8/mingyue/style_code.npy")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--frames", type=int, nargs="*", default=[0, 20, 40, 60, 80, 100, 120])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-clips", type=int, default=2)
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = NeuralShader.from_config(ckpt["model_config"])
    model.load_state_dict(ckpt["model"])
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    ds = BaseFamilyShaderDataset(
        args.root,
        split=args.split,
        resolution=512,
        style_code=args.style_code,
        style_dim=int(ckpt["model_config"].get("style_dim", 128)),
        motion_dim=int(ckpt["model_config"].get("motion_dim", 18)),
    )
    out_dir = args.out or (args.checkpoint.parent / "previews")
    out_dir.mkdir(parents=True, exist_ok=True)

    preds, targets, masks, alphas, controls, regions = [], [], [], [], [], []
    panels = []
    records = []
    clips = [c for c in ds.dataset.clips if c.clip_id.startswith(f"{args.split}/")][: args.max_clips]
    for clip in clips:
        for frame in args.frames:
            try:
                idx = ds.dataset.find_sample(clip.clip_id, int(frame))
            except KeyError:
                continue
            batch = ds[idx]
            meta = ds.dataset[idx]
            base = {k: v.unsqueeze(0).to(device).float() for k, v in batch["base"].items()}
            residual = {k: v.unsqueeze(0).to(device).float() for k, v in batch["residual"].items()}
            base["part"] = base["part"].long()
            residual["part"] = residual["part"].long()
            style = batch["style_code"].unsqueeze(0).to(device).float()
            motion = batch["motion"].unsqueeze(0).to(device).float()
            with torch.no_grad():
                result = model(base, residual, style, motion)
            pred = result["rgb"][0].clamp(0, 1)
            alpha = result["alpha"][0].clamp(0, 1)
            target = batch["target"]["rgb"].to(device).float()
            mask = batch["target"]["mask"].to(device).float()
            # Character composite over the target background for visual review.
            bg = target * (1.0 - mask)
            composite = pred * alpha + bg
            error = (composite - target).abs().mean(dim=0, keepdim=True)
            panel = _panel(target, composite, alpha, error)
            path = out_dir / f"{clip.clip_id.replace('/', '_')}_f{int(frame):06d}.png"
            Image.fromarray(panel).save(path)
            panels.append(panel)
            preds.append(composite.cpu().half())
            targets.append(target.cpu().half())
            masks.append(mask.cpu().half())
            alphas.append(alpha.cpu().half())
            controls.append(batch["control7"].float().cpu())
            if "regions" in meta:
                regions.append(torch.as_tensor(meta["regions"]).float())
            records.append({"clip_id": clip.clip_id, "frame": int(frame), "panel": str(path)})

    if not preds:
        raise SystemExit("no frames exported; check --split/--frames")
    pred = torch.stack(preds).numpy()
    target = torch.stack(targets).numpy()
    mask = torch.stack(masks).numpy()
    alpha = torch.stack(alphas).numpy()
    control7 = torch.stack(controls).numpy()
    payload = {
        "pred": pred,
        "target": target,
        "mask": mask,
        "pred_alpha": alpha,
        "control7": control7,
    }
    if regions:
        payload["regions"] = torch.stack(regions).numpy()
    np.savez_compressed(out_dir / "predictions.npz", **payload)
    metrics = summarize_sequence(
        pred,
        target,
        mask=mask,
        pred_alpha=alpha,
        regions=payload.get("regions"),
        control7=control7,
    )
    metrics["frames"] = records
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    # Contact sheet of the first panels.
    if panels:
        rows = []
        for i in range(0, len(panels), 3):
            row = panels[i : i + 3]
            width = sum(p.shape[1] for p in row)
            canvas = np.zeros((max(p.shape[0] for p in row), width, 3), dtype=np.uint8)
            x = 0
            for p in row:
                canvas[: p.shape[0], x : x + p.shape[1]] = p
                x += p.shape[1]
            rows.append(canvas)
        sheet = np.concatenate(rows, axis=0)
        Image.fromarray(sheet).save(out_dir / "contact_sheet.png")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
