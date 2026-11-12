"""Proof-of-concept region experts: tight eye / mouth crops vs the W2 face model.

This is a diagnostic, not the final experiment.  It asks one question: if the
eye and mouth are given most of the input pixels (instead of ~30 px inside a
256 face crop), how much of the weak-dim error disappears?

    .venv/Scripts/python.exe scripts/region_probe.py --extract
    .venv/Scripts/python.exe scripts/region_probe.py --train
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
POOL = ROOT / "data" / "pool512" / "train"
CACHE = ROOT / "runs" / "weak_dims_audit"
SPLIT = ROOT / "runs" / "label_regressor" / "split.json"
DIMS = (
    "head_yaw", "head_pitch", "head_roll",
    "eye_blink_l", "eye_blink_r", "eye_gaze_x", "eye_gaze_y",
    "brow_raise", "brow_furrow",
    "mouth_open", "mouth_smile", "mouth_frown", "mouth_o", "mouth_u", "mouth_close",
)


def _crop(image, box, pad, size):
    from PIL import Image

    width, height = image.size
    x0, y0, x1, y1 = (float(v) for v in box)
    cx = 0.5 * (x0 + x1) * width
    cy = 0.5 * (y0 + y1) * height
    side = max((x1 - x0) * width, (y1 - y0) * height) * (1.0 + 2.0 * pad)
    return image.crop((cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)).resize(
        (size, size), Image.Resampling.BICUBIC
    )


def extract(split: str, name: str, per_clip: int, size: int = 128) -> dict:
    from PIL import Image

    clip_ids = sorted(json.loads(SPLIT.read_text(encoding="utf-8"))[split])
    eye_l, eye_r, mouth, labels = [], [], [], []
    for clip_id in clip_ids:
        clip = clip_id.split("/")[-1]
        with np.load(POOL / clip / "params.npz") as data:
            motion = np.asarray(data["motion"], dtype=np.float32)
        regions = np.load(POOL / clip / "regions.npz")
        frames = sorted((POOL / clip / "frames").glob("*.png"))
        picks = (
            np.linspace(0, len(frames) - 1, per_clip).round().astype(int)
            if per_clip > 0
            else np.arange(len(frames))
        )
        for frame in picks:
            with Image.open(frames[frame]) as image:
                image = image.convert("RGB")
                eye_l.append(np.asarray(_crop(image, regions["eye_l"][frame], 0.25, size)))
                eye_r.append(np.asarray(_crop(image, regions["eye_r"][frame], 0.25, size)))
                mouth.append(np.asarray(_crop(image, regions["mouth"][frame], 0.18, size)))
            labels.append(motion[frame, :15])
        print(f"[extract] {name} {clip} ({len(labels)})", flush=True)
    out = CACHE / f"probe_{name}.npz"
    np.savez_compressed(
        out,
        eye_l=np.stack(eye_l), eye_r=np.stack(eye_r), mouth=np.stack(mouth),
        labels=np.stack(labels).astype(np.float32),
    )
    return {"frames": len(labels), "path": str(out)}


def train(kind: str, epochs: int = 12, batch: int = 128, lr: float = 3e-4) -> dict:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from torchvision.models import ResNet18_Weights, resnet18

    torch.manual_seed(20261112)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data = np.load(CACHE / "probe_train.npz")
    val_data = np.load(CACHE / "probe_val.npz")
    if kind == "eye":
        train_x = np.concatenate([train_data["eye_l"], train_data["eye_r"]], axis=3)
        val_x = np.concatenate([val_data["eye_l"], val_data["eye_r"]], axis=3)
        train_y = train_data["labels"][:, [3, 4, 5, 6]]
        val_y = val_data["labels"][:, [3, 4, 5, 6]]
        out_dim, names = 4, ["eye_blink_l", "eye_blink_r", "eye_gaze_x", "eye_gaze_y"]
    else:
        train_x, val_x = train_data["mouth"], val_data["mouth"]
        train_y = train_data["labels"][:, [9, 10, 11, 12, 13, 14]]
        val_y = val_data["labels"][:, [9, 10, 11, 12, 13, 14]]
        out_dim, names = 6, ["mouth_open", "mouth_smile", "mouth_frown", "mouth_o", "mouth_u", "mouth_close"]

    class DS(Dataset):
        def __len__(self):
            return len(train_x)

        def __getitem__(self, i):
            x = torch.from_numpy(train_x[i].transpose(2, 0, 1)).float() / 255.0
            return x, torch.from_numpy(train_y[i])

    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    if kind == "eye":
        conv = nn.Conv2d(6, 64, 7, 2, 3, bias=False)
        with torch.no_grad():
            conv.weight[:, :3] = model.conv1.weight
            conv.weight[:, 3:] = model.conv1.weight
        model.conv1 = conv
    model.fc = nn.Linear(512, out_dim)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = max(1, len(train_x) // batch) * epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    loader = DataLoader(DS(), batch_size=batch, shuffle=True, num_workers=0, drop_last=True)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    started = time.time()
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for x, y in loader:
            x = x.to(device)
            x = (x - mean.repeat(1, 2 if kind == "eye" else 1, 1, 1)) / std.repeat(1, 2 if kind == "eye" else 1, 1, 1)
            y = y.to(device)
            pred = model(x)
            loss = F.mse_loss(pred, y.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += float(loss.detach())
        print(f"[{kind}] epoch {epoch + 1}/{epochs} loss {total / max(1, len(loader)):.5f}", flush=True)

    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(val_x), 256):
            x = torch.from_numpy(val_x[start:start + 256].transpose(0, 3, 1, 2)).float().to(device) / 255.0
            norm_mean = mean.repeat(1, 2 if kind == "eye" else 1, 1, 1)
            norm_std = std.repeat(1, 2 if kind == "eye" else 1, 1, 1)
            preds.append(model((x - norm_mean) / norm_std).cpu().numpy())
    pred = np.concatenate(preds)
    out = {"kind": kind, "names": names, "epochs": epochs, "seconds": round(time.time() - started, 1)}
    print(f"\n[{kind}] val:")
    for i, name in enumerate(names):
        err = pred[:, i] - val_y[:, i]
        out[name] = {
            "rms": float(np.sqrt(np.mean(err ** 2))),
            "corr": float(np.corrcoef(pred[:, i], val_y[:, i])[0, 1]),
            "pred_std": float(pred[:, i].std()),
            "tgt_std": float(val_y[:, i].std()),
        }
        print(f"  {name:12s} rms {out[name]['rms']:.4f} r {out[name]['corr']:+.3f} pred_std {out[name]['pred_std']:.3f} tgt_std {out[name]['tgt_std']:.3f}")
    np.savez(CACHE / f"probe_{kind}_pred.npz", pred=pred, target=val_y, names=np.array(names), labels=val_data["labels"])
    torch.save({"model": model.state_dict(), "kind": kind, "names": names}, CACHE / f"probe_{kind}.pth")
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--per-clip", type=int, default=24)
    args = parser.parse_args(argv)
    if args.extract:
        print(extract("val", "val", -1))
        print(extract("train", "train", args.per_clip))
    if args.train:
        results = {"eye": train("eye", epochs=args.epochs), "mouth": train("mouth", epochs=args.epochs)}
        (CACHE / "probe_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
