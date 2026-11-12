"""Diagnostics for the weak 18D dims (eyes / mouth) of the W2 regressor.

The script is deliberately label-audit first: it answers *where* the error comes
from before any new model is trained.

Outputs (under ``runs/weak_dims_audit``):

* ``region_stats.json``   pixel sizes of eye/mouth boxes, in the source image
  and after the 256 face-crop resize; ResNet18 feature-cell coverage.
* ``label_audit.json``    pixel-feature <-> label correlations on grey val.
* ``knn_ceiling.json``    kNN regression from region crops, i.e. an estimate of
  how much of each dim is recoverable from the region pixels alone.
* ``ambiguity.json``      mouth-dim co-occurrence and error vs. ambiguity count.
* ``buckets.json``        error by eye/mouth pixel size, pose, label magnitude.
* contact sheets          ``audit_*.png`` for visual label inspection.

Usage::

    .venv/Scripts/python.exe scripts/audit_weak_dims.py --extract
    .venv/Scripts/python.exe scripts/audit_weak_dims.py --analyse
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
POOL = ROOT / "data" / "pool512" / "train"
CACHE = ROOT / "runs" / "weak_dims_audit"
SPLIT = ROOT / "runs" / "label_regressor" / "split.json"
CURVES = ROOT / "runs" / "label_regressor" / "eval" / "eval_grey_val_curves.npz"

DIMS = (
    "head_yaw", "head_pitch", "head_roll",
    "eye_blink_l", "eye_blink_r", "eye_gaze_x", "eye_gaze_y",
    "brow_raise", "brow_furrow",
    "mouth_open", "mouth_smile", "mouth_frown", "mouth_o", "mouth_u", "mouth_close",
)
MOUTH_DIMS = ("mouth_open", "mouth_smile", "mouth_frown", "mouth_o", "mouth_u", "mouth_close")


def _crop_square(image, box, pad: float, size: int):
    from PIL import Image

    width, height = image.size
    x0, y0, x1, y1 = (float(v) for v in box)
    cx = 0.5 * (x0 + x1) * width
    cy = 0.5 * (y0 + y1) * height
    side = max((x1 - x0) * width, (y1 - y0) * height) * (1.0 + 2.0 * pad)
    x0 = max(0.0, cx - side / 2)
    y0 = max(0.0, cy - side / 2)
    x1 = min(float(width), cx + side / 2)
    y1 = min(float(height), cy + side / 2)
    return image.crop((x0, y0, x1, y1)).resize((size, size), Image.Resampling.BICUBIC)


def extract(split: str, out_name: str, train_frames_per_clip: int = 20) -> dict:
    """Extract eye/mouth crops + labels for one split into an npz cache."""
    from PIL import Image

    split_data = json.loads(SPLIT.read_text(encoding="utf-8"))
    clip_ids = sorted(split_data[split])
    records = []
    for clip_id in clip_ids:
        name = clip_id.split("/")[-1]
        with np.load(POOL / name / "params.npz", allow_pickle=False) as data:
            motion = np.asarray(data["motion"], dtype=np.float32)
        regions = np.load(POOL / name / "regions.npz")
        frames = sorted((POOL / name / "frames").glob("*.png"))
        if split == "train" and train_frames_per_clip > 0:
            picks = np.linspace(0, len(frames) - 1, train_frames_per_clip).round().astype(int)
        else:
            picks = np.arange(len(frames))
        for frame in picks:
            records.append((name, int(frame), motion[frame], regions, frames[frame]))

    eye_l = np.zeros((len(records), 48, 48, 3), dtype=np.uint8)
    eye_r = np.zeros_like(eye_l)
    mouth = np.zeros((len(records), 64, 64, 3), dtype=np.uint8)
    labels = np.zeros((len(records), 15), dtype=np.float32)
    sizes = np.zeros((len(records), 5), dtype=np.float32)  # raw px: eye_l, eye_r, mouth_w, mouth_h, face_side
    clip_index = np.zeros(len(records), dtype=np.int32)
    frame_index = np.zeros(len(records), dtype=np.int32)
    clip_names = {name: i for i, name in enumerate(sorted({r[0] for r in records}))}
    for i, (name, frame, motion, regions, path) in enumerate(records):
        with Image.open(path) as image:
            image = image.convert("RGB")
            face = regions["face"][frame]
            eye_l[i] = np.asarray(_crop_square(image, regions["eye_l"][frame], 0.80, 48))
            eye_r[i] = np.asarray(_crop_square(image, regions["eye_r"][frame], 0.80, 48))
            mouth[i] = np.asarray(_crop_square(image, regions["mouth"][frame], 0.45, 64))
            fw = (face[2] - face[0]) * image.size[0]
            fh = (face[3] - face[1]) * image.size[1]
            sizes[i, 4] = max(fw, fh) * 1.6  # face crop side, source px
            for j, key in enumerate(("eye_l", "eye_r")):
                b = regions[key][frame]
                sizes[i, j] = max((b[2] - b[0]) * image.size[0], (b[3] - b[1]) * image.size[1])
            b = regions["mouth"][frame]
            sizes[i, 2] = (b[2] - b[0]) * image.size[0]
            sizes[i, 3] = (b[3] - b[1]) * image.size[1]
        labels[i] = motion[:15]
        clip_index[i] = clip_names[name]
        frame_index[i] = frame
        if (i + 1) % 500 == 0:
            print(f"[extract] {out_name} {i + 1}/{len(records)}", flush=True)

    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        CACHE / f"regions_{out_name}.npz",
        eye_l=eye_l, eye_r=eye_r, mouth=mouth, labels=labels, sizes=sizes,
        clip_index=clip_index, frame_index=frame_index,
        clip_names=np.array(sorted(clip_names)),
    )
    return {"frames": len(records), "clips": len(clip_names), "path": str(CACHE / f"regions_{out_name}.npz")}


def _gray(crops: np.ndarray) -> np.ndarray:
    x = crops.astype(np.float32) / 255.0
    return x @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _normalise(features: np.ndarray) -> np.ndarray:
    features = features.reshape(len(features), -1)
    mean = features.mean(axis=1, keepdims=True)
    std = features.std(axis=1, keepdims=True) + 1e-6
    return (features - mean) / std


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() < 1e-8 or b.std() < 1e-8:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _rms(a: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(a))))


def pixel_audit(val: dict) -> dict:
    """Correlate simple pixel geometry with labels, and compare to the CNN error."""
    labels = val["labels"]
    eye_l = _gray(val["eye_l"]).reshape(len(labels), -1)
    eye_r = _gray(val["eye_r"]).reshape(len(labels), -1)
    mouth = _gray(val["mouth"]).reshape(len(labels), -1)
    out = {}
    # Dark-pixel geometry: grey mannequin skin is bright, iris/lips darker.
    for name, x in (("eye_l", eye_l), ("eye_r", eye_r), ("mouth", mouth)):
        threshold = 0.50 if name != "mouth" else 0.55
        dark = (x < threshold).astype(np.float32)
        count = dark.mean(axis=1)
        # centroid / spread in normalised crop coordinates
        side = 48 if name != "mouth" else 64
        width = 48 if name != "mouth" else 64
        yy, xx = np.mgrid[0:side, 0:width]
        mass = dark.reshape(len(labels), side, width) + 1e-6
        mass = mass / mass.sum(axis=(1, 2), keepdims=True)
        cx = (mass * xx[None]).sum(axis=(1, 2))
        cy = (mass * yy[None]).sum(axis=(1, 2))
        sx = np.sqrt((mass * (xx[None] - cx[:, None, None]) ** 2).sum(axis=(1, 2)))
        sy = np.sqrt((mass * (yy[None] - cy[:, None, None]) ** 2).sum(axis=(1, 2)))
        out[name] = {
            "dark_fraction": count,
            "centroid_x": cx,
            "centroid_y": cy,
            "spread_x": sx,
            "spread_y": sy,
        }
    report = {}
    for name, feats in out.items():
        report[name] = {}
        for key, values in feats.items():
            report[name][key] = {
                dim: round(_pearson(values, labels[:, i]), 4)
                for i, dim in enumerate(DIMS)
                if abs(_pearson(values, labels[:, i])) > 0.15
            }
    return report


def knn_ceiling(train: dict, val: dict, k: int = 7, train_limit: int = 16000) -> dict:
    """kNN regression from region crops: nonparametric information estimate."""
    rng = np.random.default_rng(0)
    take = rng.choice(len(train["labels"]), size=min(train_limit, len(train["labels"])), replace=False)
    feature_sets = {}
    for name, key in (("eyes", ("eye_l", "eye_r")), ("mouth", ("mouth",))):
        train_x = []
        val_x = []
        for item in key:
            if name == "eyes":
                x = _gray(train[item])[take]
                y = _gray(val[item])
                # downsample 48 -> 16 to keep the distance matrix small
                train_x.append(x.reshape(len(x), 16, 3, 16, 3).mean(axis=(2, 4)).reshape(len(x), -1))
                val_x.append(y.reshape(len(y), 16, 3, 16, 3).mean(axis=(2, 4)).reshape(len(y), -1))
            else:
                x = _gray(train[item])[take]
                y = _gray(val[item])
                train_x.append(x.reshape(len(x), 16, 4, 16, 4).mean(axis=(2, 4)).reshape(len(x), -1))
                val_x.append(y.reshape(len(y), 16, 4, 16, 4).mean(axis=(2, 4)).reshape(len(y), -1))
        tx = _normalise(np.concatenate(train_x, axis=1))
        vx = _normalise(np.concatenate(val_x, axis=1))
        # cosine distance on normalised features == Euclidean; chunked exact kNN
        tx = tx / (np.linalg.norm(tx, axis=1, keepdims=True) + 1e-6)
        vx = vx / (np.linalg.norm(vx, axis=1, keepdims=True) + 1e-6)
        train_labels = train["labels"][take][:, :12]  # all expression dims
        pred = np.zeros((len(vx), 12), dtype=np.float32)
        dist_out = np.zeros(len(vx), dtype=np.float32)
        for start in range(0, len(vx), 512):
            sim = vx[start:start + 512] @ tx.T
            idx = np.argpartition(-sim, k, axis=1)[:, :k]
            sim_k = np.take_along_axis(sim, idx, axis=1)
            weight = np.clip(sim_k, 0, None) ** 3
            weight = weight / (weight.sum(axis=1, keepdims=True) + 1e-8)
            pred[start:start + 512] = np.einsum("bk,bkd->bd", weight, train_labels[idx])
            dist_out[start:start + 512] = 1.0 - sim_k[:, 0]
        target = val["labels"][:, :12]
        result = {}
        for j, dim in enumerate(DIMS[3:15]):
            result[dim] = {
                "rms": _rms(pred[:, j] - target[:, j]),
                "corr": _pearson(pred[:, j], target[:, j]),
            }
        feature_sets[name] = result
    feature_sets["nearest_distance_median"] = float(np.median(dist_out))
    return feature_sets


def ambiguity_report(val: dict) -> dict:
    labels = val["labels"]
    mi = [DIMS.index(name) for name in MOUTH_DIMS]
    v = labels[:, mi]
    count = (v > 0.3).sum(axis=1)
    out = {"threshold": 0.3, "frames_by_count": {}, "rms_by_count": {}}
    curves = np.load(CURVES)
    pred = curves["pred"][:, :15]
    tgt = curves["target"][:, :15]
    for n in range(7):
        sel = count == n
        if sel.sum() == 0:
            continue
        out["frames_by_count"][int(n)] = int(sel.sum())
        out["rms_by_count"][int(n)] = {
            dim: round(_rms(pred[sel, DIMS.index(dim)] - tgt[sel, DIMS.index(dim)]), 4)
            for dim in MOUTH_DIMS
        }
    # Pairwise co-occurrence > 0.5
    hi = (v > 0.5)
    out["cooccurrence_gt_0.5"] = {
        MOUTH_DIMS[i]: {MOUTH_DIMS[j]: int((hi[:, i] & hi[:, j]).sum()) for j in range(6) if j != i}
        for i in range(6)
    }
    out["frames_ge2_gt_0.5"] = int((hi.sum(axis=1) >= 2).sum())
    out["frames_total"] = int(len(v))
    return out


def size_buckets(val: dict) -> dict:
    curves = np.load(CURVES)
    pred = curves["pred"][:, :15]
    tgt = curves["target"][:, :15]
    sizes = val["sizes"]
    eye_px = sizes[:, 0] * (256.0 / sizes[:, 4])
    mouth_px = sizes[:, 2] * (256.0 / sizes[:, 4])
    out = {"eye_px_percentiles": np.percentile(eye_px, [0, 10, 50, 90, 100]).round(2).tolist(),
           "mouth_px_percentiles": np.percentile(mouth_px, [0, 10, 50, 90, 100]).round(2).tolist(),
           "by_eye_px": [], "by_mouth_px": [], "by_yaw": []}
    for lo, hi in zip([-1] + list(np.quantile(eye_px, [.25, .5, .75])), list(np.quantile(eye_px, [.25, .5, .75])) + [999]):
        sel = (eye_px > lo) & (eye_px <= hi)
        if sel.sum() < 20:
            continue
        out["by_eye_px"].append({
            "range": [round(float(lo), 2), round(float(hi), 2)], "n": int(sel.sum()),
            "blink_l": round(_rms(pred[sel, 3] - tgt[sel, 3]), 4),
            "blink_r": round(_rms(pred[sel, 4] - tgt[sel, 4]), 4),
            "gaze_x": round(_rms(pred[sel, 5] - tgt[sel, 5]), 4),
            "gaze_y": round(_rms(pred[sel, 6] - tgt[sel, 6]), 4),
        })
    for lo, hi in zip([-1] + list(np.quantile(mouth_px, [.25, .5, .75])), list(np.quantile(mouth_px, [.25, .5, .75])) + [999]):
        sel = (mouth_px > lo) & (mouth_px <= hi)
        if sel.sum() < 20:
            continue
        out["by_mouth_px"].append({
            "range": [round(float(lo), 2), round(float(hi), 2)], "n": int(sel.sum()),
            **{name: round(_rms(pred[sel, DIMS.index(name)] - tgt[sel, DIMS.index(name)]), 4)
               for name in MOUTH_DIMS},
        })
    for lo, hi in [(0, .2), (.2, .4), (.4, .6), (.6, 1.01)]:
        sel = (np.abs(tgt[:, 0]) >= lo) & (np.abs(tgt[:, 0]) < hi)
        if sel.sum() < 20:
            continue
        out["by_yaw"].append({
            "range": [lo, hi], "n": int(sel.sum()),
            "eyes": round(_rms(pred[sel, 3:7] - tgt[sel, 3:7]), 4),
            "mouth": round(_rms(pred[sel, 9:15] - tgt[sel, 9:15]), 4),
        })
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--analyse", action="store_true")
    parser.add_argument("--train-frames-per-clip", type=int, default=20)
    args = parser.parse_args(argv)
    CACHE.mkdir(parents=True, exist_ok=True)

    if args.extract:
        print(extract("val", "val"))
        print(extract("train", "train", train_frames_per_clip=args.train_frames_per_clip))

    if args.analyse:
        val = dict(np.load(CACHE / "regions_val.npz"))
        train = dict(np.load(CACHE / "regions_train.npz"))
        out = {}
        out["frames"] = {"val": len(val["labels"]), "train": len(train["labels"])}
        sizes = val["sizes"]
        fcells = {}
        for label, side in (("face256", 256.0), ("face384", 384.0), ("face512", 512.0)):
            scale = side / sizes[:, 4]
            fcells[label] = {
                "eye_px": round(float(np.median(sizes[:, 0] * scale)), 1),
                "mouth_w_px": round(float(np.median(sizes[:, 2] * scale)), 1),
                "mouth_h_px": round(float(np.median(sizes[:, 3] * scale)), 1),
                "resnet18_final_cells_per_eye": round(float(np.median(sizes[:, 0] * scale) / 32.0), 2),
                "resnet18_final_cells_mouth": round(float(np.median(sizes[:, 2] * scale) / 32.0), 2),
            }
        fcells["eye_crop_128"] = {"eye_fills_crop": True, "resnet18_final_cells": 4.0}
        fcells["mouth_crop_128"] = {"mouth_fills_crop": True, "resnet18_final_cells": 4.0}
        out["resolution"] = fcells
        out["pixel_audit"] = pixel_audit(val)
        out["knn_ceiling"] = knn_ceiling(train, val)
        out["ambiguity"] = ambiguity_report(val)
        out["size_buckets"] = size_buckets(val)
        (CACHE / "audit_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
