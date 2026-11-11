"""Per-dimension response of an NRU student (does every slider move the face?).

For a checkpoint this renders the neutral pose and each of the 18 Motion State
dims alone at +1 (and -1 for signed dims) with zero velocity, then reports per
dim how much the picture changes:

* ``full_mae``   mean |delta| over the whole image (0..1 scale),
* ``face_mae``   mean |delta| inside the *neutral* face box,
* ``region_mae`` mean |delta| inside the relevant eye / mouth box (eye and
  mouth dims only, box padded by ``region_pad``).

With a ground-truth sweep directory (``frames/``, ``motion.npy``,
``labels.json``, ``regions.npz``; static renders, velocity 0) the same numbers
are computed on the ground-truth frames, plus the ratio model / GT and the
PSNR / face PSNR of the model against every sweep frame.

CLI::

    python -m nru.response --checkpoint runs/a2p_512_base/best.pth \
        --sweep data/sweep512 --out runs/a2p_512_base/response
    python -m nru.response --checkpoint runs/train_256_final/best.pth \
        --face-box 0.33,0.22,0.67,0.62 --out tmp/response_256

Outputs ``response.json``, ``response.md`` and ``response_sheet.png``.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image, ImageDraw

from .motion import DIM_NAMES, DIM_RANGES, NUM_DIMS
from .regions import REGION_INDEX, REGION_NAMES, box_to_pixels, load_regions_file, parse_box

__all__ = [
    "DIM_REGION",
    "build_sweep_motion",
    "load_sweep",
    "render_motion",
    "compute_response",
    "make_contact_sheet",
    "response_markdown",
    "run_response",
    "main",
]

# Which region box is "the" region of a dim (None -> only the face box).
DIM_REGION: dict[str, tuple[str, ...]] = {
    "eye_blink_l": ("eye_l",),
    "eye_blink_r": ("eye_r",),
    "eye_gaze_x": ("eye_l", "eye_r"),
    "eye_gaze_y": ("eye_l", "eye_r"),
    "mouth_open": ("mouth",),
    "mouth_smile": ("mouth",),
    "mouth_frown": ("mouth",),
    "mouth_o": ("mouth",),
    "mouth_u": ("mouth",),
    "mouth_close": ("mouth",),
}

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


# ---------------------------------------------------------------------------
# Sweep definition / loading
# ---------------------------------------------------------------------------


def build_sweep_motion() -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Neutral, then every dim alone at +1 (and -1 for signed dims): 27 x 18."""
    rows = [np.zeros(NUM_DIMS, dtype=np.float32)]
    labels: list[dict[str, Any]] = [{"index": 0, "dim": None, "value": 0.0}]
    for i, name in enumerate(DIM_NAMES):
        lo, hi = DIM_RANGES[name]
        values = [hi] + ([lo] if lo < 0 else [])
        for value in values:
            motion = np.zeros(NUM_DIMS, dtype=np.float32)
            motion[i] = value
            labels.append({"index": len(rows), "dim": name, "value": float(value)})
            rows.append(motion)
    return np.stack(rows), labels


def _labels_from_motion(motion: np.ndarray) -> list[dict[str, Any]]:
    labels: list[dict[str, Any]] = []
    for index, row in enumerate(motion):
        active = np.nonzero(np.abs(row) > 1e-6)[0]
        if len(active) == 0:
            labels.append({"index": index, "dim": None, "value": 0.0})
        elif len(active) == 1:
            labels.append(
                {"index": index, "dim": DIM_NAMES[int(active[0])], "value": float(row[int(active[0])])}
            )
        else:
            labels.append({"index": index, "dim": "+".join(DIM_NAMES[int(a)] for a in active), "value": None})
    return labels


def _load_image(path: Path, size: tuple[int, int]) -> np.ndarray:
    with Image.open(path) as image:
        image = image.convert("RGB")
        if image.size != (size[1], size[0]):
            image = image.resize((size[1], size[0]), Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.float32) / 255.0
    return np.ascontiguousarray(np.transpose(array, (2, 0, 1)))


def load_sweep(sweep_dir: str | Path, resolution: tuple[int, int]) -> dict[str, Any]:
    """Load a ground-truth sweep directory, resized to ``resolution`` (H, W)."""
    sweep_dir = Path(sweep_dir)
    motion_path = sweep_dir / "motion.npy"
    if not motion_path.exists():
        raise FileNotFoundError(motion_path)
    motion = np.asarray(np.load(motion_path), dtype=np.float32)
    if motion.ndim != 2 or motion.shape[1] != NUM_DIMS:
        raise ValueError(f"{motion_path}: expected (N,{NUM_DIMS}), got {motion.shape}")
    frames_dir = sweep_dir / "frames"
    files = sorted(
        (p for p in frames_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda p: (int(p.stem) if p.stem.isdigit() else 2**31 - 1, p.name),
    )
    if len(files) != len(motion):
        raise ValueError(f"{sweep_dir}: {len(files)} frames != {len(motion)} motion rows")
    frames = np.stack([_load_image(p, resolution) for p in files])
    labels = _labels_from_motion(motion)

    labels_path = sweep_dir / "labels.json"
    if labels_path.exists():
        try:
            stored = json.loads(labels_path.read_text(encoding="utf-8"))
            if isinstance(stored, dict):
                stored = stored.get("labels", [])
            for item in stored:
                index = int(item.get("index", -1))
                if not 0 <= index < len(labels):
                    continue
                dim = item.get("dim")
                if isinstance(dim, (int, np.integer)) and 0 <= int(dim) < NUM_DIMS:
                    dim = DIM_NAMES[int(dim)]
                if dim in ("neutral", "", "none"):
                    dim = None
                if dim != labels[index]["dim"]:
                    warnings.warn(
                        f"{labels_path}: index {index} says dim={dim!r} but motion.npy says"
                        f" {labels[index]['dim']!r}; trusting motion.npy"
                    )
        except (OSError, ValueError, AttributeError, TypeError) as exc:
            warnings.warn(f"could not read {labels_path}: {exc}")

    regions = None
    regions_path = sweep_dir / "regions.npz"
    if regions_path.exists():
        regions = load_regions_file(regions_path, num_frames=len(motion))
    return {
        "dir": str(sweep_dir),
        "motion": motion,
        "frames": frames,
        "labels": labels,
        "regions": regions,
        "files": [str(p) for p in files],
    }


# ---------------------------------------------------------------------------
# Rendering / measurement
# ---------------------------------------------------------------------------


@torch.no_grad()
def render_motion(
    model,
    motion: np.ndarray,
    resolution: tuple[int, int],
    device: torch.device | str = "cpu",
    batch_size: int = 8,
) -> np.ndarray:
    """Render ``(N, 18)`` motion rows with zero velocity -> ``(N, 3, H, W)``."""
    device = torch.device(device)
    model.eval()
    motion_t = torch.from_numpy(np.asarray(motion, dtype=np.float32))
    outputs = []
    for start in range(0, len(motion_t), batch_size):
        m = motion_t[start : start + batch_size].to(device)
        x = torch.cat([m, torch.zeros_like(m)], dim=1)
        out = model(x, resolution=resolution)
        outputs.append(out["image"].float().clamp(0.0, 1.0).cpu().numpy())
    return np.concatenate(outputs, axis=0)


def _union_mask(boxes: Sequence[Sequence[float]], height: int, width: int) -> np.ndarray | None:
    union = np.zeros((height, width), dtype=bool)
    for box in boxes:
        px = box_to_pixels(box, height, width)
        if px is not None:
            union[px[0] : px[1], px[2] : px[3]] = True
    return union if union.any() else None


def _pad_box(box: Sequence[float], pad: float) -> np.ndarray:
    x0, y0, x1, y1 = (float(v) for v in box)
    w, h = max(0.0, x1 - x0), max(0.0, y1 - y0)
    return np.clip(np.array([x0 - pad * w, y0 - pad * h, x1 + pad * w, y1 + pad * h], dtype=np.float32), 0.0, 1.0)


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = max(float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)), 1e-12)
    return float(10.0 * np.log10(1.0 / mse))


def _delta_stats(
    frame: np.ndarray,
    neutral: np.ndarray,
    face_px: tuple[int, int, int, int],
    region_mask: np.ndarray | None,
) -> dict[str, float | None]:
    delta = np.abs(frame.astype(np.float64) - neutral.astype(np.float64))
    y0, y1, x0, x1 = face_px
    return {
        "full_mae": float(delta.mean()),
        "face_mae": float(delta[:, y0:y1, x0:x1].mean()),
        "face_max": float(delta[:, y0:y1, x0:x1].max()),
        "region_mae": None if region_mask is None else float(delta[:, region_mask].mean()),
    }


def compute_response(
    pred: np.ndarray,
    labels: Sequence[dict[str, Any]],
    face_box: Sequence[float],
    regions: np.ndarray | None = None,
    gt: np.ndarray | None = None,
    region_pad: float = 0.25,
) -> dict[str, Any]:
    """Per-dim response numbers from rendered (and optional ground-truth) frames.

    ``pred`` / ``gt``: ``(N, 3, H, W)`` aligned with ``labels``.  ``face_box``
    is the neutral face box; ``regions`` is the neutral ``(5, 4)`` box set (or
    ``None`` when only a face box is known).
    """
    height, width = pred.shape[-2:]
    face_px = box_to_pixels(face_box, height, width)
    if face_px is None:
        raise ValueError(f"face box {list(face_box)} selects no pixel at {height}x{width}")
    neutral_rows = [item["index"] for item in labels if item["dim"] is None]
    if not neutral_rows:
        raise ValueError("sweep has no neutral row (all-zero motion)")
    neutral_index = int(neutral_rows[0])

    entries: list[dict[str, Any]] = []
    for item in labels:
        dim = item["dim"]
        if dim is None or dim not in DIM_NAMES:
            continue
        index = int(item["index"])
        region_names = DIM_REGION.get(dim)
        region_mask = None
        if region_names and regions is not None:
            region_mask = _union_mask(
                [_pad_box(regions[REGION_INDEX[name]], region_pad) for name in region_names],
                height,
                width,
            )
        entry: dict[str, Any] = {
            "index": index,
            "dim": dim,
            "dim_index": DIM_NAMES.index(dim),
            "value": float(item["value"]),
            "region": "+".join(region_names) if region_names else None,
        }
        entry.update(_delta_stats(pred[index], pred[neutral_index], face_px, region_mask))
        if gt is not None:
            gt_stats = _delta_stats(gt[index], gt[neutral_index], face_px, region_mask)
            entry["gt_full_mae"] = gt_stats["full_mae"]
            entry["gt_face_mae"] = gt_stats["face_mae"]
            entry["gt_region_mae"] = gt_stats["region_mae"]
            entry["face_ratio"] = (
                None if gt_stats["face_mae"] <= 1e-9 else entry["face_mae"] / gt_stats["face_mae"]
            )
            entry["region_ratio"] = (
                None
                if gt_stats["region_mae"] is None or entry["region_mae"] is None or gt_stats["region_mae"] <= 1e-9
                else entry["region_mae"] / gt_stats["region_mae"]
            )
            y0, y1, x0, x1 = face_px
            # Is it the *right* change?  Pearson correlation of the signed
            # change maps (model vs GT) inside the face box; a diffuse or
            # misplaced response has a large MAE ratio but a low correlation.
            d_pred = (pred[index][:, y0:y1, x0:x1].astype(np.float64) - pred[neutral_index][:, y0:y1, x0:x1]).ravel()
            d_gt = (gt[index][:, y0:y1, x0:x1].astype(np.float64) - gt[neutral_index][:, y0:y1, x0:x1]).ravel()
            d_pred = d_pred - d_pred.mean()
            d_gt = d_gt - d_gt.mean()
            denom = float(np.sqrt((d_pred * d_pred).sum() * (d_gt * d_gt).sum()))
            entry["delta_corr"] = None if denom <= 1e-12 else float((d_pred * d_gt).sum() / denom)
            entry["psnr"] = _psnr(pred[index], gt[index])
            entry["face_psnr"] = _psnr(pred[index][:, y0:y1, x0:x1], gt[index][:, y0:y1, x0:x1])
        entries.append(entry)

    per_dim: list[dict[str, Any]] = []
    for dim_index, dim in enumerate(DIM_NAMES):
        rows = [e for e in entries if e["dim"] == dim]
        if not rows:
            per_dim.append({"dim": dim, "dim_index": dim_index, "face_mae": None, "measured": False})
            continue
        pos = next((e for e in rows if e["value"] > 0), None)
        neg = next((e for e in rows if e["value"] < 0), None)
        summary: dict[str, Any] = {
            "dim": dim,
            "dim_index": dim_index,
            "measured": True,
            # Headline numbers are the *weakest* sign, so a dim that only
            # reacts in one direction is not reported as responsive.
            "face_mae": min(e["face_mae"] for e in rows),
            "full_mae": min(e["full_mae"] for e in rows),
            "face_mae_pos": None if pos is None else pos["face_mae"],
            "face_mae_neg": None if neg is None else neg["face_mae"],
            "region": rows[0]["region"],
            "region_mae": None
            if any(e["region_mae"] is None for e in rows)
            else min(e["region_mae"] for e in rows),
        }
        if gt is not None:
            summary["gt_face_mae"] = min(e["gt_face_mae"] for e in rows)
            ratios = [e["face_ratio"] for e in rows if e["face_ratio"] is not None]
            summary["face_ratio"] = min(ratios) if ratios else None
            corrs = [e["delta_corr"] for e in rows if e["delta_corr"] is not None]
            summary["delta_corr"] = min(corrs) if corrs else None
            summary["face_psnr"] = min(e["face_psnr"] for e in rows)
            summary["psnr"] = min(e["psnr"] for e in rows)
        per_dim.append(summary)

    measured = [d for d in per_dim if d["measured"]]
    result: dict[str, Any] = {
        "resolution": [int(height), int(width)],
        "face_box": [float(v) for v in face_box],
        "face_box_pixels": {"y0": face_px[0], "y1": face_px[1], "x0": face_px[2], "x1": face_px[3]},
        "regions": None
        if regions is None
        else {name: [float(v) for v in regions[REGION_INDEX[name]]] for name in REGION_NAMES},
        "region_pad": float(region_pad),
        "neutral_index": neutral_index,
        "has_ground_truth": gt is not None,
        "entries": entries,
        "per_dim": per_dim,
        "num_dims_measured": len(measured),
        "min_face_mae": min((d["face_mae"] for d in measured), default=None),
        "min_face_mae_dim": min(measured, key=lambda d: d["face_mae"])["dim"] if measured else None,
    }
    if gt is not None:
        y0, y1, x0, x1 = face_px
        result["neutral_psnr"] = _psnr(pred[neutral_index], gt[neutral_index])
        result["neutral_face_psnr"] = _psnr(
            pred[neutral_index][:, y0:y1, x0:x1], gt[neutral_index][:, y0:y1, x0:x1]
        )
        result["sweep_psnr_mean"] = float(np.mean([e["psnr"] for e in entries])) if entries else None
        result["sweep_face_psnr_mean"] = (
            float(np.mean([e["face_psnr"] for e in entries])) if entries else None
        )
        result["sweep_face_psnr_min"] = (
            float(np.min([e["face_psnr"] for e in entries])) if entries else None
        )
    return result


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


def _to_u8(array: np.ndarray) -> np.ndarray:
    return np.clip(array * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)


def _crop_cell(frame: np.ndarray, face_px: tuple[int, int, int, int], cell: int) -> Image.Image:
    y0, y1, x0, x1 = face_px
    crop = np.transpose(frame[:, y0:y1, x0:x1], (1, 2, 0))
    return Image.fromarray(_to_u8(crop), mode="RGB").resize((cell, cell), Image.Resampling.BICUBIC)


def _delta_cell(
    frame: np.ndarray, neutral: np.ndarray, face_px: tuple[int, int, int, int], cell: int, gain: float
) -> Image.Image:
    y0, y1, x0, x1 = face_px
    delta = np.abs(frame[:, y0:y1, x0:x1] - neutral[:, y0:y1, x0:x1]).mean(axis=0) * float(gain)
    gray = _to_u8(np.clip(delta, 0.0, 1.0))
    return Image.fromarray(np.repeat(gray[..., None], 3, axis=-1), mode="RGB").resize(
        (cell, cell), Image.Resampling.NEAREST
    )


def make_contact_sheet(
    result: dict[str, Any],
    pred: np.ndarray,
    gt: np.ndarray | None,
    path: str | Path,
    cell: int = 128,
    gain: float = 8.0,
) -> Path:
    """One row per (dim, value): face crops for a human to eyeball each dim.

    Columns with ground truth: GT neutral | GT value | pred neutral |
    pred value | |delta pred| x gain | |delta GT| x gain; without: pred
    neutral | pred value | |delta pred| x gain.
    """
    face = result["face_box_pixels"]
    face_px = (face["y0"], face["y1"], face["x0"], face["x1"])
    neutral = result["neutral_index"]
    entries = result["entries"]
    if gt is not None:
        columns = ["GT neutral", "GT value", "pred neutral", "pred value", f"|d pred| x{gain:g}", f"|d GT| x{gain:g}"]
    else:
        columns = ["pred neutral", "pred value", f"|d pred| x{gain:g}"]
    label_w = 190
    header = 18
    width = label_w + cell * len(columns)
    height = header + cell * max(1, len(entries))
    canvas = Image.new("RGB", (width, height), (16, 16, 16))
    draw = ImageDraw.Draw(canvas)
    for c, title in enumerate(columns):
        draw.text((label_w + c * cell + 4, 3), title, fill=(230, 230, 230))
    for r, entry in enumerate(entries):
        top = header + r * cell
        index = entry["index"]
        cells: list[Image.Image] = []
        if gt is not None:
            cells += [_crop_cell(gt[neutral], face_px, cell), _crop_cell(gt[index], face_px, cell)]
        cells += [
            _crop_cell(pred[neutral], face_px, cell),
            _crop_cell(pred[index], face_px, cell),
            _delta_cell(pred[index], pred[neutral], face_px, cell, gain),
        ]
        if gt is not None:
            cells.append(_delta_cell(gt[index], gt[neutral], face_px, cell, gain))
        for c, image in enumerate(cells):
            canvas.paste(image, (label_w + c * cell, top))
        lines = [
            f"{entry['dim_index']:02d} {entry['dim']} {entry['value']:+.0f}",
            f"face MAE {entry['face_mae']:.5f}",
            f"full MAE {entry['full_mae']:.5f}",
        ]
        if entry.get("region_mae") is not None:
            lines.append(f"{entry['region']} MAE {entry['region_mae']:.5f}")
        if gt is not None:
            ratio = entry.get("face_ratio")
            lines.append(f"GT face MAE {entry['gt_face_mae']:.5f}")
            corr = entry.get("delta_corr")
            lines.append(
                ("ratio n/a" if ratio is None else f"ratio {ratio:.3f}")
                + ("" if corr is None else f" corr {corr:.2f}")
            )
            lines.append(f"face PSNR {entry['face_psnr']:.2f}")
        for i, text in enumerate(lines):
            draw.text((4, top + 4 + i * 13), text, fill=(230, 230, 230))
        draw.line([(0, top), (width, top)], fill=(60, 60, 60))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    return path


def _fmt(value, digits: int = 5) -> str:
    if value is None:
        return "-"
    return f"{float(value):.{digits}f}"


def response_markdown(result: dict[str, Any], title: str = "Per-dimension response") -> str:
    gt = bool(result.get("has_ground_truth"))
    lines = [f"# {title}", ""]
    if result.get("checkpoint"):
        lines.append(f"- checkpoint: `{result['checkpoint']}`")
    lines.append(f"- resolution: {result['resolution'][0]}x{result['resolution'][1]}")
    lines.append(
        "- neutral face box (x0,y0,x1,y1): "
        + ", ".join(f"{v:.4f}" for v in result["face_box"])
        + f" ({result.get('face_box_source', 'given')})"
    )
    if gt:
        lines.append(f"- ground-truth sweep: `{result.get('sweep')}`")
        lines.append(
            f"- neutral frame vs GT: PSNR {_fmt(result.get('neutral_psnr'), 3)} dB,"
            f" face PSNR {_fmt(result.get('neutral_face_psnr'), 3)} dB"
        )
        lines.append(
            f"- sweep frames vs GT: mean PSNR {_fmt(result.get('sweep_psnr_mean'), 3)} dB,"
            f" mean face PSNR {_fmt(result.get('sweep_face_psnr_mean'), 3)} dB,"
            f" min face PSNR {_fmt(result.get('sweep_face_psnr_min'), 3)} dB"
        )
    lines.append(
        f"- weakest dim: `{result.get('min_face_mae_dim')}` face MAE {_fmt(result.get('min_face_mae'), 6)}"
    )
    lines += [
        "",
        "MAE = mean |frame - neutral| on a 0..1 scale, velocity 0."
        " `face` = inside the neutral face box; `region` = inside the padded eye / mouth box."
        + (
            " `model/GT` = face MAE ratio; `delta corr` = correlation of the model's and the"
            " ground truth's signed change maps inside the face box (1 = the right change)."
            if gt
            else ""
        ),
        "",
    ]
    head = "| # | dim | value | full MAE | face MAE | region | region MAE |"
    rule = "|---:|---|---:|---:|---:|---|---:|"
    if gt:
        head += " GT face MAE | model/GT | delta corr | GT region MAE | PSNR | face PSNR |"
        rule += "---:|---:|---:|---:|---:|---:|"
    lines += [head, rule]
    for entry in result["entries"]:
        row = (
            f"| {entry['dim_index']} | `{entry['dim']}` | {entry['value']:+.0f} |"
            f" {_fmt(entry['full_mae'])} | {_fmt(entry['face_mae'])} |"
            f" {entry['region'] or '-'} | {_fmt(entry['region_mae'])} |"
        )
        if gt:
            row += (
                f" {_fmt(entry['gt_face_mae'])} | {_fmt(entry.get('face_ratio'), 3)} |"
                f" {_fmt(entry.get('delta_corr'), 3)} | {_fmt(entry.get('gt_region_mae'))} | {_fmt(entry['psnr'], 2)} |"
                f" {_fmt(entry['face_psnr'], 2)} |"
            )
        lines.append(row)
    lines += [
        "",
        "## Per dim (weakest sign)",
        "",
        "| # | dim | face MAE | +1 | -1 | region MAE |" + (" GT face MAE | model/GT | delta corr |" if gt else ""),
        "|---:|---|---:|---:|---:|---:|" + ("---:|---:|---:|" if gt else ""),
    ]
    for dim in result["per_dim"]:
        if not dim.get("measured"):
            lines.append(f"| {dim['dim_index']} | `{dim['dim']}` | not measured | - | - | - |" + (" - | - | - |" if gt else ""))
            continue
        row = (
            f"| {dim['dim_index']} | `{dim['dim']}` | {_fmt(dim['face_mae'])} |"
            f" {_fmt(dim['face_mae_pos'])} | {_fmt(dim['face_mae_neg'])} | {_fmt(dim['region_mae'])} |"
        )
        if gt:
            row += (
                f" {_fmt(dim.get('gt_face_mae'))} | {_fmt(dim.get('face_ratio'), 3)} |"
                f" {_fmt(dim.get('delta_corr'), 3)} |"
            )
        lines.append(row)
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def run_response(
    checkpoint: str | Path,
    out_dir: str | Path,
    *,
    sweep: str | Path | None = None,
    face_box: Sequence[float] | None = None,
    extra_boxes: dict[str, Sequence[float]] | None = None,
    resolution: int | None = None,
    device: str = "auto",
    region_pad: float = 0.25,
    cell: int = 128,
    gain: float = 8.0,
    model=None,
) -> dict[str, Any]:
    """Run the whole tool and write ``response.json/.md`` + the contact sheet."""
    from .evaluate import load_checkpoint_model

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_device = torch.device(device)
    if model is None:
        model, _, _ = load_checkpoint_model(checkpoint, device=torch_device)
    else:
        model = model.to(torch_device)
    if resolution:
        size = (int(resolution), int(resolution))
    else:
        size = (int(model.resolution[0]), int(model.resolution[1]))

    gt = None
    regions: np.ndarray | None = None
    face_source = "--face-box"
    sweep_data = None
    if sweep is not None:
        sweep_data = load_sweep(sweep, size)
        motion, labels, gt = sweep_data["motion"], sweep_data["labels"], sweep_data["frames"]
        if sweep_data["regions"] is not None:
            neutral = next(item["index"] for item in labels if item["dim"] is None)
            regions = np.array(sweep_data["regions"][neutral], dtype=np.float32)
    else:
        motion, labels = build_sweep_motion()

    if face_box is not None:
        face = np.asarray(parse_box(face_box), dtype=np.float32)
        if regions is None:
            regions_from_cli = np.zeros((len(REGION_NAMES), 4), dtype=np.float32)
            regions_from_cli[REGION_INDEX["face"]] = face
            regions = regions_from_cli
        else:
            regions[REGION_INDEX["face"]] = face
    elif regions is not None and (regions[REGION_INDEX["face"]][2] > regions[REGION_INDEX["face"]][0]):
        face = regions[REGION_INDEX["face"]]
        face_source = "sweep regions.npz (neutral frame)"
    else:
        raise SystemExit("a neutral face box is required: pass --face-box x0,y0,x1,y1 or a --sweep with regions.npz")
    for name, box in (extra_boxes or {}).items():
        if box is not None:
            regions[REGION_INDEX[name]] = np.asarray(parse_box(box), dtype=np.float32)
    if not any(
        regions[REGION_INDEX[name]][2] > regions[REGION_INDEX[name]][0] for name in ("eye_l", "eye_r", "mouth")
    ):
        region_boxes = None  # only a face box is known
    else:
        region_boxes = regions

    pred = render_motion(model, motion, size, device=torch_device)
    result = compute_response(pred, labels, face, regions=region_boxes, gt=gt, region_pad=region_pad)
    result["checkpoint"] = str(checkpoint)
    result["sweep"] = None if sweep is None else str(sweep)
    result["face_box_source"] = face_source
    result["model"] = model.to_config()
    result["parameters"] = model.count_parameters()
    result["macs_per_pixel"] = model.macs_per_pixel()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet = make_contact_sheet(result, pred, gt, out_dir / "response_sheet.png", cell=cell, gain=gain)
    result["contact_sheet"] = str(sheet)
    (out_dir / "response.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (out_dir / "response.md").write_text(response_markdown(result), encoding="utf-8")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Per-dimension response of an NRU student")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None, help="output dir (default: <checkpoint_dir>/response)")
    parser.add_argument("--sweep", type=Path, default=None, help="ground-truth sweep dir (e.g. data/sweep512)")
    parser.add_argument("--face-box", type=str, default=None, help="neutral face box x0,y0,x1,y1 (normalised)")
    parser.add_argument("--eye-l-box", type=str, default=None)
    parser.add_argument("--eye-r-box", type=str, default=None)
    parser.add_argument("--mouth-box", type=str, default=None)
    parser.add_argument("--region-pad", type=float, default=0.25)
    parser.add_argument("--resolution", type=int, default=None, help="default: the model resolution")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--cell", type=int, default=128, help="contact sheet cell size (px)")
    parser.add_argument("--gain", type=float, default=8.0, help="|delta| display gain")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = args.out or (Path(args.checkpoint).parent / "response")
    result = run_response(
        args.checkpoint,
        out_dir,
        sweep=args.sweep,
        face_box=args.face_box,
        extra_boxes={"eye_l": args.eye_l_box, "eye_r": args.eye_r_box, "mouth": args.mouth_box},
        resolution=args.resolution,
        device=args.device,
        region_pad=args.region_pad,
        cell=args.cell,
        gain=args.gain,
    )
    print(response_markdown(result))
    print(f"wrote {out_dir / 'response.json'}, {out_dir / 'response.md'}, {result['contact_sheet']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
