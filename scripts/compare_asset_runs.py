"""Compare two (or more) W5 asset/full runs on the same held-out frames.

    .venv/Scripts/python.exe scripts/compare_asset_runs.py \
        runs/b5_asset_mingyue_full runs/b5_asset_mingyue_w2_full
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

KEYS = (
    "psnr", "ssim", "face_psnr", "face_ssim", "head_psnr",
    "mask_iou", "eye_mae", "mouth_mae",
)


def load(run: Path) -> dict:
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    metrics = dict(summary.get("best", {}).get("metrics", {}))
    flicker = metrics.get("flicker", {}).get("clips", [])
    if flicker:
        metrics["flicker_ratio"] = sum(c["flicker_ratio"] for c in flicker) / len(flicker)
        metrics["second_ratio"] = sum(c.get("second_ratio", 0.0) for c in flicker) / len(flicker)
    metrics["step"] = summary.get("best", {}).get("step")
    metrics["elapsed_s"] = summary.get("elapsed_s")
    metrics["mode"] = summary.get("mode")
    metrics["data_root"] = summary.get("data_root")
    return metrics


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    rows = {Path(r).name: load(Path(r)) for r in args.runs}
    keys = list(KEYS) + ["flicker_ratio", "second_ratio"]
    lines = ["| metric | " + " | ".join(rows) + " |", "|---|" + "---:|" * len(rows)]
    for key in keys:
        if not any(key in row for row in rows.values()):
            continue
        lines.append("| " + key + " | " + " | ".join(
            f"{row[key]:.4f}" if isinstance(row.get(key), (int, float)) else "—"
            for row in rows.values()
        ) + " |")
    lines += ["", "| run | step | mode | elapsed_s |", "|---|---:|---|---:|"]
    for name, row in rows.items():
        lines.append(f"| {name} | {row.get('step')} | {row.get('mode')} | {row.get('elapsed_s'):.0f} |")
    text = "\n".join(lines)
    print(text)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
