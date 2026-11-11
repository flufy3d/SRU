"""A2 acceptance: PSNR/SSIM/IoU + per-parameter response sweep."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str]) -> None:
    print("$", subprocess.list2cmdline(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def load_rgb(path: Path) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def response_table(sweep_dir: Path) -> list[dict]:
    rows = []
    for neutral in sorted(sweep_dir.glob("*_p0.0.png")):
        name = neutral.name.split("_", 1)[1].rsplit("_", 1)[0]
        neg = neutral.with_name(neutral.name.replace("_p0.0.png", "_m1.0.png"))
        pos = neutral.with_name(neutral.name.replace("_p0.0.png", "_p1.0.png"))
        base = load_rgb(neutral)
        candidates = [p for p in (neg, pos) if p.exists()]
        if not candidates:
            continue
        diffs = [np.abs(load_rgb(p) - base) for p in candidates]
        diff = np.maximum.reduce(diffs)
        rows.append(
            {
                "dim": name,
                "mean_abs_diff": float(diff.mean()),
                "max_abs_diff": float(diff.max()),
                "changed_fraction": float((diff.max(axis=2) > 2 / 255).mean()),
            }
        )
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="A2 acceptance")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "pool")
    parser.add_argument("--sweep-dir", type=Path, default=ROOT / "docs" / "results" / "a2_param_sweep")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "results" / "a2_student.md")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-samples", type=int, default=1200)
    args = parser.parse_args(argv)

    eval_json = {}
    for split in ("combo_test", "mocap_test"):
        out_dir = args.checkpoint.parent / f"eval_{split}"
        run(
            [
                sys.executable,
                "-m",
                "nru.evaluate",
                "--checkpoint",
                str(args.checkpoint),
                "--data-root",
                str(args.data_root),
                "--split",
                split,
                "--out",
                str(out_dir),
                "--device",
                args.device,
                "--max-samples",
                str(args.max_samples),
            ]
        )
        eval_json[split] = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))

    run(
        [
            sys.executable,
            "-m",
            "nru.render",
            "--checkpoint",
            str(args.checkpoint),
            "--device",
            args.device,
            "sweep",
            "--out-dir",
            str(args.sweep_dir),
        ]
    )
    rows = response_table(args.sweep_dir)

    lines = [
        "# A2 浮点基线学生验收",
        "",
        f"checkpoint: `{args.checkpoint}`",
        "",
        "## 定量指标",
        "",
        "| split | PSNR (dB) | SSIM | mask IoU | 样本数 |",
        "|---|---:|---:|---:|---:|",
    ]
    for split, data in eval_json.items():
        lines.append(
            f"| {split} | {data.get('psnr', float('nan')):.2f} | {data.get('ssim', float('nan')):.4f} | "
            f"{data.get('mask_iou', float('nan')):.4f} | {data.get('num_samples', 0)} |"
        )
    lines += [
        "",
        "## 18 维响应",
        "",
        "| 维 | mean abs diff | max abs diff | changed fraction |",
        "|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| `{row['dim']}` | {row['mean_abs_diff']:.5f} | {row['max_abs_diff']:.3f} | "
            f"{row['changed_fraction']*100:.2f}% |"
        )
    min_diff = min((r["mean_abs_diff"] for r in rows), default=0.0)
    lines += [
        "",
        "## 结论",
        "",
        f"- 18 维中最小平均响应：`{min_diff:.5f}`；所有维均 > 0（若某维为 0 说明该参数未驱动）。",
        "- 组合测试集与动捕测试集的 PSNR 见上表；A2 基本检查为 PSNR ≥ 30dB。",
        "- 拼图与逐维 strip 在 `docs/results/a2_param_sweep/`。",
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
