"""A4 label/conditioning noise experiment.

Measures how PSNR degrades when the student's Motion State is noisy, delayed
or jittery (conditioning noise), and when the teacher labels themselves carry
pixel noise or a time offset (label noise).  The output is the tolerance table
used by B2/B3.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .metrics import psnr
from .motion import NUM_DIMS, clamp_motion
from .runtime import NeuralRenderer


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
    return {"motion": motion, "target": target, "clip_id": clip_dir.name}


def lowpass_noise(rng: np.random.Generator, shape: tuple[int, int], sigma: float, kernel: int = 9) -> np.ndarray:
    raw = rng.normal(0.0, 1.0, shape).astype(np.float32)
    if kernel > 1:
        k = np.ones(kernel, dtype=np.float32) / kernel
        for d in range(shape[1]):
            raw[:, d] = np.convolve(raw[:, d], k, mode="same")
    std = raw.std() or 1.0
    return raw / std * sigma


def evaluate_condition(renderer: NeuralRenderer, clip: dict, motion: np.ndarray, target: np.ndarray) -> float:
    frames = []
    for m in motion:
        frames.append(renderer.render(m)["image"].transpose(2, 0, 1))
    pred = np.stack(frames)
    return float(np.mean(psnr(pred, target)))


def run(args) -> dict:
    renderer = NeuralRenderer(args.checkpoint, device=args.device, resolution=args.resolution)
    clip_dirs = sorted(p.parent for p in Path(args.root).rglob("params.npz"))
    if args.max_clips:
        clip_dirs = clip_dirs[: args.max_clips]
    if not clip_dirs:
        raise SystemExit(f"no clips under {args.root}")
    clips = [load_clip(d, args.resolution) for d in clip_dirs]
    rng = np.random.default_rng(args.seed)
    conditions: dict[str, list[dict]] = {
        "param_gauss": [],
        "param_delay": [],
        "param_jitter": [],
        "label_gauss": [],
        "label_delay": [],
    }
    clean_psnrs = []
    for clip in clips:
        motion, target = clip["motion"], clip["target"]
        T = min(len(motion), len(target))
        motion, target = motion[:T], target[:T]
        clean = evaluate_condition(renderer, clip, motion, target)
        clean_psnrs.append(clean)

        for sigma in (0.01, 0.02, 0.05, 0.1, 0.2):
            noisy = clamp_motion(motion + rng.normal(0.0, sigma, motion.shape).astype(np.float32))
            conditions["param_gauss"].append({"sigma": sigma, "psnr": evaluate_condition(renderer, clip, noisy, target)})

        for k in (1, 2, 4, 8):
            delayed = np.concatenate([np.repeat(motion[:1], k, axis=0), motion[:-k]], axis=0)
            conditions["param_delay"].append({"frames": k, "psnr": evaluate_condition(renderer, clip, delayed, target)})

        for sigma in (0.01, 0.02, 0.05, 0.1):
            jitter = lowpass_noise(rng, motion.shape, sigma)
            conditions["param_jitter"].append({"sigma": sigma, "psnr": evaluate_condition(renderer, clip, clamp_motion(motion + jitter), target)})

        for sigma in (1 / 255, 2 / 255, 4 / 255, 8 / 255):
            noisy_target = np.clip(target + rng.normal(0.0, sigma, target.shape), 0, 1)
            conditions["label_gauss"].append(
                {
                    "sigma": sigma,
                    "psnr": evaluate_condition(renderer, clip, motion, noisy_target),
                    "target_ceiling": float(np.mean(psnr(noisy_target, target))),
                }
            )

        for k in (1, 2, 4, 8):
            shifted = np.concatenate([np.repeat(target[:1], k, axis=0), target[:-k]], axis=0)
            conditions["label_delay"].append({"frames": k, "psnr": evaluate_condition(renderer, clip, motion, shifted)})

    clean = float(np.mean(clean_psnrs))
    summary: dict[str, list[dict]] = {}
    for name, rows in conditions.items():
        keys = [k for k in rows[0] if k not in ("psnr", "target_ceiling")]
        grouped = []
        for value in sorted({row[keys[0]] for row in rows}):
            subset = [r for r in rows if r[keys[0]] == value]
            entry = {keys[0]: value, "psnr": float(np.mean([r["psnr"] for r in subset])), "drop": clean - float(np.mean([r["psnr"] for r in subset]))}
            if "target_ceiling" in subset[0]:
                entry["target_ceiling"] = float(np.mean([r["target_ceiling"] for r in subset]))
            grouped.append(entry)
        summary[name] = grouped

    result = {
        "checkpoint": str(args.checkpoint),
        "root": str(args.root),
        "num_clips": len(clips),
        "resolution": args.resolution,
        "clean_psnr": clean,
        "conditions": summary,
    }
    return result


def write_markdown(result: dict, path: Path) -> None:
    lines = [
        "# A4 标签噪声实验",
        "",
        f"checkpoint: `{result['checkpoint']}`  ",
        f"测试集: `{result['root']}`（{result['num_clips']} 段，{result['resolution']}×{result['resolution']}）  ",
        f"干净条件 PSNR: **{result['clean_psnr']:.2f} dB**",
        "",
        "## 条件噪声（Motion State 被扰动，教师画面不变）",
        "",
        "| 条件 | 幅度 | PSNR (dB) | 下降 (dB) |",
        "|---|---:|---:|---:|",
    ]
    labels = {
        "param_gauss": "高斯噪声 σ",
        "param_delay": "延迟（帧）",
        "param_jitter": "平滑抖动 σ",
    }
    for name, label in labels.items():
        for row in result["conditions"][name]:
            key = list(row)[0]
            lines.append(f"| {label} | {row[key]:g} | {row['psnr']:.2f} | {row['drop']:.2f} |")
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="A4 label noise experiment")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("data/pool/combo_test"))
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-clips", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, default=Path("docs/results/a4_noise.md"))
    parser.add_argument("--json-out", type=Path, default=Path("docs/results/a4_noise.json"))
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    result = run(args)
    write_markdown(result, args.out)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("num_clips", "clean_psnr")}, indent=2))
    print(f"wrote {args.out} and {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
