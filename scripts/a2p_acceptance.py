"""A2+ acceptance for the sharp true-512 student.

One command::

    python scripts/a2p_acceptance.py --checkpoint runs/a2p_512_base/best.pth \
        --data-root data/pool512 --sweep data/sweep512

It evaluates the checkpoint on ``combo_test`` and ``mocap_test`` (full-image and
face-region metrics), runs the per-dimension response tool, checks

* full-image PSNR      >= 32 dB   (each split)
* face-crop PSNR       >= 30 dB   (each split)
* mask IoU             >= 0.99    (each split)
* face-crop response MAE >= 0.001 for every one of the 18 dims (weakest sign)

(optional, off by default: ``--min-dim-ratio`` / ``--min-dim-corr`` also check
the per-dim response against the ground-truth sweep; a response can be large
enough yet in the wrong place, which only those two catch)

and writes ``docs/results/a2p_student512.md`` (``--out``) plus a JSON next to
it.  Every item is compared on the raw float; a value that could not be
measured counts as FAIL.  Exit code 0 = all PASS, 1 = at least one FAIL.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from nru.data import ClipDataset  # noqa: E402
from nru.evaluate import evaluate_model, load_checkpoint_model  # noqa: E402
from nru.motion import DIM_NAMES  # noqa: E402
from nru.regions import REGION_INDEX  # noqa: E402
from nru.response import run_response  # noqa: E402

THRESHOLDS = {"psnr": 32.0, "face_psnr": 30.0, "mask_iou": 0.99, "dim_face_mae": 0.001}


def _show(value: float | None, threshold: float, digits: int) -> str:
    """Format ``value`` without ever making a fail look like the threshold."""
    if value is None:
        return "n/a"
    value = float(value)
    while digits < 15:
        text = f"{value:.{digits}f}"
        if float(text) == value or (float(text) >= threshold) == (value >= threshold):
            return text
        digits += 1
    return repr(value)


def _check(name: str, value: float | None, threshold: float, digits: int, group: str, note: str = "") -> dict[str, Any]:
    measured = value is not None and np.isfinite(float(value))
    passed = bool(measured and float(value) >= float(threshold))
    if not measured and not note:
        note = "not measured -> FAIL"
    return {
        "group": group,
        "name": name,
        "value": None if not measured else float(value),
        "value_text": _show(value if measured else None, threshold, digits),
        "threshold": float(threshold),
        "status": "PASS" if passed else "FAIL",
        "note": note,
    }


def _median_face_box(dataset: ClipDataset) -> np.ndarray | None:
    boxes = [
        clip.regions[:, REGION_INDEX["face"]]
        for clip in dataset.clips
        if getattr(clip, "regions", None) is not None
    ]
    if not boxes:
        return None
    stacked = np.concatenate(boxes, axis=0)
    stacked = stacked[(stacked[:, 2] > stacked[:, 0]) & (stacked[:, 3] > stacked[:, 1])]
    if len(stacked) == 0:
        return None
    return np.median(stacked, axis=0).astype(np.float32)


def _f(value, digits: int = 4) -> str:
    return "n/a" if value is None else f"{float(value):.{digits}f}"


def build_report(payload: dict[str, Any]) -> str:
    checks = payload["checks"]
    overall = payload["overall"]
    failed = [c for c in checks if c["status"] != "PASS"]
    lines = [
        "# A2+ 512 学生验收（人脸加权 / 逐维响应）",
        "",
        f"**总体结论：{overall}**（{len(checks) - len(failed)}/{len(checks)} 项通过"
        + ("" if not failed else f"，{len(failed)} 项 FAIL") + "）",
        "",
        f"- checkpoint: `{payload['checkpoint']}`",
        f"- 数据: `{payload['data_root']}`，分辨率 {payload['resolution'][0]}x{payload['resolution'][1]}",
        f"- 模型: {payload['parameters'] / 1e6:.3f}M 参数，{payload['macs_per_pixel']} MACs/pixel",
        f"- 模型配置: `{json.dumps(payload['model'], ensure_ascii=False)}`",
        f"- 生成时间: {payload['generated']}",
        "",
        "判定全部基于未取整的原始浮点数；无法测量的项计为 FAIL。",
        "",
        "## 1. 验收项",
        "",
        "| 分组 | 项目 | 实测 | 阈值 | 结论 | 备注 |",
        "|---|---|---:|---:|:---:|---|",
    ]
    for c in checks:
        status = "PASS" if c["status"] == "PASS" else "**FAIL**"
        lines.append(
            f"| {c['group']} | {c['name']} | {c['value_text']} | >= {c['threshold']:g} | {status} | {c['note']} |"
        )
    lines += [
        "",
        "## 2. 定量指标",
        "",
        "| split | 帧数 | PSNR | PSNR p10 | SSIM | mask IoU | face PSNR | face PSNR p10 | face SSIM | head PSNR | eye MAE | mouth MAE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split, data in payload["splits"].items():
        if data is None:
            lines.append(f"| {split} | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |")
            continue
        lines.append(
            f"| {split} | {data.get('num_samples', 0)} | {_f(data.get('psnr'), 3)} | {_f(data.get('psnr_p10'), 3)} |"
            f" {_f(data.get('ssim'))} | {_f(data.get('mask_iou'), 5)} | {_f(data.get('face_psnr'), 3)} |"
            f" {_f(data.get('face_psnr_p10'), 3)} | {_f(data.get('face_ssim'))} | {_f(data.get('head_psnr'), 3)} |"
            f" {_f(data.get('eye_mae'), 5)} | {_f(data.get('mouth_mae'), 5)} |"
        )
    lines += [
        "",
        "PSNR/MAE 为逐帧平均（0..1 量程）；face/head = `regions.npz` 中逐帧框内像素；"
        "face SSIM 在重采样到 128x128 的人脸裁剪上计算；p10 = 逐帧第 10 百分位。",
        "",
    ]
    response = payload.get("response")
    lines += ["## 3. 18 维响应", ""]
    if response is None:
        lines += [f"未能运行响应工具：{payload.get('response_error')}", ""]
    else:
        gt = bool(response.get("has_ground_truth"))
        lines += [
            f"- 中性人脸框 (x0,y0,x1,y1): {', '.join(f'{v:.4f}' for v in response['face_box'])}"
            f"（来源：{response.get('face_box_source')}）",
            f"- 真值 sweep: `{response.get('sweep')}`" if gt else "- 真值 sweep: 无（仅模型自身响应）",
        ]
        if gt:
            lines.append(
                f"- sweep 帧对真值：平均 PSNR {_f(response.get('sweep_psnr_mean'), 3)} dB，"
                f"平均 face PSNR {_f(response.get('sweep_face_psnr_mean'), 3)} dB，"
                f"最低 face PSNR {_f(response.get('sweep_face_psnr_min'), 3)} dB"
            )
        lines += [
            "",
            "face MAE = 中性人脸框内 mean |帧 − 中性帧|，速度 0；有符号维取 ±1 中较弱的一侧。"
            "「模型/真值」「Δ相关」（模型与真值变化图在人脸框内的相关系数，1 = 变化位置/方向正确）"
            "仅供参考，不参与判定。",
            "",
            "| # | 维 | face MAE | +1 | −1 | 区域 | 区域 MAE |"
            + (" 真值 face MAE | 模型/真值 | Δ相关 | face PSNR |" if gt else "")
            + " 结论 |",
            "|---:|---|---:|---:|---:|---|---:|" + ("---:|---:|---:|---:|" if gt else "") + ":---:|",
        ]
        threshold = payload["thresholds"]["dim_face_mae"]
        for dim in response["per_dim"]:
            value = dim.get("face_mae")
            ok = value is not None and float(value) >= threshold
            row = (
                f"| {dim['dim_index']} | `{dim['dim']}` | {_show(value, threshold, 5)} |"
                f" {_f(dim.get('face_mae_pos'), 5)} | {_f(dim.get('face_mae_neg'), 5)} |"
                f" {dim.get('region') or '-'} | {_f(dim.get('region_mae'), 5)} |"
            )
            if gt:
                row += (
                    f" {_f(dim.get('gt_face_mae'), 5)} | {_f(dim.get('face_ratio'), 3)} |"
                    f" {_f(dim.get('delta_corr'), 3)} | {_f(dim.get('face_psnr'), 2)} |"
                )
            row += " PASS |" if ok else " **FAIL** |"
            lines.append(row)
        lines += ["", f"逐维拼图：`{response.get('contact_sheet')}`", ""]
    lines += ["## 4. 产物", ""]
    for key, value in payload["artifacts"].items():
        lines.append(f"- {key}: `{value}`")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="A2+ acceptance (512 student, face metrics, response)")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "pool512")
    parser.add_argument("--splits", nargs="+", default=["combo_test", "mocap_test"])
    parser.add_argument("--sweep", type=Path, default=None, help="GT sweep dir (default: data/sweep512 if present)")
    parser.add_argument("--no-sweep", action="store_true", help="ignore the ground-truth sweep")
    parser.add_argument("--face-box", type=str, default=None, help="neutral face box if there is no sweep")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "results" / "a2p_student512.md")
    parser.add_argument("--json", type=Path, default=None, help="default: --out with .json suffix")
    parser.add_argument("--work-dir", type=Path, default=None, help="default: <checkpoint_dir>/a2p_acceptance")
    parser.add_argument("--resolution", type=int, default=None, help="default: the model resolution")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=None, help="evenly subsample each split (default: all)")
    parser.add_argument("--ssim-samples", type=int, default=512)
    parser.add_argument("--num-grids", type=int, default=8)
    parser.add_argument("--min-psnr", type=float, default=THRESHOLDS["psnr"])
    parser.add_argument("--min-face-psnr", type=float, default=THRESHOLDS["face_psnr"])
    parser.add_argument("--min-mask-iou", type=float, default=THRESHOLDS["mask_iou"])
    parser.add_argument("--min-dim-face-mae", type=float, default=THRESHOLDS["dim_face_mae"])
    parser.add_argument(
        "--min-dim-ratio", type=float, default=None,
        help="optional extra check (needs a GT sweep): per-dim face MAE model/GT ratio >= this",
    )
    parser.add_argument(
        "--min-dim-corr", type=float, default=None,
        help="optional extra check (needs a GT sweep): per-dim correlation of the model's and"
        " the GT's change maps in the face box >= this",
    )
    args = parser.parse_args(argv)

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    thresholds = {
        "psnr": args.min_psnr,
        "face_psnr": args.min_face_psnr,
        "mask_iou": args.min_mask_iou,
        "dim_face_mae": args.min_dim_face_mae,
    }

    model, _config, _ = load_checkpoint_model(args.checkpoint, device=device)
    resolution = (
        (int(args.resolution), int(args.resolution))
        if args.resolution
        else (int(model.resolution[0]), int(model.resolution[1]))
    )
    work_dir = args.work_dir or (Path(args.checkpoint).parent / "a2p_acceptance")
    work_dir.mkdir(parents=True, exist_ok=True)

    checks: list[dict[str, Any]] = []
    splits: dict[str, Any] = {}
    fallback_face_box: np.ndarray | None = None
    for split in args.splits:
        dataset = ClipDataset(args.data_root, split=split, resolution=resolution, load_mask=True)
        if len(dataset) == 0:
            print(f"[a2p] split {split!r}: no clips under {args.data_root}")
            splits[split] = None
            note = f"no clips under {args.data_root} -> FAIL"
            checks.append(_check("full PSNR (dB)", None, thresholds["psnr"], 3, split, note))
            checks.append(_check("face-crop PSNR (dB)", None, thresholds["face_psnr"], 3, split, note))
            checks.append(_check("mask IoU", None, thresholds["mask_iou"], 5, split, note))
            continue
        if fallback_face_box is None:
            fallback_face_box = _median_face_box(dataset)
        result = evaluate_model(
            model,
            dataset,
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_samples=args.max_samples,
            ssim_max_samples=args.ssim_samples,
            num_grids=args.num_grids,
            grid_dir=work_dir / f"eval_{split}",
            split_name=split,
            progress=True,
        )
        (work_dir / f"eval_{split}" / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        splits[split] = result
        print(
            f"[a2p] {split}: PSNR {result['psnr']:.3f} | face PSNR {result.get('face_psnr')}"
            f" | IoU {result.get('mask_iou')} | {result['num_samples']} frames"
        )
        checks.append(_check("full PSNR (dB)", result.get("psnr"), thresholds["psnr"], 3, split))
        checks.append(
            _check(
                "face-crop PSNR (dB)",
                result.get("face_psnr"),
                thresholds["face_psnr"],
                3,
                split,
                "" if result.get("face_psnr") is not None else "split has no regions.npz -> FAIL",
            )
        )
        checks.append(
            _check(
                "mask IoU",
                result.get("mask_iou"),
                thresholds["mask_iou"],
                5,
                split,
                "" if result.get("mask_iou") is not None else "split has no masks -> FAIL",
            )
        )

    sweep = args.sweep
    if sweep is None and not args.no_sweep and (ROOT / "data" / "sweep512" / "motion.npy").exists():
        sweep = ROOT / "data" / "sweep512"
    if args.no_sweep:
        sweep = None
    face_box = args.face_box
    face_note = ""
    if face_box is None and sweep is None and fallback_face_box is not None:
        face_box = [float(v) for v in fallback_face_box]
        face_note = "face box = median face box of the first evaluated split (no sweep / --face-box)"

    response = None
    response_error = None
    try:
        response = run_response(
            args.checkpoint,
            work_dir / "response",
            sweep=sweep,
            face_box=face_box,
            resolution=args.resolution,
            device=device_name,
            model=model,
        )
        if face_note:
            response["face_box_source"] = face_note
    except (SystemExit, Exception) as exc:  # noqa: BLE001 - reported as FAIL below
        response_error = f"{type(exc).__name__}: {exc}"
        print(f"[a2p] response tool failed: {response_error}")

    by_dim = {d["dim"]: d for d in (response or {}).get("per_dim", [])}
    for index, name in enumerate(DIM_NAMES):
        dim = by_dim.get(name)
        value = None if dim is None else dim.get("face_mae")
        note = ""
        if value is None:
            note = (response_error or "dim missing from the sweep") + " -> FAIL"
        checks.append(
            _check(f"dim {index:02d} `{name}` face MAE", value, thresholds["dim_face_mae"], 5, "response", note)
        )

    for key, threshold, label in (
        ("face_ratio", args.min_dim_ratio, "model/GT face MAE"),
        ("delta_corr", args.min_dim_corr, "delta corr vs GT"),
    ):
        if threshold is None:
            continue
        thresholds[f"dim_{key}"] = threshold
        for index, name in enumerate(DIM_NAMES):
            value = (by_dim.get(name) or {}).get(key)
            note = "" if value is not None else "needs a ground-truth sweep -> FAIL"
            checks.append(_check(f"dim {index:02d} `{name}` {label}", value, threshold, 3, "response", note))

    overall = "PASS" if all(c["status"] == "PASS" for c in checks) else "FAIL"
    json_path = args.json or args.out.with_suffix(".json")
    payload: dict[str, Any] = {
        "overall": overall,
        "checkpoint": str(args.checkpoint),
        "data_root": str(args.data_root),
        "resolution": list(resolution),
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": model.to_config(),
        "parameters": model.count_parameters(),
        "macs_per_pixel": model.macs_per_pixel(),
        "thresholds": thresholds,
        "checks": checks,
        "splits": splits,
        "response": response,
        "response_error": response_error,
        "artifacts": {
            "report": str(args.out),
            "json": str(json_path),
            "work_dir": str(work_dir),
            "response_sheet": None if response is None else response.get("contact_sheet"),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    args.out.write_text(build_report(payload), encoding="utf-8")

    print("-" * 78)
    for c in checks:
        print(f"{c['status']:4s} | {c['group']:10s} | {c['name']:36s} | {c['value_text']:>10s} (>= {c['threshold']:g}) {c['note']}")
    print("-" * 78)
    print(f"A2+ acceptance: {overall} | wrote {args.out} and {json_path}")
    return 0 if overall == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
