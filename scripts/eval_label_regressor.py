"""Evaluate a trained W2 regressor on grey held-out clips and H3 pilots.

    # grey held-out + failure sheets + occlusion probe
    .venv/Scripts/python.exe scripts/eval_label_regressor.py \
        --ckpt runs/label_regressor/best.pth --split val \
        --contact-sheets --occlusion

    # H3 pilots (face boxes must be detected first, in the MediaPipe env)
    tmp/labels_env/Scripts/python.exe -m nru.labels.regressor.h3_boxes \
        --video data/teacher/b2free/pilot/pilot_02_turn/pilot_02_turn_0.mp4 \
        --out runs/label_regressor/h3/pilot_02_turn_boxes.npz
    .venv/Scripts/python.exe scripts/eval_label_regressor.py \
        --ckpt runs/label_regressor/best.pth --h3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from nru.labels.regressor.dataset import FaceCropDataset  # noqa: E402
from nru.labels.regressor.eval import (  # noqa: E402
    bucket_report,
    compare_with_mp,
    evaluate_split,
    failure_contact_sheets,
    load_checkpoint,
    occlusion_report,
    plot_history,
    summarize_metrics,
    write_json,
)
from nru.labels.regressor.h3 import evaluate_h3  # noqa: E402
from nru.labels.regressor.train import load_config, resolve_device  # noqa: E402

H3_SPECS = [
    {
        "name": "pilot_02_turn",
        "video": ROOT / "data/teacher/b2free/pilot/pilot_02_turn/pilot_02_turn_0.mp4",
        "labels": ROOT / "tmp/verify/labels18/pilot_02_turn_0_labels.npz",
    },
    {
        "name": "pilot_03_face_chain",
        "video": ROOT / "data/teacher/b2free/pilot/pilot_03_face_chain/pilot_03_face_chain_0.mp4",
        "labels": ROOT / "tmp/verify/labels18/pilot_03_face_chain_0_labels.npz",
    },
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate the W2 18D label regressor")
    parser.add_argument("--ckpt", type=Path, default=ROOT / "runs/label_regressor/best.pth")
    parser.add_argument("--split", choices=("val", "train"), default="val")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs/label_regressor/eval")
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-frames", type=int, help="cap evaluated grey frames")
    parser.add_argument("--contact-sheets", action="store_true")
    parser.add_argument("--occlusion", action="store_true")
    parser.add_argument(
        "--mp-baseline",
        type=Path,
        help="W1 MediaPipe npz for the same split (nru.labels.regressor.mp_baseline)",
    )
    parser.add_argument("--plot", action="store_true", help="write training_curves.png from history.json")
    parser.add_argument(
        "--legacy-masked-head",
        action="store_true",
        help="evaluate a v1 checkpoint trained with masked true head labels",
    )
    parser.add_argument("--grey", action="store_true", help="also run the grey split when --h3 is set")
    parser.add_argument("--h3", action="store_true", help="evaluate the H3 pilot videos")
    parser.add_argument("--h3-dir", type=Path, default=ROOT / "runs/label_regressor/h3")
    parser.add_argument("--h3-boxes-dir", type=Path, default=ROOT / "runs/label_regressor/h3")
    parser.add_argument("--h3-pad", type=float, default=0.30)
    return parser


def _print_table(metrics: dict, groups: dict) -> None:
    print("\n| dim | RMS | MAE | r |")
    print("|---|---:|---:|---:|")
    for name in (
        "head_yaw",
        "head_pitch",
        "head_roll",
        "eye_blink_l",
        "eye_blink_r",
        "eye_gaze_x",
        "eye_gaze_y",
        "brow_raise",
        "brow_furrow",
        "mouth_open",
        "mouth_smile",
        "mouth_frown",
        "mouth_o",
        "mouth_u",
        "mouth_close",
    ):
        item = metrics[name]
        print(
            f"| `{name}` | {item['rms']:.4f} | {item['mae']:.4f} | {item['corr']:+.3f} |"
        )
    print("\ngroups:", json.dumps(groups, indent=2))


def evaluate_grey(args: argparse.Namespace, model, config: dict, device: torch.device) -> dict:
    data = config["data"]
    root = ROOT / data["root"]
    split_path = ROOT / data["split_file"]
    split = json.loads(split_path.read_text(encoding="utf-8"))
    clip_ids = split[args.split]
    dataset = FaceCropDataset(
        root,
        data["split"],
        ROOT / data["cache_dir"],
        clip_ids=clip_ids,
        size=int(data.get("cache_size", 256)),
        pad=float(data.get("crop_pad", 0.30)),
        train=False,
        augment=False,
        head_cam_threshold=float(data.get("head_cam_threshold", 0.15)),
        apparent_head=bool(data.get("apparent_head", True)) and not args.legacy_masked_head,
        seed=int(config.get("seed", 0)),
    )
    payload = evaluate_split(
        model,
        dataset,
        device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        amp=str(config.get("train", {}).get("amp", "bf16")),
        max_frames=args.max_frames,
    )
    summary = summarize_metrics(payload)
    summary["split"] = args.split
    summary["clips"] = len(clip_ids)
    summary["clip_ids"] = clip_ids
    summary["buckets"] = bucket_report(payload)
    summary["label_stats"] = dataset.label_stats()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / f"eval_grey_{args.split}.json", summary)
    np.savez_compressed(
        out_dir / f"eval_grey_{args.split}_curves.npz",
        pred=payload["pred"].astype(np.float32),
        pred_apparent=payload["pred_apparent"].astype(np.float32),
        target=payload["target"].astype(np.float32),
        target_apparent=payload["target_apparent"].astype(np.float32),
        mask=payload["mask"].astype(np.float32),
        head_mask_still=payload["head_mask_still"].astype(np.float32),
        indices=payload["indices"].astype(np.int64),
    )

    if args.mp_baseline is not None:
        comparison = compare_with_mp(
            args.mp_baseline,
            out_dir / f"eval_grey_{args.split}_curves.npz",
            root / data["split"],
            clip_ids=clip_ids,
        )
        summary["mp_comparison"] = comparison
        write_json(out_dir / f"eval_grey_{args.split}_mp.json", comparison)
        print("\n[h2h] MediaPipe vs regressor (same detected frames)")
        print("| dim | MP RMS | reg RMS | MP r | reg r |")
        print("|---|---:|---:|---:|---:|")
        for name, values in comparison["per_dim"].items():
            print(
                f"| `{name}` | {values['mp_rms']:.4f} | {values['reg_rms']:.4f} | "
                f"{values['mp_corr']:+.3f} | {values['reg_corr']:+.3f} |"
            )
        print("groups:", json.dumps(
            {"mp": comparison["mediapipe"]["groups"], "reg": comparison["regressor"]["groups"]},
            indent=2,
        ))

    if args.contact_sheets:
        written = failure_contact_sheets(
            dataset,
            payload,
            out_dir / "contact_sheets",
        )
        summary["contact_sheets"] = written
        write_json(out_dir / f"eval_grey_{args.split}.json", summary)

    if args.occlusion:
        summary["occlusion"] = occlusion_report(
            model,
            dataset,
            device,
            frames=512,
            amp=str(config.get("train", {}).get("amp", "bf16")),
        )
        write_json(out_dir / f"eval_grey_{args.split}.json", summary)

    _print_table(summary["dims"], summary["groups"])
    print("\napparent (raw output vs image-space labels):", json.dumps(summary["groups_apparent"], indent=2))
    print("camera-still (raw output vs true labels):", json.dumps(summary["groups_still"], indent=2))
    return summary


def evaluate_h3_pilots(args: argparse.Namespace, model, config: dict, device: torch.device) -> dict:
    out_dir = args.out_dir / "h3"
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for spec in H3_SPECS:
        name = spec["name"]
        boxes = args.h3_boxes_dir / f"{name}_boxes.npz"
        if not boxes.exists():
            print(
                f"[h3] missing {boxes}; run the h3_boxes helper in tmp/labels_env first "
                f"(see the module docstring).",
                file=sys.stderr,
            )
            continue
        if not spec["video"].exists():
            print(f"[h3] missing video {spec['video']}", file=sys.stderr)
            continue
        summary = evaluate_h3(
            model,
            spec["video"],
            boxes,
            spec["labels"],
            out_dir,
            name=name,
            device=device,
            pad=args.h3_pad,
            amp=str(config.get("train", {}).get("amp", "bf16")),
        )
        summaries[name] = summary
        comparison = summary.get("comparison")
        if comparison:
            print(f"\n[h3] {name}: joint frames={comparison['num_joint_frames']}")
            for dim, values in comparison["dims"].items():
                if dim in (
                    "head_yaw",
                    "head_pitch",
                    "head_roll",
                    "eye_blink_l",
                    "eye_blink_r",
                    "eye_gaze_x",
                    "eye_gaze_y",
                    "brow_raise",
                    "mouth_open",
                    "mouth_smile",
                    "mouth_o",
                    "mouth_u",
                ) and values.get("count", 0) >= 3:
                    print(
                        f"  {dim:14s} r={values['corr']:+.3f} "
                        f"mae={values['mae']:.4f} calib_mae={values.get('calib_mae', float('nan')):.4f} "
                        f"slope={values.get('slope', float('nan')):+.2f} "
                        f"pred_std={values['pred_std']:.3f} mp_std={values['w1_std']:.3f}"
                    )
    write_json(out_dir / "h3_summary.json", summaries)
    return summaries


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    device = resolve_device(args.device or "auto")
    model, config, payload = load_checkpoint(args.ckpt, device=device)
    print(f"[eval] ckpt={args.ckpt} epoch={payload.get('epoch')} device={device}")

    if args.plot:
        history = Path(args.ckpt).parent / "history.json"
        if history.exists():
            print(f"[plot] {plot_history(history, Path(args.ckpt).parent / 'training_curves.png')}")
        else:
            print(f"[plot] missing {history}", file=sys.stderr)

    if not args.h3 or args.grey:
        evaluate_grey(args, model, config, device)
    if args.h3:
        evaluate_h3_pilots(args, model, config, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
