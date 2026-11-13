"""Fit H3 per-clip camera + 7D proxy labels for the Base Family.

Run in an environment with MediaPipe (the main ``.venv`` is intentionally
kept MediaPipe-free)::

    PYTHONPATH=. TMP_LABELS_PY scripts/fit_base_adapter.py \
        --clips pilot_04_turn_pitch pilot_05_heldout pilot_06_expr pilot_07_neutral \
        --out data/base_family/h3

    # Vita candidate: separate root, Vita canonical camera points
    PYTHONPATH=. TMP_LABELS_PY scripts/fit_base_adapter.py \
        --head head_anime_vita --out data/base_family/h3_vita

The saved ``labels.npz``/``camera.json``/``meta.json`` files are the deliverable;
training and tests only read them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nru.base.h3_proxy import DEFAULT_MODEL, head_points, process_clip  # noqa: E402

PILOT_ROOT = ROOT / "data" / "teacher" / "b2free" / "pilot"
ALL_CLIPS = ("pilot_04_turn_pitch", "pilot_05_heldout", "pilot_06_expr",
             "pilot_07_neutral", "pilot_08_heldout_turn")


def _video(clip: str) -> Path:
    return PILOT_ROOT / clip / f"{clip}_0.mp4"


def run_clips(clips, out_root: Path, model: Path, max_frames: int | None = None,
              model_points=None, head_id: str = "head_anime") -> dict:
    summary_path = out_root / "summary.json"
    summary = (json.loads(summary_path.read_text(encoding="utf-8"))
               if summary_path.exists() else {"version": "h3-proxy-v1", "clips": {}})
    summary.setdefault("clips", {})
    for clip in clips:
        video = _video(clip)
        if not video.exists():
            print(f"SKIP missing {video}")
            continue
        print(f"[{clip}] extracting {video}")
        meta = process_clip(video, out_root / clip, model,
                            model_points=model_points, head_id=head_id)
        summary["clips"][clip] = meta
        print(f"[{clip}] frames={meta['num_frames']} detected={meta['detected_frames']} "
              f"pose_rmse={meta['pose_rmse_px_mean']:.2f}px")
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="+", default=list(ALL_CLIPS))
    ap.add_argument("--head", choices=("head_anime", "head_anime_vita"),
                    default="head_anime")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--model", type=Path, default=ROOT / DEFAULT_MODEL)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--audit", default=None, help="clip id to audit (e.g. pilot_06_expr)")
    ap.add_argument("--audit-out", type=Path, default=ROOT / "runs" / "base_family" / "h3_proxy")
    args = ap.parse_args()
    if args.out is None:
        args.out = ROOT / "data" / "base_family" / (
            "h3_vita" if args.head == "head_anime_vita" else "h3")
    out = args.out if args.out.is_absolute() else ROOT / args.out
    model = args.model if args.model.is_absolute() else ROOT / args.model
    if args.audit:
        from nru.base.h3_proxy import make_blink_audit
        audit_out = args.audit_out if args.audit_out.is_absolute() else ROOT / args.audit_out
        info = make_blink_audit(_video(args.audit), out / args.audit / "labels.npz",
                               audit_out / f"blink_audit_{args.audit}.png")
        (audit_out / f"blink_audit_{args.audit}.json").write_text(
            json.dumps(info, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(info, indent=2))
        return
    run_clips(args.clips, out, model, args.max_frames,
              model_points=head_points(args.head), head_id=args.head)


if __name__ == "__main__":
    main()
