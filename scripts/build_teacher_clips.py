"""Build ClipDataset-compatible clips from H3 teacher videos.

Example (the B5 proto sample)::

    .venv/Scripts/python.exe scripts/build_teacher_clips.py \
        --driver data/teacher/b2/drivers/clip_000000_b1_closeup_1s.mp4 \
        --driver-params data/pool512/train/clip_000000/params.npz \
        --teacher data/teacher/b2/proto_1s/proto_0.mp4 \
        --out-root data/teacher_whale/proto \
        --name clip_000000 \
        --frames first24 --resize 512 --overwrite

If ``params.npz`` is missing, pass ``--driver-plan data/plans/train/clip_000000.json``
instead and the motion is regenerated from the stored plan.  The output is a
normal pool clip: ``frames/000000.png...``, ``params.npz`` and ``meta.json``
with ``source=teacher``; ``nru.data.ClipDataset`` reads it without changes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nru.data.teacher_pairs import (  # noqa: E402
    DEFAULT_FIRST_FRAMES,
    FRAME_MODES,
    TeacherPairError,
    build_teacher_clip,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert (driver motion, H3 teacher video) into a ClipDataset clip"
    )
    parser.add_argument("--teacher", type=Path, required=True, help="H3 teacher mp4")
    parser.add_argument(
        "--out-root",
        type=Path,
        default=None,
        help="dataset root; the clip is written to <out-root>/<name>",
    )
    parser.add_argument(
        "--name",
        default="clip_000000",
        help="clip directory name under --out-root (default: clip_000000)",
    )
    parser.add_argument("--clip-dir", type=Path, default=None, help="exact output clip directory")
    parser.add_argument("--clip-id", default=None, help="meta clip_id (default: <split>/<name>)")
    parser.add_argument("--split", default="train", help="split recorded in meta.json")
    parser.add_argument("--driver", type=Path, default=None, help="driver mp4 (provenance only)")
    parser.add_argument("--driver-params", type=Path, default=None, help="driver params.npz")
    parser.add_argument("--driver-plan", type=Path, default=None, help="clip plan JSON fallback")
    parser.add_argument(
        "--frames",
        choices=FRAME_MODES,
        default="first24",
        help=f"first24 = {DEFAULT_FIRST_FRAMES} aligned frames (default); all = full range",
    )
    parser.add_argument("--start", type=int, default=0, help="first source frame (inclusive)")
    parser.add_argument("--end", type=int, default=None, help="last source frame (exclusive)")
    parser.add_argument(
        "--resize",
        type=int,
        default=512,
        help="square output size (default 512); 0 keeps the teacher size",
    )
    parser.add_argument("--fps", type=float, default=24.0, help="expected fps (default 24)")
    parser.add_argument("--task-meta", type=Path, default=None, help="optional task.json")
    parser.add_argument(
        "--overwrite", action="store_true", help="replace frames/params/meta in the clip dir"
    )
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.clip_dir is None and args.out_root is None:
        parser.error("one of --out-root or --clip-dir is required")
    clip_dir = args.clip_dir if args.clip_dir is not None else args.out_root / args.name
    try:
        summary = build_teacher_clip(
            args.teacher,
            clip_dir,
            driver_params=args.driver_params,
            driver_video=args.driver,
            driver_plan=args.driver_plan,
            frames=args.frames,
            start=args.start,
            end=args.end,
            resize=args.resize,
            fps=args.fps,
            split=args.split,
            clip_id=args.clip_id,
            overwrite=args.overwrite,
            task_meta=args.task_meta,
            progress=not args.quiet,
        )
    except (TeacherPairError, FileNotFoundError) as exc:
        print(f"[build_teacher_clips] ERROR: {exc}", file=sys.stderr)
        return 2
    if not args.quiet:
        print(json.dumps({k: v for k, v in summary.items() if k != "meta"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
