"""Automatic part segmentation for the six H3 clips (parts-v1).

Usage
-----
    # all six clips (496 frames)
    .venv/Scripts/python.exe scripts/segment_parts.py --all

    # one clip, rebuild cached foreground too
    .venv/Scripts/python.exe scripts/segment_parts.py --clip pilot_05_heldout --force

    # QA only (no mask rewrite) for an existing run
    .venv/Scripts/python.exe scripts/segment_parts.py --clip clip_000001 --no-write-masks

No manual part mask is read or written.  The only inputs are RGB frames, the
automatic anime-seg foreground (plus the shipped MediaPipe selfie mask as a
second opinion where present), and YuNet face boxes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nru.segmentation.config import SegmentConfig  # noqa: E402
from nru.segmentation.pipeline import (  # noqa: E402
    aggregate_summary,
    discover_clips,
    segment_all,
    write_regions_only,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=False)
    group.add_argument("--all", action="store_true", help="segment all six H3 clips")
    group.add_argument("--clip", action="append", help="clip id (repeatable)")
    group.add_argument("--summarize", action="store_true", help="rebuild summary.json from existing runs")
    parser.add_argument("--list", action="store_true", help="list clip ids and exit")
    parser.add_argument(
        "--regions-only",
        action="store_true",
        help="write automatic regions.npz only (no mask rewrite)",
    )
    parser.add_argument("--force", action="store_true", help="rebuild cached foreground/masks")
    parser.add_argument(
        "--no-write-masks",
        action="store_true",
        help="run QA only; do not rewrite part_masks.npy",
    )
    parser.add_argument(
        "--no-contact-sheets",
        action="store_true",
        help="skip contact sheets (faster)",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=None,
        help="override segmentation output root",
    )
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=None,
        help="override derived frame/foreground cache root",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = SegmentConfig()
    if args.out_root:
        config.out_root = args.out_root
    if args.cache_root:
        config.cache_root = args.cache_root
    if not (args.all or args.clip or args.summarize or args.list or args.regions_only):
        parser.error("one of --all, --clip, --summarize, --list or --regions-only is required")
    if args.list:
        for spec in discover_clips(config):
            print(f"{spec['clip_id']}\t{spec['split']}\t{spec['description']}")
        return 0
    if args.summarize:
        summary = aggregate_summary(config)
        print(json.dumps(summary["totals"], indent=2))
        return 0
    if args.regions_only:
        ids = args.clip or [spec["clip_id"] for spec in discover_clips(config)]
        for clip_id in ids:
            print(json.dumps(write_regions_only(config, clip_id)))
        return 0
    clips = None if args.all else args.clip
    summary = segment_all(
        config,
        clips=clips,
        force=args.force,
        write_masks=not args.no_write_masks,
        contact_sheets=not args.no_contact_sheets,
    )
    print(json.dumps(summary["totals"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
