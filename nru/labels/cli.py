"""Command line entry point for the W1 MediaPipe label extractor.

Examples
--------
Single clip (isolated env):
    tmp/labels_env/Scripts/python.exe -m nru.labels.cli \\
        --input data/teacher/b2/runs/b2_expression/b2_expression_0.mp4 \\
        --out runs/labels_baseline/b2_expression/labels.npz \\
        --json runs/labels_baseline/b2_expression/curves.json

Batch:
    tmp/labels_env/Scripts/python.exe -m nru.labels.cli \\
        --input data/teacher/b2/runs/b2_expression/b2_expression_0.mp4 \\
                data/teacher/b2/tests/static_pose/static_pose_0.mp4 \\
        --out-dir runs/labels_baseline/clips

The default per-video calibration subtracts the median pose and neutral
blendshape scores of the first three detected frames.  For a character sheet,
pass ``--neutral-image`` instead (recommended: the same reference image used to
generate the H3 clip).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nru.labels.mediapipe_extractor import (  # noqa: E402
    DEFAULT_MODEL,
    ExtractOptions,
    FaceLandmarkerExtractor,
    list_inputs,
    save_result,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Extract Motion State v0 labels with MediaPipe Face Landmarker")
    p.add_argument("--input", nargs="+", required=True, help="video/image file(s) or a directory")
    p.add_argument("--out", type=Path, help="output .npz (single input only)")
    p.add_argument("--json", type=Path, help="output curve .json (single input only)")
    p.add_argument("--out-dir", type=Path, help="output directory for batch mode")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL, help=f"face_landmarker.task (default: {DEFAULT_MODEL})")
    p.add_argument("--neutral-image", type=Path, help="neutral reference image for blendshape calibration")
    p.add_argument(
        "--pose-baseline",
        choices=("none", "first", "median"),
        default="first",
        help="subtract neutral head pose (default: first 3 detected frames)",
    )
    p.add_argument(
        "--blendshape-baseline",
        choices=("none", "first", "median"),
        default="first",
        help="subtract neutral blendshape scores (default: first 3 detected frames)",
    )
    p.add_argument("--min-denom", type=float, default=0.15, help="floor for 1-base in blendshape rescaling")
    p.add_argument("--missing", choices=("zero", "hold"), default="zero", help="missing-face policy")
    p.add_argument("--max-frames", type=int, help="limit frames (debug)")
    p.add_argument("--num-faces", type=int, default=1)
    p.add_argument("--min-detection-confidence", type=float, default=0.5)
    p.add_argument("--min-presence-confidence", type=float, default=0.5)
    p.add_argument("--min-tracking-confidence", type=float, default=0.5)
    p.add_argument("--quiet", action="store_true")
    return p


def _expand(inputs: Sequence[str]) -> list[Path]:
    out: list[Path] = []
    for item in inputs:
        out.extend(list_inputs(item))
    # Stable order, de-duplicated.
    return list(dict.fromkeys(out))


def _output_stems(files: Sequence[Path]) -> list[str]:
    """Unique output stems; disambiguate same-named files in different dirs."""
    from collections import Counter

    counts = Counter(p.stem for p in files)
    return [
        p.stem if counts[p.stem] == 1 else f"{p.parent.name}_{p.stem}"
        for p in files
    ]


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    files = _expand(args.input)
    if len(files) > 1 and args.out is not None:
        raise SystemExit("--out is only valid for a single input; use --out-dir for batches")
    if args.out_dir is None and args.out is None:
        args.out_dir = ROOT / "runs" / "labels_baseline" / "clips"
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
    stems = _output_stems(files)

    options = ExtractOptions(
        model_path=args.model,
        num_faces=args.num_faces,
        min_face_detection_confidence=args.min_detection_confidence,
        min_face_presence_confidence=args.min_presence_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
        pose_baseline=args.pose_baseline,
        blendshape_baseline=args.blendshape_baseline,
        neutral_image=args.neutral_image,
        min_denom=args.min_denom,
        missing=args.missing,
        max_frames=args.max_frames,
    )
    extractor = FaceLandmarkerExtractor(options)
    for path, stem in zip(files, stems):
        if not args.quiet:
            print(f"extracting {path} ...", flush=True)
        result = extractor.extract(path)
        if args.out is not None:
            npz_path, json_path = args.out, args.json
        else:
            npz_path = args.out_dir / f"{stem}_labels.npz"
            json_path = args.out_dir / f"{stem}_curves.json"
        save_result(result, npz_path, json_path)
        if not args.quiet:
            m = result.motion
            print(
                f"  -> {npz_path}  frames={result.num_frames} "
                f"det={result.meta['detection_rate']:.2f} "
                f"yaw=[{m[:, 0].min():+.3f},{m[:, 0].max():+.3f}] "
                f"pitch=[{m[:, 1].min():+.3f},{m[:, 1].max():+.3f}] "
                f"roll=[{m[:, 2].min():+.3f},{m[:, 2].max():+.3f}] "
                f"blink=[{m[:, 3].min():.3f},{m[:, 3].max():.3f}] "
                f"jaw=[{m[:, 9].min():.3f},{m[:, 9].max():.3f}] "
                f"smile=[{m[:, 10].min():.3f},{m[:, 10].max():.3f}] "
                f"o/u=[{m[:, 12].min():.3f},{m[:, 13].max():.3f}]",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
