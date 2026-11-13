"""Build the Mingyue residual-v1 asset from automatic segmentation.

Usage
-----
    # build + save + previews
    .venv/Scripts/python.exe scripts/build_residual.py

    # rebuild the B1 reference segmentation as well
    .venv/Scripts/python.exe scripts/build_residual.py --force-reference

    # validate an existing asset without rebuilding
    .venv/Scripts/python.exe scripts/build_residual.py --validate-only

No manual part mask is read.  The reference labels come from the automatic
segmenter; previews are for human visual QA only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nru.residual.build import build_residual  # noqa: E402
from nru.residual.io import load_residual, save_residual  # noqa: E402
from nru.residual.schema import RESIDUAL_VERSION, validate_asset  # noqa: E402
from nru.segmentation.config import SegmentConfig  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data/residual/mingyue",
        help="residual output directory",
    )
    parser.add_argument(
        "--force-reference",
        action="store_true",
        help="re-segment the B1 reference image",
    )
    parser.add_argument(
        "--no-previews",
        action="store_true",
        help="skip preview rendering",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="load/validate an existing residual.npz",
    )
    parser.add_argument(
        "--per-frame",
        action="store_true",
        help="render per-frame residual LDI for the requested clips",
    )
    parser.add_argument(
        "--per-frame-clips",
        nargs="+",
        default=None,
        help="clip ids for --per-frame (default: all available)",
    )
    parser.add_argument(
        "--per-frame-max-frames",
        type=int,
        default=None,
        help="limit frames for a smoke run",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = args.out
    residual_path = out_dir / "residual.npz"
    if args.validate_only:
        asset = load_residual(residual_path)
        errors = validate_asset(asset, strict=False)
        print(json.dumps({"layers": len(asset.layers), "errors": errors}, indent=2))
        return 0 if not errors else 1
    if args.per_frame:
        from nru.residual.ldi import save_per_frame
        from nru.residual.schema import LDI_K

        asset = load_residual(residual_path)
        clips = args.per_frame_clips or [
            "pilot_04_turn_pitch", "pilot_05_heldout", "pilot_06_expr", "pilot_07_neutral",
            "pilot_08_heldout_turn", "clip_000000", "clip_000001",
        ]
        for clip_id in clips:
            try:
                meta = save_per_frame(
                    asset, clip_id, out_root=out_dir / "per_frame",
                    resolution=512, K=LDI_K, max_frames=args.per_frame_max_frames,
                )
                print(json.dumps({"clip": clip_id, "frames": meta["frames"], "arrays": meta["arrays"]}))
            except FileNotFoundError as exc:
                print(json.dumps({"clip": clip_id, "status": "skipped", "reason": str(exc)}))
        return 0

    config = SegmentConfig()
    asset = build_residual(
        config,
        out_dir=out_dir,
        force_reference=args.force_reference,
        preview=not args.no_previews,
    )
    errors = validate_asset(asset, strict=False)
    if errors:
        raise SystemExit("residual validation failed:\n- " + "\n- ".join(errors))
    save_residual(asset, residual_path, alpha_dir=out_dir / "alpha_atlas")
    manifest = {
        "version": RESIDUAL_VERSION,
        "character": asset.character,
        "layers": [layer.to_meta() for layer in asset.layers],
        "anchors": {
            name: [float(v) for v in point] for name, point in asset.anchors.items()
        },
        "metrics": asset.metrics,
        "meta": asset.meta,
        "ldi": {
            "k": int(asset.ldi_rgba.shape[0]) if asset.ldi_rgba is not None else 0,
            "rgba_shape": list(asset.ldi_rgba.shape) if asset.ldi_rgba is not None else None,
            "depth_shape": list(asset.ldi_depth.shape) if asset.ldi_depth is not None else None,
        },
        "hashes": {
            "residual.npz": sha256(residual_path),
            "reference_part_labels": sha256(
                out_dir / "reference" / "part_labels.npy"
            )
            if (out_dir / "reference" / "part_labels.npy").is_file()
            else None,
        },
        "no_manual_masks": True,
        "manual_mask_inputs": [],
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "residual": str(residual_path),
                "layers": len(asset.layers),
                "face_occlusion_turn_max": asset.metrics["face_occlusion_turn_max"],
                "inversion_max": asset.metrics["layer_inversion_max"],
                "visual_pass": asset.metrics.get("visual_gate", {}).get("visual_pass"),
                "passes": asset.metrics["passes"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
