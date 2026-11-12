"""Verify that base.pth + asset files reproduce the original checkpoint exactly.

::

    python scripts/merge_checkpoint.py \
        --checkpoint runs/a2p_512_final/best.pth \
        --asset-dir runs/assets/mingyue

Checks, in order:

1. the split base/asset in the files match the original checkpoint bit-for-bit;
2. ``base + asset`` merged back equals the checkpoint state dict;
3. a ``StudentModel`` built by ``nru.assets.load_asset_model`` and the original
   checkpoint render the fixed 8-frame head/eye/mouth/camera sequence with
   image and alpha max abs diff < 1e-7 (target 0).

Exit code 0 = all checks pass.  ``--json-out`` writes the full report.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from nru.assets import (  # noqa: E402
    fixed_motion_sequence,
    load_asset,
    load_asset_model,
    load_base,
    merge_state,
    render_compare,
    split_state_dict,
    state_diff,
)
from nru.models.student import StudentModel  # noqa: E402
from nru.runtime import _extract_config, _extract_state  # noqa: E402

TOLERANCE = 1e-7


def _build_reference(config: dict, state: dict, device: str) -> StudentModel:
    model = StudentModel.from_config(config)
    model.load_state_dict(state, strict=True)
    model.to(torch.device(device))
    model.eval()
    return model


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Merge base + asset and verify numerics")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--asset-dir", type=Path, required=True)
    parser.add_argument(
        "--base",
        type=Path,
        default=None,
        help="base.pth path (default: <asset-dir>/base.pth)",
    )
    parser.add_argument("--frames", type=int, default=8, help="1..8, default 8")
    parser.add_argument(
        "--resolution",
        type=int,
        default=None,
        help="render resolution override (default: model config)",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    if not 1 <= args.frames <= 8:
        raise SystemExit("--frames must be in 1..8")
    if not args.checkpoint.is_file():
        raise SystemExit(f"checkpoint not found: {args.checkpoint}")
    base_path = args.base or (args.asset_dir / "base.pth")
    if not base_path.is_file():
        raise SystemExit(f"base checkpoint not found: {base_path}")
    if not args.asset_dir.is_dir():
        raise SystemExit(f"asset directory not found: {args.asset_dir}")

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = _extract_config(ckpt)
    if not config:
        raise SystemExit("checkpoint has no model_config")
    state = _extract_state(ckpt)

    original_base, original_asset, _meta = split_state_dict(state, config)
    base_payload = load_base(base_path)
    asset, asset_state = load_asset(args.asset_dir)
    merged = merge_state(base_payload["base_state"], asset_state)

    checks = {
        "base_matches_checkpoint": state_diff(
            original_base, base_payload["base_state"], per_key=True
        ),
        "asset_matches_checkpoint": state_diff(original_asset, asset_state, per_key=True),
        "merge_matches_checkpoint": state_diff(state, merged, per_key=True),
    }
    config_ok = base_payload["model_config_hash"] == asset.model_config_hash

    reference = _build_reference(config, state, args.device)
    split_model, _ = load_asset_model(base_path, args.asset_dir, device=args.device)
    motion = fixed_motion_sequence()[: args.frames]
    render = render_compare(
        reference, split_model, motion, resolution=args.resolution
    )

    state_ok = config_ok and all(check["bitwise_equal"] for check in checks.values())
    render_ok = render["max_abs_diff"] < TOLERANCE
    ok = state_ok and render_ok

    print(f"checkpoint : {args.checkpoint}")
    print(f"base       : {base_path} ({base_path.stat().st_size / 1e6:.2f} MB)")
    print(f"asset      : {asset.name} {asset.resolution} "
          f"{args.asset_dir} ({(args.asset_dir / 'asset.npz').stat().st_size / 1e6:.2f} MB)")
    print(f"config hash: base+asset {'match' if config_ok else 'MISMATCH'}")
    for name, check in checks.items():
        print(f"{name:26s}: bitwise={check['bitwise_equal']} "
              f"max_abs_diff={check['max_abs_diff']:.3e} keys={check['num_keys']}")
    print(f"render     : frames={render['frames']} resolution={render['resolution']} "
          f"image_max={render['image']['max_abs_diff']:.3e} "
          f"alpha_max={render['alpha']['max_abs_diff']:.3e} "
          f"bitwise={render['bitwise_equal']}")
    print(f"result     : {'PASS' if ok else 'FAIL'} "
          f"(tolerance {TOLERANCE:g}, image/alpha)")

    if args.json_out is not None:
        report = {
            "checkpoint": str(args.checkpoint),
            "base": str(base_path),
            "asset_dir": str(args.asset_dir),
            "asset": {
                "name": asset.name,
                "resolution": list(asset.resolution),
                "face_box": list(asset.face_box) if asset.face_box else None,
                "motion_version": asset.motion_version,
                "created": asset.created,
                "model_config_hash": asset.model_config_hash,
                "base_sha256": asset.base_sha256,
            },
            "config_hash_match": config_ok,
            "state_checks": checks,
            "render": render,
            "tolerance": TOLERANCE,
            "pass": ok,
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"report     : {args.json_out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
