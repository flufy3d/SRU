"""Split a trained StudentModel checkpoint into a shared base + character asset.

::

    python scripts/split_checkpoint.py \
        --checkpoint runs/a2p_512_final/best.pth \
        --out-dir runs/assets/mingyue --name mingyue

Writes::

    runs/assets/mingyue/base.pth     # shared weights + model config
    runs/assets/mingyue/asset.npz    # per-character tensors
    runs/assets/mingyue/asset.json   # Asset metadata (face box, hashes, ...)

The script re-reads its own output and asserts that ``base + asset`` is
bit-identical to the original state dict.  Use ``scripts/merge_checkpoint.py``
for the full 8-frame image/alpha parity check.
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
    Asset,
    load_asset,
    load_base,
    merge_state,
    save_asset,
    save_base,
    split_state_dict,
    state_diff,
)
from nru.motion import MOTION_VERSION  # noqa: E402
from nru.runtime import _extract_config, _extract_state  # noqa: E402


def _face_box_from_checkpoint(ckpt: dict, checkpoint: Path):
    """Checkpoint ``face_box`` or ``face_box.json`` sidecar; ``None`` if absent."""
    box = ckpt.get("face_box")
    if box is None:
        sidecar = checkpoint.parent / "face_box.json"
        if sidecar.is_file():
            try:
                box = json.loads(sidecar.read_text(encoding="utf-8")).get("face_box")
            except (OSError, ValueError):
                box = None
    if box is None or len(box) != 4:
        return None
    box = tuple(float(min(max(v, 0.0), 1.0)) for v in box)
    if box[2] - box[0] < 0.02 or box[3] - box[1] < 0.02:
        return None
    return box


def _numel_bytes(meta: dict) -> tuple[int, int]:
    return int(meta["base_numel"]), int(meta["asset_numel"])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Split a student checkpoint into base + asset")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--name", type=str, required=True, help="character name, e.g. mingyue")
    parser.add_argument(
        "--face-box",
        type=float,
        nargs=4,
        metavar=("X0", "Y0", "X1", "Y1"),
        default=None,
        help="normalised face box; defaults to the checkpoint/sidecar value",
    )
    parser.add_argument("--notes", type=str, default="")
    parser.add_argument(
        "--created",
        type=str,
        default=None,
        help="ISO-8601 timestamp for reproducible metadata (default: now, UTC)",
    )
    parser.add_argument("--force", action="store_true", help="overwrite existing split files")
    args = parser.parse_args(argv)

    checkpoint = args.checkpoint
    if not checkpoint.is_file():
        raise SystemExit(f"checkpoint not found: {checkpoint}")
    out_dir = args.out_dir
    base_path = out_dir / "base.pth"
    existing = [p for p in (base_path, out_dir / "asset.npz", out_dir / "asset.json") if p.exists()]
    if existing and not args.force:
        raise SystemExit(
            f"refusing to overwrite {', '.join(str(p) for p in existing)}; pass --force"
        )

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise SystemExit("checkpoint must be a dict")
    config = _extract_config(ckpt)
    if not config:
        raise SystemExit("checkpoint has no model_config; cannot rebuild the model")
    state = _extract_state(ckpt)

    base_state, asset_state, meta = split_state_dict(state, config)
    save_base(
        base_path,
        base_state,
        meta,
        source=str(checkpoint),
        created=args.created,
    )
    # Hash the base exactly as written, then bind the asset to it.
    base_payload = load_base(base_path)

    if args.face_box is not None:
        face_box = tuple(float(v) for v in args.face_box)
    else:
        face_box = _face_box_from_checkpoint(ckpt, checkpoint)
    if face_box is None:
        print(
            "warning: no face_box in checkpoint/sidecar; asset.json stores null "
            "(runtime falls back to LEGACY_FACE_BOX)"
        )

    resolution = config.get("resolution", (512, 512))
    asset = Asset(
        name=args.name,
        resolution=resolution,
        face_box=face_box,
        motion_version=MOTION_VERSION,
        source=str(checkpoint),
        model_config=config,
        base_sha256=base_payload["state_sha256"],
        created=args.created,
        asset_keys=meta["asset_keys"],
        asset_shapes=meta["asset_shapes"],
        notes=args.notes,
    )
    npz_path, json_path = save_asset(out_dir, asset, asset_state)

    # Round-trip check: re-read both files and compare with the checkpoint.
    loaded_asset, loaded_tensors = load_asset(out_dir)
    merged = merge_state(base_payload["base_state"], loaded_tensors)
    diff = state_diff(state, merged)
    if not diff["bitwise_equal"]:
        raise SystemExit(
            "split verification failed: "
            f"max_abs_diff={diff['max_abs_diff']} missing={diff['missing']} "
            f"unexpected={diff['unexpected']} shapes={diff['shape_mismatch']}"
        )

    base_numel, asset_numel = _numel_bytes(meta)
    print(f"checkpoint : {checkpoint}")
    print(f"model      : {config.get('channels')} ch, {config.get('resolution')} res, "
          f"dyn_basis={config.get('dyn_basis', 0)}, iris={config.get('iris_layer', False)}")
    print(f"base       : {len(base_payload['base_state'])} keys, {base_numel:,} params, "
          f"{base_path.stat().st_size / 1e6:.2f} MB -> {base_path}")
    print(f"asset      : {len(loaded_tensors)} keys, {asset_numel:,} params, "
          f"{npz_path.stat().st_size / 1e6:.2f} MB -> {npz_path}")
    print(f"metadata   : {json_path} (name={loaded_asset.name}, "
          f"resolution={loaded_asset.resolution}, face_box={loaded_asset.face_box})")
    print(f"hashes     : model_config={asset.model_config_hash[:16]} "
          f"base={asset.base_sha256[:16]}")
    print(f"round-trip : bitwise_equal={diff['bitwise_equal']} "
          f"max_abs_diff={diff['max_abs_diff']:.3e} keys={diff['num_keys']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
