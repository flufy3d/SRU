"""Assemble the Base Family v2 character dataset from A/B outputs.

This is the main-agent integration step between:

* A: ``runs/base_family/control_maps/<clip>/control.npz`` and
  ``data/base_family/h3/<clip>/labels.npz``;
* B: ``data/residual/<character>/segmentation/<clip>/{part_masks.npy,
  foreground.npy,regions.npz}`` and the per-character residual asset;
* H3: legacy frames/masks under ``data/teacher_whale/asset_mingyue_hybrid``
  and new-clip frames under ``data/residual/h3_cache``.

Output layout (``BaseFamilyDataset`` compatible)::

    data/b8/<character>/clips/<clip_id>/
        frames/000000.png ...
        masks/000000.png ...
        regions.npz
        params.npz          # motion(18), velocity(18), frame, time, control7, control_mask
        control.npz         # A's base geometry buffers
        part_masks.npy      # B's automatic segmentation
        residual.npz        # B's per-frame LDI (if available)
    dataset.json
    split.json
    style_code.npy          # zeros until the appearance adapter is fitted

No file is modified in A/B source directories. Files are hard-linked when
possible (same volume), otherwise copied.

Usage::

    .venv/Scripts/python.exe scripts/build_b8_dataset.py --character mingyue --force
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CLIPS = [
    "clip_000000",
    "clip_000001",
    "pilot_04_turn_pitch",
    "pilot_05_heldout",
    "pilot_06_expr",
    "pilot_07_neutral",
    "pilot_08_heldout_turn",
]
DEFAULT_VAL = ["pilot_05_heldout", "pilot_08_heldout_turn"]
CONTROL7_NAMES = [
    "head_yaw",
    "head_pitch",
    "head_roll",
    "eye_blink_l",
    "eye_blink_r",
    "mouth_open",
    "mouth_smile",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _write_png(array: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if array.ndim == 2:
        Image.fromarray(array.astype(np.uint8)).save(path)
    else:
        Image.fromarray(array.astype(np.uint8)).save(path)


def _find_frames(clip: str, h3_cache: Path, legacy_root: Path) -> tuple[Path, str]:
    cache = h3_cache / clip / "frames"
    if cache.is_dir() and any(cache.glob("*.png")):
        return cache, "h3_cache"
    legacy = legacy_root / clip / "frames"
    if legacy.is_dir() and any(legacy.glob("*.png")):
        return legacy, "legacy"
    raise FileNotFoundError(f"{clip}: no frames under {cache} or {legacy}")


def _find_masks(clip: str, seg_root: Path, legacy_root: Path) -> tuple[Path | None, str]:
    legacy = legacy_root / clip / "masks"
    if legacy.is_dir() and any(legacy.glob("*.png")):
        return legacy, "legacy"
    foreground = seg_root / clip / "foreground.npy"
    if foreground.is_file():
        return foreground, "segmentation_foreground"
    return None, "missing"


def _find_regions(clip: str, seg_root: Path, legacy_root: Path) -> Path | None:
    seg = seg_root / clip / "regions.npz"
    if seg.is_file():
        return seg
    legacy = legacy_root / clip / "regions.npz"
    if legacy.is_file():
        return legacy
    return None


def _labels_path(clip: str, h3_labels: Path) -> Path | None:
    path = h3_labels / clip / "labels.npz"
    return path if path.is_file() else None


def _build_params(clip: str, labels: Path | None, legacy_root: Path, num_frames: int) -> dict:
    control7 = None
    control_mask = None
    fps = 24.0
    if labels is not None:
        with np.load(labels, allow_pickle=False) as data:
            if "control7" in data:
                control7 = np.asarray(data["control7"], dtype=np.float32)
            if "control_mask" in data:
                control_mask = np.asarray(data["control_mask"], dtype=np.uint8)
            if "fps" in data:
                fps = float(data["fps"])
    if control7 is None:
        legacy = legacy_root / clip / "params.npz"
        if not legacy.is_file():
            raise FileNotFoundError(f"{clip}: no labels control7 and no legacy params.npz")
        with np.load(legacy, allow_pickle=False) as data:
            motion = np.asarray(data["motion"], dtype=np.float32)
            control7 = np.stack(
                [
                    motion[:, 0],
                    motion[:, 1],
                    motion[:, 2],
                    motion[:, 3],
                    motion[:, 4],
                    motion[:, 9],
                    motion[:, 10],
                ],
                axis=1,
            ).astype(np.float32)
            control_mask = np.ones((len(motion), 7), dtype=np.uint8)
    control7 = np.asarray(control7, dtype=np.float32)
    if control7.shape[0] != num_frames:
        raise ValueError(f"{clip}: control7 has {control7.shape[0]} frames, expected {num_frames}")
    if control_mask is None:
        control_mask = np.ones_like(control7, dtype=np.uint8)

    motion = np.zeros((num_frames, 18), dtype=np.float32)
    motion[:, 0:3] = control7[:, 0:3]
    motion[:, 3:5] = control7[:, 3:5]
    motion[:, 9] = control7[:, 5]
    motion[:, 10] = control7[:, 6]
    velocity = np.zeros_like(motion)
    if num_frames > 1:
        velocity[1:] = (motion[1:] - motion[:-1]) * (24.0 / fps)
    frame = np.arange(num_frames, dtype=np.int32)
    time = frame.astype(np.float32) / fps
    return {
        "motion": motion,
        "velocity": velocity,
        "frame": frame,
        "time": time,
        "control7": control7,
        "control7_names": np.asarray(CONTROL7_NAMES),
        "control_mask": control_mask.astype(np.uint8),
        "fps": np.asarray(fps, dtype=np.float32),
    }


def build(
    *,
    character: str,
    clips: list[str],
    val_clips: list[str],
    control_root: Path,
    seg_root: Path,
    residual_root: Path,
    h3_cache: Path,
    legacy_root: Path,
    h3_labels: Path,
    out_root: Path,
    force: bool,
) -> dict:
    if force and out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    split = {clip: ("val" if clip in val_clips else "train") for clip in clips}
    records: list[dict] = []
    missing: list[str] = []

    for clip in clips:
        try:
            frames, frames_source = _find_frames(clip, h3_cache, legacy_root)
        except FileNotFoundError as exc:
            missing.append(str(exc))
            continue
        frame_files = sorted(frames.glob("*.png"))
        num_frames = len(frame_files)
        clip_out = out_root / "clips" / clip
        clip_out.mkdir(parents=True, exist_ok=True)

        # frames (hard-link/copy)
        for src in frame_files:
            _link_or_copy(src, clip_out / "frames" / src.name)

        # masks
        masks, masks_source = _find_masks(clip, seg_root, legacy_root)
        if masks is None:
            missing.append(f"{clip}: no masks/foreground")
            continue
        if masks.suffix == ".npy":
            arr = np.load(masks, allow_pickle=False)
            if arr.ndim != 3 or arr.shape[0] != num_frames:
                raise ValueError(f"{clip}: foreground shape {arr.shape}, expected ({num_frames},H,W)")
            for i in range(num_frames):
                _write_png(arr[i], clip_out / "masks" / f"{i:06d}.png")
        else:
            for src in sorted(masks.glob("*.png")):
                _link_or_copy(src, clip_out / "masks" / src.name)

        # regions
        regions = _find_regions(clip, seg_root, legacy_root)
        if regions is not None:
            _link_or_copy(regions, clip_out / "regions.npz")

        # params + meta (ClipDataset discovery needs meta.json with split)
        labels = _labels_path(clip, h3_labels)
        params = _build_params(clip, labels, legacy_root, num_frames)
        np.savez(clip_out / "params.npz", **params)
        meta = {
            "clip_id": f"{split[clip]}/{clip}",
            "split": split[clip],
            "fps": 24,
            "num_frames": num_frames,
            "resolution": [512, 512],
            "source": "b8-dataset-v1",
            "motion_version": "0.1.0",
            "control7_names": CONTROL7_NAMES,
        }
        (clip_out / "meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        # A control maps + camera
        control = control_root / clip / "control.npz"
        if control.is_file():
            _link_or_copy(control, clip_out / "control.npz")
        else:
            missing.append(f"{clip}: no control.npz under {control_root}")
        camera_src = h3_labels / clip / "camera.json"
        if camera_src.is_file():
            _link_or_copy(camera_src, clip_out / "camera.json")

        # B segmentation
        part_masks = seg_root / clip / "part_masks.npy"
        if part_masks.is_file():
            _link_or_copy(part_masks, clip_out / "part_masks.npy")
        else:
            missing.append(f"{clip}: no part_masks.npy under {seg_root}")

        # B per-frame residual LDI (optional until B adds the renderer)
        residual_candidates = [
            residual_root / clip / "residual.npz",
            residual_root / "per_frame" / clip / "residual.npz",
        ]
        residual_src = next((p for p in residual_candidates if p.is_file()), None)
        if residual_src is not None:
            _link_or_copy(residual_src, clip_out / "residual.npz")

        records.append(
            {
                "clip_id": clip,
                "split": split[clip],
                "frames": num_frames,
                "frames_source": frames_source,
                "masks_source": masks_source,
                "has_regions": regions is not None,
                "has_labels": labels is not None,
                "has_control": control.is_file(),
                "has_part_masks": part_masks.is_file(),
                "has_residual": residual_src is not None,
            }
        )

    style_path = out_root / "style_code.npy"
    if style_path.is_file():
        style = np.load(style_path, allow_pickle=False).astype(np.float32).reshape(-1)
    else:
        rng = np.random.default_rng(20261113)
        style = rng.normal(0.0, 0.5, 128).astype(np.float32)
    np.save(style_path, style)
    dataset = {
        "version": "b8-dataset-v1",
        "character": character,
        "clips": records,
        "missing": missing,
        "control7_names": CONTROL7_NAMES,
    }
    (out_root / "dataset.json").write_text(
        json.dumps(dataset, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_root / "split.json").write_text(
        json.dumps(
            {
                "train": [c for c in clips if split[c] == "train"],
                "val": [c for c in clips if split[c] == "val"],
                "policy": "clip-level; val clips must never appear in train",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--character", default="mingyue")
    parser.add_argument("--out-root", type=Path, default=None)
    parser.add_argument("--control-root", type=Path, default=ROOT / "runs/base_family/control_maps")
    parser.add_argument("--seg-root", type=Path, default=ROOT / "data/residual/mingyue/segmentation")
    parser.add_argument("--residual-root", type=Path, default=ROOT / "data/residual/mingyue")
    parser.add_argument("--h3-cache", type=Path, default=ROOT / "data/residual/h3_cache")
    parser.add_argument(
        "--legacy-root",
        type=Path,
        default=ROOT / "data/teacher_whale/asset_mingyue_hybrid",
    )
    parser.add_argument("--h3-labels", type=Path, default=ROOT / "data/base_family/h3")
    parser.add_argument("--clips", nargs="*", default=DEFAULT_CLIPS)
    parser.add_argument("--val-clips", nargs="*", default=DEFAULT_VAL)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    out_root = args.out_root or (ROOT / "data/b8" / args.character)
    dataset = build(
        character=args.character,
        clips=list(args.clips),
        val_clips=list(args.val_clips),
        control_root=args.control_root,
        seg_root=args.seg_root,
        residual_root=args.residual_root,
        h3_cache=args.h3_cache,
        legacy_root=args.legacy_root,
        h3_labels=args.h3_labels,
        out_root=out_root,
        force=args.force,
    )
    print(json.dumps(dataset, indent=2, ensure_ascii=False))
    return 0 if not dataset["missing"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
