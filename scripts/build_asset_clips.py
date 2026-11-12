"""Build ClipDataset-compatible clips for W5 character-asset training.

The source is an H3 free-performance video plus the W1 18D labels
(``*_labels.npz``).  This script only rearranges existing local data; it never
calls an API.  Per clip it writes::

    clip_000000/
      frames/000000.png ...      # decoded H3 frames, 512x512 RGB
      masks/000000.png  ...      # optional soft character mask (0..255)
      params.npz                 # motion (T,18), velocity (T,18), frame, ...
      regions.npz                # optional head/face/eye/mouth boxes (T,5,4)
      meta.json

``params.npz["motion"]`` is rebuilt from the calibrated 52 ARKit blendshapes
and head angles through ``nru.motion.arkit_to_motion`` so frame and label are
guaranteed to use the same mapping.  Frames where the W1 extractor lost the
face are linearly interpolated between the nearest detected neighbours (the
provided ``*_labels.npz`` used ``--missing hold``; both variants are kept in
``params.npz`` for audit).

Example::

    .venv/Scripts/python.exe scripts/build_asset_clips.py \
        --root data/teacher_whale/asset_mingyue --force
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Sequence

import imageio.v2 as iio
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nru.motion import ARKIT_52, NUM_DIMS, arkit_to_motion, velocity_from_motion

DEFAULT_SPECS: list[dict[str, str]] = [
    {
        "clip_id": "clip_000000",
        "stem": "pilot_03_face_chain_0",
        "video": "data/teacher/b2free/pilot/pilot_03_face_chain/pilot_03_face_chain_0.mp4",
        "labels": "tmp/verify/labels18/pilot_03_face_chain_0_labels.npz",
        "aux": "tmp/b5_asset/aux/pilot_03_face_chain_0_aux.npz",
        "masks": "tmp/b5_asset/masks/pilot_03_face_chain_0",
        "notes": "H3 pilot_03 face chain: identity/expression stable, yaw ~0",
    },
    {
        "clip_id": "clip_000001",
        "stem": "pilot_02_turn_0",
        "video": "data/teacher/b2free/pilot/pilot_02_turn/pilot_02_turn_0.mp4",
        "labels": "tmp/verify/labels18/pilot_02_turn_0_labels.npz",
        "aux": "tmp/b5_asset/aux/pilot_02_turn_0_aux.npz",
        "masks": "tmp/b5_asset/masks/pilot_02_turn_0",
        "notes": "H3 pilot_02 turn: yaw -27..+23 deg, 32/124 frames without face",
    },
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_frames(path: Path) -> tuple[list[np.ndarray], float]:
    reader = iio.get_reader(str(path))
    try:
        meta = reader.get_meta_data()
        fps = float(meta.get("fps", 24.0) or 24.0)
        frames = [np.asarray(frame)[..., :3] for frame in reader]
    finally:
        reader.close()
    if not frames:
        raise ValueError(f"no frames in {path}")
    return frames, fps


def _interp_time(values: np.ndarray, detected: np.ndarray) -> np.ndarray:
    """Linear interpolation of ``(T, ...)`` values over undetected frames."""
    values = np.asarray(values, dtype=np.float32)
    idx = np.nonzero(detected)[0]
    if len(idx) == 0:
        raise ValueError("no detected frames to interpolate from")
    out = values.copy()
    flat = values.reshape(len(values), -1)
    target = out.reshape(len(out), -1)
    for col in range(flat.shape[1]):
        target[:, col] = np.interp(
            np.arange(len(values), dtype=np.float64), idx, flat[idx, col]
        )
    return out


def _smooth_time(values: np.ndarray, window: int) -> np.ndarray:
    """Binomial low-pass along time (window 3 or 5); edges replicate."""
    if window <= 1:
        return values
    if window == 3:
        kernel = np.array([0.25, 0.5, 0.25], dtype=np.float32)
    elif window == 5:
        kernel = np.array([1, 4, 6, 4, 1], dtype=np.float32) / 16.0
    else:
        raise ValueError("smooth window must be 1, 3 or 5")
    pad = len(kernel) // 2
    padded = np.pad(values, ((pad, pad), (0, 0)), mode="edge")
    out = np.zeros_like(values, dtype=np.float32)
    for i, weight in enumerate(kernel):
        out += weight * padded[i : i + len(values)]
    return out


def _load_labels(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as data:
        required = ("motion", "arkit", "head_deg", "detected")
        missing = [name for name in required if name not in data]
        if missing:
            raise ValueError(f"{path}: missing {missing}; use the W1 18D labels, not face_labels.json")
        labels = {name: np.asarray(data[name]) for name in required}
        labels["arkit_names"] = (
            [str(v) for v in np.asarray(data["arkit_names"]).tolist()]
            if "arkit_names" in data
            else list(ARKIT_52)
        )
        labels["meta"] = (
            json.loads(str(data["meta_json"])) if "meta_json" in data else {}
        )
    if labels["arkit"].shape[1] != len(ARKIT_52):
        raise ValueError(
            f"{path}: arkit has {labels['arkit'].shape[1]} columns, expected {len(ARKIT_52)}"
        )
    if labels["arkit_names"] != list(ARKIT_52):
        raise ValueError(f"{path}: arkit_names differ from nru.motion.ARKIT_52")
    return labels


def _build_motion(
    arkit: np.ndarray, head_deg: np.ndarray, smooth: int
) -> np.ndarray:
    if smooth > 1:
        arkit = _smooth_time(arkit, smooth)
        head_deg = _smooth_time(head_deg.astype(np.float32), smooth)
    motion = np.empty((len(arkit), NUM_DIMS), dtype=np.float32)
    for i in range(len(arkit)):
        arkit_row = {name: float(arkit[i, j]) for j, name in enumerate(ARKIT_52)}
        motion[i] = arkit_to_motion(arkit_row, head_deg=head_deg[i], camera=(0.0, 0.0, 0.0))
    return motion


def _write_clip(
    root: Path,
    spec: dict[str, str],
    *,
    smooth: int,
    force: bool,
    copy_sources: bool,
) -> dict[str, Any]:
    clip_dir = root / spec["clip_id"]
    if clip_dir.exists():
        if not force:
            raise SystemExit(f"{clip_dir} exists; pass --force to rebuild")
        shutil.rmtree(clip_dir)
    (clip_dir / "frames").mkdir(parents=True)
    (clip_dir / "masks").mkdir(parents=True)

    video = ROOT / spec["video"]
    labels_path = ROOT / spec["labels"]
    frames, fps = _read_frames(video)
    labels = _load_labels(labels_path)
    if len(frames) != len(labels["motion"]):
        raise ValueError(
            f"{spec['stem']}: {len(frames)} video frames != {len(labels['motion'])} label rows"
        )

    detected = labels["detected"].astype(bool)
    missing = ~detected
    # Rebuild 18D from the calibrated 52 ARKit rows.  Undetected rows in the
    # provided npz are hold-filled; interpolate those instead.
    arkit = labels["arkit"].astype(np.float32)
    head = labels["head_deg"].astype(np.float32)
    arkit_interp = _interp_time(arkit, detected)
    head_interp = _interp_time(head, detected)
    motion = _build_motion(arkit_interp, head_interp, smooth)
    motion_hold = labels["motion"].astype(np.float32)

    for index, rgb in enumerate(frames):
        Image.fromarray(np.ascontiguousarray(rgb), mode="RGB").save(
            clip_dir / "frames" / f"{index:06d}.png", optimize=True
        )

    mask_source = ROOT / spec.get("masks", "")
    mask_count = 0
    if spec.get("masks") and mask_source.is_dir():
        for index in range(len(frames)):
            source = mask_source / f"{index:06d}.png"
            if not source.is_file():
                raise FileNotFoundError(source)
            shutil.copyfile(source, clip_dir / "masks" / f"{index:06d}.png")
            mask_count += 1

    aux_path = ROOT / spec.get("aux", "")
    regions_count = 0
    if spec.get("aux") and aux_path.is_file():
        with np.load(aux_path, allow_pickle=False) as aux:
            regions = np.asarray(aux["regions"], dtype=np.float32)
        if len(regions) != len(frames):
            raise ValueError(f"{aux_path}: {len(regions)} regions != {len(frames)} frames")
        names = ("head", "face", "eye_l", "eye_r", "mouth")
        np.savez_compressed(
            clip_dir / "regions.npz",
            **{name: regions[:, i].astype(np.float32) for i, name in enumerate(names)},
        )
        regions_count = len(regions)

    velocity = velocity_from_motion(motion, fps=fps)
    np.savez(
        clip_dir / "params.npz",
        motion=motion.astype(np.float32),
        velocity=velocity.astype(np.float32),
        frame=np.arange(len(motion), dtype=np.int32),
        detected=detected,
        motion_hold=motion_hold,
    )

    # Missing-frame audit: ratio and longest contiguous run.
    missing_runs: list[list[int]] = []
    start = None
    for i, ok in enumerate(detected):
        if not ok and start is None:
            start = i
        elif ok and start is not None:
            missing_runs.append([start, i - 1])
            start = None
    if start is not None:
        missing_runs.append([start, len(detected) - 1])

    meta = {
        "clip_id": f"asset_mingyue/{spec['clip_id']}",
        "split": "train",
        "source": str(video.relative_to(ROOT)).replace("\\", "/"),
        "source_sha256": _sha256(video),
        "fps": float(fps),
        "num_frames": int(len(frames)),
        "resolution": [int(frames[0].shape[1]), int(frames[0].shape[0])],
        "motion_version": "0.1.0",
        "camera": "fixed at 0",
        "label_source": str(labels_path.relative_to(ROOT)).replace("\\", "/"),
        "label_source_sha256": _sha256(labels_path),
        "label_extractor": labels["meta"].get("extractor"),
        "label_detection_rate": float(detected.mean()),
        "label_missing_frames": int(missing.sum()),
        "label_missing_ratio": float(missing.mean()),
        "label_missing_runs": missing_runs,
        "label_missing_policy": (
            "provided labels18 used --missing hold; this clip stores "
            "linear interpolation in params.npz['motion'] and the original "
            "hold-filled labels in params.npz['motion_hold']"
        ),
        "label_smooth_window": int(smooth),
        "mask_source": (
            str(mask_source.relative_to(ROOT)).replace("\\", "/") if mask_count else None
        ),
        "mask_count": mask_count,
        "mask_model": "mediapipe selfie_multiclass_256x256 (1 - P(background))",
        "regions_source": (
            str(aux_path.relative_to(ROOT)).replace("\\", "/") if regions_count else None
        ),
        "regions_count": regions_count,
        "notes": spec.get("notes", ""),
        "params_extra": ["detected", "motion_hold"],
    }
    (clip_dir / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    if copy_sources:
        labels_dir = root / "_labels"
        labels_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(labels_path, labels_dir / f"{spec['stem']}_labels18.npz")
        if aux_path.is_file():
            shutil.copyfile(aux_path, labels_dir / f"{spec['stem']}_aux.npz")

    return meta


def build(
    root: Path,
    specs: Sequence[dict[str, str]],
    *,
    smooth: int = 1,
    force: bool = False,
    copy_sources: bool = True,
) -> list[dict[str, Any]]:
    root.mkdir(parents=True, exist_ok=True)
    metas = [
        _write_clip(root, spec, smooth=smooth, force=force, copy_sources=copy_sources)
        for spec in specs
    ]
    summary = {
        "root": str(root),
        "clips": len(metas),
        "frames": sum(m["num_frames"] for m in metas),
        "masked_frames": sum(m["mask_count"] for m in metas),
        "region_frames": sum(m["regions_count"] for m in metas),
        "label_missing_frames": sum(m["label_missing_frames"] for m in metas),
        "label_missing_ratio": (
            sum(m["label_missing_frames"] for m in metas)
            / max(1, sum(m["num_frames"] for m in metas))
        ),
        "smooth_window": int(smooth),
        "clips_meta": metas,
    }
    (root / "dataset.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return metas


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT / "data/teacher_whale/asset_mingyue",
        help="output dataset root",
    )
    parser.add_argument(
        "--spec",
        type=Path,
        help="JSON file with [{clip_id, stem, video, labels, aux, masks}, ...]",
    )
    parser.add_argument(
        "--smooth",
        type=int,
        choices=(1, 3, 5),
        default=1,
        help="temporal low-pass window on labels (1 = off)",
    )
    parser.add_argument("--force", action="store_true", help="rebuild existing clips")
    parser.add_argument(
        "--no-copy-sources",
        action="store_true",
        help="do not copy the labels npz into <root>/_labels",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.spec:
        specs = json.loads(args.spec.read_text(encoding="utf-8"))
    else:
        specs = DEFAULT_SPECS
    metas = build(
        args.root,
        specs,
        smooth=args.smooth,
        force=args.force,
        copy_sources=not args.no_copy_sources,
    )
    for meta in metas:
        print(
            f"{meta['clip_id']}: frames={meta['num_frames']} masks={meta['mask_count']} "
            f"regions={meta['regions_count']} missing={meta['label_missing_frames']} "
            f"({100.0 * meta['label_missing_ratio']:.1f}%)"
        )
    print(f"wrote {args.root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
