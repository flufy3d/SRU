"""Audit a rendered clip pool against Data Format v0.

Checks per clip
---------------
* meta.json shape/ranges/fps/num_frames vs params.npz;
* motion (T,18) range/neutral first frame, velocity formula and velocity[0]=0;
* frame array strictly ``0..T-1`` and time = frame / fps;
* frames/masks counts and continuous six-digit filenames;
* PNG dimensions match meta.resolution, with mode warnings;
* params.npz matches the stored plan (procedural/combo) or mocap npz;
* optional manifest SHA256 verification.

Exit code is non-zero when any error is found.  A Markdown report can be
written with ``--report``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nru.data.manifest import load_manifest, sha256_file, verify_manifest
from nru.motion import NUM_DIMS, validate_motion, velocity_from_motion
from nru.sampling import ClipPlan, generate_motion

PNG_SUFFIX = ".png"


def sha256_pixels(path: Path) -> str:
    """Hash decoded RGB pixels, ignoring PNG metadata.

    Blender writes Date/RenderTime tEXt chunks, so raw-byte hashes differ even
    when two renders are pixel identical.  The neutral-first-frame check is
    about pixels, not metadata.
    """
    import hashlib

    from PIL import Image

    with Image.open(path) as image:
        rgb = image.convert("RGB")
        return hashlib.sha256(rgb.tobytes()).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class Audit:
    def __init__(self) -> None:
        self.errors: list[dict[str, str]] = []
        self.warnings: list[dict[str, str]] = []
        self.clips: list[dict[str, Any]] = []

    def error(self, clip: str, check: str, detail: str) -> None:
        self.errors.append({"clip": clip, "check": check, "detail": detail})

    def warning(self, clip: str, check: str, detail: str) -> None:
        self.warnings.append({"clip": clip, "check": check, "detail": detail})


def _find_clips(root: Path) -> list[Path]:
    if (root / "meta.json").is_file():
        return [root]
    return sorted({p.parent for p in root.rglob("meta.json") if p.is_file()}, key=lambda p: p.as_posix())


def _png_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted((p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == PNG_SUFFIX),
                  key=lambda p: p.name)


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError("not a JSON object")
    return data


def _resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def load_plan_index(plans_root: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    if not plans_root.is_dir():
        return index
    for path in sorted(plans_root.rglob("*.json")):
        try:
            data = _load_json(path)
        except Exception:
            continue
        clip_id = data.get("clip_id")
        if isinstance(clip_id, str):
            index[clip_id] = path
    return index


def _check_png(
    path: Path,
    clip: str,
    kind: str,
    resolution: tuple[int, int] | None,
    audit: Audit,
) -> str | None:
    from PIL import Image

    if path.stat().st_size == 0:
        audit.error(clip, f"{kind}_png", f"{path.name}: empty file")
        return None
    try:
        with Image.open(path) as image:
            size = tuple(int(v) for v in image.size)
            mode = image.mode
    except Exception as exc:  # noqa: BLE001 - report unreadable PNG
        audit.error(clip, f"{kind}_png", f"{path.name}: cannot decode: {exc}")
        return None
    if resolution is not None and size != resolution:
        audit.error(clip, f"{kind}_png", f"{path.name}: size {size} != meta resolution {resolution}")
    if kind == "frame":
        if mode != "RGB":
            severity = "warning" if mode == "RGBA" else "error"
            getattr(audit, severity)(
                clip,
                "frame_png_mode",
                f"{path.name}: mode {mode}, expected RGB 8-bit without alpha",
            )
    else:
        if mode not in ("L", "1"):
            audit.warning(clip, "mask_png_mode", f"{path.name}: mode {mode}, expected 8-bit grayscale")
    return None


def _check_names(
    actual: list[Path],
    expected: list[str],
    clip: str,
    kind: str,
    audit: Audit,
) -> None:
    names = [p.name for p in actual]
    if names == expected:
        return
    missing = sorted(set(expected) - set(names))
    extra = sorted(set(names) - set(expected))
    parts = []
    if missing:
        parts.append(f"missing {len(missing)} ({missing[:5]})")
    if extra:
        parts.append(f"extra {len(extra)} ({extra[:5]})")
    if not parts:
        parts.append("not continuous from 000000")
    audit.error(clip, f"{kind}_files", "; ".join(parts))


def _check_params(
    clip: str,
    meta: dict[str, Any],
    params_path: Path,
    audit: Audit,
) -> tuple[np.ndarray | None, int | None, float | None]:
    if not params_path.is_file():
        audit.error(clip, "params", "missing params.npz")
        return None, None, None
    declared_hash = meta.get("params_sha256")
    if declared_hash and sha256_file(params_path) != declared_hash:
        audit.error(clip, "meta_params_sha256", "meta.params_sha256 does not match params.npz")
    try:
        with np.load(params_path, allow_pickle=False) as npz:
            arrays = {key: npz[key] for key in npz.files}
    except Exception as exc:  # noqa: BLE001 - report corrupt npz
        audit.error(clip, "params", f"cannot load params.npz: {exc}")
        return None, None, None

    required = ("motion", "velocity", "frame", "time")
    for key in required:
        if key not in arrays:
            audit.error(clip, "params", f"missing key {key!r}")
    if not all(key in arrays for key in required):
        return None, None, None

    motion = arrays["motion"]
    velocity = arrays["velocity"]
    frame = arrays["frame"]
    time = arrays["time"]

    if motion.dtype != np.float32:
        audit.error(clip, "params_dtype", f"motion dtype {motion.dtype}, expected float32")
    if velocity.dtype != np.float32:
        audit.error(clip, "params_dtype", f"velocity dtype {velocity.dtype}, expected float32")
    if frame.dtype != np.int32:
        audit.error(clip, "params_dtype", f"frame dtype {frame.dtype}, expected int32")
    if time.dtype != np.float32:
        audit.error(clip, "params_dtype", f"time dtype {time.dtype}, expected float32")

    if motion.ndim != 2 or motion.shape[1] != NUM_DIMS:
        audit.error(clip, "params_shape", f"motion shape {motion.shape}, expected (T,{NUM_DIMS})")
        return None, None, None
    if velocity.shape != motion.shape:
        audit.error(clip, "params_shape", f"velocity shape {velocity.shape} != motion {motion.shape}")
    if frame.shape != (motion.shape[0],):
        audit.error(clip, "params_shape", f"frame shape {frame.shape} != ({motion.shape[0]},)")
    if time.shape != (motion.shape[0],):
        audit.error(clip, "params_shape", f"time shape {time.shape} != ({motion.shape[0]},)")

    T = int(motion.shape[0])
    try:
        validate_motion(motion)
    except ValueError as exc:
        audit.error(clip, "motion_range", str(exc))
    if not np.isfinite(velocity).all():
        audit.error(clip, "velocity", "velocity contains NaN/Inf")

    expected_frames = np.arange(T, dtype=np.int32)
    if frame.shape == expected_frames.shape and not np.array_equal(frame, expected_frames):
        bad = np.flatnonzero(frame != expected_frames)[:5].tolist()
        audit.error(clip, "frame_array", f"frame is not 0..T-1 at indices {bad}")
    elif frame.shape != expected_frames.shape:
        audit.error(clip, "frame_array", f"frame shape {frame.shape}")

    fps = meta.get("fps")
    try:
        fps = float(fps)
    except (TypeError, ValueError):
        fps = None
        audit.error(clip, "meta_fps", f"invalid fps {meta.get('fps')!r}")
    if fps is not None:
        if fps <= 0:
            audit.error(clip, "meta_fps", f"fps must be positive, got {fps}")
        else:
            expected_time = np.arange(T, dtype=np.float32) / np.float32(fps)
            if time.shape == expected_time.shape:
                max_err = float(np.max(np.abs(time - expected_time))) if T else 0.0
                if max_err > 1e-5:
                    audit.error(clip, "time_array", f"time != frame/fps (max error {max_err:.3g})")

    if motion.shape == velocity.shape:
        if velocity.shape[0] and np.max(np.abs(velocity[0])) > 1e-7:
            audit.error(clip, "velocity_first", f"velocity[0] must be 0, got max {float(np.max(np.abs(velocity[0]))):.3g}")
        if fps is not None and fps > 0 and T > 1:
            expected_velocity = velocity_from_motion(motion, fps)
            max_err = float(np.max(np.abs(velocity - expected_velocity)))
            if max_err > 2e-4:
                audit.error(clip, "velocity_formula", f"velocity != d(motion)*24/fps (max error {max_err:.3g})")

    if T and not np.allclose(motion[0], 0.0, atol=1e-6):
        source = str(meta.get("source", ""))
        check = "first_frame_neutral"
        if source == "mocap":
            audit.warning(clip, check, "motion[0] is not the neutral pose")
        else:
            audit.error(clip, check, "motion[0] is not the neutral pose")

    declared = meta.get("num_frames")
    try:
        declared = int(declared)
    except (TypeError, ValueError):
        declared = None
        audit.error(clip, "meta_num_frames", f"invalid num_frames {meta.get('num_frames')!r}")
    if declared is not None and declared != T:
        audit.error(clip, "meta_num_frames", f"meta num_frames {declared} != motion frames {T}")
    return motion, T, fps


def _check_plan(
    clip: str,
    meta: dict[str, Any],
    motion: np.ndarray | None,
    plan_index: dict[str, Path],
    require_plan: bool,
    audit: Audit,
) -> None:
    plan_path = plan_index.get(clip)
    if plan_path is None:
        (audit.error if require_plan else audit.warning)(clip, "plan", "no plan JSON found for clip_id")
        return
    try:
        plan = ClipPlan.from_json(plan_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - report malformed plan
        audit.error(clip, "plan", f"cannot read {plan_path}: {exc}")
        return
    if motion is None:
        return
    if plan.style == "mocap":
        source = plan.extra.get("motion_npz")
        if not source:
            audit.warning(clip, "plan", "mocap plan has no extra.motion_npz")
            return
        npz_path = _resolve(str(source))
        if not npz_path.is_file():
            audit.error(clip, "plan", f"mocap plan motion_npz missing: {npz_path}")
            return
        try:
            with np.load(npz_path, allow_pickle=False) as npz:
                expected = npz["motion"]
        except Exception as exc:  # noqa: BLE001
            audit.error(clip, "plan", f"cannot read mocap npz {npz_path}: {exc}")
            return
        if expected.shape != motion.shape or not np.allclose(expected, motion, atol=1e-6):
            audit.error(clip, "plan", "rendered params.motion does not match plan mocap npz")
        return
    expected = generate_motion(plan)
    if expected.shape != motion.shape:
        audit.error(clip, "plan", f"plan motion shape {expected.shape} != params {motion.shape}")
    else:
        max_err = float(np.max(np.abs(expected - motion)))
        if max_err > 1e-5:
            audit.error(clip, "plan", f"params.motion does not match plan seed (max error {max_err:.3g})")


def _check_meta(clip: str, meta: dict[str, Any], audit: Audit) -> tuple[int, int] | None:
    resolution = meta.get("resolution")
    parsed = None
    if not isinstance(resolution, (list, tuple)) or len(resolution) != 2:
        audit.error(clip, "meta_resolution", f"invalid resolution {resolution!r}")
    else:
        try:
            parsed = (int(resolution[0]), int(resolution[1]))
        except (TypeError, ValueError):
            audit.error(clip, "meta_resolution", f"invalid resolution {resolution!r}")
        else:
            if parsed[0] <= 0 or parsed[1] <= 0:
                audit.error(clip, "meta_resolution", f"invalid resolution {parsed}")
                parsed = None
    if not meta.get("clip_id"):
        audit.error(clip, "meta_clip_id", "missing clip_id")
    if meta.get("motion_version") not in (None, "0.1.0"):
        audit.warning(clip, "meta_version", f"motion_version {meta.get('motion_version')!r}, expected 0.1.0")
    if meta.get("source") not in ("procedural", "mocap", "combo"):
        audit.warning(clip, "meta_source", f"unexpected source {meta.get('source')!r}")
    return parsed


REGION_NAMES = ("head", "face", "eye_l", "eye_r", "mouth")
REGION_RANGE = (-0.5, 1.5)


def _check_regions(clip: str, clip_dir: Path, meta: dict[str, Any], num_frames: int | None,
                   audit: Audit) -> None:
    """Opt-in (--regions): regions.npz written by render_clip.py --regions."""
    path = clip_dir / "regions.npz"
    if not path.is_file():
        audit.error(clip, "regions", "missing regions.npz")
        return
    declared = (meta.get("regions") or {}).get("sha256") if isinstance(meta.get("regions"), dict) else None
    if not declared:
        audit.error(clip, "regions_meta", "meta.json has no regions.sha256")
    elif sha256_file(path) != declared:
        audit.error(clip, "regions_meta", "meta.regions.sha256 does not match regions.npz")
    try:
        with np.load(path, allow_pickle=False) as npz:
            arrays = {key: npz[key] for key in npz.files}
    except Exception as exc:  # noqa: BLE001
        audit.error(clip, "regions", f"cannot load regions.npz: {exc}")
        return
    for name in REGION_NAMES:
        box = arrays.get(name)
        if box is None:
            audit.error(clip, "regions", f"missing key {name!r}")
            continue
        if box.dtype != np.float32:
            audit.error(clip, "regions_dtype", f"{name} dtype {box.dtype}, expected float32")
        if box.ndim != 2 or box.shape[1] != 4 or (num_frames is not None and box.shape[0] != num_frames):
            audit.error(clip, "regions_shape", f"{name} shape {box.shape}, expected ({num_frames},4)")
            continue
        if not np.isfinite(box).all():
            audit.error(clip, "regions_finite", f"{name} contains NaN/Inf")
            continue
        if not ((box[:, 0] < box[:, 2]).all() and (box[:, 1] < box[:, 3]).all()):
            audit.error(clip, "regions_order", f"{name}: x0<x1 / y0<y1 violated")
        if box.min() < REGION_RANGE[0] or box.max() > REGION_RANGE[1]:
            audit.error(clip, "regions_range",
                        f"{name}: values [{float(box.min()):.3f}, {float(box.max()):.3f}] outside {REGION_RANGE}")
    head = arrays.get("head")
    if head is not None and head.ndim == 2 and head.shape[1] == 4:
        if head[:, 0].min() < 0.0 or head[:, 1].min() < 0.0 or head[:, 2].max() > 1.0 or head[:, 3].max() > 1.0:
            audit.warning(clip, "regions_head_in_frame",
                          f"head box leaves the picture (min {head[:, :2].min(axis=0).round(3).tolist()}, "
                          f"max {head[:, 2:].max(axis=0).round(3).tolist()})")
        for name in REGION_NAMES[1:]:
            box = arrays.get(name)
            if box is None or box.shape != head.shape:
                continue
            cx = (box[:, 0] + box[:, 2]) / 2
            cy = (box[:, 1] + box[:, 3]) / 2
            inside = (cx >= head[:, 0]) & (cx <= head[:, 2]) & (cy >= head[:, 1]) & (cy <= head[:, 3])
            if not inside.all():
                audit.error(clip, "regions_nesting",
                            f"{name} box centre outside the head box in {int((~inside).sum())} frames")


def audit_clip(
    clip_dir: Path,
    root: Path,
    plan_index: dict[str, Path],
    require_plan: bool,
    audit: Audit,
    first_frames: dict[tuple[str, int, int], set[str]],
    options: argparse.Namespace | None = None,
) -> None:
    rel = clip_dir.relative_to(root).as_posix()
    meta_path = clip_dir / "meta.json"
    try:
        meta = _load_json(meta_path)
    except Exception as exc:  # noqa: BLE001
        audit.error(rel, "meta", f"cannot read meta.json: {exc}")
        return
    clip = str(meta.get("clip_id") or rel)
    path_split = rel.split("/")[0] if "/" in rel else None
    split = str(meta.get("split") or path_split or "unknown")
    if path_split and meta.get("split") not in (None, path_split):
        audit.error(clip, "meta_split", f"meta.split {meta.get('split')!r} != directory {path_split!r}")
    resolution = _check_meta(clip, meta, audit)
    motion, num_frames, _fps = _check_params(clip, meta, clip_dir / "params.npz", audit)
    if options is not None:
        if options.regions:
            _check_regions(clip, clip_dir, meta, num_frames, audit)
        if options.expect_resolution is not None and resolution != (
            int(options.expect_resolution), int(options.expect_resolution)
        ):
            audit.error(clip, "expect_resolution",
                        f"meta resolution {resolution} != expected {options.expect_resolution}")
        if options.expect_scene_version is not None and meta.get("scene_version") != options.expect_scene_version:
            audit.error(clip, "expect_scene_version",
                        f"scene_version {meta.get('scene_version')!r} != expected {options.expect_scene_version!r}")
    _check_plan(clip, meta, motion, plan_index, require_plan, audit)

    frames = _png_files(clip_dir / "frames")
    masks = _png_files(clip_dir / "masks")
    if num_frames is not None:
        expected = [f"{i:06d}.png" for i in range(num_frames)]
        _check_names(frames, expected, clip, "frame", audit)
        _check_names(masks, expected, clip, "mask", audit)
    if not frames:
        audit.error(clip, "frame_files", "frames/ directory is empty or missing")
    if not masks:
        audit.error(clip, "mask_files", "masks/ directory is empty or missing")

    for path in frames:
        _check_png(path, clip, "frame", resolution, audit)
    for path in masks:
        _check_png(path, clip, "mask", resolution, audit)

    if frames and resolution is not None:
        first_frames.setdefault((split, resolution[0], resolution[1]), set()).add(sha256_pixels(frames[0]))
        if num_frames is not None and frames[0].name != "000000.png":
            audit.error(clip, "frame_zero", f"first frame file is {frames[0].name}, expected 000000.png")

    audit.clips.append({"clip_id": clip, "path": rel, "split": split, "num_frames": num_frames or 0})


def check_manifests(manifests: Sequence[Path], root: Path, audit: Audit) -> list[dict[str, Any]]:
    results = []
    for path in manifests:
        if not path.is_file():
            audit.error("manifest", str(path), "manifest file not found")
            results.append({"path": str(path), "ok": False, "clips": 0, "frames": 0})
            continue
        try:
            manifest = load_manifest(path)
            manifest_root = root
            source_root = manifest.get("source_root")
            if source_root:
                candidate = _resolve(str(source_root))
                if candidate.is_dir():
                    manifest_root = candidate
            errors = verify_manifest(manifest, manifest_root)
        except Exception as exc:  # noqa: BLE001
            audit.error("manifest", str(path), f"cannot verify: {exc}")
            results.append({"path": str(path), "ok": False, "clips": 0, "frames": 0})
            continue
        for error in errors:
            audit.error("manifest", str(path), error)
        results.append(
            {
                "path": str(path),
                "ok": not errors,
                "clips": int(manifest.get("total_clips", 0) or 0),
                "frames": int(manifest.get("total_frames", 0) or 0),
            }
        )
    return results


def build_report(
    root: Path,
    audit: Audit,
    manifests: Sequence[Path],
    manifest_results: Sequence[dict[str, Any]],
    plan_count: int,
) -> str:
    by_split: dict[str, dict[str, int]] = defaultdict(lambda: {"clips": 0, "frames": 0, "errors": 0, "warnings": 0})
    for clip in audit.clips:
        row = by_split[clip["split"]]
        row["clips"] += 1
        row["frames"] += int(clip["num_frames"])
    for record in audit.errors:
        if record["clip"] in by_split:
            by_split[record["clip"]]["errors"] += 1
    for record in audit.warnings:
        if record["clip"] in by_split:
            by_split[record["clip"]]["warnings"] += 1

    lines = [
        "# A1 dataset audit",
        "",
        f"- Generated: {utc_now()}",
        f"- Root: `{root}`",
        f"- Clips scanned: {len(audit.clips)}",
        f"- Plans indexed: {plan_count}",
        f"- Errors: {len(audit.errors)}",
        f"- Warnings: {len(audit.warnings)}",
        f"- Manifests: {', '.join(f'`{p}`' for p in manifests) if manifests else '(none)'}",
        "",
        "## Summary by split",
        "",
        "| split | clips | frames | errors | warnings |",
        "|---|---:|---:|---:|---:|",
    ]
    for split in sorted(by_split):
        row = by_split[split]
        lines.append(f"| {split} | {row['clips']} | {row['frames']} | {row['errors']} | {row['warnings']} |")

    lines += [
        "",
        "## Checks",
        "",
        "- meta.json vs params.npz (fps, num_frames, resolution), meta.split vs directory",
        "- motion range, first-frame neutrality, velocity formula and velocity[0] = 0",
        "- frame array 0..T-1, time = frame / fps",
        "- frames/masks counts and continuous six-digit filenames",
        "- PNG dimensions vs meta resolution; RGB/grayscale mode",
        "- params.motion vs plan seed / mocap npz",
        "- first frames of same split/resolution must hash identically",
        "- manifest SHA256 values (when supplied)",
        "",
    ]

    if manifest_results:
        lines += ["## Manifest verification", "", "| manifest | result | clips | frames |", "|---|---|---:|---:|"]
        for result in manifest_results:
            lines.append(
                f"| `{result['path']}` | {'PASS' if result['ok'] else 'FAIL'} | "
                f"{result['clips']} | {result['frames']} |"
            )
        lines.append("")

    if audit.errors:
        lines += ["## Errors", ""]
        grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
        for record in audit.errors:
            grouped[record["clip"]].append(record)
        for clip in sorted(grouped):
            lines.append(f"### `{clip}`")
            for record in grouped[clip]:
                lines.append(f"- **{record['check']}**: {record['detail']}")
            lines.append("")
    else:
        lines += ["## Errors", "", "No errors.", ""]

    if audit.warnings:
        lines += ["## Warnings", ""]
        grouped = defaultdict(list)
        for record in audit.warnings:
            grouped[record["clip"]].append(record)
        for clip in sorted(grouped):
            lines.append(f"### `{clip}`")
            for record in grouped[clip]:
                lines.append(f"- **{record['check']}**: {record['detail']}")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit an NRU clip pool")
    parser.add_argument("--root", type=Path, default=REPO_ROOT / "data" / "pool")
    parser.add_argument("--manifest", type=Path, nargs="*", default=[])
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--plans-root", type=Path, default=REPO_ROOT / "data" / "plans")
    parser.add_argument("--require-plan", action="store_true", help="missing plan JSON is an error")
    # --- opt-in extensions; default checks are unchanged when these are absent ---
    parser.add_argument("--regions", action="store_true",
                        help="also audit regions.npz (shape/finite/order/range/nesting/meta sha)")
    parser.add_argument("--expect-resolution", type=int, default=None,
                        help="every clip must have this square resolution")
    parser.add_argument("--expect-scene-version", type=str, default=None,
                        help="every clip must carry exactly this meta.scene_version")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    root = args.root
    audit = Audit()
    if not root.is_dir():
        message = f"root does not exist: {root}"
        print(f"ERROR: {message}")
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(f"# A1 dataset audit\n\n- {message}\n", encoding="utf-8")
        return 2

    clip_dirs = _find_clips(root)
    if not clip_dirs:
        message = f"no clips (meta.json) found under {root}"
        print(f"ERROR: {message}")
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(f"# A1 dataset audit\n\n- {message}\n", encoding="utf-8")
        return 2

    plan_index = load_plan_index(args.plans_root)
    first_frames: dict[tuple[str, int, int], set[str]] = defaultdict(set)
    for clip_dir in clip_dirs:
        audit_clip(clip_dir, root, plan_index, args.require_plan, audit, first_frames, args)

    for key, hashes in sorted(first_frames.items()):
        if len(hashes) > 1:
            audit.warning(
                "global",
                "first_frame_hash",
                f"{key[0]} {key[1]}x{key[2]}: {len(hashes)} distinct neutral first-frame images "
                "(non-deterministic render or non-neutral starts)",
            )

    manifest_results = check_manifests(args.manifest, root, audit)
    report = build_report(root, audit, args.manifest, manifest_results, len(plan_index))
    extras = []
    if args.regions:
        extras.append("- regions.npz: keys/dtype/shape (T,4), finite, x0<x1 & y0<y1, range, "
                      "centres inside head box, meta.regions.sha256; head box inside the picture (warning)")
    if args.expect_resolution is not None:
        extras.append(f"- every clip resolution == {args.expect_resolution}")
    if args.expect_scene_version is not None:
        extras.append(f"- every clip scene_version == `{args.expect_scene_version}`")
    if extras:
        nl = chr(10)
        block = nl + "## Opt-in checks" + nl + nl + nl.join(extras) + nl + nl + "## Errors"
        report = report.replace(nl + "## Errors", block, 1)

    print(
        f"audited {len(audit.clips)} clips: {len(audit.errors)} errors, "
        f"{len(audit.warnings)} warnings"
    )
    for record in audit.errors[:20]:
        print(f"  ERROR {record['clip']} [{record['check']}] {record['detail']}")
    if len(audit.errors) > 20:
        print(f"  ... {len(audit.errors) - 20} more errors")

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report, encoding="utf-8")
        print(f"report: {args.report}")
    return 1 if audit.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
