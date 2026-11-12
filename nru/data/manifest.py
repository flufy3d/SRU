"""Dataset manifests for NRU clips.

A manifest is a JSON document that pins every byte of a clip set:

* per-clip SHA256 for ``meta.json``, ``params.npz``, all frame PNGs and all
  mask PNGs (the frame/mask hashes are aggregate digests over ordered files);
* one combined ``sha256`` per clip for quick comparisons;
* counts, fps, resolution and total frames.

All file reads are chunked, so multi-gigabyte clip pools never have to fit in
memory.  ``verify_manifest`` recomputes every digest and returns a list of
human-readable errors (empty list means the manifest is valid).
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

MANIFEST_VERSION = "0.1.0"
CHUNK_SIZE = 1024 * 1024

_PNG_SUFFIX = ".png"


def utc_now() -> str:
    """ISO-8601 UTC timestamp with a stable ``Z`` suffix."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha256_file(path: str | Path, chunk_size: int = CHUNK_SIZE) -> str:
    """SHA256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_ordered_files(items: Iterable[tuple[str, Path]], chunk_size: int = CHUNK_SIZE) -> str:
    """Aggregate digest over ``(relative_name, path)`` pairs.

    The digest is independent of the host filesystem: names are hashed in the
    given order with a NUL separator and each file contributes its own SHA256.
    """
    digest = hashlib.sha256()
    for name, path in items:
        digest.update(name.replace("\\", "/").encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(path, chunk_size=chunk_size).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _png_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted((p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == _PNG_SUFFIX),
                  key=lambda p: p.name)


def _relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.name


def _find_clip_dirs(root: Path) -> list[Path]:
    """Find clip directories (dirs containing ``meta.json``), sorted by path."""
    if (root / "meta.json").is_file():
        return [root]
    candidates = [p.parent for p in root.rglob("meta.json") if p.is_file()]
    # A nested clip could contain another clip in theory; keep every meta dir.
    return sorted(set(candidates), key=lambda p: p.as_posix())


def _read_meta(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: meta.json must contain an object")
    return data


def _params_num_frames(path: Path) -> int | None:
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as npz:
            motion = npz["motion"]
            return int(motion.shape[0])
    except Exception:
        return None


def _resolution(meta: Mapping[str, Any]) -> list[int] | None:
    value = meta.get("resolution")
    if isinstance(value, (list, tuple)) and len(value) == 2:
        try:
            return [int(value[0]), int(value[1])]
        except (TypeError, ValueError):
            return None
    return None


def clip_sha256(entry: Mapping[str, Any]) -> str:
    """Combined digest of the four component digests of one clip."""
    digest = hashlib.sha256()
    for key in ("meta_sha256", "params_sha256", "frames_sha256", "mask_sha256"):
        digest.update(f"{key}={entry.get(key, '')}\n".encode("utf-8"))
    return digest.hexdigest()


def build_manifest(root: str | Path, name: str, extra: Mapping[str, Any] | None = None) -> dict:
    """Scan ``root`` for clips and return a manifest dict.

    ``root`` may be a pool root (``data/pool``), a split root
    (``data/pool/train``) or a single clip directory.  Clip entries store the
    path relative to ``root`` so manifests stay portable.
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"manifest root does not exist: {root}")

    clips: list[dict[str, Any]] = []
    for clip_dir in _find_clip_dirs(root):
        meta_path = clip_dir / "meta.json"
        params_path = clip_dir / "params.npz"
        if not params_path.is_file():
            raise FileNotFoundError(f"{clip_dir}: missing params.npz")

        meta = _read_meta(meta_path)
        rel = _relative(clip_dir, root)
        clip_id = str(meta.get("clip_id") or (rel if rel != "." else clip_dir.name))

        num_frames = int(meta.get("num_frames", 0) or 0)
        params_frames = _params_num_frames(params_path)
        if params_frames is not None:
            num_frames = params_frames

        frame_paths = _png_files(clip_dir / "frames")
        mask_paths = _png_files(clip_dir / "masks")

        frames_sha = _sha256_ordered_files((p.name, p) for p in frame_paths)
        mask_sha = _sha256_ordered_files((p.name, p) for p in mask_paths)

        entry: dict[str, Any] = {
            "clip_id": clip_id,
            "path": rel,
            "split": meta.get("split"),
            "source": meta.get("source"),
            "fps": meta.get("fps"),
            "num_frames": num_frames,
            "resolution": _resolution(meta),
            "meta_sha256": sha256_file(meta_path),
            "params_sha256": sha256_file(params_path),
            "frames": len(frame_paths),
            "masks": len(mask_paths),
            "frames_sha256": frames_sha,
            "mask_sha256": mask_sha,
        }
        entry["sha256"] = clip_sha256(entry)
        clips.append(entry)

    clips.sort(key=lambda c: (c["path"], c["clip_id"]))

    top: dict[str, Any] = {
        "name": name,
        "version": MANIFEST_VERSION,
        "created": utc_now(),
        "fps": None,
        "num_frames": None,
        "resolution": None,
        "clips": clips,
        "total_clips": len(clips),
        "total_frames": int(sum(int(c.get("num_frames") or 0) for c in clips)),
    }
    if extra:
        for key, value in dict(extra).items():
            if key in {"clips", "total_clips", "total_frames"}:
                raise ValueError(f"extra may not override reserved manifest key {key!r}")
            top[key] = value

    if clips:
        fps_values = {c["fps"] for c in clips if c["fps"] is not None}
        frame_values = {c["num_frames"] for c in clips if c["num_frames"] is not None}
        res_values = {tuple(c["resolution"]) for c in clips if c["resolution"] is not None}
        top["fps"] = sorted(fps_values)[0] if len(fps_values) == 1 else sorted(fps_values)
        top["num_frames"] = sorted(frame_values)[0] if len(frame_values) == 1 else sorted(frame_values)
        top["resolution"] = list(next(iter(res_values))) if len(res_values) == 1 else None

    # Recompute the combined per-clip digest after extras in case a caller
    # supplied component hashes directly; normally this is a no-op.
    for entry in clips:
        entry["sha256"] = clip_sha256(entry)
    return top


def save_manifest(manifest: Mapping[str, Any], path: str | Path) -> None:
    """Write a manifest atomically (``.tmp`` then ``replace``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(dict(manifest), fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    tmp.replace(path)


def load_manifest(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: manifest must contain an object")
    return data


def _safe_clip_dir(root: Path, entry: Mapping[str, Any]) -> tuple[Path | None, str | None]:
    raw = entry.get("path")
    if raw in (None, ""):
        raw = entry.get("clip_id")
    if not isinstance(raw, str) or not raw:
        return None, "clip entry has neither 'path' nor 'clip_id'"
    candidate = (root / raw).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError:
        return None, f"clip path escapes manifest root: {raw}"
    return candidate, None


def verify_manifest(manifest: Mapping[str, Any], root: str | Path) -> list[str]:
    """Verify every file referenced by ``manifest`` against ``root``.

    Returns an error list; an empty list means the manifest matches the bytes
    on disk.  Hashes are streamed, so this is safe for large pools.
    """
    errors: list[str] = []
    root = Path(root)
    if not root.is_dir():
        return [f"manifest root does not exist: {root}"]

    clips = manifest.get("clips")
    if not isinstance(clips, list):
        return ["manifest has no 'clips' list"]

    seen_paths: set[str] = set()
    seen_ids: set[str] = set()
    total_frames = 0
    fps_values: set[Any] = set()
    frame_values: set[Any] = set()
    res_values: set[tuple[int, ...]] = set()

    for index, entry in enumerate(clips):
        if not isinstance(entry, Mapping):
            errors.append(f"clips[{index}]: entry is not an object")
            continue
        clip_id = str(entry.get("clip_id") or f"clips[{index}]")
        prefix = f"{clip_id}: "
        if clip_id in seen_ids:
            errors.append(prefix + "duplicate clip_id")
        seen_ids.add(clip_id)

        clip_dir, path_error = _safe_clip_dir(root, entry)
        if path_error:
            errors.append(prefix + path_error)
            continue
        assert clip_dir is not None
        rel = _relative(clip_dir, root)
        if rel in seen_paths:
            errors.append(prefix + f"duplicate clip path {rel}")
        seen_paths.add(rel)

        if not clip_dir.is_dir():
            errors.append(prefix + f"clip directory missing: {rel}")
            continue

        meta_path = clip_dir / "meta.json"
        params_path = clip_dir / "params.npz"
        if not meta_path.is_file():
            errors.append(prefix + "missing meta.json")
        elif entry.get("meta_sha256") and sha256_file(meta_path) != entry["meta_sha256"]:
            errors.append(prefix + "meta.json SHA256 mismatch")

        if not params_path.is_file():
            errors.append(prefix + "missing params.npz")
        elif entry.get("params_sha256") and sha256_file(params_path) != entry["params_sha256"]:
            errors.append(prefix + "params.npz SHA256 mismatch")

        num_frames = entry.get("num_frames")
        try:
            num_frames = int(num_frames)
        except (TypeError, ValueError):
            errors.append(prefix + "invalid num_frames")
            num_frames = None

        frame_paths = _png_files(clip_dir / "frames")
        mask_paths = _png_files(clip_dir / "masks")

        if num_frames is not None:
            total_frames += num_frames
            frame_values.add(num_frames)
            expected_names = [f"{i:06d}.png" for i in range(num_frames)]
            actual_names = [p.name for p in frame_paths]
            if actual_names != expected_names:
                missing = sorted(set(expected_names) - set(actual_names))
                extra = sorted(set(actual_names) - set(expected_names))
                detail = []
                if missing:
                    detail.append(f"missing {missing[:5]}")
                if extra:
                    detail.append(f"unexpected {extra[:5]}")
                if not missing and not extra:
                    detail.append("frame filenames are not continuous from 000000")
                errors.append(prefix + "frame files mismatch: " + ", ".join(detail))
            if entry.get("frames") is not None and int(entry["frames"]) != len(frame_paths):
                errors.append(prefix + f"frame count mismatch: manifest={entry['frames']} disk={len(frame_paths)}")
            if entry.get("masks") not in (None, 0) or mask_paths:
                if actual_names and [p.name for p in mask_paths] != expected_names:
                    errors.append(prefix + "mask files do not mirror frame filenames")
                if entry.get("masks") is not None and int(entry["masks"]) != len(mask_paths):
                    errors.append(prefix + f"mask count mismatch: manifest={entry['masks']} disk={len(mask_paths)}")

        if entry.get("frames_sha256"):
            actual = _sha256_ordered_files((p.name, p) for p in frame_paths)
            if actual != entry["frames_sha256"]:
                errors.append(prefix + "frames SHA256 mismatch")
        if entry.get("mask_sha256") and mask_paths:
            actual = _sha256_ordered_files((p.name, p) for p in mask_paths)
            if actual != entry["mask_sha256"]:
                errors.append(prefix + "mask SHA256 mismatch")

        if entry.get("sha256") and clip_sha256(entry) != entry["sha256"]:
            errors.append(prefix + "combined clip SHA256 mismatch")

        meta: dict[str, Any] | None = None
        if meta_path.is_file():
            try:
                meta = _read_meta(meta_path)
            except Exception as exc:  # noqa: BLE001 - report malformed metadata
                errors.append(prefix + f"cannot read meta.json: {exc}")
            if meta is not None:
                if meta.get("clip_id") not in (None, clip_id):
                    errors.append(prefix + f"meta clip_id {meta.get('clip_id')!r} != manifest {clip_id!r}")
                if meta.get("fps") is not None:
                    fps_values.add(meta["fps"])
                if num_frames is not None and meta.get("num_frames") is not None and int(meta["num_frames"]) != num_frames:
                    errors.append(prefix + f"meta num_frames {meta['num_frames']} != {num_frames}")
                res = _resolution(meta)
                if res is not None:
                    res_values.add(tuple(res))

        if params_path.is_file() and num_frames is not None:
            try:
                with np.load(params_path, allow_pickle=False) as npz:
                    motion = npz["motion"]
                if motion.ndim != 2 or motion.shape[0] != num_frames:
                    errors.append(prefix + f"params motion shape {motion.shape} != ({num_frames}, 18)")
                elif motion.shape[1] != 18:
                    errors.append(prefix + f"params motion has {motion.shape[1]} dims, expected 18")
            except Exception as exc:  # noqa: BLE001 - report corrupt params
                errors.append(prefix + f"cannot read params.npz: {exc}")

    try:
        declared_clips = int(manifest.get("total_clips"))
    except (TypeError, ValueError):
        declared_clips = None
    if declared_clips is not None and declared_clips != len(clips):
        errors.append(f"total_clips mismatch: manifest={declared_clips} entries={len(clips)}")

    try:
        declared_frames = int(manifest.get("total_frames"))
    except (TypeError, ValueError):
        declared_frames = None
    if declared_frames is not None and declared_frames != total_frames:
        errors.append(f"total_frames mismatch: manifest={declared_frames} clips sum={total_frames}")

    if len(fps_values) > 1:
        errors.append(f"clips use inconsistent fps: {sorted(fps_values)}")
    if len(frame_values) > 1:
        errors.append(f"clips use inconsistent num_frames: {sorted(frame_values)}")
    if len(res_values) > 1:
        errors.append(f"clips use inconsistent resolution: {sorted(res_values)}")

    return errors
