"""Export a Motion State v0 clip to the browser viewer's JSON format.

Examples:
    python -m tools.export_motion_clip data/pool512/combo_test/combo_000037
    python -m tools.export_motion_clip path/to/params.npz --out clip.json

The viewer accepts either this file or a bare float32[18] JSON array.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sru.rig.motion import DIM_NAMES, MOTION_VERSION, clamp_motion, validate_motion  # noqa: E402



def resolve_params(path: Path) -> tuple[Path, Path]:
    """Return (params.npz, clip_dir)."""
    path = path.resolve()
    if path.is_dir():
        params = path / "params.npz"
        if not params.is_file():
            raise SystemExit(f"{path}: params.npz not found")
        return params, path
    if path.is_file():
        return path, path.parent
    raise SystemExit(f"{path}: not found")


def read_fps(clip_dir: Path, fallback: float) -> float:
    meta = clip_dir / "meta.json"
    if meta.is_file():
        try:
            data = json.loads(meta.read_text(encoding="utf-8"))
            value = float(data.get("fps", fallback))
            if value > 0:
                return value
        except (OSError, ValueError, TypeError):
            pass
    return fallback


def export_clip(clip_path: Path, out_path: Path, fps: float | None = None) -> dict:
    params_path, clip_dir = resolve_params(clip_path)
    with np.load(params_path) as data:
        if "motion" not in data:
            raise SystemExit(f"{params_path}: missing 'motion' key")
        motion = np.asarray(data["motion"], dtype=np.float32)

    if motion.ndim != 2 or motion.shape[1] != len(DIM_NAMES):
        raise SystemExit(f"{params_path}: expected (T, {len(DIM_NAMES)}), got {motion.shape}")
    validate_motion(motion)
    motion = clamp_motion(motion)

    clip_fps = float(fps) if fps else read_fps(clip_dir, 24.0)
    payload = {
        "version": MOTION_VERSION,
        "type": "motion-state-v0",
        "source": clip_path.as_posix(),
        "clip": clip_dir.name,
        "fps": clip_fps,
        "num_frames": int(motion.shape[0]),
        "duration_s": round(motion.shape[0] / clip_fps, 4),
        "dims": list(DIM_NAMES),
        "motion": np.round(motion, 6).tolist(),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path, help="clip directory or params.npz")
    parser.add_argument("--out", type=Path, help="output JSON (default: <clip>.motion.json)")
    parser.add_argument("--fps", type=float, help="override fps (default: meta.json or 24)")
    args = parser.parse_args(argv)

    clip_path = args.clip
    out = args.out
    if out is None:
        name = clip_path.name if clip_path.is_dir() else clip_path.stem
        out = Path("tmp") / "viewer_clips" / f"{name}.motion.json"

    payload = export_clip(clip_path, out, args.fps)
    print(
        f"wrote {out} ({payload['num_frames']} frames, {payload['fps']:g} fps, "
        f"{payload['duration_s']:g}s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
