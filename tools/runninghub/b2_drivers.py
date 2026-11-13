"""Generate the four B2 teacher drivers (1 s / 24 fps / 512 / b1_closeup).

Drivers
-------
b2_head_turn   head_yaw 0 -> +0.9 -> 0 -> -0.5 -> 0 (+ small head_pitch)
b2_expression  blink + brow + mouth open / smile / O-U / pressed lips, 3 beats
b2_camera      cam_orbit_x 0 -> +0.8 -> 0, cam_orbit_y 0 -> +0.5 -> 0,
               cam_distance 0 -> +0.5 -> 0; neutral head/expression
b2_orbit       neutral pose, 24 azimuths x 15 deg, background hidden

Motion clips are rendered with scripts/render_clip_fast.py (same renderer as
the training corpus).  b2_orbit uses blender/render_orbit.py with the new
--framing option.  Every driver is encoded to a 24-frame 24 fps mp4 for the
H3 Ref2VA motion reference.

Outputs (all under data/teacher/b2/drivers/):
    <name>/plan.json          recipe (ClipPlan for the motion clips)
    <name>/motion.npz         (24, 18) motion + velocity + frame/time
    <name>/frames/000000.png  24 x 512 x 512 RGB
    <name>/meta.json          render meta (camera override, hashes)
    <name>_1s.mp4             24 fps motion reference for H3

Usage:
    .venv/Scripts/python.exe tools/runninghub/b2_drivers.py
    .venv/Scripts/python.exe tools/runninghub/b2_drivers.py --only b2_head_turn --force
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nru.motion import DIM_INDEX, NUM_DIMS, clamp_motion  # noqa: E402
from nru.sampling import ClipPlan, save_clip_arrays  # noqa: E402

BLENDER = Path("D:/Tools/blender-4.5.16-windows-x64/blender.exe")
DRIVERS = ROOT / "data" / "teacher" / "b2" / "drivers"
FPS = 24
FRAMES = 24
RESOLUTION = 512
FRAMING = "b1_closeup"
SAMPLES = 8
SEED = 20261112
NAMES = ("b2_head_turn", "b2_expression", "b2_camera", "b2_orbit")


# ---------------------------------------------------------------------------
# Motion construction
# ---------------------------------------------------------------------------
def _minjerk(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def keyed_curve(num_frames: int, keys: list[tuple[int, float]]) -> np.ndarray:
    """Piecewise min-jerk through (frame, value) keys; flat outside the keys."""
    keys = sorted(keys)
    out = np.full(num_frames, float(keys[0][1]), dtype=np.float32)
    for (f0, v0), (f1, v1) in zip(keys, keys[1:]):
        if f1 <= f0:
            continue
        mask = np.arange(num_frames)
        sel = (mask >= f0) & (mask <= f1)
        u = (mask[sel] - f0) / float(f1 - f0)
        out[sel] = float(v0) + (float(v1) - float(v0)) * _minjerk(u)
        out[mask > f1] = float(v1)
    return out


def motion_from_curves(curves: dict[str, list[tuple[int, float]]], num_frames: int) -> np.ndarray:
    motion = np.zeros((num_frames, NUM_DIMS), dtype=np.float32)
    for name, keys in curves.items():
        motion[:, DIM_INDEX[name]] = keyed_curve(num_frames, keys)
    return clamp_motion(motion)


def head_turn_curves(num_frames: int, scale: float = 1.0) -> dict[str, list[tuple[int, float]]]:
    """Neutral -> right -> neutral -> left -> neutral, min-jerk."""
    last = num_frames - 1
    return {
        "head_yaw": [(0, 0.0), (round(0.26 * last), 0.9 * scale),
                     (round(0.52 * last), 0.0), (round(0.78 * last), -0.5 * scale),
                     (last, 0.0)],
        "head_pitch": [(0, 0.0), (round(0.26 * last), 0.12 * scale),
                       (round(0.52 * last), 0.0), (round(0.78 * last), -0.06 * scale),
                       (last, 0.0)],
    }


def expression_curves(num_frames: int) -> dict[str, list[tuple[int, float]]]:
    """Three strong beats: blink+surprise, smile, O->U->pressed lips."""
    return {
        # beat 1: blink at 3-4, brows up 5-8, mouth open 6-8
        "eye_blink_l": [(0, 0.0), (2, 0.0), (3, 1.0), (4, 1.0), (5, 0.0), (23, 0.0)],
        "eye_blink_r": [(0, 0.0), (2, 0.0), (3, 1.0), (4, 1.0), (5, 0.0), (23, 0.0)],
        "brow_raise": [(0, 0.0), (3, 0.0), (5, 0.9), (8, 0.9), (9, 0.0), (23, 0.0)],
        "mouth_open": [(0, 0.0), (4, 0.0), (6, 0.7), (8, 0.7), (9, 0.0), (23, 0.0)],
        # beat 2: smile 12-15
        "mouth_smile": [(0, 0.0), (10, 0.0), (12, 0.95), (15, 0.95), (16, 0.0), (23, 0.0)],
        # beat 3: O 17-19, U 21-22, then press (mouth_close)
        "mouth_o": [(0, 0.0), (16, 0.0), (17, 0.9), (19, 0.9), (20, 0.0), (23, 0.0)],
        "mouth_u": [(0, 0.0), (20, 0.0), (21, 0.9), (22, 0.9), (23, 0.0)],
        "mouth_close": [(0, 0.0), (22, 0.0), (23, 0.85)],
        "brow_furrow": [(0, 0.0), (18, 0.0), (19, 0.6), (21, 0.6), (22, 0.0), (23, 0.0)],
    }


def camera_curves(num_frames: int) -> dict[str, list[tuple[int, float]]]:
    """Orbit right/up and pull back, then return; head/face stay neutral."""
    return {
        "cam_orbit_x": [(0, 0.0), (8, 0.0), (10, 0.8), (18, 0.8), (23, 0.0)],
        "cam_orbit_y": [(0, 0.0), (8, 0.0), (11, 0.5), (18, 0.5), (23, 0.0)],
        "cam_distance": [(0, 0.0), (8, 0.0), (12, 0.5), (18, 0.5), (23, 0.0)],
    }


CURVES = {
    "b2_head_turn": head_turn_curves,
    "b2_expression": expression_curves,
    "b2_camera": camera_curves,
}


def make_plan(name: str, motion: np.ndarray) -> ClipPlan:
    active = [i for i in range(NUM_DIMS) if float(np.max(np.abs(motion[:, i]))) > 1e-6]
    amplitudes = []
    for i in active:
        peak = int(np.argmax(np.abs(motion[:, i])))
        amplitudes.append(float(motion[peak, i]))
    return ClipPlan(
        clip_id=f"teacher/b2/{name}",
        seed=SEED,
        split="teacher",
        active_dims=active,
        amplitudes=amplitudes,
        num_frames=len(motion),
        fps=FPS,
        camera_enabled=any(i >= 15 for i in active),
        style="external",
        notes="B2 teacher driver; hand-authored keyframes (min-jerk), starts neutral",
        version="0.1.0",
        extra={"framing": FRAMING, "resolution": RESOLUTION, "role": "H3 motion reference"},
    )


# ---------------------------------------------------------------------------
# Render / encode
# ---------------------------------------------------------------------------
def _run(cmd: list[str], log: Path | None = None) -> None:
    print("$", " ".join(str(c) for c in cmd))
    if log is None:
        subprocess.run([str(c) for c in cmd], cwd=ROOT, check=True)
        return
    with log.open("w", encoding="utf-8") as fh:
        proc = subprocess.run([str(c) for c in cmd], cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
    print(log.read_text(encoding="utf-8", errors="replace")[-2500:])
    if proc.returncode != 0:
        raise SystemExit(f"command failed ({proc.returncode}); see {log}")


def encode(frames_dir: Path, out_path: Path, frames: int = FRAMES) -> None:
    import imageio_ffmpeg

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    _run([
        ffmpeg, "-y", "-framerate", str(FPS), "-i", str(frames_dir / "%06d.png"),
        "-frames:v", str(frames), "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "18", "-movflags", "+faststart", str(out_path),
    ])


def render_motion_driver(name: str, motion: np.ndarray, force: bool) -> Path:
    out_dir = DRIVERS / name
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = make_plan(name, motion)
    (out_dir / "plan.json").write_text(plan.to_json() + "\n", encoding="utf-8")
    save_clip_arrays(out_dir / "motion.npz", motion, fps=FPS)
    assert motion.shape == (FRAMES, NUM_DIMS)
    assert np.allclose(motion[0], 0.0)

    rel_out = out_dir.relative_to(ROOT).as_posix()
    rel_motion = (out_dir / "motion.npz").relative_to(ROOT).as_posix()
    cmd = [
        str(BLENDER), "-b", "assets/grey_model_fast.blend",
        "-P", "scripts/render_clip_fast.py", "--",
        "--motion-npz", rel_motion, "--out-dir", rel_out,
        "--resolution", str(RESOLUTION), "--framing", FRAMING,
        "--samples", str(SAMPLES), "--start", "0", "--end", str(FRAMES - 1),
        "--clip-id", f"teacher/b2/{name}", "--split", "teacher",
        "--source", "procedural", "--seed", str(SEED),
    ]
    if force:
        for f in (out_dir / "frames").glob("*.png"):
            f.unlink()
    _run(cmd, log=out_dir / "render.log")

    frames = sorted((out_dir / "frames").glob("*.png"))
    if len(frames) != FRAMES:
        raise SystemExit(f"{name}: expected {FRAMES} frames, found {len(frames)}")
    mp4 = DRIVERS / f"{name}_1s.mp4"
    encode(out_dir / "frames", mp4)
    print(f"{name}: {len(frames)} frames -> {mp4.relative_to(ROOT)}")
    return mp4


def render_orbit(force: bool) -> Path:
    name = "b2_orbit"
    out_dir = DRIVERS / name
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = {
        "clip_id": f"teacher/b2/{name}",
        "kind": "orbit",
        "seed": SEED,
        "split": "teacher",
        "num_frames": FRAMES,
        "fps": FPS,
        "resolution": RESOLUTION,
        "framing": FRAMING,
        "azimuths": 24,
        "azimuth_step_deg": 15.0,
        "elevations_deg": [0.0],
        "background": "hidden",
        "motion": "zeros (neutral pose / expression)",
        "notes": "360-degree neutral orbit, 15 deg per frame, encoded at 24 fps",
    }
    (out_dir / "plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n",
                                        encoding="utf-8")
    rel_out = out_dir.relative_to(ROOT).as_posix()
    cmd = [
        str(BLENDER), "-b", "assets/grey_model.blend",
        "-P", "blender/render_orbit.py", "--",
        "--out", rel_out, "--resolution", str(RESOLUTION),
        "--samples", "16", "--azimuths", "24", "--elevations", "0",
        "--framing", FRAMING,
    ]
    if force:
        cmd.append("--force")
    _run(cmd, log=out_dir / "render.log")

    views = sorted((out_dir / "views").glob("*.png"))
    if len(views) != FRAMES:
        raise SystemExit(f"{name}: expected {FRAMES} views, found {len(views)}")
    mp4 = DRIVERS / f"{name}_1s.mp4"
    encode(out_dir / "views", mp4)
    print(f"{name}: {len(views)} views -> {mp4.relative_to(ROOT)}")
    return mp4


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default=None,
                        help=f"comma separated subset of {', '.join(NAMES)}")
    parser.add_argument("--force", action="store_true", help="re-render existing frames/views")
    args = parser.parse_args()

    todo = list(NAMES)
    if args.only:
        todo = [n.strip() for n in args.only.split(",") if n.strip()]
        bad = [n for n in todo if n not in NAMES]
        if bad:
            raise SystemExit(f"unknown driver(s): {bad}")

    DRIVERS.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name in todo:
        if name == "b2_orbit":
            mp4 = render_orbit(args.force)
            summary[name] = {"mp4": mp4.relative_to(ROOT).as_posix(), "frames": FRAMES}
            continue
        motion = motion_from_curves(CURVES[name](FRAMES), FRAMES)
        mp4 = render_motion_driver(name, motion, args.force)
        summary[name] = {
            "mp4": mp4.relative_to(ROOT).as_posix(),
            "frames": FRAMES,
            "peak_dims": {k: float(np.max(np.abs(motion[:, DIM_INDEX[k]])))
                          for k in [d for d in DIM_INDEX if np.abs(motion[:, DIM_INDEX[d]]).max() > 0]},
        }
    (DRIVERS / "b2_drivers_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("summary:", json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
