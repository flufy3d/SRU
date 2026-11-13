"""B2 controlled-test drivers: 2 s head-turn and 5 s flat skin-tone proxy.

Not part of the four B2 drivers.  Used only for the H3 pairing-length tests.

Outputs (data/teacher/b2/drivers/):
    b2_head_turn_2s/           48 frames, motion = one 2 s head turn
    b2_head_turn_2s.mp4
    b2_head_turn_proxy_5s/     120 frames, 5 head-turn cycles of varying size,
                               rendered with blender/render_clip_skinproxy.py
    b2_head_turn_proxy_5s.mp4
    b2_camera_proxy_1s/        24 frames, camera motion, skin-tone material
    b2_camera_proxy_1s.mp4     (extra diagnostic: does colour stop the copy?)

Usage:
    .venv/Scripts/python.exe tools/runninghub/b2_test_drivers.py
    .venv/Scripts/python.exe tools/runninghub/b2_test_drivers.py --only b2_head_turn_2s
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "runninghub"))

from nru.motion import NUM_DIMS  # noqa: E402
from nru.sampling import save_clip_arrays  # noqa: E402
import b2_drivers as bd  # noqa: E402

NAMES = ("b2_head_turn_2s", "b2_head_turn_proxy_5s", "b2_camera_proxy_1s")


def head_turn_2s() -> np.ndarray:
    return bd.motion_from_curves(bd.head_turn_curves(48), 48)


def head_turn_proxy_5s() -> np.ndarray:
    """Five 1 s head-turn cycles with different amplitudes (120 frames)."""
    scales = [1.0, 0.8, 0.95, 0.7, 1.0]
    parts = [bd.motion_from_curves(bd.head_turn_curves(24, s), 24) for s in scales]
    motion = np.concatenate(parts, axis=0).astype(np.float32)
    assert motion.shape == (120, NUM_DIMS)
    return motion


def render(name: str, motion: np.ndarray, script: str, force: bool) -> Path:
    out_dir = bd.DRIVERS / name
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = bd.make_plan(name, motion)
    plan.notes = ("B2 pairing-length test driver; " +
                  ("2 s head turn" if name.endswith("2s") else
                   "5 s proxy with flat skin-tone material (eyes/brows/teeth kept)"))
    (out_dir / "plan.json").write_text(plan.to_json() + "\n", encoding="utf-8")
    save_clip_arrays(out_dir / "motion.npz", motion, fps=bd.FPS)

    rel_out = out_dir.relative_to(ROOT).as_posix()
    rel_motion = (out_dir / "motion.npz").relative_to(ROOT).as_posix()
    cmd = [
        str(bd.BLENDER), "-b", "assets/grey_model_fast.blend",
        "-P", script, "--",
        "--motion-npz", rel_motion, "--out-dir", rel_out,
        "--resolution", str(bd.RESOLUTION), "--framing", bd.FRAMING,
        "--samples", str(bd.SAMPLES), "--start", "0", "--end", str(len(motion) - 1),
        "--clip-id", f"teacher/b2/{name}", "--split", "teacher",
        "--source", "procedural", "--seed", str(bd.SEED),
    ]
    if force:
        for f in (out_dir / "frames").glob("*.png"):
            f.unlink()
    bd._run(cmd, log=out_dir / "render.log")

    frames = sorted((out_dir / "frames").glob("*.png"))
    if len(frames) != len(motion):
        raise SystemExit(f"{name}: expected {len(motion)} frames, found {len(frames)}")
    mp4 = bd.DRIVERS / f"{name}.mp4"
    bd.encode(out_dir / "frames", mp4, frames=len(motion))
    print(f"{name}: {len(frames)} frames -> {mp4.relative_to(ROOT)}")
    assert np.allclose(motion[0], 0.0)
    return mp4


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default=None, help=f"comma separated subset of {', '.join(NAMES)}")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    todo = list(NAMES)
    if args.only:
        todo = [n.strip() for n in args.only.split(",") if n.strip()]
        bad = [n for n in todo if n not in NAMES]
        if bad:
            raise SystemExit(f"unknown test driver(s): {bad}")

    for name in todo:
        if name == "b2_head_turn_2s":
            render(name, head_turn_2s(), "scripts/render_clip_fast.py", args.force)
        elif name == "b2_head_turn_proxy_5s":
            render(name, head_turn_proxy_5s(), "blender/render_clip_skinproxy.py", args.force)
        else:
            render(name, bd.motion_from_curves(bd.camera_curves(24), 24),
                   "blender/render_clip_skinproxy.py", args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
