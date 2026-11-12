"""Render a deterministic Motion State v0 clip from assets/grey_model.blend.

Usage:
    blender -b assets/grey_model.blend -P blender/render_clip.py -- \
        --seed 123 --out-dir tmp/clip_000123 --frames 120 --fps 24 \
        --resolution 256 --mask [--plan-json path] [--motion-npz path] \
        [--start 0 --end 119]

Outputs:
    frames/000000.png ...   RGB 8-bit
    masks/000000.png ...    gray 8-bit (alpha of a character-only render)
    params.npz              motion/velocity/frame/time
    meta.json               data-format-v0.md metadata
    plan.json               ClipPlan used for this clip
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import nru_blender as nb  # noqa: E402
from nru.motion import NUM_DIMS, clamp_motion  # noqa: E402
from nru.sampling import ClipPlan, generate_motion, make_plan  # noqa: E402


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--mask", action="store_true", help="also render masks/")
    parser.add_argument("--plan-json", type=Path, default=None)
    parser.add_argument("--motion-npz", type=Path, default=None)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--clip-id", type=str, default=None)
    parser.add_argument("--split", type=str, default=None,
                        help="defaults to the plan split, or 'train' for seed mode")
    parser.add_argument("--source", type=str, default="procedural",
                        choices=["procedural", "mocap", "combo"])
    # --- opt-in extensions (absent => stock 256 behaviour, v0 meta) ---
    parser.add_argument("--framing", type=str, default=None,
                        help="named camera framing override: tight512 | b1_closeup")
    parser.add_argument("--sensor-width", type=float, default=None,
                        help="override camera sensor width in mm (crop-zoom)")
    parser.add_argument("--shift-x", type=float, default=None, help="override lens shift_x")
    parser.add_argument("--shift-y", type=float, default=None, help="override lens shift_y")
    parser.add_argument("--regions", action="store_true",
                        help="also write regions.npz (projected head/face/eye/mouth boxes)")
    return parser.parse_args(argv)


def load_clip(args) -> tuple[np.ndarray, ClipPlan, int]:
    """Return motion, plan, fps."""
    fps = int(args.fps)
    seed = int(args.seed)
    plan = None
    out_dir = nb.resolve_path(args.out_dir)
    split = args.split or "train"

    if args.plan_json is not None:
        plan = ClipPlan.from_json(nb.resolve_path(args.plan_json).read_text(encoding="utf-8"))
    elif args.motion_npz is not None:
        candidate = nb.resolve_path(args.motion_npz).with_name("plan.json")
        if candidate.exists():
            plan = ClipPlan.from_json(candidate.read_text(encoding="utf-8"))
        else:
            candidate = out_dir / "plan.json"
            if candidate.exists():
                plan = ClipPlan.from_json(candidate.read_text(encoding="utf-8"))

    if args.motion_npz is not None:
        motion, _ = nb.read_motion_npz(nb.resolve_path(args.motion_npz))
        if motion.ndim != 2 or motion.shape[1] != NUM_DIMS:
            raise ValueError(f"motion npz must be (T,{NUM_DIMS}), got {motion.shape}")
        motion = clamp_motion(motion)
        if plan is None:
            active = [i for i in range(NUM_DIMS) if float(np.max(np.abs(motion[:, i]))) > 1e-6]
            amplitudes = []
            for i in active:
                peak = int(np.argmax(np.abs(motion[:, i])))
                amplitudes.append(float(motion[peak, i]))
            plan = ClipPlan(
                clip_id=args.clip_id or f"{split}/{out_dir.name}",
                seed=seed,
                split=split,
                active_dims=active,
                amplitudes=amplitudes,
                num_frames=len(motion),
                fps=fps,
                camera_enabled=any(i >= 15 for i in active),
                style="external",
                notes="reconstructed from motion npz",
            )
    else:
        if plan is not None:
            motion = generate_motion(plan)
        else:
            clip_id = args.clip_id or f"{split}/{out_dir.name}"
            plan = make_plan(
                clip_id=clip_id,
                seed=seed,
                split=split,
                num_frames=int(args.frames),
                fps=fps,
            )
            motion = generate_motion(plan)

    motion = clamp_motion(np.asarray(motion, dtype=np.float32))
    if args.motion_npz is None and args.plan_json is None and len(motion) != int(args.frames):
        print(f"WARN: --frames {args.frames} != generated length {len(motion)}; using {len(motion)}")
    if plan.fps != fps:
        print(f"WARN: plan fps {plan.fps} != --fps {fps}; using {fps}")
    if plan.num_frames != len(motion):
        plan.num_frames = len(motion)
    return motion, plan, fps


def main() -> int:
    args = parse_args()
    scene = bpy.context.scene
    if not scene.get("nru_scene_version"):
        raise RuntimeError("this script must be run on assets/grey_model.blend")

    motion, plan, fps = load_clip(args)
    split = args.split or plan.split
    plan.split = split
    extra = {}
    override = nb.set_camera_override(
        scene, framing=args.framing, sensor_width=args.sensor_width,
        shift_x=args.shift_x, shift_y=args.shift_y)
    if override:
        print("nru render_clip: camera override " + str(override))
    if override or args.regions:
        extra["extra_meta"] = {"render_samples": int(args.samples)}
    if args.regions:
        extra["regions"] = True
    nb.render_clip_arrays(
        scene,
        nb.find_rig(),
        motion,
        plan,
        out_dir=args.out_dir,
        fps=fps,
        resolution=int(args.resolution),
        samples=int(args.samples),
        mask=bool(args.mask),
        start=int(args.start),
        end=args.end,
        clip_id=args.clip_id or plan.clip_id,
        split=split,
        source=args.source,
        seed=int(plan.seed),
        **extra,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
