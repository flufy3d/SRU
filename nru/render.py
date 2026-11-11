"""Render sequences and parameter sweeps with a trained NRU student."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .motion import DIM_NAMES, DIM_RANGES, NUM_DIMS
from .runtime import NeuralRenderer


def save_image(path: Path, image: np.ndarray) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.clip(image, 0, 1) * 255).astype(np.uint8)).save(path)


def render_sequence(args) -> dict:
    renderer = NeuralRenderer(args.checkpoint, device=args.device, resolution=args.resolution)
    if args.motion:
        data = np.load(args.motion)
        motion = np.asarray(data["motion"], dtype=np.float32)
    elif args.replay_csv:
        from .motion import _resample, read_arkit_csv

        motions, meta = read_arkit_csv(args.replay_csv)
        motion = _resample(motions, meta["fps"], args.fps, int(args.seconds * args.fps))
    else:
        raise SystemExit("--motion or --replay-csv is required")
    if args.start > 0 or args.end is not None:
        motion = motion[args.start : args.end]
    frames = renderer.render_sequence(motion, fps=args.fps)
    out_dir = Path(args.out_dir)
    for i, frame in enumerate(frames):
        save_image(out_dir / "frames" / f"{i:06d}.png", frame)
    if args.video:
        import imageio.v2 as imageio

        video = (np.clip(frames, 0, 1) * 255).astype(np.uint8)
        imageio.mimsave(args.video, video, fps=args.fps, macro_block_size=1)
    return {"num_frames": len(frames), "out_dir": str(out_dir), "video": str(args.video) if args.video else None}


def render_sweep(args) -> dict:
    renderer = NeuralRenderer(args.checkpoint, device=args.device, resolution=args.resolution)
    out_dir = Path(args.out_dir)
    results = {}
    neutral = np.zeros(NUM_DIMS, dtype=np.float32)
    for i, name in enumerate(DIM_NAMES):
        lo, hi = DIM_RANGES[name]
        values = [lo, 0.0, hi] if lo < 0 else [0.0, 0.5, hi]
        for value in values:
            motion = neutral.copy()
            motion[i] = value
            frame = renderer.render(motion, velocity=np.zeros(NUM_DIMS, dtype=np.float32))["image"]
            tag = f"{i:02d}_{name}_{value:+.1f}".replace("+", "p").replace("-", "m")
            save_image(out_dir / f"{tag}.png", frame)
            results[tag] = float(frame.mean())
    (out_dir / "sweep.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return {"num_images": len(results), "out_dir": str(out_dir)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render with an NRU student")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resolution", type=int, default=None)
    sub = parser.add_subparsers(dest="command", required=True)

    seq = sub.add_parser("sequence")
    seq.add_argument("--motion", type=Path)
    seq.add_argument("--replay-csv", type=Path)
    seq.add_argument("--seconds", type=float, default=5.0)
    seq.add_argument("--fps", type=float, default=24.0)
    seq.add_argument("--start", type=int, default=0)
    seq.add_argument("--end", type=int, default=None)
    seq.add_argument("--out-dir", type=Path, required=True)
    seq.add_argument("--video", type=Path, default=None)

    sweep = sub.add_parser("sweep")
    sweep.add_argument("--out-dir", type=Path, required=True)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "sequence":
        result = render_sequence(args)
    else:
        result = render_sweep(args)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
