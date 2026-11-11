"""Render a single Motion State v0 frame from assets/grey_model.blend.

Usage:
    blender -b assets/grey_model.blend -P blender/render_frame.py -- \
        --motion-json '{"head_yaw": 0.5, ...}' --out tmp/frame.png \
        [--mask-out tmp/mask.png] [--resolution 256] [--samples 16] [--frame 0]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import bpy

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import nru_blender as nb  # noqa: E402


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion-json", required=True,
                        help="inline JSON object, or path to a JSON file")
    parser.add_argument("--out", type=Path, required=True, help="output RGB PNG")
    parser.add_argument("--mask-out", type=Path, default=None,
                        help="optional RGBA PNG of the character silhouette")
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--frame", type=int, default=0,
                        help="scene frame number (also seeds EEVEE TAA)")
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    scene = bpy.context.scene
    if not scene.get("nru_scene_version"):
        raise RuntimeError("this script must be run on assets/grey_model.blend")

    motion = nb.parse_motion_json(args.motion_json)
    resolution = int(args.resolution)
    samples = int(args.samples)
    nb.configure_render(scene, resolution=resolution, samples=samples, fps=24,
                        transparent=False)
    scene.frame_set(int(args.frame))

    rig = nb.find_rig()
    t0 = time.perf_counter()
    nb.apply_motion(scene, motion, rig)
    t_apply = time.perf_counter() - t0

    out_path = nb.resolve_path(args.out)
    t0 = time.perf_counter()
    nb.render_still(scene, out_path, transparent=False)
    t_full = time.perf_counter() - t0

    t_mask = 0.0
    if args.mask_out is not None:
        mask_path = nb.resolve_path(args.mask_out)
        nb.set_character_only(scene, True)
        try:
            t0 = time.perf_counter()
            nb.render_mask_rgba(scene, mask_path)
            t_mask = time.perf_counter() - t0
        finally:
            # Always restore the scene for a following full-frame render.
            nb.set_character_only(scene, False)
            scene.render.film_transparent = False
            scene.render.image_settings.color_mode = "RGB"

    print(
        "nru render_frame:"
        f" apply={t_apply:.4f}s full={t_full:.4f}s mask={t_mask:.4f}s"
        f" total={t_apply + t_full + t_mask:.4f}s"
    )
    print(f"nru render_frame: frame={args.frame} out={out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
