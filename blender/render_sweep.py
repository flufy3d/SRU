"""Render static single-dimension ground-truth frames (velocity = 0).

    blender -b assets/grey_model_fast.blend -P blender/render_sweep.py -- \
        --out-dir data/sweep512 --resolution 512 --samples 16 \
        --framing tight512 --mask --regions

Default set (27 frames): neutral, every dim alone at +1, and the 8 signed
dims (head yaw/pitch/roll, eye gaze x/y, camera orbit x/y, camera distance)
alone at -1.  ``--motions-json`` replaces the set with a custom list of
``{"label": str, "motion": {dim: value}}`` entries (used for framing checks).

Outputs: frames/NNNNNN.png, masks/NNNNNN.png, motion.npy (N,18) float32,
labels.json, regions.npz (with --regions), meta.json, README.md.

This is NOT a data-format-v0 clip: the frames are unrelated static poses and
the velocity is zero by construction.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import nru_blender as nb  # noqa: E402
from nru.motion import DIM_INDEX, DIM_NAMES, DIM_RANGES, NUM_DIMS, clamp_motion  # noqa: E402


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--mask", action="store_true")
    parser.add_argument("--regions", action="store_true")
    parser.add_argument("--framing", type=str, default=None)
    parser.add_argument("--sensor-width", type=float, default=None)
    parser.add_argument("--shift-x", type=float, default=None)
    parser.add_argument("--shift-y", type=float, default=None)
    parser.add_argument("--motions-json", type=Path, default=None)
    parser.add_argument("--no-render", action="store_true",
                        help="projection only: write motion/labels/regions, no images")
    return parser.parse_args(argv)


def default_set() -> list[dict]:
    items = [{"dim": "neutral", "value": 0.0, "motion": np.zeros(NUM_DIMS, dtype=np.float32)}]
    for idx, name in enumerate(DIM_NAMES):
        motion = np.zeros(NUM_DIMS, dtype=np.float32)
        motion[idx] = 1.0
        items.append({"dim": name, "value": 1.0, "motion": motion})
    for idx, name in enumerate(DIM_NAMES):
        if DIM_RANGES[name][0] < 0.0:
            motion = np.zeros(NUM_DIMS, dtype=np.float32)
            motion[idx] = -1.0
            items.append({"dim": name, "value": -1.0, "motion": motion})
    return items


def custom_set(path: Path) -> list[dict]:
    items = []
    for entry in json.loads(nb.resolve_path(path).read_text(encoding="utf-8")):
        motion = np.zeros(NUM_DIMS, dtype=np.float32)
        for name, value in entry["motion"].items():
            motion[DIM_INDEX[name]] = float(value)
        items.append({"dim": entry.get("label", "custom"), "value": None,
                      "label": entry.get("label"), "motion": clamp_motion(motion)})
    return items


def main() -> int:
    args = parse_args()
    scene = bpy.context.scene
    if not scene.get("nru_scene_version"):
        raise RuntimeError("this script must be run on the NRU grey model scene")
    out_dir = nb.resolve_path(args.out_dir)
    frames_dir = out_dir / "frames"
    masks_dir = out_dir / "masks"
    temp_dir = out_dir / "_mask_rgba"
    out_dir.mkdir(parents=True, exist_ok=True)

    items = custom_set(args.motions_json) if args.motions_json else default_set()
    rig = nb.find_rig()
    override = nb.set_camera_override(
        scene, framing=args.framing, sensor_width=args.sensor_width,
        shift_x=args.shift_x, shift_y=args.shift_y)
    nb.configure_render(scene, resolution=int(args.resolution), samples=int(args.samples),
                        fps=24, transparent=False)

    projector = None
    boxes: list[dict] = []
    if args.regions:
        import nru_regions

        projector = nru_regions.RegionProjector(scene, rig)

    for i, item in enumerate(items):
        nb.apply_motion(scene, item["motion"], rig)
        if projector is not None:
            boxes.append(projector.boxes(scene))
        if args.no_render:
            continue
        nb.render_still(scene, frames_dir / f"{i:06d}.png", transparent=False)
        if args.mask:
            temp_rgba = temp_dir / f"{i:06d}.png"
            nb.set_character_only(scene, True)
            try:
                nb.render_mask_rgba(scene, temp_rgba)
                nb.rgba_to_gray_png(temp_rgba, masks_dir / f"{i:06d}.png")
            finally:
                nb.set_character_only(scene, False)
                scene.render.film_transparent = False
                scene.render.image_settings.color_mode = "RGB"
                if temp_rgba.exists():
                    temp_rgba.unlink()
        print(f"[{i:06d}] {item['dim']} {item['value']}")
    if temp_dir.exists():
        try:
            temp_dir.rmdir()
        except OSError:
            pass

    motion = np.stack([item["motion"] for item in items]).astype(np.float32)
    np.save(out_dir / "motion.npy", motion)
    labels = []
    for i, item in enumerate(items):
        record = {"index": i, "dim": item["dim"], "value": item["value"]}
        labels.append(record)
    (out_dir / "labels.json").write_text(json.dumps(labels, indent=2) + "\n", encoding="utf-8")
    if projector is not None:
        import nru_regions

        nru_regions.save_regions_npz(out_dir / "regions.npz", {
            name: np.stack([b[name] for b in boxes]) for name in nru_regions.REGION_NAMES
        })
    meta = {
        "kind": "static_sweep",
        "num_frames": len(items),
        "resolution": [int(args.resolution), int(args.resolution)],
        "render_samples": int(args.samples),
        "motion_version": "0.1.0",
        "scene_version": str(scene.get("nru_scene_version", nb.SCENE_VERSION))
        + (f"+{override['name']}" if override else ""),
        "blender_version": ".".join(str(v) for v in bpy.app.version[:3]),
        "velocity": "zero for every frame (static poses)",
        "mask": bool(args.mask),
        "regions": bool(args.regions),
    }
    if override:
        meta["camera_override"] = override
    if projector is not None:
        meta["region_definitions"] = projector.describe()
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (out_dir / "README.md").write_text(
        "Static per-dimension sweep ground truth (blender/render_sweep.py). "
        "NOT a data-format-v0 clip: each frame is an independent static pose, "
        "velocity = 0 for all frames by construction. `motion.npy` row i <-> "
        "`frames/00000i.png` / `masks/` / `regions.npz` row i; see `labels.json` and `meta.json`.\n",
        encoding="utf-8",
    )
    print(f"nru render_sweep: wrote {len(items)} items to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
