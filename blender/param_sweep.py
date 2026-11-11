"""Render the P1 per-dimension parameter sweep.

    blender -b assets/grey_model.blend -P blender/param_sweep.py -- \
        [--out-dir docs/results/p1_param_sweep] [--resolution 512]

For signed dims the panels are -1 / 0 / +1; for expression dims 0 / +1.
Each dimension gets a horizontal strip `dNN_name.png` plus the individual
panels.  A 3x6 overview of the +1 frames and a `sweep_metrics.json` are also
written.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import nru_blender as nb  # noqa: E402
from nru.motion import DIM_NAMES, DIM_RANGES, NUM_DIMS  # noqa: E402


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path,
                        default=nb.PROJECT_ROOT / "docs" / "results" / "p1_param_sweep")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--samples", type=int, default=8)
    return parser.parse_args(argv)


def load_rgb(path: Path) -> np.ndarray:
    rgba = nb.load_png_rgba(path)
    return np.clip(np.rint(rgba[:, :, :3] * 255.0), 0, 255).astype(np.uint8)


def strip(panels: list[np.ndarray], separator: int = 6) -> np.ndarray:
    h = panels[0].shape[0]
    w = panels[0].shape[1]
    out = np.full((h, len(panels) * w + (len(panels) - 1) * separator, 3), 32, dtype=np.uint8)
    x = 0
    for panel in panels:
        out[:, x:x + w] = panel
        x += w + separator
    return out


def downsample2(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    return img[: h // 2 * 2, : w // 2 * 2].reshape(h // 2, 2, w // 2, 2, 3).mean(axis=(1, 3)).astype(np.uint8)


def main() -> int:
    args = parse_args()
    scene = bpy.context.scene
    if not scene.get("nru_scene_version"):
        raise RuntimeError("this script must be run on assets/grey_model.blend")
    out_dir = nb.resolve_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = int(args.resolution)
    nb.configure_render(scene, resolution=res, samples=int(args.samples), fps=24)
    rig = nb.find_rig()

    neutral_path = out_dir / "neutral.png"
    nb.apply_motion(scene, np.zeros(NUM_DIMS, dtype=np.float32), rig)
    nb.render_still(scene, neutral_path)
    neutral = load_rgb(neutral_path)
    print("neutral", neutral_path)

    metrics = {
        "resolution": res,
        "samples": int(args.samples),
        "panel_order": {"signed": ["-1", "0", "+1"], "expression": ["0", "+1"]},
        "camera_sensor_width_mm": 14.0,
        "dims": [],
        "samples": {},
    }
    positive_panels: list[np.ndarray] = []

    for idx, name in enumerate(DIM_NAMES):
        lo, hi = DIM_RANGES[name]
        signed = lo < 0.0
        values = [-1.0, 0.0, 1.0] if signed else [0.0, 1.0]
        tags = ["neg", "zero", "pos"] if signed else ["zero", "pos"]
        panels = []
        entry = {
            "index": idx,
            "name": name,
            "range": [lo, hi],
            "signed": signed,
            "values": values,
            "panels": [],
        }
        for value, tag in zip(values, tags):
            motion = np.zeros(NUM_DIMS, dtype=np.float32)
            motion[idx] = value
            semantic = nb.apply_motion(scene, motion, rig)
            if value == 0.0:
                panel_path = out_dir / f"d{idx:02d}_{name}_{tag}.png"
                shutil.copyfile(neutral_path, panel_path)
                panel = neutral
            else:
                panel_path = out_dir / f"d{idx:02d}_{name}_{tag}.png"
                nb.render_still(scene, panel_path)
                panel = load_rgb(panel_path)
            panels.append(panel)
            if value > 0:
                positive_panels.append(panel)

            eye = rig.pose.bones["eye.L"]
            eye_dir = (eye.matrix @ Vector((0, 1, 0)) - eye.matrix.translation).normalized()
            head = rig.pose.bones["head"]
            record = {
                "value": value,
                "tag": tag,
                "image": panel_path.name,
                "shape_keys": {k: round(float(v), 6) for k, v in semantic["shape_keys"].items() if abs(v) > 1e-9},
                "bones_deg": {
                    bone: [round(float(np.degrees(a)), 4) for a in euler]
                    for bone, euler in semantic["bones"].items()
                },
                "camera_semantic": {k: round(float(v), 6) for k, v in semantic["camera"].items()},
                "camera_world": [round(float(v), 6) for v in scene.camera.location],
                "eyeL_dir_world": [round(float(v), 6) for v in eye_dir],
                "head_tail_world": [round(float(v), 6) for v in head.tail],
            }
            metrics["samples"][f"d{idx:02d}_{name}_{tag}"] = record
            entry["panels"].append({"value": value, "tag": tag, "image": panel_path.name})
            print(
                f"d{idx:02d} {name} {value:+.1f} -> {panel_path.name} "
                f"cam=({scene.camera.location.x:+.3f},{scene.camera.location.y:+.3f},{scene.camera.location.z:+.3f}) "
                f"eye=({eye_dir.x:+.3f},{eye_dir.y:+.3f},{eye_dir.z:+.3f})"
            )

        strip_img = strip(panels)
        strip_path = out_dir / f"d{idx:02d}_{name}.png"
        nb.write_rgb_png(strip_path, strip_img)
        entry["strip"] = strip_path.name
        metrics["dims"].append(entry)
        print("STRIP", strip_path)

    # 3 columns x 6 rows overview of the +1 panels, downsampled to 256.
    cell = 256
    sep = 6
    small = [downsample2(p) for p in positive_panels]
    rows = 6
    cols = 3
    grid = np.full((rows * cell + (rows - 1) * sep, cols * cell + (cols - 1) * sep, 3),
                   32, dtype=np.uint8)
    for i, panel in enumerate(small):
        r, c = divmod(i, cols)
        y = r * (cell + sep)
        x = c * (cell + sep)
        grid[y:y + cell, x:x + cell] = panel
    overview = out_dir / "p1_param_sweep_overview.png"
    nb.write_rgb_png(overview, grid)
    metrics["overview"] = overview.name
    metrics["overview_order"] = [f"{i:02d} {DIM_NAMES[i]}" for i in range(NUM_DIMS)]

    (out_dir / "sweep_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("wrote", out_dir / "sweep_metrics.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
