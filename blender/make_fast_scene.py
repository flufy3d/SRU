"""Create a render-speed copy of the grey model scene.

The small MHCLO assets (eyes, eyebrows, teeth, tongue) ship with a SUBSURF
modifier.  It costs roughly half of the per-frame render time and is visually
negligible at 256x256.  This script disables those modifiers and saves a
separate .blend so the canonical asset stays untouched.

    blender -b assets/grey_model.blend -P blender/make_fast_scene.py -- \
        --out assets/grey_model_fast.blend
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import bpy

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import nru_blender as nb  # noqa: E402


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=nb.PROJECT_ROOT / "assets" / "grey_model_fast.blend")
    parser.add_argument("--samples", type=int, default=8)
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    scene = bpy.context.scene
    if not scene.get("nru_scene_version"):
        raise RuntimeError("run this on assets/grey_model.blend")

    disabled = []
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        for mod in obj.modifiers:
            if mod.type == "SUBSURF":
                mod.show_render = False
                mod.show_viewport = False
                disabled.append(f"{obj.name}:{mod.name}")

    scene.eevee.taa_render_samples = int(args.samples)
    scene.eevee.taa_samples = int(args.samples)
    scene["nru_fast_scene"] = True
    scene["nru_disabled_modifiers"] = disabled

    out = nb.resolve_path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out))
    print(f"saved {out}")
    print("disabled:", ", ".join(disabled) if disabled else "(none)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
