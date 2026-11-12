"""A6: render a 360-degree multi-view orbit of the grey model.

36 azimuths (10 deg step) x 3 elevations (-15, 0, +15) = 108 views at
256x256, using the scene's 50 mm lens / 14 mm sensor at the base distance
(~2.2 m).  The neutral pose / expression is used (motion vector all zero).

Run with Blender:

    blender -b assets/grey_model.blend -P blender/render_orbit.py -- \
        --out data/gauss/orbit [--only 1] [--limit 8] [--force]

Outputs:

    <out>/views/000000.png       RGB (character over the world colour)
    <out>/masks/000000.png       8-bit silhouette mask (0/255)
    <out>/meta.json              per-view camera parameters + timings
    <out>/mesh.npz               neutral-pose character mesh (world space)

The background collection is hidden for the whole orbit: the grey model is a
bust shot and the background set only makes sense from the front.  All SUBSURF
modifiers (small assets only) are disabled for speed; Human keeps its Armature
and "Hide helpers" MASK modifier.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import nru_blender as nb  # noqa: E402


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/gauss/orbit"))
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--samples", type=int, default=16,
                        help="EEVEE render samples for the RGB views")
    parser.add_argument("--azimuths", type=int, default=36,
                        help="number of evenly spaced azimuths over 360 deg")
    parser.add_argument("--elevations", type=str, default="-15,0,15",
                        help="comma separated elevation offsets in degrees")
    parser.add_argument("--only", type=str, default=None,
                        help="comma separated view indices to render (meta still lists all)")
    parser.add_argument("--limit", type=int, default=None,
                        help="render only the first N view indices")
    parser.add_argument("--framing", type=str, default=None,
                        help="opt-in camera framing override: tight512 | b1_closeup "
                             "(default: stock camera, unchanged)")
    parser.add_argument("--force", action="store_true", help="re-render existing files")
    return parser.parse_args(argv)


def scene_vector(scene, key: str, default) -> Vector:
    value = scene.get(key, default)
    return Vector(tuple(float(v) for v in value))


def setup_scene(scene) -> dict:
    """Neutral pose, fast render settings, background hidden, small assets fast."""
    rig = nb.find_rig()
    motion = nb.apply_motion(scene, np.zeros(18, dtype=np.float32), rig)
    scene.frame_start = 0
    scene.frame_end = 0
    scene.frame_set(0)

    # The grey model is a bust; the background set only works from the front.
    nb.set_character_only(scene, True)

    # Small assets: the SUBSURF modifiers are invisible at 256 and cost time.
    # Never touch Human's Armature / "Hide helpers" MASK modifiers.
    disabled = []
    for obj in nb.character_meshes():
        for mod in obj.modifiers:
            if mod.type == "SUBSURF" and mod.show_render:
                mod.show_render = False
                mod.show_viewport = False
                disabled.append(f"{obj.name}:{mod.name}")

    nb.configure_render(scene, resolution=256, samples=16, fps=24, transparent=False)
    scene.render.film_transparent = False
    scene.render.image_settings.color_mode = "RGB"
    bpy.context.view_layer.update()
    return {"rig": rig, "disabled_subsurf": disabled, "semantic": motion}


def orbit_camera(scene, azimuth_deg: float, elevation_deg: float) -> dict:
    """Place the camera at base distance around the scene target.

    azimuth 0 = in front of the character (camera at -Y, character faces -Y),
    positive azimuth rotates the camera toward the character's left (+X).
    elevation is relative to the base camera elevation.
    """
    cam = scene.camera
    target = scene_vector(scene, "nru_camera_target", (0.0, 0.0, 1.42))
    base = scene_vector(scene, "nru_camera_base_position", (0.0, -2.2, 1.45))
    offset = base - target
    distance = offset.length
    base_az = math.atan2(offset.x, -offset.y)
    base_el = math.atan2(offset.z, math.hypot(offset.x, offset.y))

    az = base_az + math.radians(float(azimuth_deg))
    el = base_el + math.radians(float(elevation_deg))
    cos_el = math.cos(el)
    loc = target + Vector((
        distance * cos_el * math.sin(az),
        -distance * cos_el * math.cos(az),
        distance * math.sin(el),
    ))
    cam.location = loc
    cam.rotation_mode = "XYZ"
    cam.rotation_euler = (target - loc).to_track_quat("-Z", "Y").to_euler()
    cam.data.dof.use_dof = False
    bpy.context.view_layer.update()
    return {
        "position": [float(v) for v in loc],
        "target": [float(v) for v in target],
        "distance_m": float(distance),
        "base_azimuth_deg": float(math.degrees(base_az)),
        "base_elevation_deg": float(math.degrees(base_el)),
        "azimuth_deg": float(azimuth_deg),
        "elevation_deg": float(elevation_deg),
    }


def camera_meta(scene, resolution: int) -> dict:
    cam = scene.camera
    c2w = cam.matrix_world.copy()
    w2c = c2w.inverted()
    lens = float(cam.data.lens)
    sensor = float(cam.data.sensor_width)
    fx = lens / sensor * resolution
    fy = fx
    cx = resolution / 2.0
    cy = resolution / 2.0
    fov_x = 2.0 * math.atan(sensor / (2.0 * lens))
    return {
        "camera": cam.name,
        "lens_mm": lens,
        "sensor_width_mm": sensor,
        "sensor_fit": cam.data.sensor_fit,
        "shift_x": float(cam.data.shift_x),
        "shift_y": float(cam.data.shift_y),
        "clip_start": float(cam.data.clip_start),
        "clip_end": float(cam.data.clip_end),
        "fov_x_deg": float(math.degrees(fov_x)),
        "fov_y_deg": float(math.degrees(fov_x)),
        "fx_px": float(fx),
        "fy_px": float(fy),
        "cx_px": float(cx),
        "cy_px": float(cy),
        "resolution": [int(resolution), int(resolution)],
        "camera_to_world": [[float(v) for v in row] for row in c2w],
        "world_to_camera": [[float(v) for v in row] for row in w2c],
        "rotation_matrix": [[float(c2w[row][col]) for col in range(3)] for row in range(3)],
    }


def export_mesh(scene, out_path: Path) -> dict:
    """Evaluated neutral-pose character meshes in world space (triangles)."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    vertices: list[np.ndarray] = []
    triangles: list[np.ndarray] = []
    objects: list[dict] = []
    base = 0
    for obj in nb.character_meshes():
        if obj.type != "MESH":
            continue
        ev = obj.evaluated_get(depsgraph)
        mesh = ev.to_mesh()
        mesh.calc_loop_triangles()
        mw = ev.matrix_world
        verts = np.asarray([tuple(mw @ v.co) for v in mesh.vertices], dtype=np.float32)
        tris = np.asarray([tuple(t.vertices) for t in mesh.loop_triangles], dtype=np.int32)
        if len(verts) == 0 or len(tris) == 0:
            ev.to_mesh_clear()
            continue
        objects.append({
            "name": obj.name,
            "vertices": int(len(verts)),
            "triangles": int(len(tris)),
            "vertex_offset": int(base),
        })
        vertices.append(verts)
        triangles.append(tris + base)
        base += len(verts)
        ev.to_mesh_clear()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        vertices=np.concatenate(vertices, axis=0),
        triangles=np.concatenate(triangles, axis=0),
    )
    return {
        "path": str(out_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "vertices": int(sum(o["vertices"] for o in objects)),
        "triangles": int(sum(o["triangles"] for o in objects)),
        "objects": objects,
    }


def main() -> int:
    args = parse_args()
    scene = bpy.context.scene
    if not scene.get("nru_scene_version"):
        raise RuntimeError("run this script on assets/grey_model.blend")
    out_dir = nb.resolve_path(args.out)
    views_dir = out_dir / "views"
    masks_dir = out_dir / "masks"
    tmp_dir = out_dir / "_mask_rgba"
    for d in (views_dir, masks_dir, tmp_dir):
        d.mkdir(parents=True, exist_ok=True)

    info = setup_scene(scene)
    # apply --samples after setup_scene (configure_render uses a fixed 16)
    nb.configure_render(scene, resolution=int(args.resolution), samples=int(args.samples),
                        fps=24, transparent=False)
    nb.set_character_only(scene, True)
    # Opt-in crop-zoom framing (camera data only; orbit geometry is untouched).
    # None keeps the historical stock-camera behaviour and meta shape.
    framing_override = nb.set_camera_override(scene, framing=args.framing)
    if framing_override:
        print("nru orbit: camera override " + str(framing_override))

    elevations = [float(v) for v in args.elevations.split(",") if v.strip()]
    azimuths = [360.0 * i / int(args.azimuths) for i in range(int(args.azimuths))]
    # Azimuth-major: view index = azimuth_index * len(elevations) + elevation_index.
    view_specs = []
    for ai, az in enumerate(azimuths):
        for ei, el in enumerate(elevations):
            view_specs.append((ai, ei, az, el))

    only = None
    if args.only:
        only = {int(v) for v in args.only.split(",") if v.strip()}
    total = len(view_specs) if args.limit is None else min(len(view_specs), int(args.limit))

    mesh_meta = export_mesh(scene, out_dir / "mesh.npz")
    meta_path = out_dir / "meta.json"
    previous_views: dict[int, dict] = {}
    if meta_path.exists():
        try:
            old = json.loads(meta_path.read_text(encoding="utf-8"))
            previous_views = {int(v["index"]): v for v in old.get("views", []) if "index" in v}
        except Exception:
            previous_views = {}
    meta_common = {
        "scene": "assets/grey_model.blend",
        "scene_version": str(scene.get("nru_scene_version", "")),
        "blender_version": ".".join(str(v) for v in bpy.app.version[:3]),
        "motion": "zeros (neutral pose / expression)",
        "background_collection_hidden": True,
        "disabled_subsurf": info["disabled_subsurf"],
        "resolution": [int(args.resolution), int(args.resolution)],
        "num_views": len(view_specs),
        "azimuths_deg": azimuths,
        "elevations_deg": elevations,
        "index_order": "idx = azimuth_index * len(elevations) + elevation_index",
        "mesh": mesh_meta,
        "camera_base_position": [float(v) for v in scene_vector(scene, "nru_camera_base_position", (0, -2.2, 1.45))],
        "camera_target": [float(v) for v in scene_vector(scene, "nru_camera_target", (0, 0, 1.42))],
    }
    if framing_override:
        meta_common["camera_override"] = framing_override

    views_meta = []
    t_start = time.perf_counter()
    for i, (ai, ei, az, el) in enumerate(view_specs):
        place = orbit_camera(scene, az, el)
        cam_meta = camera_meta(scene, int(args.resolution))
        view_path = views_dir / f"{i:06d}.png"
        mask_path = masks_dir / f"{i:06d}.png"
        entry = {
            "index": int(i),
            "azimuth_index": int(ai),
            "elevation_index": int(ei),
            "azimuth_deg": float(az),
            "elevation_deg": float(el),
            "view": str(view_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "mask": str(mask_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            **place,
            **cam_meta,
        }

        should_render = (only is None or i in only) and i < total
        have = view_path.exists() and view_path.stat().st_size > 0 and mask_path.exists() and mask_path.stat().st_size > 0
        if should_render and (args.force or not have):
            scene.frame_set(0)
            t0 = time.perf_counter()
            t_full = nb.render_still(scene, view_path, transparent=False)
            temp_rgba = tmp_dir / f"{i:06d}.png"
            t_mask = nb.render_mask_rgba(scene, temp_rgba)
            nb.rgba_to_gray_png(temp_rgba, mask_path)
            if temp_rgba.exists():
                temp_rgba.unlink()
            scene.render.film_transparent = False
            scene.render.image_settings.color_mode = "RGB"
            elapsed = time.perf_counter() - t0
            entry["time_full_s"] = round(float(t_full), 4)
            entry["time_mask_s"] = round(float(t_mask), 4)
            entry["time_total_s"] = round(float(elapsed), 4)
            print(f"[{i:06d}] az={az:6.1f} el={el:+5.1f} full={t_full:.4f}s "
                  f"mask={t_mask:.4f}s total={elapsed:.4f}s")
        else:
            prev = previous_views.get(i, {})
            entry["time_full_s"] = prev.get("time_full_s")
            entry["time_mask_s"] = prev.get("time_mask_s")
            entry["time_total_s"] = prev.get("time_total_s")
            if should_render:
                print(f"[{i:06d}] exists, skip")
        views_meta.append(entry)

    wall = time.perf_counter() - t_start
    rendered = [v for v in views_meta if v["time_total_s"] is not None]
    timings = {
        "wall_s": round(float(wall), 3),
        "views_with_timing": len(rendered),
        "avg_full_s": round(float(np.mean([v["time_full_s"] for v in rendered])), 4) if rendered else None,
        "avg_mask_s": round(float(np.mean([v["time_mask_s"] for v in rendered])), 4) if rendered else None,
        "sum_total_s": round(float(np.sum([v["time_total_s"] for v in rendered])), 4) if rendered else None,
    }
    meta = {**meta_common, "timings": timings, "views": views_meta}
    meta_path = out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if tmp_dir.exists():
        try:
            tmp_dir.rmdir()
        except OSError:
            pass

    print(f"nru a6 orbit: {len(views_meta)} views, timed {len(rendered)}, wall={wall:.3f}s")
    print(f"nru a6 orbit: meta={meta_path}")
    if timings["avg_full_s"] is not None:
        print(f"nru a6 orbit: avg full={timings['avg_full_s']:.4f}s "
              f"mask={timings['avg_mask_s']:.4f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
