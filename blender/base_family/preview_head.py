"""Build the procedural anime head in the grey scene and render validation views.

Usage (headless):
  blender -b assets/grey_model.blend -P blender/base_family/preview_head.py -- \
      --out runs/base_family/head_anime/views --resolution 512

This is the iteration harness; the production build/export is
``build_base_family.py``.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "blender"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import nru_blender as nb  # noqa: E402
from nru.base.anime_head import (  # noqa: E402
    ANIME_BLENDSHAPES,
    MATERIALS,
    build_anime_head,
    compute_blendshapes,
)


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="runs/base_family/head_anime/views")
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--samples", type=int, default=24)
    p.add_argument("--no-body", action="store_true")
    return p.parse_args(argv)


def remove_old_character():
    for name in ("Human.eyebrow001", "Human.low-poly", "Human.teeth_base",
                 "Human.tongue01", "NRU_MouthInterior", "head_anime"):
        obj = bpy.data.objects.get(name)
        if obj is not None:
            bpy.data.objects.remove(obj, do_unlink=True)


def make_materials():
    mats = []
    for name, rgb, rough, spec in MATERIALS:
        mat = nb.make_material(name, rgb, roughness=rough, specular=spec)
        mats.append(mat)
    return mats


def make_head(mesh, mats, rig):
    me = bpy.data.meshes.new("head_anime")
    me.from_pydata(mesh.verts.tolist(), [], mesh.faces.tolist())
    me.update()
    uv = me.uv_layers.new(name="UVMap")
    loop_uv = mesh.uvs[mesh.faces.reshape(-1)].astype(np.float32)
    uv.data.foreach_set("uv", loop_uv.reshape(-1))
    obj = bpy.data.objects.new("head_anime", me)
    bpy.context.scene.collection.objects.link(obj)
    for mat in mats:
        me.materials.append(mat)
    for poly, mi in zip(me.polygons, mesh.material):
        poly.material_index = int(mi)
    for poly in me.polygons:
        poly.use_smooth = True
    # Vertex groups from bone weights.
    for bone, w in mesh.weights.items():
        vg = obj.vertex_groups.new(name=bone)
        idx = np.flatnonzero(w > 1e-5)
        for i in idx:
            vg.add([int(i)], float(w[i]), "REPLACE")
    # Shape keys.
    obj.shape_key_add(name="Basis", from_mix=False)
    deltas = compute_blendshapes(mesh)
    for name in ANIME_BLENDSHAPES:
        key = obj.shape_key_add(name=name, from_mix=False)
        co = mesh.verts + deltas[name]
        key.data.foreach_set("co", co.astype(np.float32).reshape(-1))
    obj.parent = rig
    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = rig
    return obj


def hide_body_head():
    human = bpy.data.objects.get("Human")
    rig = bpy.data.objects.get("Human.rig")
    if human is None or rig is None:
        return
    groups = {g.index: g.name for g in human.vertex_groups}
    bone_names = {b.name for b in rig.data.bones}
    head_bones = set()

    def walk(bone):
        head_bones.add(bone.name)
        for c in bone.children:
            walk(c)
    walk(rig.data.bones["head"])
    n = len(human.data.vertices)
    head_w = np.zeros(n)
    total = np.zeros(n)
    for i, v in enumerate(human.data.vertices):
        for g in v.groups:
            name = groups[g.group]
            if name in bone_names:
                total[i] += g.weight
                if name in head_bones:
                    head_w[i] += g.weight
    hide = (total > 0) & (head_w >= 0.5 * np.maximum(total, 1e-12))
    vg = human.vertex_groups.get("nru_hide_head")
    if vg is None:
        vg = human.vertex_groups.new(name="nru_hide_head")
    for i in np.flatnonzero(hide):
        vg.add([int(i)], 1.0, "REPLACE")
    mod = human.modifiers.get("nru_hide_head")
    if mod is None:
        mod = human.modifiers.new("nru_hide_head", "MASK")
    mod.vertex_group = "nru_hide_head"
    mod.invert_vertex_group = True
    mod.show_render = True


def place_camera(scene, azimuth_deg: float, target=(0.0, 0.0, 1.550), distance=2.2,
                 height=0.0, sensor=8.0, shift_y=0.0):
    cam = scene.camera
    az = math.radians(azimuth_deg)
    loc = np.array([target[0] + distance * math.sin(az),
                    target[1] - distance * math.cos(az),
                    target[2] + height])
    from mathutils import Vector
    cam.location = Vector(loc.tolist())
    cam.rotation_mode = "XYZ"
    cam.rotation_euler = (Vector(target) - Vector(loc.tolist())).to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = 50.0
    cam.data.sensor_width = sensor
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.shift_x = 0.0
    cam.data.shift_y = shift_y


def set_expression(head, name, value):
    for key in head.data.shape_keys.key_blocks:
        if key.name in ANIME_BLENDSHAPES:
            key.value = float(value) if key.name == name else 0.0
    bpy.context.view_layer.update()


def main():
    args = parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    rig = bpy.data.objects["Human.rig"]
    remove_old_character()
    if args.no_body:
        pass
    else:
        hide_body_head()
    mesh = build_anime_head()
    head = make_head(mesh, make_materials(), rig)
    head.visible_shadow = False
    print(f"head_anime: {mesh.num_verts} verts, {mesh.num_faces} faces")

    nb.configure_render(scene, resolution=args.resolution, samples=args.samples, fps=24)
    scene.render.film_transparent = False
    # Neutral grey world in case the background wall is out of frame.
    for key in ANIME_BLENDSHAPES:
        head.data.shape_keys.key_blocks[key].value = 0.0

    # Plain grey background for geometry/style checks.
    bg = bpy.data.collections.get("NRU_Background")
    if bg is not None:
        bg.hide_render = True
    scene.world.color = (0.5, 0.5, 0.5)

    for az in (0, 30, 60, 90):
        place_camera(scene, az)
        path = out / f"neutral_{az:03d}.png"
        nb.render_still(scene, path)
        print("rendered", path)

    # Head-only masks for silhouette metrics.
    human = bpy.data.objects.get("Human")
    if human is not None:
        human.hide_render = True
    for az in (0, 30, 60, 90):
        place_camera(scene, az)
        path = out / f"mask_neutral_{az:03d}.png"
        nb.render_still(scene, path, transparent=True)
        print("rendered", path)
    if human is not None:
        human.hide_render = False

    # Contract framing (b1_closeup) for one neutral front view.
    if bg is not None:
        bg.hide_render = False
    nb.set_camera_override(scene, framing="b1_closeup")
    for az in (0, 30, 60, 90):
        place_camera(scene, az, target=(0.0, 0.0, 1.550), sensor=9.5, shift_y=-0.18)
        nb.render_still(scene, out / f"neutral_{az:03d}_b1_closeup.png")
    # Wider bust views (body shoulders visible) for visual review.
    for az in (0, 30, 60, 90):
        place_camera(scene, az, target=(0.0, 0.0, 1.440), distance=2.2, sensor=12.0)
        nb.render_still(scene, out / f"bust_{az:03d}.png")
    nb.set_camera_override(scene, sensor_width=8.0, shift_x=0.0, shift_y=0.0)
    if bg is not None:
        bg.hide_render = True

    place_camera(scene, 25)
    for name in ANIME_BLENDSHAPES:
        set_expression(head, name, 1.0)
        path = out / f"expr_{name}.png"
        nb.render_still(scene, path)
        print("rendered", path)
    set_expression(head, "", 0.0)

    # Side profile at exactly 90 with a plain background for silhouette QA.
    place_camera(scene, 90)
    nb.render_still(scene, out / "profile_090_plain.png")
    print("done")


if __name__ == "__main__":
    main()
