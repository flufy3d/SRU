"""Build the NRU neutral grey model scene and save assets/grey_model.blend.

Run:
    blender -b -P blender/build_scene.py -- [--out PATH] [--meta PATH] [--preview PATH]

The script uses MPFB's Python API.  MPFB is enabled in the portable user
profile, so it is already imported when Blender starts with -b.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import nru_blender as nb  # noqa: E402

ROOT = nb.PROJECT_ROOT


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "assets" / "grey_model.blend")
    parser.add_argument("--meta", type=Path, default=ROOT / "assets" / "grey_scene_meta.json")
    parser.add_argument("--preview", type=Path, default=None)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--samples", type=int, default=8)
    return parser.parse_args(argv)


def build():
    HumanService = nb.dynamic_import("mpfb.services.humanservice", "HumanService")
    TargetService = nb.dynamic_import("mpfb.services.targetservice", "TargetService")
    HumanObjectProperties = nb.dynamic_import("mpfb.entities.objectproperties", "HumanObjectProperties")
    FaceService = nb.dynamic_import("mpfb.services.faceservice", "FaceService")
    AssetService = nb.dynamic_import("mpfb.services.assetservice", "AssetService")

    scene = bpy.context.scene
    nb.clear_scene()

    character_coll = nb.ensure_collection(nb.CHARACTER_COLLECTION)
    background_coll = nb.ensure_collection(nb.BACKGROUND_COLLECTION)
    light_coll = nb.ensure_collection(nb.LIGHT_COLLECTION)
    camera_coll = nb.ensure_collection(nb.CAMERA_COLLECTION)

    # ------------------------------------------------------------------
    # 1. Neutral, young, androgynous basemesh
    # ------------------------------------------------------------------
    human = HumanService.create_human()
    human.name = "Human"
    macro = {
        "gender": 0.5,
        "age": 0.35,
        "muscle": 0.5,
        "weight": 0.5,
        "height": 0.5,
        "proportions": 0.5,
        "cupsize": 0.5,
        "firmness": 0.5,
        "african": 1.0 / 3.0,
        "asian": 1.0 / 3.0,
        "caucasian": 1.0 / 3.0,
    }
    for name, value in macro.items():
        HumanObjectProperties.set_value(name, value, entity_reference=human)
    TargetService.reapply_macro_details(human)

    # ------------------------------------------------------------------
    # 2. Rig, facial targets, system assets
    # ------------------------------------------------------------------
    rig = HumanService.add_builtin_rig(human, "default")
    if rig is None:
        raise RuntimeError("MPFB could not create the default rig")
    rig.name = "Human.rig"

    FaceService.load_targets(human, load_arkit_faceunits=True)

    asset_specs = [
        ("eyes", "low-poly.mhclo", "Eyes"),
        ("eyebrows", "eyebrow001.mhclo", "Eyebrows"),
        ("teeth", "teeth_base.mhclo", "Teeth"),
        ("tongue", "tongue01.mhclo", "Tongue"),
    ]
    assets = {}
    for subdir, fname, atype in asset_specs:
        path = AssetService.find_asset_absolute_path(fname, asset_subdir=subdir)
        if path is None:
            raise FileNotFoundError(f"asset {subdir}/{fname} not installed")
        obj = HumanService.add_mhclo_asset(path, human, asset_type=atype)
        if obj is None:
            raise RuntimeError(f"MPFB failed to add asset {subdir}/{fname}")
        assets[atype] = obj

    # Propagate all ARKit face-unit keys from the basemesh to the child meshes.
    FaceService.interpolate_targets(human)

    # Performance: MPFB's system assets each carry a Subdivision modifier.
    # At 256x256 removing it is visually indistinguishable but roughly halves
    # the full-frame cost.  Keep the basemesh's Armature + Hide helpers MASK.
    removed_subsurf = []
    for atype, obj in assets.items():
        for modifier in list(obj.modifiers):
            if modifier.type == "SUBSURF":
                removed_subsurf.append(f"{obj.name}:{modifier.name}")
                obj.modifiers.remove(modifier)
    print("removed SUBSURF modifiers:", removed_subsurf)

    for obj in [human, rig, *assets.values()]:
        nb.move_to_collection(obj, character_coll)

    # ------------------------------------------------------------------
    # 3. Materials
    # ------------------------------------------------------------------
    skin_mat = nb.make_material("NRU_Skin", (0.55, 0.55, 0.55), roughness=0.8, specular=0.2)
    brow_mat = nb.make_material("NRU_Brow", (0.035, 0.035, 0.035), roughness=0.9, specular=0.1)
    teeth_mat = nb.make_material("NRU_Teeth", (0.82, 0.82, 0.80), roughness=0.35, specular=0.4)
    tongue_mat = nb.make_material("NRU_Tongue", (0.035, 0.028, 0.028), roughness=0.85, specular=0.1)
    mouth_mat = nb.make_material("NRU_MouthInterior", (0.008, 0.006, 0.006), roughness=1.0, specular=0.0)

    nb.assign_single_material(human, skin_mat)
    nb.assign_single_material(assets["Eyebrows"], brow_mat)
    nb.assign_single_material(assets["Teeth"], teeth_mat)
    nb.assign_single_material(assets["Tongue"], tongue_mat)

    # Keep the system brown eye material (brown_eye.png).  Make it a touch
    # glossier so the cornea catches a highlight and the gaze reads at 256px.
    eyes = assets["Eyes"]
    for slot in eyes.material_slots:
        mat = slot.material
        if not mat or not mat.use_nodes:
            continue
        for node in mat.node_tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                node.inputs["Roughness"].default_value = 0.35
                if "Specular IOR Level" in node.inputs:
                    node.inputs["Specular IOR Level"].default_value = 0.4

    # ------------------------------------------------------------------
    # 4. Dark oral cavity, bone-parented to the head
    # ------------------------------------------------------------------
    teeth = assets["Teeth"]
    tco = np.array([v.co[:] for v in teeth.data.vertices], dtype=np.float64)
    tmin, tmax = tco.min(axis=0), tco.max(axis=0)
    mouth_center = Vector((
        0.0,
        float(tmax[1] + 0.019),
        float((tmin[2] + tmax[2]) * 0.5 + 0.0045),
    ))
    mouth_scale = Vector((0.045, 0.045, 0.035))

    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=24, ring_count=12, radius=1.0, location=(0.0, 0.0, 0.0)
    )
    mouth = bpy.context.active_object
    mouth.name = "NRU_MouthInterior"
    for poly in mouth.data.polygons:
        poly.use_smooth = True
    nb.assign_single_material(mouth, mouth_mat)

    mouth.parent = rig
    mouth.parent_type = "BONE"
    mouth.parent_bone = "head"
    mouth.matrix_world = Matrix.Translation(mouth_center) @ Matrix.Diagonal(
        (mouth_scale.x, mouth_scale.y, mouth_scale.z, 1.0)
    )
    nb.move_to_collection(mouth, character_coll)
    bpy.context.view_layer.update()
    print(
        "mouth interior: center",
        tuple(round(v, 5) for v in mouth_center),
        "scale",
        tuple(round(v, 5) for v in mouth_scale),
        "world",
        tuple(round(v, 5) for v in mouth.matrix_world.translation),
    )

    # ------------------------------------------------------------------
    # 5. Background, soft three-point light, camera
    # ------------------------------------------------------------------
    ground_mat = nb.make_material("NRU_Ground", (0.28, 0.28, 0.28), roughness=0.95, specular=0.1)
    wall_mat = nb.make_material("NRU_Wall", (0.38, 0.38, 0.38), roughness=0.95, specular=0.1)
    block_mats = [
        nb.make_material("NRU_BlockA", (0.30, 0.30, 0.30), roughness=0.9, specular=0.1),
        nb.make_material("NRU_BlockB", (0.34, 0.34, 0.34), roughness=0.9, specular=0.1),
        nb.make_material("NRU_BlockC", (0.41, 0.41, 0.41), roughness=0.9, specular=0.1),
    ]

    bpy.ops.mesh.primitive_plane_add(size=20.0, location=(0.0, 0.0, -0.02))
    ground = bpy.context.active_object
    ground.name = "NRU_Ground"
    nb.assign_single_material(ground, ground_mat)
    nb.move_to_collection(ground, background_coll)

    bpy.ops.mesh.primitive_cube_add(location=(0.0, 2.45, 2.2))
    wall = bpy.context.active_object
    wall.name = "NRU_BackWall"
    wall.scale = (6.0, 0.08, 2.6)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    nb.assign_single_material(wall, wall_mat)
    nb.move_to_collection(wall, background_coll)

    columns = [
        ("NRU_BlockA", (-0.28, 0.30, 1.10), (0.10, 0.10, 1.10), block_mats[0]),
        ("NRU_BlockB", (0.30, 0.85, 1.30), (0.13, 0.13, 1.30), block_mats[1]),
        ("NRU_BlockC", (-0.12, 1.40, 1.55), (0.12, 0.12, 1.55), block_mats[2]),
    ]
    for name, loc, scale, mat in columns:
        bpy.ops.mesh.primitive_cube_add(location=loc)
        obj = bpy.context.active_object
        obj.name = name
        obj.scale = scale
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        nb.assign_single_material(obj, mat)
        bevel = obj.modifiers.new("Soft edges", "BEVEL")
        bevel.width = 0.008
        bevel.segments = 2
        nb.move_to_collection(obj, background_coll)

    target = (0.0, 0.0, 1.42)
    key = nb.add_area_light("NRU_Key", (-2.2, -2.6, 2.6), target, energy=100.0, size=2.5,
                            color=(1.0, 0.98, 0.95))
    fill = nb.add_area_light("NRU_Fill", (2.4, -2.0, 1.7), target, energy=40.0, size=3.0,
                             color=(0.95, 0.97, 1.0))
    rim = nb.add_area_light("NRU_Rim", (0.8, 2.0, 2.8), target, energy=80.0, size=2.0,
                            color=(1.0, 1.0, 1.0))
    for light in (key, fill, rim):
        nb.move_to_collection(light, light_coll)

    cam_data = bpy.data.cameras.new("NRU_Camera")
    cam_data.lens = 50.0
    cam_data.sensor_fit = "HORIZONTAL"
    # 14 mm sensor: at the specified 2.2 m distance a 50 mm lens then frames a
    # head/shoulder/chest bust (the task's composition) while keeping the
    # specified camera position and focal length.
    cam_data.sensor_width = 14.0
    cam_data.clip_start = 0.05
    cam_data.clip_end = 100.0
    cam_data.dof.use_dof = False
    cam = bpy.data.objects.new("NRU_Camera", cam_data)
    camera_coll.objects.link(cam)
    scene.camera = cam

    base_pos = Vector((0.0, -2.2, 1.45))
    cam.location = base_pos
    cam.rotation_mode = "XYZ"
    cam.rotation_euler = (Vector(target) - base_pos).to_track_quat("-Z", "Y").to_euler()

    scene["nru_scene_version"] = nb.SCENE_VERSION
    scene["nru_camera_base_position"] = list(base_pos)
    scene["nru_camera_target"] = list(target)
    scene["nru_camera_lens"] = 50.0
    scene["nru_camera_sensor_width"] = 14.0
    scene["nru_rig_name"] = rig.name
    scene["nru_mouth_center"] = list(mouth_center)
    scene["nru_mouth_scale"] = list(mouth_scale)

    world = bpy.data.worlds.new("NRU_World")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.35, 0.35, 0.35, 1.0)
    bg.inputs["Strength"].default_value = 0.35
    scene.world = world

    nb.configure_render(scene, resolution=256, samples=8, fps=24, transparent=False)
    scene.frame_start = 0
    scene.frame_end = 119
    scene.frame_set(0)

    # Pack the eye texture so the .blend is self-contained.
    try:
        bpy.ops.file.pack_all()
    except Exception as exc:  # noqa: BLE001
        print("WARN: pack_all failed:", exc)

    return {
        "human": human,
        "rig": rig,
        "assets": assets,
        "mouth": mouth,
        "cam": cam,
        "lights": [key, fill, rim],
        "materials": {
            "skin": skin_mat,
            "brow": brow_mat,
            "teeth": teeth_mat,
            "tongue": tongue_mat,
            "mouth": mouth_mat,
            "eyes": eyes.material_slots[0].material if eyes.material_slots else None,
            "ground": ground_mat,
            "wall": wall_mat,
            "blocks": block_mats,
        },
        "mouth_center": mouth_center,
        "mouth_scale": mouth_scale,
    }


def material_info(mat) -> dict:
    if mat is None:
        return {"name": None}
    info = {"name": mat.name, "use_nodes": mat.use_nodes}
    if not mat.use_nodes:
        return info
    for node in mat.node_tree.nodes:
        if node.type == "TEX_IMAGE":
            info.setdefault("textures", []).append(
                {"image": node.image.name if node.image else None,
                 "size": list(node.image.size) if node.image else None}
            )
        if node.type == "BSDF_PRINCIPLED":
            info["base_color"] = [round(float(v), 5) for v in node.inputs["Base Color"].default_value[:3]]
            info["roughness"] = round(float(node.inputs["Roughness"].default_value), 4)
            info["metallic"] = round(float(node.inputs["Metallic"].default_value), 4)
            if "Specular IOR Level" in node.inputs:
                info["specular"] = round(float(node.inputs["Specular IOR Level"].default_value), 4)
            info["textured"] = bool(node.inputs["Base Color"].is_linked)
            break
    return info


def make_meta(built) -> dict:
    scene = bpy.context.scene
    rig = built["rig"]
    human = built["human"]
    co = np.array([v.co[:] for v in human.data.vertices], dtype=np.float64)
    meshes = nb.character_meshes()
    shape_keys = {
        obj.name: [k.name for k in obj.data.shape_keys.key_blocks]
        for obj in meshes
        if obj.data.shape_keys
    }
    lights = []
    for light in built["lights"]:
        data = light.data
        lights.append({
            "name": light.name,
            "type": data.type,
            "shape": data.shape,
            "energy_w": float(data.energy),
            "size_m": float(data.size),
            "color": [round(float(c), 4) for c in data.color],
            "location": [round(float(v), 5) for v in light.location],
            "rotation_euler": [round(float(v), 6) for v in light.rotation_euler],
        })
    cam = built["cam"]
    return {
        "scene_version": nb.SCENE_VERSION,
        "blender_version": ".".join(str(v) for v in bpy.app.version),
        "blender_version_string": bpy.app.version_string,
        "mpfb_version": nb.mpfb_version(),
        "character": {
            "name": human.name,
            "verts": len(human.data.vertices),
            "bbox_min": [round(float(v), 6) for v in co.min(axis=0)],
            "bbox_max": [round(float(v), 6) for v in co.max(axis=0)],
            "macro": {
                "gender": 0.5, "age": 0.35, "muscle": 0.5, "weight": 0.5,
                "height": 0.5, "proportions": 0.5, "cupsize": 0.5,
                "firmness": 0.5, "race": [1.0 / 3.0] * 3,
            },
            "assets": ["eyes/low-poly", "eyebrows/eyebrow001", "teeth/teeth_base", "tongue/tongue01"],
            "hair": False,
            "eyelashes": False,
            "clothes": False,
        },
        "rig": {
            "name": rig.name,
            "type": "default",
            "bones": [b.name for b in rig.data.bones],
            "bone_count": len(rig.data.bones),
        },
        "camera": {
            "name": cam.name,
            "base_position": [round(float(v), 5) for v in scene["nru_camera_base_position"]],
            "target": [round(float(v), 5) for v in scene["nru_camera_target"]],
            "lens_mm": 50.0,
            "sensor_width_mm": 14.0,
            "sensor_fit": "HORIZONTAL",
            "resolution": [256, 256],
            "fps": 24,
            "note": "14mm sensor keeps the requested 2.2m / 50mm camera as a head-chest bust.",
        },
        "lights": lights,
        "world": {
            "color": [0.35, 0.35, 0.35],
            "strength": 0.35,
            "hdri": False,
        },
        "materials": {
            key: material_info(mat) for key, mat in built["materials"].items()
            if not isinstance(mat, list)
        },
        "materials_blocks": [material_info(mat) for mat in built["materials"]["blocks"]],
        "mouth_interior": {
            "name": built["mouth"].name,
            "center": [round(float(v), 6) for v in built["mouth_center"]],
            "scale": [round(float(v), 6) for v in built["mouth_scale"]],
            "parent": f"{built['rig'].name}/bone:{built['mouth'].parent_bone}",
            "material": "NRU_MouthInterior",
        },
        "render": {
            "engine": scene.render.engine,
            "resolution": [scene.render.resolution_x, scene.render.resolution_y],
            "fps": scene.render.fps,
            "samples": scene.eevee.taa_render_samples,
            "film_transparent": scene.render.film_transparent,
            "view_transform": scene.view_settings.view_transform,
            "look": scene.view_settings.look,
            "output": "PNG RGB 8-bit",
            "hdri": False,
        },
        "shape_keys": shape_keys,
        "shape_key_count": {name: len(keys) for name, keys in shape_keys.items()},
        "modifiers": {
            obj.name: [{"name": m.name, "type": m.type,
                        "show_render": bool(m.show_render)}
                       for m in obj.modifiers]
            for obj in meshes
        },
        "subsurf_on_assets": False,
        "scene_objects": [
            {"name": o.name, "type": o.type,
             "collections": [c.name for c in o.users_collection]}
            for o in sorted(bpy.data.objects, key=lambda o: o.name)
        ],
    }


def main():
    args = parse_args()
    built = build()
    meta = make_meta(built)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.meta.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(args.out.resolve()), compress=True)
    args.meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("saved", args.out, "and", args.meta)

    if args.preview is not None:
        nb.configure_render(bpy.context.scene, resolution=args.resolution, samples=args.samples)
        nb.apply_motion(bpy.context.scene, np.zeros(18, dtype=np.float32), built["rig"])
        elapsed = nb.render_still(bpy.context.scene, args.preview, transparent=False)
        print(f"preview rendered in {elapsed:.4f}s -> {args.preview}")


if __name__ == "__main__":
    main()
