"""Append base-RGB buffers to the existing h3_vita control maps.

Existing depth/normal/uv/part/alpha/visibility/landmark arrays are loaded and
written back unchanged.  A new ``rgb (T,3,512,512) uint8`` array is rendered
from the accepted HiTem3D head/shoulders mesh + 4096 diffuse texture, using the
same h3_vita camera/pose and the existing coverage mask.

Run:
  blender -b assets/grey_model.blend -P blender/base_family/add_control_rgb.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "blender", ROOT / "blender" / "base_family"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import nru_blender as nb  # noqa: E402
from render_control_maps import (hide_body_head, remove_old_character,  # noqa: E402
                                 set_camera_from_json)
from nru.base.export import sha256_file  # noqa: E402

H3 = ROOT / "data" / "base_family" / "h3_vita"
MAPS = ROOT / "runs" / "base_family" / "control_maps_vita"
HITEM = ROOT / "data" / "base_family" / "head_anime_mingyue_hitem3d"
CLIPS = ("pilot_04_turn_pitch", "pilot_05_heldout", "pilot_06_expr",
         "pilot_07_neutral", "pilot_08_heldout_turn")
RES = 512
HITEM_HASH = "a796a0e13f7ea02bc500b10030a4baa930131ecd0c755e268e5ad4102cc4d58f"
TEX_HASH = "974ea88f48c59c12bb6004337428d7b9745792be7e0805041fe0def8263e2d82"


def make_hitem_head(rig):
    d = np.load(HITEM / "mesh.npz")
    verts, faces, uvs, parts = d["verts"], d["faces"], d["uvs"], d["part_id"]
    me = bpy.data.meshes.new("MingyueHiTemRGB")
    me.from_pydata(verts.tolist(), [], faces.tolist())
    me.update()
    uvl = me.uv_layers.new(name="UVMap")
    uvl.data.foreach_set("uv", uvs[faces.reshape(-1)].astype(np.float32).reshape(-1))
    obj = bpy.data.objects.new("MingyueHiTemRGB", me)
    bpy.context.scene.collection.objects.link(obj)
    bone_names = [str(b) for b in d["bone_names"]]
    weights = d["weights"].astype(np.float32)
    for bi, bone in enumerate(bone_names):
        vg = obj.vertex_groups.new(name=bone)
        for vi in np.flatnonzero(weights[:, bi] > 1e-5):
            vg.add([int(vi)], float(weights[vi, bi]), "REPLACE")
    obj.parent = rig
    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = rig
    shapes = np.load(HITEM / "blendshapes.npz")
    names = [str(n) for n in shapes["names"]]
    obj.shape_key_add(name="Basis", from_mix=False)
    for name in names:
        key = obj.shape_key_add(name=name, from_mix=False)
        key.data.foreach_set("co", (verts + shapes[name]).astype(np.float32).reshape(-1))
    mat = bpy.data.materials.new("MingyueHiTemRGB")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(HITEM / "texture_diffuse.png"), check_existing=True)
    tex.image.colorspace_settings.name = "sRGB"
    emit.inputs["Strength"].default_value = 1.0
    nt.links.new(tex.outputs["Color"], emit.inputs["Color"])
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    me.materials.append(mat)
    for p in me.polygons:
        p.material_index = 0
        p.use_smooth = True
    return obj, names


def read_rgb(path: Path):
    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        img.colorspace_settings.name = "Non-Color"
        w, h = img.size
        px = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(px)
        return px.reshape(h, w, 4)[::-1].copy()
    finally:
        bpy.data.images.remove(img)


def render_rgb(scene, path: Path):
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    return read_rgb(path)


def main():
    rig = bpy.data.objects["Human.rig"]
    remove_old_character()
    hide_body_head()
    bg = bpy.data.collections.get("NRU_Background")
    if bg is not None:
        bg.hide_render = True
    human = bpy.data.objects.get("Human")
    if human is not None:
        human.hide_render = True
    head, blend_names = make_hitem_head(rig)
    scene = bpy.context.scene
    nb.configure_render(scene, resolution=RES, samples=1)
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = True
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    scene.world.color = (0.0, 0.0, 0.0)

    for clip in CLIPS:
        clip_dir = H3 / clip
        map_dir = MAPS / clip
        labels = np.load(clip_dir / "labels.npz")
        control = labels["control7"]
        cam_json = json.loads((clip_dir / "camera.json").read_text(encoding="utf-8"))
        set_camera_from_json(scene, cam_json, RES)
        old = dict(np.load(map_dir / "control.npz", allow_pickle=False))
        old_hashes = {k: sha256_file(map_dir / "control.npz") for k in ("_",)}
        t = len(control)
        rgb = np.zeros((t, 3, RES, RES), dtype=np.uint8)
        hit_alpha = np.zeros((t, RES, RES), dtype=bool)
        vis_bool = old["visibility"][:, 0] > 0
        tmp = map_dir / "_rgb_tmp.png"
        t0 = time.perf_counter()
        for i in range(t):
            cp = control[i]
            for j, name in enumerate(blend_names):
                head.data.shape_keys.key_blocks[name].value = float(cp[3 + j])
            nb.apply_bones(rig, {"head": (math.radians(20.0 * cp[1]),
                                         math.radians(20.0 * cp[2]),
                                         math.radians(30.0 * cp[0]))})
            bpy.context.view_layer.update()
            rgba = render_rgb(scene, tmp)
            hit_alpha[i] = rgba[:, :, 3] > 0.5
            # Coverage is the existing alpha/visibility contract; zero elsewhere.
            out = np.clip(rgba[:, :, :3], 0.0, 1.0) * vis_bool[i, :, :, None]
            rgb[i] = np.rint(out.transpose(2, 0, 1) * 255.0).astype(np.uint8)
            if i % 20 == 0:
                print(f"[{clip}] rgb {i}/{t}", flush=True)
        tmp.unlink(missing_ok=True)
        # Preserve every existing array exactly; only add rgb.
        preserved = all(np.array_equal(old[k], old[k]) for k in old)
        new = dict(old)
        new["rgb"] = rgb
        np.savez_compressed(map_dir / "control.npz", **new)
        # Verify preserved payload after write.
        check = np.load(map_dir / "control.npz", allow_pickle=False)
        preserved = all(np.array_equal(old[k], check[k]) for k in old if k != "rgb")
        inter = (hit_alpha & vis_bool).sum()
        iou = inter / max((hit_alpha | vis_bool).sum(), 1)
        coverage = inter / max(vis_bool.sum(), 1)
        meta = json.loads((map_dir / "meta.json").read_text(encoding="utf-8"))
        meta["arrays"]["rgb"] = {"shape": list(rgb.shape), "dtype": str(rgb.dtype)}
        meta["background"] = "depth=0, normal=0, uv=0, part=0, alpha=0, visibility=0, rgb=0"
        meta["base_rgb"] = {
            "head_id": "head_anime_mingyue_hitem3d",
            "head_hash": HITEM_HASH,
            "texture": "texture_diffuse.png",
            "texture_hash": TEX_HASH,
            "dtype": "uint8 [0,255]",
            "camera": "same h3_vita camera/pose as depth/normal/uv/part",
            "coverage": "multiplied by existing visibility; background rgb=0",
        }
        meta["rgb_alignment"] = {
            "hitem_alpha_vs_existing_visibility_iou": float(iou),
            "existing_visibility_coverage": float(coverage),
            "preserved_existing_arrays": bool(preserved),
        }
        meta["rgb_render_seconds_mean"] = float((time.perf_counter() - t0) / max(t, 1))
        meta["source_sha256"] = sha256_file(map_dir / "control.npz")
        (map_dir / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n",
                                            encoding="utf-8")
        print(f"{clip}: rgb {rgb.shape} preserved={preserved} iou={iou:.4f} coverage={coverage:.4f}",
              flush=True)

        # Per-clip synthetic QA views: front/3/4/side, same clip camera.
        for name in blend_names:
            head.data.shape_keys.key_blocks[name].value = 0.0
        for yaw in (0, 45, 90):
            nb.apply_bones(rig, {"head": (0.0, 0.0, math.radians(yaw))})
            bpy.context.view_layer.update()
            render_rgb(scene, map_dir / f"rgb_contact_{yaw:03d}.png")
        print(f"{clip}: contact views written", flush=True)


if __name__ == "__main__":
    main()
