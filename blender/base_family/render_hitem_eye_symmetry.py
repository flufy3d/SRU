"""Render close-up before/after eye symmetry + blink L/R for HiTem3D."""
from __future__ import annotations

import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "blender", ROOT / "blender" / "base_family"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

H = ROOT / "data" / "base_family" / "head_anime_mingyue_hitem3d"
OUT = ROOT / "runs" / "base_family" / "head_anime_mingyue_hitem3d" / "eye_symmetry"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    d = np.load(H / "mesh.npz")
    v, f, uv = d["verts"], d["faces"], d["uvs"]
    me = bpy.data.meshes.new("EyeSym")
    me.from_pydata(v.tolist(), [], f.tolist())
    me.update()
    uvl = me.uv_layers.new(name="UVMap")
    uvl.data.foreach_set("uv", uv[f.reshape(-1)].astype(np.float32).reshape(-1))
    obj = bpy.data.objects.new("EyeSym", me)
    bpy.context.scene.collection.objects.link(obj)
    shapes = np.load(H / "blendshapes.npz")
    names = [str(n) for n in shapes["names"]]
    obj.shape_key_add(name="Basis", from_mix=False)
    for name in names:
        key = obj.shape_key_add(name=name, from_mix=False)
        key.data.foreach_set("co", (v + shapes[name]).astype(np.float32).reshape(-1))
    mat = bpy.data.materials.new("EyeSymMat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(H / "texture_diffuse.png"), check_existing=True)
    tex.image.colorspace_settings.name = "sRGB"
    nt.links.new(tex.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    me.materials.append(mat)
    for p in me.polygons:
        p.material_index = 0
        p.use_smooth = True
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    if scene.world is None:
        scene.world = bpy.data.worlds.new("EyeWorld")
    scene.world.color = (0.42, 0.42, 0.44)
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    cam_data = bpy.data.cameras.new("EyeCam")
    cam = bpy.data.objects.new("EyeCam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam_data.lens = 50
    cam_data.sensor_width = 14.0
    target = Vector((0.0, -0.01, 1.525))
    loc = Vector((0.0, -1.05, 1.525))
    cam.location = loc
    cam.rotation_euler = (target - loc).to_track_quat("-Z", "Y").to_euler()
    for name in names:
        obj.data.shape_keys.key_blocks[name].value = 0.0
    for res, suffix in ((1024, "1024"), (512, "512")):
        scene.render.resolution_x = scene.render.resolution_y = res
        scene.render.filepath = str(OUT / f"front_closeup_{suffix}.png")
        bpy.ops.render.render(write_still=True)
        for name in ("blink_l", "blink_r"):
            for n in names:
                obj.data.shape_keys.key_blocks[n].value = 1.0 if n == name else 0.0
            bpy.context.view_layer.update()
            scene.render.filepath = str(OUT / f"{name}_{suffix}.png")
            bpy.ops.render.render(write_still=True)
        for n in names:
            obj.data.shape_keys.key_blocks[n].value = 0.0
    print("eye symmetry renders", OUT, flush=True)


if __name__ == "__main__":
    main()
