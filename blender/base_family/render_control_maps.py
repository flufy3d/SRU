"""Render H3 base control maps for head_anime or head_anime_vita at 512.

For each clip this writes ``runs/base_family/control_maps/<clip>/control.npz``
(or ``control_maps_vita`` with ``--head head_anime_vita``) with
depth/normal/uv/part/alpha/visibility/landmark arrays and ``meta.json``
(camera + hashes + timing).

Run (one Blender process per clip):
  blender -b assets/grey_model.blend -P blender/base_family/render_control_maps.py -- \
      --clip pilot_06_expr --max-frames 8
  blender -b assets/grey_model.blend -P blender/base_family/render_control_maps.py -- \
      --clip pilot_06_expr --head head_anime_vita

The camera comes from ``data/base_family/h3/<clip>/camera.json`` (or
``h3_vita`` for Vita); per-frame 7D controls come from ``labels.npz``.  Only
the shared base is rendered (per-character hair/clothes residual layers are
not part of M1-A).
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
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "blender", ROOT / "blender" / "base_family"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import nru_blender as nb  # noqa: E402
import nru_regions  # noqa: E402
from nru.base.anime_head import ANIME_BLENDSHAPES, build_anime_head  # noqa: E402
from preview_head import (hide_body_head, make_head, remove_old_character)  # noqa: E402

H3 = ROOT / "data" / "base_family" / "h3"
OUT = ROOT / "runs" / "base_family" / "control_maps"
DEPTH_SCALE = 5.0
LANDMARK_NAMES = (
    "eye_l_outer", "eye_l_inner", "eye_l_top", "eye_l_bottom",
    "eye_r_outer", "eye_r_inner", "eye_r_top", "eye_r_bottom",
    "brow_l_inner", "brow_l_mid", "brow_l_outer",
    "brow_r_inner", "brow_r_mid", "brow_r_outer",
    "nose_tip", "nose_bridge", "mouth_l", "mouth_r", "mouth_top", "mouth_bottom",
    "chin", "forehead", "face_l", "face_r", "neck_l", "neck_r",
)


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--head", choices=("head_anime", "head_anime_vita"),
                    default="head_anime")
    ap.add_argument("--h3-root", default=None)
    ap.add_argument("--out-root", default=None)
    return ap.parse_args(argv)


# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------
def set_camera_from_json(scene, cam_json: dict, resolution: int) -> None:
    r = np.asarray(cam_json["R_wc"], dtype=np.float64)
    t = np.asarray(cam_json["t_wc"], dtype=np.float64)
    loc = -r.T @ t
    rot = Matrix((
        (r[0, 0], r[1, 0], -r[2, 0], float(loc[0])),
        (r[0, 1], r[1, 1], -r[2, 1], float(loc[1])),
        (r[0, 2], r[1, 2], -r[2, 2], float(loc[2])),
        (0.0, 0.0, 0.0, 1.0),
    ))
    cam = scene.camera
    cam.matrix_world = rot
    cam.data.lens = float(cam_json.get("lens_mm", 50.0))
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.sensor_width = float(cam_json["lens_mm"] * resolution / cam_json["fx"])
    # Initial principal-point shift (Blender's shift_y is positive downward).
    cam.data.shift_x = float(cam_json["cx"] / resolution - 0.5)
    cam.data.shift_y = float(cam_json["cy"] / resolution - 0.5)
    # Calibrate against the pure pinhole so Blender renders, control-map
    # projection and downstream rasterizers share one camera to <0.01 px.
    from nru.base.h3_proxy import project_points as pure_project
    pts = np.array([[0.0, 0.0, 1.45], [0.08, 0.0, 1.55], [-0.08, 0.0, 1.55],
                    [0.0, 0.0, 1.65], [0.0, -0.10, 1.55]], dtype=np.float64)
    for _ in range(3):
        uvb = nru_regions.project_points(scene, pts)
        uvp = pure_project(pts, cam_json) / float(resolution)
        ex = float(np.mean(uvb[:, 0] - uvp[:, 0]))
        ey = float(np.mean(uvb[:, 1] - uvp[:, 1]))
        cam.data.shift_x += ex
        cam.data.shift_y -= ey
    bpy.context.view_layer.update()


# ---------------------------------------------------------------------------
# Materials
# ---------------------------------------------------------------------------
def _emission(name, color=(1, 0, 0, 1)):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeEmission")
    bsdf.inputs["Color"].default_value = color
    bsdf.inputs["Strength"].default_value = 1.0
    mat.node_tree.links.new(bsdf.outputs["Emission"], out.inputs["Surface"])
    return mat, nodes, mat.node_tree.links


def uv_material():
    mat, nodes, links = _emission("CTRL_UV")
    out = [n for n in nodes if n.type == "OUTPUT_MATERIAL"][0]
    emission = [n for n in nodes if n.type == "EMISSION"][0]
    uv = nodes.new("ShaderNodeUVMap")
    uv.uv_map = "UVMap"
    links.new(uv.outputs["UV"], emission.inputs["Color"])
    return mat


def depth_material():
    mat, nodes, links = _emission("CTRL_DEPTH")
    emission = [n for n in nodes if n.type == "EMISSION"][0]
    geo = nodes.new("ShaderNodeNewGeometry")
    vt = nodes.new("ShaderNodeVectorTransform")
    vt.vector_type = "POINT"
    vt.convert_from = "WORLD"
    vt.convert_to = "CAMERA"
    links.new(geo.outputs["Position"], vt.inputs["Vector"])
    sep = nodes.new("ShaderNodeSeparateXYZ")
    links.new(vt.outputs["Vector"], sep.inputs["Vector"])
    mul = nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = 1.0 / DEPTH_SCALE
    links.new(sep.outputs["Z"], mul.inputs[0])
    links.new(mul.outputs["Value"], emission.inputs["Color"])
    return mat


def normal_material():
    mat, nodes, links = _emission("CTRL_NORMAL")
    emission = [n for n in nodes if n.type == "EMISSION"][0]
    geo = nodes.new("ShaderNodeNewGeometry")
    vt = nodes.new("ShaderNodeVectorTransform")
    vt.vector_type = "VECTOR"
    vt.convert_from = "WORLD"
    vt.convert_to = "CAMERA"
    links.new(geo.outputs["Normal"], vt.inputs["Vector"])
    flip = nodes.new("ShaderNodeVectorMath")
    flip.operation = "MULTIPLY"
    flip.inputs[1].default_value = (1.0, 1.0, -1.0)  # +Z toward the viewer
    links.new(vt.outputs["Vector"], flip.inputs[0])
    half = nodes.new("ShaderNodeVectorMath")
    half.operation = "MULTIPLY"
    half.inputs[1].default_value = (0.5, 0.5, 0.5)
    links.new(flip.outputs["Vector"], half.inputs[0])
    add = nodes.new("ShaderNodeVectorMath")
    add.operation = "ADD"
    add.inputs[1].default_value = (0.5, 0.5, 0.5)
    links.new(half.outputs["Vector"], add.inputs[0])
    links.new(add.outputs["Vector"], emission.inputs["Color"])
    return mat


def _ensure_part_materials(obj):
    me = obj.data
    if len(me.materials) >= 32:
        return
    me.materials.clear()
    for pid in range(32):
        mat, _, _ = _emission(f"CTRL_PART_{pid:02d}", (pid / 31.0, 0.0, 0.0, 1.0))
        me.materials.append(mat)


_PASS_MATS = {}


def _pass_material(mode: str):
    if mode not in _PASS_MATS:
        _PASS_MATS[mode] = {"uv": uv_material, "depth": depth_material,
                            "normal": normal_material}[mode]()
    return _PASS_MATS[mode]


def setup_control_materials(obj, mode: str, part_ids=None):
    me = obj.data
    _ensure_part_materials(obj)
    if mode == "part":
        for poly, pid in zip(me.polygons, part_ids):
            poly.material_index = int(pid)
        return
    mat = _pass_material(mode)
    if len(me.materials) > 32:
        old = me.materials[32]
        me.materials[32] = mat
    else:
        me.materials.append(mat)
    for poly in me.polygons:
        poly.material_index = 32


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------
def read_render(path: Path) -> np.ndarray:
    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        img.colorspace_settings.name = "Non-Color"
        w, h = img.size
        pixels = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(pixels)
        return pixels.reshape(h, w, 4)[::-1].copy()
    finally:
        bpy.data.images.remove(img)


def render_pass(scene, obj, mode, path, part_ids, resolution, samples):
    setup_control_materials(obj, mode, part_ids)
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "16"
    scene.render.film_transparent = True
    scene.eevee.taa_render_samples = samples
    scene.eevee.taa_samples = samples
    nb.render_still(scene, path, transparent=True)
    arr = read_render(path)
    path.unlink(missing_ok=True)
    return arr


# ---------------------------------------------------------------------------
# Vita head object
# ---------------------------------------------------------------------------
def make_vita_head(rig):
    base = ROOT / "data" / "base_family" / "head_anime_vita"
    data = np.load(base / "mesh.npz")
    shapes = np.load(base / "blendshapes.npz")
    verts = data["verts"].astype(np.float64)
    faces = data["faces"].astype(np.int64)
    uvs = data["uvs"].astype(np.float64)
    me = bpy.data.meshes.new("head_anime_vita")
    me.from_pydata(verts.tolist(), [], faces.tolist())
    me.update()
    uv = me.uv_layers.new(name="UVMap")
    uv.data.foreach_set("uv", uvs[faces.reshape(-1)].astype(np.float32).reshape(-1))
    obj = bpy.data.objects.new("head_anime_vita", me)
    bpy.context.scene.collection.objects.link(obj)
    for poly in me.polygons:
        poly.use_smooth = True
    bone_names = [str(b) for b in data["bone_names"]]
    weights = data["weights"].astype(np.float32)
    for bi, bone in enumerate(bone_names):
        vg = obj.vertex_groups.new(name=bone)
        idx = np.flatnonzero(weights[:, bi] > 1e-5)
        for i in idx:
            vg.add([int(i)], float(weights[i, bi]), "REPLACE")
    obj.parent = rig
    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = rig
    names = [str(n) for n in shapes["names"]]
    obj.shape_key_add(name="Basis", from_mix=False)
    for name in names:
        key = obj.shape_key_add(name=name, from_mix=False)
        key.data.foreach_set("co", (verts + shapes[name]).astype(np.float32).reshape(-1))
    class MeshView:
        pass
    mv = MeshView()
    mv.verts = verts
    mv.part_id = data["part_id"].astype(np.uint8)
    mv.faces = faces
    return obj, mv, names


def vita_landmark_indices(mesh) -> tuple[np.ndarray, list[str]]:
    v = mesh.verts
    targets = {
        "eye_l_outer": (0.065, 1.528), "eye_l_inner": (0.018, 1.528),
        "eye_l_top": (0.041, 1.545), "eye_l_bottom": (0.041, 1.512),
        "eye_r_outer": (-0.065, 1.528), "eye_r_inner": (-0.018, 1.528),
        "eye_r_top": (-0.041, 1.545), "eye_r_bottom": (-0.041, 1.512),
        "brow_l_inner": (0.018, 1.560), "brow_l_mid": (0.040, 1.565), "brow_l_outer": (0.062, 1.560),
        "brow_r_inner": (-0.018, 1.560), "brow_r_mid": (-0.040, 1.565), "brow_r_outer": (-0.062, 1.560),
        "nose_tip": (0.0, 1.480), "nose_bridge": (0.0, 1.530),
        "mouth_l": (0.026, 1.477), "mouth_r": (-0.026, 1.477),
        "mouth_top": (0.0, 1.486), "mouth_bottom": (0.0, 1.466),
        "chin": (0.0, 1.444), "forehead": (0.0, 1.600),
        "face_l": (0.094, 1.528), "face_r": (-0.094, 1.528),
        "neck_l": (0.040, 1.400), "neck_r": (-0.040, 1.400),
    }
    names, idx = [], []
    for name, (x, z) in targets.items():
        d2 = (v[:, 0] - x) ** 2 + (v[:, 2] - z) ** 2
        # Prefer front-facing vertices for face landmarks.
        if z > 1.45:
            d2 = d2 + np.where(v[:, 1] < 0.02, 0.0, 0.001)
        idx.append(int(np.argmin(d2)))
        names.append(name)
    return np.asarray(idx, dtype=np.int64), names


# ---------------------------------------------------------------------------
# Landmarks
# ---------------------------------------------------------------------------
def landmark_indices(mesh) -> tuple[np.ndarray, list[str]]:
    v = mesh.verts
    targets = {}
    ex, ez = 0.047, 1.530
    a = 0.0225
    targets = {
        "eye_l_outer": (ex + a, ez), "eye_l_inner": (ex - a, ez),
        "eye_l_top": (ex, ez + 0.010), "eye_l_bottom": (ex, ez - 0.008),
        "eye_r_outer": (-ex - a, ez), "eye_r_inner": (-ex + a, ez),
        "eye_r_top": (-ex, ez + 0.010), "eye_r_bottom": (-ex, ez - 0.008),
        "brow_l_inner": (0.025, 1.575), "brow_l_mid": (0.050, 1.583), "brow_l_outer": (0.075, 1.570),
        "brow_r_inner": (-0.025, 1.575), "brow_r_mid": (-0.050, 1.583), "brow_r_outer": (-0.075, 1.570),
        "nose_tip": (0.0, 1.506), "nose_bridge": (0.0, 1.545),
        "mouth_l": (0.021, 1.470), "mouth_r": (-0.021, 1.470),
        "mouth_top": (0.0, 1.478), "mouth_bottom": (0.0, 1.462),
        "chin": (0.0, 1.446), "forehead": (0.0, 1.600),
        "face_l": (0.093, 1.530), "face_r": (-0.093, 1.530),
        "neck_l": (0.040, 1.360), "neck_r": (-0.040, 1.360),
    }
    names, idx = [], []
    for name, (x, z) in targets.items():
        d2 = (v[:, 0] - x) ** 2 + (v[:, 2] - z) ** 2 + (v[:, 1] + 0.09) ** 2
        idx.append(int(np.argmin(d2)))
        names.append(name)
    return np.asarray(idx, dtype=np.int64), names


def eval_coords(obj) -> np.ndarray:
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        co = np.empty(len(me.vertices) * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
    finally:
        ev.to_mesh_clear()
    mw = np.array(obj.matrix_world, dtype=np.float64)
    return co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]


def camera_depth(points_world: np.ndarray, cam_json: dict) -> np.ndarray:
    r = np.asarray(cam_json["R_wc"], dtype=np.float64)
    t = np.asarray(cam_json["t_wc"], dtype=np.float64)
    return (points_world @ r.T + t)[:, 2]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    clip = args.clip
    h3_root = Path(args.h3_root) if args.h3_root else (
        ROOT / "data" / "base_family" / ("h3_vita" if args.head == "head_anime_vita" else "h3"))
    out_root = Path(args.out_root) if args.out_root else (
        ROOT / "runs" / "base_family" / ("control_maps_vita" if args.head == "head_anime_vita" else "control_maps"))
    clip_dir = h3_root / clip
    labels = np.load(clip_dir / "labels.npz")
    control = labels["control7"]
    control_mask = labels["control_mask"] if "control_mask" in labels else np.ones_like(control, dtype=np.uint8)
    cam_json = json.loads((clip_dir / "camera.json").read_text(encoding="utf-8"))
    out_dir = (ROOT / args.out) if args.out else (out_root / clip)
    out_dir.mkdir(parents=True, exist_ok=True)

    scene = bpy.context.scene
    rig = bpy.data.objects["Human.rig"]
    remove_old_character()
    hide_body_head()
    bg = bpy.data.collections.get("NRU_Background")
    if bg is not None:
        bg.hide_render = True
    human = bpy.data.objects.get("Human")
    if human is not None:
        human.hide_render = True
    if args.head == "head_anime_vita":
        head, mesh, blend_names = make_vita_head(rig)
    else:
        mesh = build_anime_head()
        head = make_head(mesh, [], rig)
        blend_names = list(ANIME_BLENDSHAPES)
    head.visible_shadow = False

    nb.configure_render(scene, resolution=args.resolution, samples=args.samples)
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.compression = 15
    scene.view_settings.view_transform = "Raw"
    scene.world.color = (0.0, 0.0, 0.0)
    set_camera_from_json(scene, cam_json, args.resolution)

    lm_idx, lm_names = (vita_landmark_indices(mesh) if args.head == "head_anime_vita"
                        else landmark_indices(mesh))
    t0 = args.start
    t1 = len(control) if args.max_frames is None else min(len(control), t0 + args.max_frames)
    arrays = {k: [] for k in ("depth", "normal", "uv", "part", "alpha", "visibility", "landmark")}
    times = []
    tmp = out_dir / "_tmp.png"

    for i in range(t0, t1):
        # 7D pose + expression.
        cp = control[i]
        shape = head.data.shape_keys.key_blocks
        for j, name in enumerate(blend_names):
            shape[name].value = float(cp[3 + j])
        nb.apply_bones(rig, {"head": (math.radians(20.0 * cp[1]),
                                     math.radians(20.0 * cp[2]),
                                     math.radians(30.0 * cp[0]))})
        bpy.context.view_layer.update()
        start = time.perf_counter()
        uv = render_pass(scene, head, "uv", tmp, None, args.resolution, args.samples)
        dep = render_pass(scene, head, "depth", tmp, None, args.resolution, args.samples)
        nor = render_pass(scene, head, "normal", tmp, None, args.resolution, args.samples)
        part = render_pass(scene, head, "part", tmp, mesh.part_id, args.resolution, args.samples)
        times.append(time.perf_counter() - start)

        alpha = uv[:, :, 3]
        vis = ((uv[:, :, 3] > 0.5) & (dep[:, :, 3] > 0.5)
               & (nor[:, :, 3] > 0.5) & (part[:, :, 3] > 0.5)).astype(np.uint8)
        u = uv[:, :, 0]
        v = uv[:, :, 1]
        z = np.clip(dep[:, :, 0], 0.0, 1.0) * DEPTH_SCALE
        n = np.clip(nor[:, :, :3], 0.0, 1.0) * 2.0 - 1.0
        pid = np.rint(np.clip(part[:, :, 0], 0.0, 1.0) * 31.0).astype(np.uint8)
        pid[vis == 0] = 0
        arrays["depth"].append(np.where(vis > 0, z, 0.0)[None].astype(np.float16))
        arrays["normal"].append(np.where(vis[None] > 0, n.transpose(2, 0, 1), 0.0).astype(np.float16))
        arrays["uv"].append(np.where(vis[None] > 0, np.stack([u, v], 0), 0.0).astype(np.float16))
        arrays["part"].append(pid[None].astype(np.uint8))
        arrays["alpha"].append(alpha[None].astype(np.float16))
        arrays["visibility"].append(vis[None].astype(np.uint8))

        co = eval_coords(head)
        pts = co[lm_idx]
        proj = nru_regions.project_points(scene, pts)
        zc = camera_depth(pts, cam_json)
        lm = np.stack([np.clip(proj[:, 0], 0.0, 1.0),
                       np.clip(proj[:, 1], 0.0, 1.0), zc], axis=1)
        arrays["landmark"].append(lm.astype(np.float16))
        if i % 10 == 0:
            print(f"[{clip}] {i}/{t1} {times[-1]:.3f}s")

    packed = {k: np.stack(v, axis=0) for k, v in arrays.items()}
    np.savez_compressed(out_dir / "control.npz",
                        **packed,
                        control7=control[t0:t1].astype(np.float32),
                        control_mask=control_mask[t0:t1].astype(np.uint8),
                        landmark_names=np.asarray(lm_names, dtype=str))
    from nru.base.export import sha256_file
    meta = {
        "version": "control-v1",
        "clip_id": clip,
        "head_id": args.head,
        "frames": [int(t0), int(t1)],
        "num_frames": int(t1 - t0),
        "resolution": [args.resolution, args.resolution],
        "arrays": {k: {"shape": list(v.shape), "dtype": str(v.dtype)}
                   for k, v in packed.items()},
        "background": "depth=0, normal=0, uv=0, part=0, alpha=0, visibility=0",
        "landmark_scheme": ("vita26" if args.head == "head_anime_vita"
                            else "anime26") + " (not yet retargeted to MediaPipe 478)",
        "camera": cam_json,
        "camera_file": str(clip_dir / "camera.json"),
        "render_seconds_mean": float(np.mean(times)),
        "source_sha256": sha256_file(out_dir / "control.npz"),
        "note": ("base head_anime only; per-character hair/clothes residual layers "
                 "are outside M1-A (agent B)"),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n",
                                        encoding="utf-8")
    print(f"wrote {out_dir} frames={t1 - t0} mean={np.mean(times):.3f}s")


if __name__ == "__main__":
    main()
