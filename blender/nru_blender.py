"""Shared Blender-side helpers for the NRU grey model scene.

Imported by build_scene.py / render_frame.py / render_clip.py /
render_arkit_demo.py.  Kept dependency-free apart from bpy, numpy and the
``nru`` package.

Conventions
-----------
The character stands at the origin facing -Y, +Z is up.  The character's own
right hand therefore points toward -X (the viewer's left).

``nru.motion.motion_to_blender`` returns world-axis Euler angles.  For the
scene convention above the raw signs are inverted for all three head axes
and both eye-gaze axes; the renderer applies the calibrated sign map in
``BONE_SIGN``.  Camera azimuth is likewise negated so that +cam_orbit_x puts
the camera on the character's right (-X).  These signs are verified by the
P1 parameter sweep (docs/results/p1_blender.md).
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import struct
import sys
import time
import zlib
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nru.motion import (  # noqa: E402
    DIM_INDEX,
    DIM_RANGES,
    NUM_DIMS,
    clamp_motion,
    motion_to_blender,
    velocity_from_motion,
)

SCENE_VERSION = "grey-v0"
CHARACTER_COLLECTION = "NRU_Character"
BACKGROUND_COLLECTION = "NRU_Background"
LIGHT_COLLECTION = "NRU_Lights"
CAMERA_COLLECTION = "NRU_Camera"

# World-axis -> bone-local calibration.  See module docstring.
BONE_SIGN = {
    "head": (-1.0, -1.0, -1.0),
    "eye.L": (-1.0, -1.0, -1.0),
    "eye.R": (-1.0, -1.0, -1.0),
}
MODELING_KEY_PREFIX = "$md-"


# ---------------------------------------------------------------------------
# MPFB import quirk
# ---------------------------------------------------------------------------
def dynamic_import(absolute_package_str: str, key: str):
    for amod in sys.modules:
        if amod.endswith(absolute_package_str):
            mod = importlib.import_module(amod)
            if not hasattr(mod, key):
                raise AttributeError(f"Module {amod} does not have attribute {key}")
            return getattr(mod, key)
    raise ValueError(f"No module found with name ending in {absolute_package_str}")


def mpfb_version() -> str:
    try:
        for amod in sys.modules:
            if amod.endswith("mpfb"):
                mod = importlib.import_module(amod)
                version = getattr(mod, "VERSION", None)
                if version:
                    return ".".join(str(v) for v in version)
    except Exception:
        pass
    return "unknown"


# ---------------------------------------------------------------------------
# Scene / collection plumbing
# ---------------------------------------------------------------------------
def clear_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for coll in list(bpy.data.collections):
        bpy.data.collections.remove(coll)
    for datablocks in (
        bpy.data.meshes,
        bpy.data.armatures,
        bpy.data.materials,
        bpy.data.images,
        bpy.data.lights,
        bpy.data.cameras,
    ):
        for block in list(datablocks):
            if block.users == 0:
                datablocks.remove(block)


def ensure_collection(name: str, parent=None):
    coll = bpy.data.collections.get(name)
    if coll is None:
        coll = bpy.data.collections.new(name)
        (parent or bpy.context.scene.collection).children.link(coll)
    return coll


def move_to_collection(obj, coll) -> None:
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    coll.objects.link(obj)


def find_rig():
    for obj in bpy.data.objects:
        if obj.type == "ARMATURE":
            return obj
    raise RuntimeError("no armature in scene")


def character_meshes():
    coll = bpy.data.collections.get(CHARACTER_COLLECTION)
    if coll is None:
        return [o for o in bpy.data.objects if o.type == "MESH"]
    return [o for o in coll.objects if o.type == "MESH"]


# ---------------------------------------------------------------------------
# Materials
# ---------------------------------------------------------------------------
def make_material(name: str, color, roughness: float = 0.8, specular: float = 0.2,
                  metallic: float = 0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.diffuse_color = (*color, 1.0)
    nodes = mat.node_tree.nodes
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (300, 0)
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (0, 0)
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = float(roughness)
    bsdf.inputs["Metallic"].default_value = float(metallic)
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = float(specular)
    mat.node_tree.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def assign_single_material(obj, mat) -> None:
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    for poly in obj.data.polygons:
        poly.material_index = 0


# ---------------------------------------------------------------------------
# Pose driving
# ---------------------------------------------------------------------------
def reset_pose(rig) -> None:
    for pb in rig.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
        pb.matrix_basis = Matrix.Identity(4)


def reset_character(scene, rig) -> None:
    """Zero all expression shape keys and the whole pose."""
    for obj in character_meshes():
        data = obj.data
        if not data.shape_keys:
            continue
        for key in data.shape_keys.key_blocks:
            if key.name == "Basis" or key.name.startswith(MODELING_KEY_PREFIX):
                continue
            key.value = 0.0
    reset_pose(rig)
    reset_camera(scene)


def apply_shape_keys(values: dict[str, float]) -> list[str]:
    """Write shape-key values to every character mesh that owns the key.

    Returns the list of (mesh:key) pairs that were actually applied.
    """
    applied: list[str] = []
    for obj in character_meshes():
        data = obj.data
        if not data.shape_keys:
            continue
        for name, value in values.items():
            key = data.shape_keys.key_blocks.get(name)
            if key is not None and not key.name.startswith(MODELING_KEY_PREFIX):
                key.value = float(value)
                applied.append(f"{obj.name}:{name}")
    return applied


def _rest_rotation(rig, bone_name: str) -> Matrix:
    bone = rig.data.bones.get(bone_name)
    if bone is None:
        raise KeyError(f"rig has no bone {bone_name!r}")
    return bone.matrix_local.to_quaternion().to_matrix()


def apply_bones(rig, bones: dict[str, tuple[float, float, float]]) -> None:
    """Apply world-axis Euler rotations in each bone's local space."""
    for bone_name, euler in bones.items():
        pb = rig.pose.bones.get(bone_name)
        if pb is None:
            raise KeyError(f"rig has no pose bone {bone_name!r}")
        sign = BONE_SIGN.get(bone_name, (1.0, 1.0, 1.0))
        world = Euler(
            (euler[0] * sign[0], euler[1] * sign[1], euler[2] * sign[2]),
            "XYZ",
        ).to_matrix()
        rest = _rest_rotation(rig, bone_name)
        local = rest.transposed() @ world @ rest
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = local.to_quaternion()


def apply_motion(scene, motion, rig=None) -> dict:
    """Apply one Motion State v0 vector to the loaded scene.

    Resets every expression key and the pose first, so the result is a pure
    function of ``motion``.  Returns the semantic mapping from
    ``motion_to_blender`` for logging / auditing.
    """
    rig = rig or find_rig()
    motion = clamp_motion(np.asarray(motion, dtype=np.float32).reshape(NUM_DIMS))
    semantic = motion_to_blender(motion)
    reset_character(scene, rig)
    apply_shape_keys(semantic["shape_keys"])
    apply_bones(rig, semantic["bones"])
    apply_camera(scene, semantic["camera"])
    bpy.context.view_layer.update()
    return semantic


# ---------------------------------------------------------------------------
# Camera / lights helpers
# ---------------------------------------------------------------------------
def _scene_vec(scene, key: str, default) -> Vector:
    value = scene.get(key, default)
    return Vector(tuple(float(v) for v in value))


def reset_camera(scene) -> None:
    cam = scene.camera
    if cam is None:
        return
    base = _scene_vec(scene, "nru_camera_base_position", cam.location)
    target = _scene_vec(scene, "nru_camera_target", (0.0, 0.0, 1.42))
    cam.location = base
    cam.rotation_mode = "XYZ"
    cam.rotation_euler = (target - base).to_track_quat("-Z", "Y").to_euler()
    cam.data.dof.use_dof = False


def apply_camera(scene, camera_params: dict) -> None:
    """Orbit the camera around the stored target.

    +cam_orbit_x moves the camera toward the character's right (-X).
    +cam_orbit_y raises the camera.  +cam_distance pulls it back.
    """
    cam = scene.camera
    if cam is None:
        raise RuntimeError("scene has no active camera")
    target = _scene_vec(scene, "nru_camera_target", (0.0, 0.0, 1.42))
    base = _scene_vec(scene, "nru_camera_base_position", (0.0, -2.2, 1.45))
    offset = base - target
    distance = offset.length
    base_az = math.atan2(offset.x, -offset.y)
    base_el = math.atan2(offset.z, math.hypot(offset.x, offset.y))

    az = base_az - math.radians(float(camera_params["azimuth_deg"]))
    el = base_el + math.radians(float(camera_params["elevation_deg"]))
    dist = distance * float(camera_params["distance_scale"])
    cos_el = math.cos(el)
    loc = target + Vector((
        dist * cos_el * math.sin(az),
        -dist * cos_el * math.cos(az),
        dist * math.sin(el),
    ))
    cam.location = loc
    cam.rotation_mode = "XYZ"
    cam.rotation_euler = (target - loc).to_track_quat("-Z", "Y").to_euler()


# ---------------------------------------------------------------------------
# Opt-in camera framing override (2-D crop-zoom of the stock view)
# ---------------------------------------------------------------------------
# The stock camera (50 mm lens, 14 mm sensor, no shift) is never moved: a
# smaller sensor_width plus a lens shift selects a sub-window of the very same
# perspective image, so Motion State v0 orbit geometry is untouched.
# reset_camera()/apply_camera() only write location/rotation, therefore the
# camera *data* values set here survive the per-frame calls.
#
# tight512: window = 0.7786 x the stock frame, bottom edge on the stock bottom
# edge (x 0.111..0.889, y 0.221..1.000 of the stock picture).
# b1_closeup: tighter B-phase portrait framing matched to the B1 key visual
# (zoom 1.47, head ~60% of frame height, shoulders at the bottom edge).
FRAMINGS = {
    "tight512": {"sensor_width": 10.9, "shift_x": 0.0, "shift_y": -0.142},
    "b1_closeup": {"sensor_width": 9.5, "shift_x": 0.0, "shift_y": -0.18},
}
_CAMERA_OVERRIDE: dict | None = None


def set_camera_override(scene, *, framing: str | None = None,
                        sensor_width: float | None = None,
                        shift_x: float | None = None,
                        shift_y: float | None = None) -> dict | None:
    """Apply an opt-in framing override to the active camera's data block.

    ``framing`` picks a named preset; explicit values win over the preset.
    Returns the record that write_clip_meta() stores, or None when nothing
    was requested (stock behaviour, nothing is touched).
    """
    global _CAMERA_OVERRIDE
    if framing is None and sensor_width is None and shift_x is None and shift_y is None:
        return None
    cam = scene.camera
    if cam is None:
        raise RuntimeError("scene has no active camera")
    base_sensor = float(scene.get("nru_camera_sensor_width", cam.data.sensor_width))
    values = {"sensor_width": base_sensor, "shift_x": 0.0, "shift_y": 0.0}
    name = "custom"
    if framing is not None:
        if framing not in FRAMINGS:
            raise KeyError(f"unknown framing {framing!r}; known: {sorted(FRAMINGS)}")
        values.update(FRAMINGS[framing])
        name = framing
    explicit = {"sensor_width": sensor_width, "shift_x": shift_x, "shift_y": shift_y}
    for key, value in explicit.items():
        if value is not None:
            if framing is not None and float(value) != float(values[key]):
                name = f"{framing}-custom"
            values[key] = float(value)
    cam.data.sensor_width = values["sensor_width"]
    cam.data.shift_x = values["shift_x"]
    cam.data.shift_y = values["shift_y"]
    zoom = base_sensor / values["sensor_width"]
    scale = values["sensor_width"] / base_sensor
    # Crop window in stock-frame coordinates (x right, y down, 0..1); assumes
    # a square picture with horizontal sensor fit, as every NRU render uses.
    cx = 0.5 + values["shift_x"] * scale
    cy = 0.5 - values["shift_y"] * scale
    _CAMERA_OVERRIDE = {
        "name": name,
        "lens_mm": float(cam.data.lens),
        "sensor_fit": str(cam.data.sensor_fit),
        "sensor_width_mm": values["sensor_width"],
        "shift_x": values["shift_x"],
        "shift_y": values["shift_y"],
        "base_sensor_width_mm": base_sensor,
        "zoom": round(zoom, 6),
        "crop_window_xyxy": [round(cx - scale / 2, 6), round(cy - scale / 2, 6),
                             round(cx + scale / 2, 6), round(cy + scale / 2, 6)],
    }
    return dict(_CAMERA_OVERRIDE)


def camera_override() -> dict | None:
    return dict(_CAMERA_OVERRIDE) if _CAMERA_OVERRIDE else None


def add_area_light(name: str, location, target, energy: float, size: float,
                   color=(1.0, 1.0, 1.0)):
    data = bpy.data.lights.new(name, type="AREA")
    data.energy = float(energy)
    data.shape = "DISK"
    data.size = float(size)
    data.color = color
    data.use_shadow = True
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = Vector(location)
    obj.rotation_euler = (Vector(target) - Vector(location)).to_track_quat("-Z", "Y").to_euler()
    return obj


# ---------------------------------------------------------------------------
# Render helpers
# ---------------------------------------------------------------------------
def configure_render(scene, resolution: int = 256, samples: int = 8, fps: int = 24,
                     transparent: bool = False) -> None:
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.render.resolution_x = int(resolution)
    scene.render.resolution_y = int(resolution)
    scene.render.resolution_percentage = 100
    scene.render.fps = int(fps)
    scene.render.fps_base = 1.0
    scene.render.film_transparent = bool(transparent)
    scene.render.use_motion_blur = False
    scene.render.dither_intensity = 0.0
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA" if transparent else "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 15
    scene.eevee.taa_render_samples = int(samples)
    scene.eevee.taa_samples = int(samples)
    scene.eevee.use_shadows = True
    scene.eevee.shadow_ray_count = 2
    scene.eevee.shadow_step_count = 6
    scene.eevee.use_raytracing = False
    scene.display_settings.display_device = "sRGB"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    scene.sequencer_colorspace_settings.name = "sRGB"
    # Blender writes File/Date/RenderTime tEXt chunks by default, which makes
    # PNG bytes differ between otherwise identical renders.  Turning every
    # stamp field off removes those chunks; the remaining eXIf/oFFs/pHYs
    # chunks are constant.  This keeps PNG SHA256 reproducible without a
    # second encode pass.
    scene.render.use_stamp = False
    for prop in dir(scene.render):
        if prop.startswith("use_stamp"):
            try:
                setattr(scene.render, prop, False)
            except (AttributeError, TypeError):
                pass


def set_character_only(scene, enabled: bool) -> None:
    coll = bpy.data.collections.get(BACKGROUND_COLLECTION)
    if coll is not None:
        coll.hide_render = bool(enabled)


def resolve_path(path) -> Path:
    """Resolve a CLI path against the project root, not Blender's CWD."""
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def render_still(scene, path: Path, transparent: bool = False) -> float:
    path = resolve_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    scene.render.film_transparent = bool(transparent)
    scene.render.image_settings.color_mode = "RGBA" if transparent else "RGB"
    scene.render.filepath = str(path)
    start = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    return time.perf_counter() - start


def render_mask_rgba(scene, path: Path) -> float:
    """Fast character silhouette render: 1 TAA sample, shadows off.

    The callers are responsible for hiding the background and restoring
    film_transparent/color_mode afterwards.
    """
    prev_samples = scene.eevee.taa_render_samples
    prev_taa = scene.eevee.taa_samples
    prev_shadows = scene.eevee.use_shadows
    try:
        scene.eevee.taa_render_samples = 1
        scene.eevee.taa_samples = 1
        scene.eevee.use_shadows = False
        return render_still(scene, path, transparent=True)
    finally:
        scene.eevee.taa_render_samples = prev_samples
        scene.eevee.taa_samples = prev_taa
        scene.eevee.use_shadows = prev_shadows


# ---------------------------------------------------------------------------
# PNG helpers (exact 8-bit grayscale mask, no colour management)
# ---------------------------------------------------------------------------
def _png_chunk(kind: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + kind
        + data
        + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    )


def write_gray_png(path: Path, array: np.ndarray) -> None:
    """Write an 8-bit grayscale PNG without any colour management."""
    array = np.asarray(array, dtype=np.uint8)
    if array.ndim != 2:
        raise ValueError("gray PNG expects a 2-D array")
    height, width = array.shape
    raw = b"".join(b"\x00" + array[y].tobytes() for y in range(height))
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
        + _png_chunk(b"IDAT", zlib.compress(raw, 9))
        + _png_chunk(b"IEND", b"")
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def write_rgb_png(path: Path, array: np.ndarray) -> None:
    """Write an 8-bit RGB PNG without any colour management."""
    array = np.asarray(array, dtype=np.uint8)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("RGB PNG expects an HxWx3 array")
    height, width = array.shape[:2]
    raw = b"".join(b"\x00" + array[y].tobytes() for y in range(height))
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + _png_chunk(b"IDAT", zlib.compress(raw, 9))
        + _png_chunk(b"IEND", b"")
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def canonicalize_png(path: Path) -> None:
    """Strip non-deterministic PNG metadata and re-encode deterministically.

    Blender writes Date/RenderTime/File tEXt chunks, which makes byte-wise
    reproducibility impossible even when every pixel is identical.  Keeping
    only IHDR/IDAT/IEND also removes the render-time metadata.  The raw
    filtered scanlines are re-compressed at a fixed zlib level, so identical
    pixels produce identical bytes.
    """
    path = Path(path)
    data = path.read_bytes()
    signature = b"\x89PNG\r\n\x1a\n"
    if not data.startswith(signature):
        return
    pos = 8
    ihdr = None
    idat = bytearray()
    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        kind = data[pos + 4:pos + 8]
        end = pos + 12 + length
        if end > len(data):
            break
        body = data[pos + 8:pos + 8 + length]
        if kind == b"IHDR":
            ihdr = body
        elif kind == b"IDAT":
            idat.extend(body)
        elif kind == b"IEND":
            break
        pos = end
    if ihdr is None or not idat:
        return
    try:
        raw = zlib.decompress(bytes(idat))
    except zlib.error:
        return
    png = (
        signature
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(raw, 9))
        + _png_chunk(b"IEND", b"")
    )
    path.write_bytes(png)


def rgba_to_gray_png(rgba_path: Path, gray_path: Path) -> None:
    """Convert the alpha of a transparent render into an 8-bit gray mask."""
    img = bpy.data.images.load(str(rgba_path), check_existing=False)
    try:
        img.colorspace_settings.name = "Non-Color"
        width, height = img.size
        pixels = np.empty(width * height * 4, dtype=np.float32)
        img.pixels.foreach_get(pixels)
        alpha = pixels.reshape(height, width, 4)[:, :, 3]
        gray = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)
        # Blender images are bottom-up; PNG is top-down.
        write_gray_png(gray_path, gray[::-1])
    finally:
        bpy.data.images.remove(img)


def load_png_rgba(path: Path) -> np.ndarray:
    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        img.colorspace_settings.name = "Non-Color"
        width, height = img.size
        pixels = np.empty(width * height * 4, dtype=np.float32)
        img.pixels.foreach_get(pixels)
        return pixels.reshape(height, width, 4)[::-1]
    finally:
        bpy.data.images.remove(img)


# ---------------------------------------------------------------------------
# Output / metadata
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def aggregate_sha256(paths: list[Path]) -> str:
    """Stable aggregate over the per-file SHA256 digests in given order."""
    h = hashlib.sha256()
    for path in paths:
        h.update(bytes.fromhex(sha256_file(path)))
    return h.hexdigest()


def save_params_npz(path: Path, motion: np.ndarray, fps: int) -> None:
    motion = np.asarray(motion, dtype=np.float32)
    frames = np.arange(len(motion), dtype=np.int32)
    np.savez(
        path,
        motion=motion,
        velocity=velocity_from_motion(motion, fps).astype(np.float32),
        frame=frames,
        time=(frames.astype(np.float32) / float(fps)),
    )


def read_motion_npz(path: Path) -> tuple[np.ndarray, dict]:
    with np.load(path) as data:
        motion = np.asarray(data["motion"], dtype=np.float32)
        meta = {k: np.asarray(data[k]) for k in data.files if k != "motion"}
    return motion, meta


def write_clip_meta(path: Path, *, clip_id: str, split: str, source: str, fps: int,
                    num_frames: int, resolution: int, seed: int,
                    params_path: Path, frame_paths: list[Path],
                    mask_paths: list[Path] | None,
                    extra_meta: dict | None = None) -> dict:
    meta = {
        "clip_id": clip_id,
        "split": split,
        "source": source,
        "fps": int(fps),
        "num_frames": int(num_frames),
        "resolution": [int(resolution), int(resolution)],
        "seed": int(seed),
        "motion_version": "0.1.0",
        "scene_version": str(bpy.context.scene.get("nru_scene_version", SCENE_VERSION)),
        "blender_version": ".".join(str(v) for v in bpy.app.version[:3]),
        "params_sha256": sha256_file(params_path),
        "frames_sha256": aggregate_sha256(frame_paths),
        "mask_sha256": aggregate_sha256(mask_paths) if mask_paths else "",
    }
    # Opt-in additions only; a stock render keeps the exact v0 key set.
    override = camera_override()
    if override:
        meta["scene_version"] = f"{meta['scene_version']}+{override['name']}"
        meta["camera_override"] = override
    if extra_meta:
        meta.update(extra_meta)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta


def render_clip_arrays(
    scene,
    rig,
    motion: np.ndarray,
    plan,
    *,
    out_dir: Path,
    fps: int,
    resolution: int,
    samples: int,
    mask: bool,
    start: int = 0,
    end: int | None = None,
    clip_id: str | None = None,
    split: str = "train",
    source: str = "procedural",
    seed: int | None = None,
    regions: bool = False,
    extra_meta: dict | None = None,
) -> dict:
    """Render one clip.  Shared by render_clip.py and render_arkit_demo.py.

    Every frame applies motion[i] exactly once, then renders the full frame
    and (optionally) the mask from that same scene state.  Existing outputs
    are skipped so runs can resume.
    """
    out_dir = resolve_path(out_dir)
    frames_dir = out_dir / "frames"
    masks_dir = out_dir / "masks"
    temp_dir = out_dir / "_mask_rgba"
    frames_dir.mkdir(parents=True, exist_ok=True)
    if mask:
        masks_dir.mkdir(parents=True, exist_ok=True)

    motion = np.asarray(motion, dtype=np.float32)
    total_frames = len(motion)
    clip_id = clip_id or getattr(plan, "clip_id", out_dir.name)
    plan.clip_id = clip_id
    if seed is None:
        seed = int(getattr(plan, "seed", 0))

    (out_dir / "plan.json").write_text(plan.to_json() + "\n", encoding="utf-8")
    params_path = out_dir / "params.npz"
    save_params_npz(params_path, motion, fps)

    start = max(0, int(start))
    end = total_frames - 1 if end is None else min(total_frames - 1, int(end))
    if end < start:
        raise ValueError(f"empty frame range {start}..{end}")

    configure_render(scene, resolution=int(resolution), samples=int(samples),
                     fps=fps, transparent=False)
    scene.frame_start = 0
    scene.frame_end = max(0, total_frames - 1)

    region_projector = None
    region_boxes: dict[int, dict] = {}
    if regions:
        import nru_regions

        region_projector = nru_regions.RegionProjector(scene, rig)

    total = 0.0
    full_times: list[float] = []
    mask_times: list[float] = []
    rendered = 0
    skipped = 0
    t_clip0 = time.perf_counter()

    for i in range(start, end + 1):
        frame_path = frames_dir / f"{i:06d}.png"
        mask_path = masks_dir / f"{i:06d}.png"
        have_frame = frame_path.exists() and frame_path.stat().st_size > 0
        have_mask = (not mask) or (mask_path.exists() and mask_path.stat().st_size > 0)
        if have_frame and have_mask:
            skipped += 1
            print(f"[{i:06d}] skip (frame=yes, mask={'yes' if mask else 'n/a'})")
            continue

        t_frame0 = time.perf_counter()
        apply_motion(scene, motion[i], rig)
        scene.frame_set(i)
        if region_projector is not None:
            # Same scene state as the frame rendered right below.
            region_boxes[i] = region_projector.boxes(scene)
        t_apply = time.perf_counter() - t_frame0

        t_full = 0.0
        if not have_frame:
            t0 = time.perf_counter()
            render_still(scene, frame_path, transparent=False)
            t_full = time.perf_counter() - t0
            full_times.append(t_full)

        t_mask = 0.0
        if mask and not have_mask:
            temp_rgba = temp_dir / f"{i:06d}.png"
            set_character_only(scene, True)
            try:
                t0 = time.perf_counter()
                render_mask_rgba(scene, temp_rgba)
                rgba_to_gray_png(temp_rgba, mask_path)
                t_mask = time.perf_counter() - t0
            finally:
                set_character_only(scene, False)
                scene.render.film_transparent = False
                scene.render.image_settings.color_mode = "RGB"
                if temp_rgba.exists():
                    temp_rgba.unlink()
            mask_times.append(t_mask)

        elapsed = time.perf_counter() - t_frame0
        total += elapsed
        rendered += 1
        print(
            f"[{i:06d}] apply={t_apply:.4f}s full={t_full:.4f}s mask={t_mask:.4f}s "
            f"frame_total={elapsed:.4f}s"
        )

    if temp_dir.exists():
        try:
            temp_dir.rmdir()
        except OSError:
            pass

    if region_projector is not None:
        import nru_regions

        # Frames skipped above (resume / partial range) are projection-only.
        for i in range(total_frames):
            if i not in region_boxes:
                apply_motion(scene, motion[i], rig)
                scene.frame_set(i)
                region_boxes[i] = region_projector.boxes(scene)
        regions_path = out_dir / "regions.npz"
        nru_regions.save_regions_npz(regions_path, {
            name: np.stack([region_boxes[i][name] for i in range(total_frames)])
            for name in nru_regions.REGION_NAMES
        })
        extra_meta = dict(extra_meta or {})
        extra_meta["regions"] = {
            "file": "regions.npz",
            "version": "regions-v0",
            "names": list(nru_regions.REGION_NAMES),
            "sha256": sha256_file(regions_path),
        }

    frame_paths = [frames_dir / f"{i:06d}.png" for i in range(total_frames)
                   if (frames_dir / f"{i:06d}.png").exists()]
    mask_paths = None
    if mask:
        mask_paths = [masks_dir / f"{i:06d}.png" for i in range(total_frames)
                      if (masks_dir / f"{i:06d}.png").exists()]

    meta = write_clip_meta(
        out_dir / "meta.json",
        clip_id=clip_id,
        split=split,
        source=source,
        fps=fps,
        num_frames=total_frames,
        resolution=int(resolution),
        seed=seed,
        params_path=params_path,
        frame_paths=frame_paths,
        mask_paths=mask_paths,
        extra_meta=extra_meta,
    )

    wall = time.perf_counter() - t_clip0
    print(
        f"nru render_clip: {total_frames} frames, rendered {rendered}, skipped {skipped}, "
        f"range {start}..{end}, rendered_total={total:.3f}s, wall={wall:.3f}s"
    )
    if full_times:
        print(f"nru render_clip: full avg={np.mean(full_times):.4f}s over {len(full_times)} frames")
    if mask_times:
        print(f"nru render_clip: mask avg={np.mean(mask_times):.4f}s over {len(mask_times)} frames")
    print("nru render_clip: meta=" + json.dumps(meta, ensure_ascii=False))
    return {
        "meta": meta,
        "rendered": rendered,
        "skipped": skipped,
        "total": total,
        "wall": wall,
        "full_times": full_times,
        "mask_times": mask_times,
    }


def parse_motion_json(text: str) -> np.ndarray:
    """Accept an inline JSON object or a path to a JSON file.

    The object may be named 18-dim keys, or ``{"motion": [...]}``.
    """
    stripped = text.strip()
    if stripped.startswith("{") or stripped.startswith("["):
        payload = json.loads(stripped)
    else:
        payload = json.loads(Path(text).read_text(encoding="utf-8"))
    motion = np.zeros(NUM_DIMS, dtype=np.float32)
    if isinstance(payload, dict):
        if "motion" in payload and not any(name in payload for name in DIM_INDEX):
            values = payload["motion"]
            if isinstance(values, dict):
                for name, value in values.items():
                    motion[DIM_INDEX[name]] = float(value)
            else:
                motion[:] = np.asarray(values, dtype=np.float32)
        else:
            for name, value in payload.items():
                if name in DIM_INDEX:
                    motion[DIM_INDEX[name]] = float(value)
    else:
        motion[:] = np.asarray(payload, dtype=np.float32)
    return clamp_motion(motion)


def set_scene_frame(scene, frame: int) -> None:
    scene.frame_set(int(frame))


def format_seconds(seconds: float) -> str:
    return f"{seconds:.4f}s"
