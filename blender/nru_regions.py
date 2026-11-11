"""Per-frame projected face regions for the NRU grey model (opt-in).

``RegionProjector`` computes, once per process, five vertex index sets on the
*evaluated* body mesh (after the MASK modifier, i.e. exactly the vertices that
are rendered) and then, for any scene state, the tight 2-D box of each set in
normalized image coordinates::

    [x0, y0, x1, y1]   0..1, x -> right, y -> down, origin top-left

which is the PNG convention (``world_to_camera_view`` with y flipped).  Boxes
are NOT clipped to the frame, so values slightly outside 0..1 mean that the
region leaves the picture.

Region definitions (all on the body mesh ``Human``)
---------------------------------------------------
head    vertices whose skin weight on the ``head`` bone and all of its
        descendants (jaw, facial muscles, eyes, tongue ...) is >= 0.5 of the
        vertex' total bone weight: skull top -> chin, ears included, neck
        excluded.
face    vertices displaced by >= ``FACE_MIN_DISP`` by at least one of the
        ARKit shape keys that Motion State v0 drives (blink, brows, jawOpen,
        smile, frown, funnel, pucker, close): brows -> chin.
mouth   the MakeHuman ``lips`` vertex group plus the vertices displaced by
        >= ``MOUTH_REL_DISP`` x (key maximum) by mouthSmileLeft/Right,
        mouthFunnel or mouthPucker.  jawOpen is deliberately not thresholded
        here (its largest displacement is the chin, not the lips); the lips
        themselves follow the jaw, so the box still opens with the mouth.
eye_l   the eyeball of the character's LEFT eye (mesh ``Human.low-poly``,
        the half at +X; on the viewer's right in a frontal picture) plus the
        eyelid vertices of the body mesh: displaced by >= ``EYE_REL_DISP`` x
        (key maximum) by eyeBlinkLeft and lying within ``EYE_PAD`` of the
        eyeball's rest x/z extent (the raw MPFB blink key also drags part of
        the nose bridge and cheek, which the extent test removes).
eye_r   same with the -X eyeball and eyeBlinkRight (character's right).

The sets are found empirically on the evaluated mesh (set one key to 1,
evaluate, diff), so they do not depend on the vertex order of the original
mesh surviving the modifier stack.
"""

from __future__ import annotations

import bpy
import numpy as np

import nru_blender as nb

REGION_NAMES = ("head", "face", "eye_l", "eye_r", "mouth")

BODY_OBJECT = "Human"
HEAD_BONE = "head"
HEAD_WEIGHT_MIN = 0.5
LIPS_GROUP = "lips"

FACE_KEYS = (
    "eyeBlinkLeft", "eyeBlinkRight",
    "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "browDownLeft", "browDownRight",
    "jawOpen", "mouthSmileLeft", "mouthSmileRight",
    "mouthFrownLeft", "mouthFrownRight",
    "mouthFunnel", "mouthPucker", "mouthClose",
)
MOUTH_KEYS = ("mouthSmileLeft", "mouthSmileRight", "mouthFunnel", "mouthPucker")
FACE_MIN_DISP = 0.0010      # metres
MOUTH_REL_DISP = 0.5        # fraction of the key's largest displacement
EYE_REL_DISP = 0.5
EYE_PAD = 0.004             # metres around the eyeball's rest extent
EYE_OBJECT = "Human.low-poly"

DEFINITIONS = {
    "convention": "[x0,y0,x1,y1] normalized image coords, x right, y down, origin top-left; not clipped",
    "mesh": BODY_OBJECT,
    "head": f"skin weight on '{HEAD_BONE}' bone + descendants >= {HEAD_WEIGHT_MIN}",
    "face": f"displaced >= {FACE_MIN_DISP * 1000:.1f} mm by any of {list(FACE_KEYS)}",
    "mouth": f"vertex group '{LIPS_GROUP}' + displaced >= {MOUTH_REL_DISP} x key max by {list(MOUTH_KEYS)}",
    "eye_l": f"{EYE_OBJECT} eyeball at +X (character's left) + body verts displaced >= {EYE_REL_DISP} x key max "
             f"by eyeBlinkLeft within {EYE_PAD * 1000:.0f} mm of the eyeball x/z extent",
    "eye_r": f"same with the -X eyeball (character's right) and eyeBlinkRight",
}


def _body_object():
    obj = bpy.data.objects.get(BODY_OBJECT)
    if obj is None or obj.type != "MESH":
        meshes = [o for o in nb.character_meshes() if o.data.shape_keys]
        if not meshes:
            raise RuntimeError("no character mesh with shape keys")
        obj = max(meshes, key=lambda o: len(o.data.vertices))
    return obj


def _eval_coords(obj) -> np.ndarray:
    """World-space coordinates of the evaluated (deformed) mesh, (N,3) float64."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(depsgraph)
    mesh = ev.to_mesh()
    try:
        co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
    finally:
        ev.to_mesh_clear()
    co = co.reshape(-1, 3).astype(np.float64)
    mw = np.array(obj.matrix_world, dtype=np.float64)
    return co @ mw[:3, :3].T + mw[:3, 3]


def project_points(scene, world_co: np.ndarray) -> np.ndarray:
    """Vectorised ``bpy_extras.object_utils.world_to_camera_view`` + y flip.

    Returns (N,2) image coordinates (x right, y down, 0..1 inside the frame).
    Honours sensor size, sensor fit and lens shift because it uses
    ``Camera.view_frame`` exactly like the bpy_extras helper.
    """
    cam = scene.camera
    inv = np.array(cam.matrix_world.normalized().inverted(), dtype=np.float64)
    local = world_co @ inv[:3, :3].T + inv[:3, 3]
    z = -local[:, 2]
    frame = [np.array(v, dtype=np.float64) for v in cam.data.view_frame(scene=scene)[:3]]
    if cam.data.type != "ORTHO":
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = z / -frame[0][2]
    else:
        scale = np.ones_like(z)
    min_x, max_x = frame[2][0] * scale, frame[1][0] * scale
    min_y, max_y = frame[1][1] * scale, frame[0][1] * scale
    with np.errstate(divide="ignore", invalid="ignore"):
        x = (local[:, 0] - min_x) / (max_x - min_x)
        y = (local[:, 1] - min_y) / (max_y - min_y)
    return np.stack([x, 1.0 - y], axis=1)


class RegionProjector:
    """Vertex sets computed once; ``boxes(scene)`` for the current state."""

    def __init__(self, scene, rig=None):
        self.scene = scene
        self.rig = rig or nb.find_rig()
        self.obj = _body_object()
        self.eye_obj = bpy.data.objects.get(EYE_OBJECT)
        if self.eye_obj is None:
            raise RuntimeError(f"scene has no {EYE_OBJECT!r} eyeball mesh")
        self.eye_sets: dict[str, np.ndarray] = {}
        self.sets = self._build_sets()

    # -- one-off set construction -----------------------------------------
    def _build_sets(self) -> dict[str, np.ndarray]:
        scene, rig, obj = self.scene, self.rig, self.obj
        nb.reset_character(scene, rig)
        bpy.context.view_layer.update()
        base = _eval_coords(obj)
        n = len(base)

        # Skin weights straight from the evaluated mesh (survives MASK).
        head_bones = set()

        def walk(bone):
            head_bones.add(bone.name)
            for child in bone.children:
                walk(child)

        walk(rig.data.bones[HEAD_BONE])
        bone_names = {b.name for b in rig.data.bones}
        group_names = [g.name for g in obj.vertex_groups]
        is_bone = np.array([name in bone_names for name in group_names], dtype=bool)
        is_head = np.array([name in head_bones for name in group_names], dtype=bool)
        lips_index = group_names.index(LIPS_GROUP) if LIPS_GROUP in group_names else -1

        depsgraph = bpy.context.evaluated_depsgraph_get()
        ev = obj.evaluated_get(depsgraph)
        mesh = ev.to_mesh()
        head_w = np.zeros(n, dtype=np.float64)
        total_w = np.zeros(n, dtype=np.float64)
        lips = np.zeros(n, dtype=bool)
        try:
            for i, vert in enumerate(mesh.vertices):
                for g in vert.groups:
                    gi = g.group
                    if gi == lips_index and g.weight > 0.0:
                        lips[i] = True
                    if is_bone[gi]:
                        total_w[i] += g.weight
                        if is_head[gi]:
                            head_w[i] += g.weight
        finally:
            ev.to_mesh_clear()
        head = (total_w > 0) & (head_w >= HEAD_WEIGHT_MIN * np.maximum(total_w, 1e-12))

        # Shape-key displacement on the evaluated mesh.
        keys = obj.data.shape_keys.key_blocks
        disp: dict[str, np.ndarray] = {}
        for name in sorted(set(FACE_KEYS) | set(MOUTH_KEYS)):
            key = keys.get(name)
            if key is None:
                raise KeyError(f"{obj.name} has no shape key {name!r}")
            key.value = 1.0
            bpy.context.view_layer.update()
            disp[name] = np.linalg.norm(_eval_coords(obj) - base, axis=1)
            key.value = 0.0
        bpy.context.view_layer.update()

        face = np.zeros(n, dtype=bool)
        for name in FACE_KEYS:
            face |= disp[name] >= FACE_MIN_DISP
        face &= head
        mouth = lips.copy()
        for name in MOUTH_KEYS:
            mouth |= disp[name] >= MOUTH_REL_DISP * disp[name].max()
        eye_base = _eval_coords(self.eye_obj)
        self.eye_count = len(eye_base)
        eyes = {}
        for name, key, side in (("eye_l", "eyeBlinkLeft", eye_base[:, 0] > 0.0),
                                ("eye_r", "eyeBlinkRight", eye_base[:, 0] < 0.0)):
            ball = eye_base[side]
            if len(ball) == 0:
                raise RuntimeError(f"no eyeball vertices for {name}")
            lo, hi = ball.min(axis=0) - EYE_PAD, ball.max(axis=0) + EYE_PAD
            near = ((base[:, 0] >= lo[0]) & (base[:, 0] <= hi[0])
                    & (base[:, 2] >= lo[2]) & (base[:, 2] <= hi[2]))
            eyes[name] = (disp[key] >= EYE_REL_DISP * disp[key].max()) & near
            self.eye_sets[name] = np.flatnonzero(side)
        eye_l, eye_r = eyes["eye_l"], eyes["eye_r"]

        sets = {"head": head, "face": face, "eye_l": eye_l, "eye_r": eye_r, "mouth": mouth}
        out = {}
        for name in REGION_NAMES:
            idx = np.flatnonzero(sets[name])
            if idx.size == 0:
                raise RuntimeError(f"region {name!r} has no vertices")
            out[name] = idx
        # Left/right sanity: the character faces -Y, its left is +X.
        if base[out["eye_l"], 0].mean() <= base[out["eye_r"], 0].mean():
            raise RuntimeError("eye_l/eye_r vertex sets are swapped")
        self.base_count = n
        return out

    # -- per-frame ----------------------------------------------------------
    def boxes(self, scene=None) -> dict[str, np.ndarray]:
        """Boxes for the CURRENT scene state (call after nb.apply_motion)."""
        scene = scene or self.scene
        co = _eval_coords(self.obj)
        eye_co = _eval_coords(self.eye_obj)
        if len(co) != self.base_count or len(eye_co) != self.eye_count:
            raise RuntimeError("evaluated vertex count changed")
        out = {}
        for name, idx in self.sets.items():
            pts3 = co[idx]
            if name in self.eye_sets:
                pts3 = np.concatenate([pts3, eye_co[self.eye_sets[name]]])
            pts = project_points(scene, pts3)
            out[name] = np.array(
                [pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()],
                dtype=np.float32,
            )
        return out

    def describe(self) -> dict:
        info = dict(DEFINITIONS)
        info["vertex_counts"] = {
            name: int(len(idx)) + int(len(self.eye_sets.get(name, ())))
            for name, idx in self.sets.items()
        }
        return info


def save_regions_npz(path, boxes_per_frame: dict[str, np.ndarray]) -> None:
    np.savez(path, **{name: np.asarray(boxes_per_frame[name], dtype=np.float32)
                      for name in REGION_NAMES})
