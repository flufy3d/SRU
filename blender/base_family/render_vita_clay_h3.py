"""Render the clay preview in h3_vita camera space (CLDA compositing).

This is the second clay set: the first set used the B1-closeup camera and could
not be composited over h3_vita control maps.  Here the camera always comes from
``data/base_family/h3_vita/<clip>/camera.json``:

- synthetic yaw views: ``pilot_05_heldout`` h3_vita camera; head rotated to
  yaw 0/+20/-20/+30/-30 with pitch/roll 0;
- exact poses: corresponding h3_vita camera and ``control_maps_vita`` control7.

The head asset is read-only.  Run:
  blender -b -P blender/base_family/render_vita_clay_h3.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "blender", ROOT / "blender" / "base_family"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from nru.base.export import PAYLOAD_FILES, aggregate_hash  # noqa: E402
from render_vita_clay import (HEAD, HEAD_HASH, RES, load_head, png_size,  # noqa: E402
                              render, reset_pose, set_camera_from_json,
                              set_head_pose, setup_scene)

OUT = ROOT / "runs" / "base_family" / "head_anime_vita" / "clay_h3"
OUT.mkdir(parents=True, exist_ok=True)
H3_VITA = ROOT / "data" / "base_family" / "h3_vita"
CONTROL_VITA = ROOT / "runs" / "base_family" / "control_maps_vita"
CLIPS = (("pilot_05_heldout", 0),
         ("pilot_04_turn_pitch", 13),
         ("pilot_08_heldout_turn", 33))


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    head_hash_before = aggregate_hash([HEAD / n for n in PAYLOAD_FILES])
    if head_hash_before != HEAD_HASH:
        raise RuntimeError(f"head hash changed before clay_h3 render: {head_hash_before}")

    obj, shape_names = load_head()
    scene, cam = setup_scene()

    rig = json.loads((ROOT / "data" / "base_family" / "rig_mpfb.json")
                     .read_text(encoding="utf-8"))
    head_bone = next(b for b in rig["bones"] if b["name"] == "head")
    pivot = Vector(tuple(float(v) for v in head_bone["head"]))

    # Synthetic yaw views: one fixed h3_vita camera, head rotates.
    yaw_cam_path = H3_VITA / "pilot_05_heldout" / "camera.json"
    yaw_cam = json.loads(yaw_cam_path.read_text(encoding="utf-8"))
    views = []
    for yaw in (0, 20, -20, 30, -30):
        reset_pose(obj, shape_names)
        set_head_pose(obj, yaw, 0.0, 0.0, pivot)
        set_camera_from_json(scene, yaw_cam)
        name = f"clay_h3_yaw_{yaw:+03d}.png".replace("+", "p").replace("-", "m")
        path = OUT / name
        render(path)
        views.append({
            "file": name,
            "view_yaw_deg": yaw,
            "head_pose_deg": [float(yaw), 0.0, 0.0],
            "control7": [float(yaw) / 30.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "control_mask": [1] * 7,
            "pose_source": "synthetic_head_yaw",
            "camera_json": rel(yaw_cam_path),
            "camera": yaw_cam,
            "resolution": [RES, RES],
            "head_hash": head_hash_before,
            "png_size": list(png_size(path)),
        })

    # Exact A/Vita control-map poses, corresponding h3_vita camera.
    exact = []
    for clip, frame in CLIPS:
        control_path = CONTROL_VITA / clip / "control.npz"
        with np.load(control_path) as data:
            cp = data["control7"][frame].astype(np.float64)
            mask = data["control_mask"][frame].astype(int).tolist()
        cam_path = H3_VITA / clip / "camera.json"
        cam_json = json.loads(cam_path.read_text(encoding="utf-8"))
        reset_pose(obj, shape_names)
        for j, name in enumerate(shape_names):
            obj.data.shape_keys.key_blocks[name].value = float(cp[3 + j])
        yaw, pitch, roll = (float(cp[0]) * 30.0, float(cp[1]) * 20.0,
                            float(cp[2]) * 20.0)
        set_head_pose(obj, yaw, pitch, roll, pivot)
        set_camera_from_json(scene, cam_json)
        name = f"clay_h3_pose_{clip}_f{frame:03d}.png"
        path = OUT / name
        render(path)
        exact.append({
            "file": name,
            "clip": clip,
            "frame": frame,
            "control7": cp.tolist(),
            "control7_names": ["head_yaw", "head_pitch", "head_roll",
                               "eye_blink_l", "eye_blink_r", "mouth_open", "mouth_smile"],
            "control_mask": mask,
            "head_pose_deg": [yaw, pitch, roll],
            "pose_method": "rigid head rotation about MPFB head bone; shape keys from control7",
            "control_source": rel(control_path),
            "camera_json": rel(cam_path),
            "camera": cam_json,
            "resolution": [RES, RES],
            "head_hash": head_hash_before,
            "png_size": list(png_size(path)),
        })

    payload = {
        "version": "clay-preview-h3-v1",
        "head_id": "head_anime_vita",
        "head_hash": head_hash_before,
        "asset_unchanged": True,
        "resolution": [RES, RES],
        "camera_set": "h3_vita",
        "synthetic_yaw_camera_json": rel(yaw_cam_path),
        "material": {
            "name": "Clay_Neutral_Matte",
            "base_color": [0.82, 0.79, 0.75],
            "roughness": 0.92,
            "all_head_parts": True,
            "textures": False,
            "note": "single matte clay material on skin, brows, lids, mouth and eyes",
        },
        "views": views,
        "exact_poses": exact,
        "renderer": "blender/base_family/render_vita_clay_h3.py",
    }
    (OUT / "clay_h3_preview.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    head_hash_after = aggregate_hash([HEAD / n for n in PAYLOAD_FILES])
    if head_hash_after != HEAD_HASH:
        raise RuntimeError(f"head hash changed after clay_h3 render: {head_hash_after}")
    print("clay_h3", OUT, "head", head_hash_after, flush=True)


if __name__ == "__main__":
    main()
