#!/usr/bin/env python
"""M3.5 身体动作：金模型渲染、查看器参数一致性、定点位宽核对。

  node scripts/m3_5_viewer_ref.mjs
  python scripts/m3_5_body.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from sru import clips, control_update as C, motion as M, quantize, spring as SP
from sru.asset.format import read_sru
from sru.asset.vrm import load_vrm
from sru.raster import Camera, look_at
import m3_1_dims as S1
import m3_2_spring as S2

ASSET = REPO / "tmp" / "mingyue_5000.sru"
CLIP = REPO / "sru" / "data" / "clips" / "body_wave.motion.json"
SIZE = (400, 500)
FRAMES = [0, 20, 40, 60, 80, 100]
CAM = ((0.0, 1.20, 4.40), (0.0, 1.10, 0.0), 34.0)
BONES = ["spine", "neck", "leftUpperArm", "rightUpperArm", "leftLowerArm", "rightLowerArm"]


def load_body_clip():
    motion, fps, meta = clips.read_clip(CLIP)
    body = meta.get("body")
    if body is None:
        body = clips.builtin_body_clip("body_wave")[2]
    return motion, fps, np.asarray(body, dtype=np.float64)


def main() -> int:
    t0 = time.perf_counter()
    motion, fps, body = load_body_clip()
    asset = read_sru(ASSET)
    data = C.ControlUpdateData.from_asset(asset)
    pose_rig = M.PoseRig.from_asset(asset)
    srig = SP.SpringRig(pose_rig, asset.spring_data, asset.bone_nodes)
    sim = SP.SpringSimulator(srig)
    dt = 1.0 / fps
    first = np.asarray(motion[0], dtype=np.float64)
    for _ in range(120):
        sim.advance(first, dt, body=body[0])

    skins, cps, weights_all = [], [], []
    max_rot = max_trans = 0
    saturations = 0
    for f in range(len(motion)):
        m = np.asarray(motion[f], dtype=np.float64)
        b = body[f]
        skin = sim.advance(m, dt, body=b)
        w = M.expression_weight_vector(m, asset.expression_names)
        wq = M.quantize_expression_weights(w)
        rot, trans = M.quantize_skin_matrices(skin)
        max_rot = max(max_rot, int(np.abs(rot).max()))
        max_trans = max(max_trans, int(np.abs(trans).max()))
        cp, sat = C.update(data, wq, rot, trans, return_saturated=True)
        saturations += int(sat)
        skins.append(skin)
        cps.append(cp)
        weights_all.append(w)

    # 位宽核对
    width = {
        "frames": len(motion),
        "max_abs_rot_q14": max_rot,
        "rot_int16_limit": 32767,
        "max_abs_trans_q20": max_trans,
        "trans_design_limit": 1 << 24,
        "max_abs_trans_m": max_trans / float(1 << 20),
        "saturated_control_points": saturations,
        "ctrl_min": int(min(int(c.min()) for c in cps)),
        "ctrl_max": int(max(int(c.max()) for c in cps)),
        "ctrl_int16_limit": 32767,
    }

    # 查看器参数对比
    match = {}
    node_path = REPO / "tmp" / "m3_5_viewer_params.json"
    if node_path.exists():
        ref = json.loads(node_path.read_text(encoding="utf-8"))
        names = ref["names"]
        wmax = 0.0
        rmax = {}
        for f in range(len(motion)):
            py = M.expression_weights(motion[f])
            pw = np.array([py.get(n, 0.0) for n in names])
            wmax = max(wmax, float(np.abs(pw - np.array(ref["frames"][f]["weights"])).max()))
            entries = pose_rig._rotations_for(motion[f], body=body[f])
            for name in BONES + ["head"]:
                b = pose_rig.humanoid[name]
                R = M._euler_world(entries[int(b)]) if int(b) in entries else np.eye(3)
                V = np.asarray(ref["frames"][f]["rotations"][name]).reshape(3, 3).T
                rmax[name] = max(rmax.get(name, 0.0), float(np.abs(R - V).max()))
        match = {"frames": len(motion), "weight_max_diff": wmax,
                 "rotation_max_diff": rmax}
    else:
        match = {"error": f"missing {node_path}; run node scripts/m3_5_viewer_ref.mjs"}

    # v0 兼容：18 维路径与“只有 head”手写公式逐位比较
    v0 = np.asarray(motion[0], dtype=np.float64).copy()
    v0[0], v0[1], v0[2] = 0.7, -0.4, 0.3
    p_new = pose_rig.pose_world(v0)
    rest = pose_rig.rest
    head = pose_rig.head_bone
    rel = pose_rig.rest_relative()
    p_old = np.empty_like(rest)
    for b in pose_rig.order:
        p = int(pose_rig.parents[b])
        base = rel[b].copy() if p < 0 else p_old[p] @ rel[b]
        if b == head:
            anchor = rest[head][:3, 3]
            r3 = M.head_world_rotation(v0)
            tr = np.eye(4)
            tr[:3, :3] = r3
            tr[:3, 3] = anchor - r3 @ anchor
            loc = np.linalg.inv(rest[int(pose_rig.parents[head])]) @ tr @ rest[head]
            base = loc if p < 0 else p_old[p] @ loc
        p_old[b] = base
    v0_diff = float(np.abs(p_new - p_old).max())

    # 渲染 6 帧全身
    cam = Camera(width=SIZE[0], height=SIZE[1], fov_y_deg=CAM[2],
                 view=look_at(CAM[0], CAM[1]))
    ref_mesh = None
    if (REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm").exists():
        ref_mesh = S1.ReferenceMesh(load_vrm(REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"))
    rows = []
    render_seconds = []
    for f in FRAMES:
        t1 = time.perf_counter()
        m = np.asarray(motion[f], dtype=np.float64)
        wq = M.quantize_expression_weights(M.expression_weight_vector(m, asset.expression_names))
        rot, trans = M.quantize_skin_matrices(skins[f])
        cp = C.update(data, wq, rot, trans)
        gold = S1.render_gold(asset, cp, cam)
        ref_img = None
        if ref_mesh is not None:
            ref_img = S1.rasterize(ref_mesh.skinned_vertices(m, skins[f]),
                                   ref_mesh.triangles, ref_mesh.colors, cam)
        render_seconds.append(round(time.perf_counter() - t1, 2))
        rows.append((f, ref_img, gold))

    if ref_mesh is not None:
        pad = 18
        canvas = Image.new("RGB", (SIZE[0] * 2, pad + len(rows) * (SIZE[1] + pad)), (250, 250, 250))
        draw = ImageDraw.Draw(canvas)
        draw.text((4, 3), "original VRM mesh (same skin matrices)", fill=(20, 20, 20))
        draw.text((SIZE[0] + 4, 3), "SRU golden (fixed-point + spring)", fill=(20, 20, 20))
        for i, (f, ref_img, gold) in enumerate(rows):
            y = pad + i * (SIZE[1] + pad)
            draw.text((4, y + 2), f"frame {f}", fill=(20, 20, 20))
            draw.text((SIZE[0] + 4, y + 2), f"frame {f}", fill=(20, 20, 20))
            canvas.paste(Image.fromarray(ref_img), (0, y + pad))
            canvas.paste(Image.fromarray(gold), (SIZE[0], y + pad))
        out = REPO / "docs" / "images" / "m3_5_body_sheet.png"
        canvas.save(out)
        print("wrote", out)

    stats = {
        "clip": str(CLIP), "frames": len(motion), "fps": fps,
        "size": list(SIZE), "frame_picks": FRAMES,
        "width": width, "viewer_match": match, "v0_pose_max_diff": v0_diff,
        "render_seconds": render_seconds,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    out = REPO / "tmp" / "m3_5_body.json"
    out.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: stats[k] for k in ("width", "viewer_match", "v0_pose_max_diff",
                                            "render_seconds", "seconds")}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
