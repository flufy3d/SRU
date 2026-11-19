#!/usr/bin/env python
"""M3.2 摇摆骨骼验收：性质、碰撞、90 帧转头片段与看图联系表。

  python -m tools.check_spring              # 全部（约 3 分钟）
  python -m tools.check_spring --no-images  # 只出数字

输出：
  tmp/m3_2_spring.json           性质/碰撞/逐关节最小距离
  tmp/check_spring/images/m3_2_turn_sheet.png  6 帧（原网格 | 金模型）并排
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sru.rig import control_update as C  # noqa: E402

from sru.rig import motion as M  # noqa: E402

from sru.rig import spring as SP  # noqa: E402

from sru.asset.format import read_sru  # noqa: E402
from sru.asset.vrm import load_vrm  # noqa: E402
from sru.scene.raster import Camera, look_at  # noqa: E402


from tools import check_dims as S  # noqa: E402  参考光栅与金模型渲染复用 M3.1 的口径

DEFAULT_ASSET = REPO / "tmp" / "mingyue_5000.sru"
DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"

# 胸像镜头，能同时看到头、前发、胸前和裙腰。
BUST_CAM = ((0.0, 1.35, 1.45), (0.0, 1.30, 0.0), 30.0)
CLIP_SIZE = (400, 300)
TURN_FRAMES = 90
SHEET_FRAMES = [0, 15, 30, 45, 60, 75]

REP_BONES = ["DS_hair_01_1_04", "DS_hair_03_1_04_CharakitEnd",
             "DS_hair_31_1_04_CharakitEnd", "DS_skirt_2_04_CharakitEnd",
             "DS_ribbon_tail_L_03_CharakitEnd"]


def make_motion(yaw: float = 0.0, pitch: float = 0.0) -> np.ndarray:
    motion = np.zeros(M.NUM_DIMS)
    motion[M.DIM_INDEX["head_yaw"]] = yaw
    motion[M.DIM_INDEX["head_pitch"]] = pitch
    return M.clamp_motion(motion)


def clip_motion(frame: int) -> np.ndarray:
    if frame < 30:
        yaw, pitch = frame / 30.0, 0.0
    elif frame < 60:
        yaw, pitch = 1.0, -(frame - 30) / 30.0
    else:
        yaw, pitch = 1.0 - (frame - 60) / 30.0, -1.0
    return make_motion(yaw, pitch)


def tail_angle(sim: SP.SpringSimulator, rig: SP.SpringRig, bone: int) -> float:
    """尾端相对「父姿态下直骨方向」的偏角（度）。"""
    parent = int(rig.parents[bone])
    base = rig.rel[bone] if parent < 0 else sim.last_pose[parent] @ rig.rel[bone]
    axis = base[:3, :3] @ rig.joints[bone].bone_axis_local
    p = sim.current_joint_position(bone)
    d = sim.current[bone] - p
    return float(np.degrees(np.arccos(np.clip(
        np.dot(d, axis) / (np.linalg.norm(d) * np.linalg.norm(axis) + 1e-30), -1, 1))))


def settle(sim: SP.SpringSimulator, frames: int = 180) -> np.ndarray:
    motion = make_motion()
    for _ in range(frames):
        sim.advance(motion, 1.0 / 60.0)
    return motion


def render_frame(asset, data, ref_mesh, skin, motion, cam):
    weights = M.expression_weight_vector(motion, asset.expression_names)
    weights_q = M.quantize_expression_weights(weights)
    rot, trans = M.quantize_skin_matrices(skin)
    ctrl = C.update(data, weights_q, rot, trans)
    gold = S.render_gold(asset, ctrl, cam)
    if ref_mesh is None:
        return gold, None
    verts = ref_mesh.skinned_vertices(motion, skin)
    ref = S.rasterize(verts, ref_mesh.triangles, ref_mesh.colors, cam)
    return gold, ref


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="M3.2 摇摆骨骼验收")
    ap.add_argument("--asset", type=Path, default=DEFAULT_ASSET)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=REPO / "tmp" / "check_spring")
    ap.add_argument("--image-dir", type=Path, default=REPO / "tmp" / "check_spring" / "images")
    args = ap.parse_args(argv)
    if not args.asset.exists():
        raise SystemExit(f"缺少资产 {args.asset}")

    t_all = time.perf_counter()
    asset = read_sru(args.asset)
    data = C.ControlUpdateData.from_asset(asset)
    pose = M.PoseRig.from_asset(asset)
    rig = SP.SpringRig(pose, asset.spring_data, asset.bone_nodes)
    print(f"asset {asset.num_control_points} cps; spring chains={len(rig.chains)} "
          f"joints={len(rig.joints)} colliders={len(rig.colliders)} "
          f"groups={len(asset.spring_data.get('colliderGroups', []))}", flush=True)

    bone_by_name = {name: i for i, name in enumerate(asset.bone_names)}
    rep = [(name, bone_by_name[name]) for name in REP_BONES if name in bone_by_name]
    stats = {
        "asset": str(args.asset),
        "control_points": int(asset.num_control_points),
        "chains": len(rig.chains),
        "joints": len(rig.joints),
        "colliders": len(rig.colliders),
        "representative_bones": [n for n, _ in rep],
        "fixed_dt": SP.FIXED_DT,
    }

    # ---- 1) 静止：预热后不漂移 -------------------------------------------- #
    t0 = time.perf_counter()
    sim = SP.SpringSimulator(rig)
    motion0 = settle(sim, 180)
    settled = sim.current.copy()
    for _ in range(60):
        sim.advance(motion0, 1.0 / 60.0)
    drift = float(np.abs(sim.current - settled).max())
    # 与资产静止姿态的差（碰撞体把头发/裙撑开，不等于 mesh rest）
    rest_offset = float(np.abs(settled - rig.rest_tail).max())
    stats["idle"] = {"settle_frames": 180, "post_settle_drift_m": drift,
                     "settled_vs_mesh_rest_m": rest_offset,
                     "seconds": round(time.perf_counter() - t0, 2)}
    print(f"idle: drift {drift:.3e} m, settled vs mesh rest {rest_offset * 1000:.1f} mm", flush=True)

    # ---- 2) 阶跃响应：yaw 0 -> +30°，再回 0 ------------------------------- #
    sim = SP.SpringSimulator(rig)
    settle(sim, 180)
    trail = {name: [] for name, _ in rep}
    motion_turn = make_motion(1.0)
    for frame in range(150):
        sim.advance(motion_turn, 1.0 / 60.0)
        for name, bone in rep:
            trail[name].append(tail_angle(sim, rig, bone))
    step = {}
    for name, values in trail.items():
        v = np.asarray(values)
        peak = float(v.max())
        peak_frame = int(v.argmax())
        settle_frame = None
        for k in range(len(v)):
            if np.all(np.abs(v[k:]) < 1.0):
                settle_frame = int(k)
                break
        step[name] = {"peak_deg": peak, "peak_frame": peak_frame,
                      "settle_frame_1deg": settle_frame,
                      "end_deg": float(v[-1])}
    stats["step_response"] = step
    print("step response:", json.dumps(step, ensure_ascii=False), flush=True)

    # ---- 3) 重力方向与长时稳定性 ------------------------------------------- #
    gravity = []
    for name, bone in rep:
        d = rig.rest_tail[bone] - rig.rest[bone][:3, 3]
        gravity.append(float(d[1] / (np.linalg.norm(d) + 1e-30)))
    stats["rest_tail_down_component"] = dict(zip([n for n, _ in rep], gravity))
    sim = SP.SpringSimulator(rig)
    settle(sim, 120)
    max_disp = 0.0
    finite = True
    for frame in range(600):
        motion = make_motion(1.0 if (frame // 30) % 2 == 0 else -1.0)
        sim.advance(motion, 1.0 / 60.0)
        if not np.isfinite(sim.current).all():
            finite = False
            break
        max_disp = max(max_disp, float(np.abs(sim.current - rig.rest_tail).max()))
    stats["long_run"] = {"frames": 600, "finite": finite,
                         "max_tail_displacement_m": max_disp}
    print(f"long run: finite={finite} max tail disp {max_disp * 1000:.1f} mm", flush=True)

    # ---- 4) 90 帧转头 + 低头片段：碰撞统计 + 渲染 ------------------------- #
    sim = SP.SpringSimulator(rig)
    settle(sim, 180)
    per_joint_min = {bone: 1e9 for bone in rig.joints}
    penetrations = []
    worst = {"distance": 1e9, "frame": -1, "bone": -1, "collider": ""}
    skins = []
    motions = []
    t0 = time.perf_counter()
    for frame in range(TURN_FRAMES):
        motion = clip_motion(frame)
        skin = sim.advance(motion, 1.0 / 60.0)
        skins.append(skin)
        motions.append(motion)
        for row in sim.collision_report(motion):
            bone = row["bone"]
            per_joint_min[bone] = min(per_joint_min[bone], row["distance"])
            if row["distance"] < worst["distance"]:
                worst = {"distance": row["distance"], "frame": frame,
                         "bone": bone, "collider": row["collider"]}
            if row["distance"] < -1e-3:
                penetrations.append({"frame": frame, "bone": bone,
                                     "name": asset.bone_names[bone],
                                     "collider": row["collider"],
                                     "distance_m": row["distance"]})
    sim_seconds = time.perf_counter() - t0
    stats["clip"] = {
        "frames": TURN_FRAMES,
        "simulation_seconds": round(sim_seconds, 2),
        "collision_tolerance_m": 1e-3,
        "min_distance_m": float(worst["distance"]),
        "worst": {**worst,
                  "name": asset.bone_names[worst["bone"]] if worst["bone"] >= 0 else ""},
        "penetrations": penetrations,
        "per_joint_min_m": {asset.bone_names[b]: float(v) for b, v in per_joint_min.items()},
    }
    print(f"clip: collision min {worst['distance'] * 1000:.3f} mm "
          f"({asset.bone_names[worst['bone']] if worst['bone'] >= 0 else '?'} @ {worst['frame']}), "
          f"penetrating rows {len(penetrations)}", flush=True)

    # 速度/响应曲线（给文档）
    stats["representative_angle_tracks"] = {
        name: [round(float(x), 3) for x in values[::5]]
        for name, values in trail.items()
    }

    # ---- 5) 6 帧联系表 ------------------------------------------------------ #
    if not args.no_images and args.model.exists():
        ref_mesh = S.ReferenceMesh(load_vrm(args.model))
        cam = Camera(width=CLIP_SIZE[0], height=CLIP_SIZE[1],
                     fov_y_deg=BUST_CAM[2], view=look_at(BUST_CAM[0], BUST_CAM[1]))
        rows = []
        render_seconds = []
        for frame in SHEET_FRAMES:
            t0 = time.perf_counter()
            gold, ref = render_frame(asset, data, ref_mesh, skins[frame],
                                     motions[frame], cam)
            render_seconds.append(round(time.perf_counter() - t0, 2))
            rows.append((frame, ref, gold))
        pad = 18
        canvas = Image.new("RGB", (CLIP_SIZE[0] * 2, pad + len(rows) * (CLIP_SIZE[1] + pad)),
                           (250, 250, 250))
        draw = ImageDraw.Draw(canvas)
        draw.text((4, 3), "original VRM mesh (same spring skin matrices)", fill=(20, 20, 20))
        draw.text((CLIP_SIZE[0] + 4, 3), "SRU golden (fixed-point control update)", fill=(20, 20, 20))
        for i, (frame, ref, gold) in enumerate(rows):
            y = pad + i * (CLIP_SIZE[1] + pad)
            draw.text((4, y + 2), f"frame {frame}", fill=(20, 20, 20))
            draw.text((CLIP_SIZE[0] + 4, y + 2), f"frame {frame}", fill=(20, 20, 20))
            canvas.paste(Image.fromarray(ref), (0, y + pad))
            canvas.paste(Image.fromarray(gold), (CLIP_SIZE[0], y + pad))
        out = args.image_dir / "m3_2_turn_sheet.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out)
        stats["render"] = {"frames_rendered": len(SHEET_FRAMES),
                           "seconds_per_frame": render_seconds,
                           "sheet": str(out)}
        print("wrote", out, flush=True)

    stats["seconds"] = round(time.perf_counter() - t_all, 1)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "m3_2_spring.json"
    out_json.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out_json} ({stats['seconds']} s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
