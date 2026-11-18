#!/usr/bin/env python
"""M3.2 收尾：身体驱动下的裙摆摆动、头发到胸碰撞体的有符号距离、每帧耗时。

  python scripts/m3_2_followup.py
  python scripts/m3_2_followup.py --no-hair   # 只跑裙摆/耗时

输出 tmp/m3b/m3_2_followup.json；打印每条裙链末端相对静止平衡的最大位移（mm）、
头发控制点到胸部碰撞体的最小有符号距离（mm，负 = 穿入）、摇摆骨骼每帧耗时。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from sru import clips, control_update as C, motion as M, spring as SP
from sru.asset.format import read_sru
import m3_2_spring as S2

DEFAULT_ASSET = REPO / "tmp" / "mingyue_5000.sru"


def settle(rig, steps=600):
    sim = SP.SpringSimulator(rig)
    neutral = np.zeros(M.NUM_DIMS, dtype=np.float64)
    for _ in range(steps):
        sim.advance(neutral, 1.0 / 60.0)
    return sim


def hair_control_points(data, pose_rig):
    names = list(pose_rig.names)
    selected = []
    for i, bone in enumerate(np.asarray(data.cp_bone_indices)):
        weights = np.asarray(data.cp_bone_weights[i])
        top = int(np.argmax(weights))
        name = names[int(bone[top])] if int(bone[top]) < len(names) else ""
        if name.startswith("DS_hair"):
            selected.append(i)
    return np.asarray(selected, dtype=np.int64)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="M3.2 follow-up")
    ap.add_argument("--asset", type=Path, default=DEFAULT_ASSET)
    ap.add_argument("--no-hair", action="store_true")
    ap.add_argument("--out", type=Path, default=REPO / "tmp" / "m3b" / "m3_2_followup.json")
    args = ap.parse_args(argv)
    asset = read_sru(args.asset)
    data = C.ControlUpdateData.from_asset(asset)
    pose_rig = M.PoseRig.from_asset(asset)
    rig = SP.SpringRig(pose_rig, asset.spring_data, asset.bone_nodes)

    report = {"asset": str(args.asset), "chains": len(rig.chains),
              "joints": len(rig.joints), "colliders": len(rig.colliders)}

    # --- C.3 每帧耗时（body_twist，带身体） ------------------------------- #
    motion, fps, meta = clips.clip_argument("body_twist")
    body = np.asarray(meta["body"], dtype=np.float64)
    root = meta.get("root")
    sim = SP.SpringSimulator(rig)
    for _ in range(120):
        sim.advance(motion[0], 1.0 / 60.0, body=body[0],
                    root=root[0] if root else None)
    times = []
    for f in range(len(motion)):
        t0 = time.perf_counter()
        sim.advance(motion[f], 1.0 / fps, body=body[f],
                    root=root[f] if root else None)
        times.append((time.perf_counter() - t0) * 1000.0)
    report["spring_ms"] = {
        "frames": len(times), "mean": float(np.mean(times)),
        "p95": float(np.percentile(times, 95)), "max": float(np.max(times)),
    }

    # --- C.1 裙摆：身体扭转下每条链末端相对静止平衡的位移 ---------------- #
    static = settle(rig)
    skirt = [c for c in rig.chains if c["name"].startswith("skirt")]
    tails = {}
    for chain in skirt:
        bones = [b for b in chain["bones"] if b >= 0]
        if not bones:
            continue
        bone = bones[-1]
        tails[chain["name"]] = (bone, static.current[bone].copy())
    max_by_chain = {name: {"max_mm": 0.0, "frame": -1} for name in tails}
    sim = SP.SpringSimulator(rig)
    for _ in range(120):
        sim.advance(motion[0], 1.0 / 60.0, body=body[0],
                    root=root[0] if root else None)
    for f in range(len(motion)):
        sim.advance(motion[f], 1.0 / fps, body=body[f],
                    root=root[f] if root else None)
        for name, (bone, rest) in tails.items():
            d = float(np.linalg.norm(sim.current[bone] - rest) * 1000.0)
            if d > max_by_chain[name]["max_mm"]:
                max_by_chain[name] = {"max_mm": d, "frame": int(f)}
    report["skirt"] = {
        "chains": len(tails), "frames": len(motion), "fps": float(fps),
        "max_by_chain": max_by_chain,
        "max_mm": max(v["max_mm"] for v in max_by_chain.values()),
        "mean_chain_max_mm": float(np.mean([v["max_mm"] for v in max_by_chain.values()])),
    }

    # --- C.2 头发控制点到胸部碰撞体的最小有符号距离 ---------------------- #
    if not args.no_hair:
        hair = hair_control_points(data, pose_rig)
        chest = [c for c in rig.colliders if c.name == "chest"]
        turn = np.stack([S2.clip_motion(i) for i in range(90)])
        sim = SP.SpringSimulator(rig)
        for _ in range(120):
            sim.advance(turn[0], 1.0 / 60.0)
        rows = []
        min_all = {"distance_mm": 1e9, "frame": -1, "collider": "", "cp": -1}
        min_front = {"distance_mm": 1e9, "frame": -1, "collider": "", "cp": -1}
        for f in range(len(turn)):
            m = np.asarray(turn[f], dtype=np.float64)
            skin = sim.advance(m, 1.0 / 60.0)
            weights = M.expression_weight_vector(m, asset.expression_names)
            ctrl = M.float_control_points(data, weights, skin)
            all_pts = ctrl[hair]
            # “正面”子集：在胸胶囊中轴平面之前（z 大于胸中心 + 5 cm），
            # 这一部分才有可能在画面上从胸前露出。
            z_front = 0.285 + 0.05
            front_idx = hair[all_pts[:, 2] > z_front]
            pts = all_pts
            best = (1e9, "", -1)
            for ci in chest:
                center, tail = rig.collider_pose(ci, sim.last_pose)
                if ci.kind == "sphere":
                    dist = np.linalg.norm(pts - center, axis=1) - ci.radius
                else:
                    seg = tail - center
                    seg_len2 = float(np.dot(seg, seg))
                    if seg_len2 <= 1e-18:
                        dist = np.linalg.norm(pts - center, axis=1) - ci.radius
                    else:
                        t = np.clip(((pts - center) @ seg) / seg_len2, 0.0, 1.0)
                        closest = center + t[:, None] * seg
                        dist = np.linalg.norm(pts - closest, axis=1) - ci.radius
                k = int(np.argmin(dist))
                if float(dist[k]) < best[0]:
                    best = (float(dist[k]), ci.name, int(hair[k]))
            rows.append({"frame": f, "min_mm": best[0] * 1000.0,
                         "collider": best[1], "cp": best[2]})
            if best[0] * 1000.0 < min_all["distance_mm"]:
                min_all = {"distance_mm": best[0] * 1000.0, "frame": f,
                           "collider": best[1], "cp": best[2]}
            if front_idx.size:
                fpts = ctrl[front_idx]
                fbest = (1e9, "", -1)
                for ci in chest:
                    center, tail = rig.collider_pose(ci, sim.last_pose)
                    if ci.kind == "sphere":
                        dist = np.linalg.norm(fpts - center, axis=1) - ci.radius
                    else:
                        seg = tail - center
                        seg_len2 = float(np.dot(seg, seg))
                        t = np.clip(((fpts - center) @ seg) / max(seg_len2, 1e-18), 0.0, 1.0)
                        closest = center + t[:, None] * seg
                        dist = np.linalg.norm(fpts - closest, axis=1) - ci.radius
                    k = int(np.argmin(dist))
                    if float(dist[k]) < fbest[0]:
                        fbest = (float(dist[k]), ci.name, int(front_idx[k]))
                if fbest[0] * 1000.0 < min_front["distance_mm"]:
                    min_front = {"distance_mm": fbest[0] * 1000.0, "frame": f,
                                 "collider": fbest[1], "cp": fbest[2]}
        report["hair_chest"] = {
            "control_points": int(hair.size), "frames": len(turn),
            "front_control_points": int((ctrl[hair][:, 2] > 0.335).sum()),
            "min_mm": min_all["distance_mm"], "min_frame": min_all["frame"],
            "min_collider": min_all["collider"], "min_cp": min_all["cp"],
            "min_front_mm": min_front["distance_mm"], "min_front_frame": min_front["frame"],
            "frames_below_0": sum(1 for r in rows if r["min_mm"] < 0.0),
            "per_frame": rows,
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: report[k] for k in report if k not in ("skirt", "hair_chest")},
                     indent=1))
    print("skirt max mm", round(report["skirt"]["max_mm"], 3),
          "per-chain", {k: round(v["max_mm"], 3) for k, v in report["skirt"]["max_by_chain"].items()})
    if "hair_chest" in report:
        print("hair-chest min mm", round(report["hair_chest"]["min_mm"], 3),
              "frame", report["hair_chest"]["min_frame"],
              "cp", report["hair_chest"]["min_cp"])
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
