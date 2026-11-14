#!/usr/bin/env python
"""M3.2：导出 three-vrm 数值对照所需的输入（骨骼、spring、碰撞体、90 帧运动）。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from sru.asset.format import read_sru  # noqa: E402

ASSET = REPO / "tmp" / "m3_1_mingyue.sru"
OUT = REPO / "tmp" / "m3_2_threevrm_input.json"


def clip_motion(frame: int) -> list[float]:
    yaw = 0.0
    pitch = 0.0
    if frame < 30:
        yaw, pitch = frame / 30.0, 0.0
    elif frame < 60:
        yaw, pitch = 1.0, -(frame - 30) / 30.0
    else:
        yaw, pitch = 1.0 - (frame - 60) / 30.0, -1.0
    motion = np.zeros(18)
    motion[0] = yaw
    motion[1] = pitch
    return [float(x) for x in motion]


def main() -> int:
    asset = read_sru(ASSET)
    node_to_bone = {int(n): i for i, n in enumerate(asset.bone_nodes)}
    springs = []
    for sp in asset.spring_data["springs"]:
        joints = []
        for j in sp["joints"]:
            joints.append({
                "node": int(j["node"]),
                "bone": int(node_to_bone[int(j["node"])]),
                "stiffness": float(j["stiffness"]),
                "gravityPower": float(j["gravityPower"]),
                "gravityDir": [float(x) for x in j["gravityDir"]],
                "dragForce": float(j["dragForce"]),
                "hitRadius": float(j["hitRadius"]),
            })
        springs.append({"name": sp["name"], "joints": joints,
                        "colliderGroups": [int(x) for x in sp["colliderGroups"]]})
    colliders = []
    for c in asset.spring_data["colliders"]:
        shape = c["shape"]
        if "sphere" in shape:
            s = shape["sphere"]
            colliders.append({"name": c.get("name", ""), "bone": int(node_to_bone[int(c["node"])]),
                              "type": "sphere", "offset": [float(x) for x in s["offset"]],
                              "radius": float(s["radius"])})
        elif "capsule" in shape:
            s = shape["capsule"]
            colliders.append({"name": c.get("name", ""), "bone": int(node_to_bone[int(c["node"])]),
                              "type": "capsule", "offset": [float(x) for x in s["offset"]],
                              "radius": float(s["radius"]),
                              "tail": [float(x) for x in s["tail"]]})
    groups = [{"name": g["name"], "colliders": [int(x) for x in g["colliders"]]}
              for g in asset.spring_data["colliderGroups"]]
    data = {
        "bones": {
            "rest": np.asarray(asset.bone_rest_matrices, dtype=np.float64).tolist(),
            "parents": [int(x) for x in np.asarray(asset.bone_parents).reshape(-1).tolist()],
            "names": list(asset.bone_names),
            "head": int(asset.humanoid["head"]),
        },
        "springs": springs,
        "colliders": colliders,
        "colliderGroups": groups,
        "motions": [clip_motion(i) for i in range(90)],
        "dt": 1.0 / 60.0,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size} B, {len(springs)} springs, "
          f"{sum(len(s['joints']) for s in springs)} joints, {len(colliders)} colliders)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
