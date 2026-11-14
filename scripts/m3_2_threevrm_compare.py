#!/usr/bin/env python
"""M3.2：把 three-vrm 导出轨迹与 sru/spring.py 比较。

  python scripts/m3_2_threevrm_input.py
  node scripts/m3_2_threevrm_ref.mjs
  python scripts/m3_2_threevrm_compare.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from sru import motion as M, spring as SP  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402

ASSET = REPO / "tmp" / "m3_1_mingyue.sru"
TRACKS = REPO / "tmp" / "m3_2_threevrm_tracks.json"
TRACKS_NC = REPO / "tmp" / "m3_2_threevrm_tracks_nocollision.json"
OUT = REPO / "tmp" / "m3_2_threevrm_compare.json"


def motion(f: int):
    if f < 30:
        return f / 30.0, 0.0
    if f < 60:
        return 1.0, -(f - 30) / 30.0
    return 1.0 - (f - 60) / 30.0, -1.0


def run(rig, ref, passes: int, collisions: bool) -> dict:
    bones = ref["bones"]
    sim = SP.SpringSimulator(rig, collision_passes=passes, collisions=collisions)
    for _ in range(180):
        sim.advance(np.zeros(18), 1.0 / 60.0)
    ours = np.array([sim.current[b] for b in bones])
    warm = float(np.linalg.norm(ours - np.array(ref["warmup"]["tails"]), axis=1).max() * 1000)
    errs = []
    for f in range(90):
        yaw, pitch = motion(f)
        m = np.zeros(18)
        m[0], m[1] = yaw, pitch
        sim.advance(m, 1.0 / 60.0)
        errs.append(np.linalg.norm(ours := np.array([sim.current[b] for b in bones])
                                   - np.array(ref["frames"][f]["tails"]), axis=1))
    errs = np.asarray(errs)
    rest = np.array([rig.rest_tail[b] for b in bones])
    return {
        "collision_passes": passes,
        "collisions": collisions,
        "warmup_max_mm": warm,
        "max_mm": float(errs.max() * 1000),
        "rms_mm": float(np.sqrt((errs ** 2).mean()) * 1000),
        "max_displacement_from_rest_mm": float(np.linalg.norm(
            np.array([sim.current[b] for b in bones]) - rest, axis=1).max() * 1000),
    }


def main() -> int:
    a = read_sru(ASSET)
    rig = SP.SpringRig(M.PoseRig.from_asset(a), a.spring_data, a.bone_nodes)
    ref = json.loads(TRACKS.read_text(encoding="utf-8"))
    out = {
        "note": "与 node scripts/m3_2_threevrm_ref.mjs 的轨迹比较；同一 90 帧、同一预热",
        "frames": 90,
        "passes_1": run(rig, ref, 1, True),
        "passes_12_default": run(rig, ref, 12, True),
    }
    if TRACKS_NC.exists():
        out["passes_1_no_collision"] = run(rig, json.loads(
            TRACKS_NC.read_text(encoding="utf-8")), 1, False)
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
