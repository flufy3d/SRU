"""Rasterizer <-> Blender control-map parity check for head_anime or head_anime_vita.

Uses agent D's frozen ``nru.deploy.mesh_runtime.MeshRuntime`` (no edits) and
compares one frame against ``runs/base_family/control_maps/<clip>/control.npz``
(or ``control_maps_vita`` with ``--head head_anime_vita``).

Thresholds (contract §11):
  silhouette IoU >= 0.99
  depth mean abs error < 1e-3 m
  normal mean angle < 1 deg
  UV mean error < 0.5 px
  part mismatch < 0.5 % of covered pixels

Run:
  .venv/Scripts/python.exe scripts/check_base_parity.py --clip pilot_07_neutral --frame 0
  .venv/Scripts/python.exe scripts/check_base_parity.py --head head_anime_vita \
      --clip pilot_07_neutral --frame 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BASE = ROOT / "data" / "base_family"
MAPS = ROOT / "runs" / "base_family" / "control_maps"
MAPS_VITA = ROOT / "runs" / "base_family" / "control_maps_vita"


def compare(clip: str = "pilot_07_neutral", frame: int = 0,
            head: str = "head_anime") -> dict:
    from nru.deploy.mesh_runtime import MeshRuntime

    if head == "head_anime_vita":
        clip_dir = BASE / "h3_vita" / clip
        map_dir = MAPS_VITA / clip
        head_dir = BASE / "head_anime_vita"
    else:
        clip_dir = BASE / "h3" / clip
        map_dir = MAPS / clip
        head_dir = BASE / "head_anime"
    with np.load(map_dir / "control.npz") as data:
        ours = {k: np.array(data[k]) for k in
                ("depth", "normal", "uv", "part", "alpha", "visibility", "control7")}
    control7 = ours["control7"][frame]
    rt = MeshRuntime(
        head_dir / "mesh.npz",
        clip_dir / "camera.json",
        resolution=512,
        device="cpu",
        blendshapes=head_dir / "blendshapes.npz",
    )
    out = rt.render(weights=control7, recompute_normals=True, aa=1)
    pred = rt.buffers_numpy(out)

    vis = ours["visibility"][frame, 0] > 0
    pvis = pred["visibility"][0] > 0
    inter = vis & pvis
    union = vis | pvis
    iou = float(inter.sum() / max(union.sum(), 1))
    depth_err = float(np.abs(ours["depth"][frame, 0].astype(np.float32)[inter]
                             - pred["depth"][0].astype(np.float32)[inter]).mean())
    n1 = ours["normal"][frame].astype(np.float32)[:, inter]
    n2 = pred["normal"].astype(np.float32)[:, inter]
    n1 /= np.maximum(np.linalg.norm(n1, axis=0, keepdims=True), 1e-8)
    n2 /= np.maximum(np.linalg.norm(n2, axis=0, keepdims=True), 1e-8)
    cos = np.clip((n1 * n2).sum(axis=0), -1.0, 1.0)
    normal_deg = float(np.degrees(np.arccos(cos)).mean())
    uv1 = ours["uv"][frame].astype(np.float32)[:, inter]
    uv2 = pred["uv"].astype(np.float32)[:, inter]
    uv_px = float(np.linalg.norm(uv1 - uv2, axis=0).mean() * 512.0)
    part_mismatch = float((ours["part"][frame, 0][inter] != pred["part"][0][inter]).mean())
    result = {
        "clip": clip,
        "head": head,
        "frame": int(frame),
        "covered_pixels": int(inter.sum()),
        "silhouette_iou": iou,
        "depth_mean_abs_m": depth_err,
        "normal_mean_deg": normal_deg,
        "uv_mean_px": uv_px,
        "part_mismatch_frac": part_mismatch,
        "thresholds": {"iou": 0.99, "depth_m": 1e-3, "normal_deg": 1.0,
                       "uv_px": 0.5, "part_frac": 0.005},
        "passed": bool(iou >= 0.99 and depth_err < 1e-3 and normal_deg < 1.0
                       and uv_px < 0.5 and part_mismatch < 0.005),
    }
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="pilot_07_neutral")
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--head", choices=("head_anime", "head_anime_vita"),
                    default="head_anime")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "base_family" / "parity")
    args = ap.parse_args()
    result = compare(args.clip, args.frame, args.head)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.head}_{args.clip}_f{args.frame:03d}.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
