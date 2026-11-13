"""Render H3 base control maps for the Base Family (driver).

Calls Blender headlessly once per clip; see
``blender/base_family/render_control_maps.py`` for the passes.

Examples:
  .venv/Scripts/python.exe scripts/render_control_maps.py
  .venv/Scripts/python.exe scripts/render_control_maps.py --clips pilot_06_expr
  .venv/Scripts/python.exe scripts/render_control_maps.py --head head_anime_vita
  .venv/Scripts/python.exe scripts/render_control_maps.py --head head_anime_vita --check
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BLENDER = Path("D:/Tools/blender-4.5.16-windows-x64/blender.exe")
GREY = ROOT / "assets" / "grey_model.blend"
SCRIPT = ROOT / "blender" / "base_family" / "render_control_maps.py"
H3 = ROOT / "data" / "base_family" / "h3"
OUT = ROOT / "runs" / "base_family" / "control_maps"
CLIPS = ("pilot_04_turn_pitch", "pilot_05_heldout", "pilot_06_expr", "pilot_07_neutral",
         "pilot_08_heldout_turn")


def render(clip: str, max_frames: int | None = None, head: str = "head_anime") -> None:
    cmd = [str(BLENDER), "-b", str(GREY), "-P", str(SCRIPT), "--", "--clip", clip,
           "--head", head]
    if max_frames:
        cmd += ["--max-frames", str(max_frames)]
    cmd += ["--samples", "1"]
    print("RUN", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def check(head: str = "head_anime") -> None:
    h3_root = H3 if head == "head_anime" else ROOT / "data" / "base_family" / "h3_vita"
    out_root = OUT if head == "head_anime" else ROOT / "runs" / "base_family" / "control_maps_vita"
    problems = []
    for clip in CLIPS:
        d = out_root / clip
        npz, meta_path = d / "control.npz", d / "meta.json"
        if not npz.exists() or not meta_path.exists():
            problems.append(f"{clip}: missing control.npz/meta.json")
            continue
        with np.load(npz) as data:
            shapes = {k: data[k].shape for k in
                      ("depth", "normal", "uv", "part", "alpha", "visibility", "landmark")}
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        print(clip, meta["num_frames"], shapes)
        if shapes["depth"][1:] != (1, 512, 512):
            problems.append(f"{clip}: depth shape {shapes['depth']}")
        if shapes["normal"][1:] != (3, 512, 512):
            problems.append(f"{clip}: normal shape {shapes['normal']}")
        cam = json.loads((h3_root / clip / "camera.json").read_text(encoding="utf-8"))
        if abs(meta["camera"]["fx"] - cam["fx"]) > 1e-6:
            problems.append(f"{clip}: camera fx mismatch")
        if meta.get("head_id") != head:
            problems.append(f"{clip}: head_id {meta.get('head_id')} != {head}")
    if problems:
        print("PROBLEMS")
        for p in problems:
            print(" -", p)
        raise SystemExit(1)
    print("control maps OK")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="+", default=list(CLIPS))
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--head", choices=("head_anime", "head_anime_vita"),
                    default="head_anime")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        check(args.head)
        return
    for clip in args.clips:
        render(clip, args.max_frames, args.head)
    check(args.head)


if __name__ == "__main__":
    main()
