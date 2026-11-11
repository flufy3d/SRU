"""0-frame alignment + params-equality check for the 512 pool.

For each chosen clip, frames 0/1/17/60/119 are re-rendered one by one from
``params.npz`` ``motion[i]`` (fresh Blender process, ``--start i --end i``)
and the decoded pixels of frame + mask are compared with the pool files.
The neighbour frames i-1 / i+1 are compared too, to show that an off-by-one
would be detected.  Also checks that ``params.npz`` of every pool512 clip is
identical to the 256 pool clip of the same plan.

    .venv/Scripts/python.exe scripts/a2p_alignment512.py \
        --clips train/clip_000013 combo_test/combo_000009 mocap_test/mocap_000002
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
BLENDER = Path(r"D:\Tools\blender-4.5.16-windows-x64\blender.exe")
FRAMES = (0, 1, 17, 60, 119)


def pixels(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB") if im.mode not in ("L", "1") else im.convert("L"))


def sha(arr: np.ndarray) -> str:
    return hashlib.sha256(arr.tobytes()).hexdigest()


def params_equal(pool512: Path, pool256: Path) -> dict:
    rows = []
    for meta in sorted(pool512.glob("*/*/meta.json")):
        clip = meta.parent
        rel = clip.relative_to(pool512)
        other = pool256 / rel / "params.npz"
        row = {"clip": rel.as_posix(), "has_256": other.is_file()}
        if other.is_file():
            with np.load(clip / "params.npz") as a, np.load(other) as b:
                row["motion_equal"] = bool(np.array_equal(a["motion"], b["motion"]))
                row["all_arrays_equal"] = bool(
                    sorted(a.files) == sorted(b.files)
                    and all(np.array_equal(a[k], b[k]) for k in a.files)
                )
        rows.append(row)
    return {
        "clips": len(rows),
        "motion_equal": sum(1 for r in rows if r.get("motion_equal")),
        "all_arrays_equal": sum(1 for r in rows if r.get("all_arrays_equal")),
        "mismatches": [r for r in rows if not r.get("all_arrays_equal")],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool-root", type=Path, default=REPO_ROOT / "data" / "pool512")
    ap.add_argument("--pool256-root", type=Path, default=REPO_ROOT / "data" / "pool")
    ap.add_argument("--clips", nargs="+", required=True, help="e.g. train/clip_000013")
    ap.add_argument("--work", type=Path, default=REPO_ROOT / "tmp" / "a2p" / "align")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "docs" / "results" / "a2p_alignment512.json")
    ap.add_argument("--blend", type=Path, default=REPO_ROOT / "assets" / "grey_model_fast.blend")
    ap.add_argument("--render-script", type=Path, default=REPO_ROOT / "scripts" / "render_clip_fast.py")
    args = ap.parse_args()

    result = {"frames": list(FRAMES), "clips": [], "compare": "decoded pixels (PNG metadata ignored)"}
    ok = True
    for clip_rel in args.clips:
        clip = args.pool_root / clip_rel
        meta = json.loads((clip / "meta.json").read_text(encoding="utf-8"))
        override = meta["camera_override"]
        records = []
        for i in FRAMES:
            work = args.work / clip_rel.replace("/", "_") / f"f{i:06d}"
            if work.exists():
                shutil.rmtree(work)
            cmd = [
                str(BLENDER), "-b", str(args.blend), "-P", str(args.render_script), "--",
                "--motion-npz", str(clip / "params.npz"), "--out-dir", str(work),
                "--fps", str(meta["fps"]), "--resolution", str(meta["resolution"][0]),
                "--samples", str(meta["render_samples"]), "--mask",
                "--sensor-width", str(override["sensor_width_mm"]),
                "--shift-x", str(override["shift_x"]), "--shift-y", str(override["shift_y"]),
                "--start", str(i), "--end", str(i), "--split", meta["split"], "--source", meta["source"],
            ]
            proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
            if proc.returncode != 0:
                print(proc.stdout[-2000:], proc.stderr[-2000:])
                return 2
            rec = {"frame": i}
            for kind in ("frames", "masks"):
                new = pixels(work / kind / f"{i:06d}.png")
                old = pixels(clip / kind / f"{i:06d}.png")
                key = "frame" if kind == "frames" else "mask"
                rec[f"clip_{key}_pixel_sha256"] = sha(old)
                rec[f"reproduced_{key}_pixel_sha256"] = sha(new)
                rec[f"{key}_match"] = bool(np.array_equal(new, old))
                rec[f"{key}_max_abs_diff"] = int(np.abs(new.astype(int) - old.astype(int)).max())
                ok &= rec[f"{key}_match"]
                if kind == "frames":
                    for j in (i - 1, i + 1):
                        nb_path = clip / kind / f"{j:06d}.png"
                        if nb_path.is_file():
                            other = pixels(nb_path)
                            rec[f"changed_pixel_fraction_vs_frame_{j}"] = round(
                                float((new != other).any(axis=-1).mean()), 6)
            records.append(rec)
            print(clip_rel, i, "frame", rec["frame_match"], "mask", rec["mask_match"])
        result["clips"].append({
            "clip_id": clip_rel,
            "scene_version": meta["scene_version"],
            "resolution": meta["resolution"],
            "frames_matched": sum(r["frame_match"] for r in records),
            "masks_matched": sum(r["mask_match"] for r in records),
            "selected_frames": records,
        })
    result["alignment_error_frames"] = 0 if ok else None
    result["all_match"] = bool(ok)
    result["params_vs_pool256"] = params_equal(args.pool_root, args.pool256_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("all_match", ok, "| params", {k: v for k, v in result["params_vs_pool256"].items() if k != "mismatches"})
    print("wrote", args.out)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
