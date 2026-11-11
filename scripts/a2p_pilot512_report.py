"""Measurements + side-by-side crops for the pool512 pilot (docs/results/a2p_pilot512*).

Inputs
------
* tmp/a2p/proj256/regions.npz   projection-only regions with the STOCK camera
  (blender/render_sweep.py --no-render --regions, no framing override)
* data/sweep512/regions.npz     same poses with the tight512 framing
* tmp/a2p/extremes_orig.json    head box of 1458 extreme pose combinations (stock camera)
* data/pool512 + data/pool      pilot clips and their 256 counterparts
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nru.motion import DIM_INDEX  # noqa: E402

OUT = ROOT / "docs" / "results" / "a2p_pilot512"
NAMES = ("head", "face", "eye_l", "eye_r", "mouth")


def lap_var(gray: np.ndarray) -> float:
    g = gray.astype(np.float64)
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())


def grad_energy(gray: np.ndarray) -> float:
    g = gray.astype(np.float64)
    return float(np.mean(np.abs(np.diff(g, axis=0))) + np.mean(np.abs(np.diff(g, axis=1))))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report: dict = {}
    meta = json.loads((ROOT / "data/pool512/train/clip_000000/meta.json").read_text(encoding="utf-8"))
    win = np.array(meta["camera_override"]["crop_window_xyxy"])
    scale = win[2] - win[0]
    report["camera_override"] = meta["camera_override"]

    # ---- neutral pixel sizes --------------------------------------------
    r256 = np.load(ROOT / "tmp/a2p/proj256/regions.npz")
    r512 = np.load(ROOT / "data/sweep512/regions.npz")
    table = {}
    for name in NAMES:
        a, c = r256[name][0], r512[name][0]
        table[name] = {
            "old256_w": float((a[2] - a[0]) * 256), "old256_h": float((a[3] - a[1]) * 256),
            "old_up512_w": float((a[2] - a[0]) * 512), "old_up512_h": float((a[3] - a[1]) * 512),
            "tight512_w": float((c[2] - c[0]) * 512), "tight512_h": float((c[3] - c[1]) * 512),
            "old_frac_h": float(a[3] - a[1]), "tight_frac_h": float(c[3] - c[1]),
        }
        # crop-window consistency: tight = (old - win0) / scale
        pred = np.array([(a[0] - win[0]) / scale, (a[1] - win[1]) / scale,
                         (a[2] - win[0]) / scale, (a[3] - win[1]) / scale])
        table[name]["crop_mapping_max_err"] = float(np.abs(pred - c).max())
    report["neutral_sizes"] = table
    report["neutral_head_box_tight"] = [float(v) for v in r512["head"][0]]

    # ---- worst-case margins (extreme combos, analytic crop mapping) ------
    ext = json.loads((ROOT / "tmp/a2p/extremes_orig.json").read_text(encoding="utf-8"))
    boxes = np.array([e["head"] for e in ext])
    mapped = np.stack([(boxes[:, 0] - win[0]) / scale, (boxes[:, 1] - win[1]) / scale,
                       (boxes[:, 2] - win[0]) / scale, (boxes[:, 3] - win[1]) / scale], axis=1)
    margins = np.stack([mapped[:, 0], mapped[:, 1], 1 - mapped[:, 2], 1 - mapped[:, 3]], axis=1)
    side = ("left", "top", "right", "bottom")
    report["extreme_margins"] = {
        "combos": len(ext),
        "dims": ["head_yaw", "head_pitch", "head_roll", "cam_orbit_x", "cam_orbit_y", "cam_distance", "mouth_open"],
        **{s: {"margin_frac": float(margins[:, k].min()), "margin_px512": float(margins[:, k].min() * 512),
               "combo": ext[int(margins[:, k].argmin())]["combo"]} for k, s in enumerate(side)},
        "max_head_height_frac": float((mapped[:, 3] - mapped[:, 1]).max()),
    }

    # ---- observed margins over the pilot clips ---------------------------
    heads = []
    clips = sorted((ROOT / "data/pool512").glob("*/*/regions.npz"))
    for p in clips:
        heads.append(np.load(p)["head"])
    heads = np.concatenate(heads)
    report["pilot_margins"] = {
        "clips": len(clips), "frames": int(len(heads)),
        "left": float(heads[:, 0].min()), "top": float(heads[:, 1].min()),
        "right": float(1 - heads[:, 2].max()), "bottom": float(1 - heads[:, 3].max()),
        "head_height_frac_min": float((heads[:, 3] - heads[:, 1]).min()),
        "head_height_frac_max": float((heads[:, 3] - heads[:, 1]).max()),
    }

    # ---- side-by-side crops ----------------------------------------------
    def pick(split: str, dim: str) -> tuple[str, int]:
        best = (None, -1, -1.0)
        for p in sorted((ROOT / "data/pool512" / split).glob("*/params.npz")):
            m = np.load(p)["motion"]
            col = m[:, DIM_INDEX[dim]]
            # prefer frames where the head is near frontal and the camera calm
            score = col - 0.25 * np.abs(m[:, :3]).sum(axis=1) - 0.25 * np.abs(m[:, 15:]).sum(axis=1)
            i = int(score.argmax())
            if score[i] > best[2]:
                best = (f"{split}/{p.parent.name}", i, float(score[i]))
        return best[0], best[1]

    picks = [
        ("mouth_open", *pick("train", "mouth_open")),
        ("smile", *pick("train", "mouth_smile")),
        ("blink", *pick("combo_test", "eye_blink_l")),
        ("brow_raise", *pick("train", "brow_raise")),
        ("mocap", *pick("mocap_test", "mouth_open")),
    ]
    sharp = []
    for tag, clip, i in picks:
        reg = np.load(ROOT / "data/pool512" / clip / "regions.npz")
        im512 = Image.open(ROOT / "data/pool512" / clip / "frames" / f"{i:06d}.png").convert("RGB")
        im256 = Image.open(ROOT / "data/pool" / clip / "frames" / f"{i:06d}.png").convert("RGB")
        motion = np.load(ROOT / "data/pool512" / clip / "params.npz")["motion"][i]
        rows = []
        rec = {"tag": tag, "clip": clip, "frame": i,
               "motion_nonzero": {k: round(float(motion[v]), 3) for k, v in DIM_INDEX.items()
                                  if abs(motion[v]) > 0.02}}
        for region, pad, zoom in (("face", 0.08, 3), ("eye_l", 0.6, 8), ("mouth", 0.25, 5)):
            x0, y0, x1, y1 = reg[region][i]
            w, h = x1 - x0, y1 - y0
            box = np.array([x0 - pad * w, y0 - pad * h, x1 + pad * w, y1 + pad * h])
            box = np.clip(box, 0, 1)
            b512 = box * 512
            size = (int(round((b512[2] - b512[0]) * zoom)), int(round((b512[3] - b512[1]) * zoom)))
            # same scene window inside the stock 256 picture
            bo = np.array([win[0] + box[0] * scale, win[1] + box[1] * scale,
                           win[0] + box[2] * scale, win[1] + box[3] * scale]) * 256
            up256 = im256.resize(size, Image.BICUBIC, box=tuple(float(v) for v in bo))
            true512 = im512.resize(size, Image.BICUBIC, box=tuple(float(v) for v in b512))
            # sharpness at the 512 crop's native pixel grid (no display zoom)
            nat = (int(round(b512[2] - b512[0])), int(round(b512[3] - b512[1])))
            g_old = np.asarray(im256.resize(nat, Image.BICUBIC, box=tuple(float(v) for v in bo)).convert("L"))
            g_new = np.asarray(im512.resize(nat, Image.BICUBIC, box=tuple(float(v) for v in b512)).convert("L"))
            rec[region] = {
                "src_px_256": [round(float(bo[2] - bo[0]), 1), round(float(bo[3] - bo[1]), 1)],
                "src_px_512": [round(float(b512[2] - b512[0]), 1), round(float(b512[3] - b512[1]), 1)],
                "lap_var_256up": round(lap_var(g_old), 2), "lap_var_512": round(lap_var(g_new), 2),
                "grad_256up": round(grad_energy(g_old), 3), "grad_512": round(grad_energy(g_new), 3),
            }
            pair = Image.new("RGB", (size[0] * 2 + 8, size[1] + 18), (20, 20, 20))
            pair.paste(up256, (0, 18))
            pair.paste(true512, (size[0] + 8, 18))
            d = ImageDraw.Draw(pair)
            d.text((3, 3), f"256 old framing -> bicubic ({region})", fill=(255, 255, 255))
            d.text((size[0] + 11, 3), f"true 512 tight ({region})", fill=(255, 255, 255))
            rows.append(pair)
        width = max(r.width for r in rows)
        sheet = Image.new("RGB", (width, sum(r.height for r in rows) + 6 * (len(rows) - 1)), (20, 20, 20))
        y = 0
        for r in rows:
            sheet.paste(r, (0, y))
            y += r.height + 6
        name = f"cmp_{tag}_{clip.replace('/', '_')}_{i:06d}.png"
        sheet.save(OUT / name)
        rec["image"] = name
        sharp.append(rec)
        # full-frame pair for context
        full = Image.new("RGB", (512 * 2 + 8, 512), (20, 20, 20))
        full.paste(im256.resize((512, 512), Image.BICUBIC), (0, 0))
        full.paste(im512, (520, 0))
        full.save(OUT / f"full_{tag}.png")
    report["comparisons"] = sharp
    (OUT / "measurements.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
