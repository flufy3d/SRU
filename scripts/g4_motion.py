#!/usr/bin/env python
"""G4 动态评审材料：look_around 24 帧「查看器 | SRU 默认画面」并排。

输入由外部生成：
  viewer : `?capture=1&clip=/m3/look_around.motion.json&frames=0,3,...,69
            &pose=tpose&shadow=1`，落盘 `g4_motion_XXXX.png` / `_mask.png`
  SRU    : `scripts/m3_3_render_clip.py --lit`，落盘 `frame_XXXX.png` / `_mask.png`

输出：
  tmp/g4/g4_motion.gif          并排 GIF（400×300 两个面板，12.5 fps ≈ 3 s）
  tmp/g4/g4_motion.mp4          并排 MP4（1600×600，8 fps；有 ffmpeg 才出）
  docs/images/g4_motion.png     8 帧联系表
  tmp/g4/g4_motion.json         每帧 IoU / 颜色 MAE / ΔE

只读已有帧，不重新渲染。
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from m4_1_shade_eval import srgb_to_lab  # noqa: E402

FRAMES = list(range(0, 70, 3))  # 24 帧，0..69，24 fps 源片段 = 2.875 s
SHEET = [0, 9, 18, 27, 36, 45, 54, 69]
FONT = "C:/Windows/Fonts/msyh.ttc"


def font(size: int, bold: bool = False):
    path = "C:/Windows/Fonts/msyhbd.ttc" if bold else FONT
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


def metrics(viewer: np.ndarray, vmask: np.ndarray, sru: np.ndarray,
            smask: np.ndarray):
    both = vmask & smask
    inter = np.count_nonzero(both)
    union = np.count_nonzero(vmask | smask)
    out = {"iou": float(inter / union) if union else 1.0,
           "viewer_px": int(vmask.sum()), "sru_px": int(smask.sum()),
           "both_px": int(inter)}
    if both.any():
        d = np.abs(viewer[both].astype(np.float64) - sru[both].astype(np.float64))
        out["color_mae"] = float(d.mean())
        out["delta_e"] = float(np.linalg.norm(
            srgb_to_lab(viewer[both]) - srgb_to_lab(sru[both]), axis=-1).mean())
    else:
        out["color_mae"] = float("nan")
        out["delta_e"] = float("nan")
    return out


def side(viewer, sru, frame, row, w=800, h=600):
    """两个面板 + 顶栏（整幅 1600×640）。"""
    head = 40
    canvas = Image.new("RGB", (w * 2, h + head), (250, 250, 250))
    canvas.paste(Image.fromarray(viewer), (0, head))
    canvas.paste(Image.fromarray(sru), (w, head))
    draw = ImageDraw.Draw(canvas)
    draw.text((5, 4), f"viewer (three-vrm MToon, ?shadow=1)  frame {frame}  "
                       f"{frame / 24.0:.2f}s", fill=(20, 20, 28), font=font(18, True))
    draw.text((w + 5, 4), f"SRU default (MToon + DSM N=8)  frame {frame}  "
                          f"IoU {row['iou']:.4f}  MAE {row['color_mae']:.2f}  "
                          f"ΔE {row['delta_e']:.2f}",
              fill=(20, 20, 28), font=font(18, True))
    return canvas


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="G4 动态并排")
    ap.add_argument("--frames", default=",".join(str(f) for f in FRAMES))
    ap.add_argument("--viewer-dir", type=Path, default=REPO / "tmp" / "g4" / "viewer")
    ap.add_argument("--gold-dir", type=Path,
                    default=REPO / "tmp" / "g4" / "motion_gold" / "m3_3_clip_frames")
    ap.add_argument("--out-dir", type=Path, default=REPO / "tmp" / "g4")
    ap.add_argument("--image-dir", type=Path, default=REPO / "docs" / "images")
    ap.add_argument("--gif-width", type=int, default=800)
    args = ap.parse_args(argv)

    frames = [int(x) for x in args.frames.split(",") if x.strip()]
    rows = []
    panels = []
    for frame in frames:
        vp = args.viewer_dir / f"g4_motion_{frame:04d}.png"
        vm = args.viewer_dir / f"g4_motion_{frame:04d}_mask.png"
        gp = args.gold_dir / f"frame_{frame:04d}.png"
        gm = args.gold_dir / f"frame_{frame:04d}_mask.png"
        for p in (vp, vm, gp):
            if not p.exists():
                raise SystemExit(f"缺少 {p}")
        viewer = np.asarray(Image.open(vp).convert("RGB"))
        sru = np.asarray(Image.open(gp).convert("RGB"))
        vmask = np.asarray(Image.open(vm).convert("L")) > 127
        smask = (np.asarray(Image.open(gm).convert("L")) > 127 if gm.exists()
                 else np.any(sru != 235, axis=2))
        row = metrics(viewer, vmask, sru, smask)
        row["frame"] = int(frame)
        row["time_s"] = round(frame / 24.0, 3)
        rows.append(row)
        panels.append(side(viewer, sru, frame, row))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # GIF：缩到 panels 宽 400（总 800）
    scale = args.gif_width / 1600.0
    gif_frames = [p.resize((args.gif_width, int(round(p.height * scale))), Image.LANCZOS)
                  for p in panels]
    gif_path = args.out_dir / "g4_motion.gif"
    gif_frames[0].save(gif_path, save_all=True, append_images=gif_frames[1:],
                       duration=125, loop=0, optimize=True)
    print("wrote", gif_path, flush=True)

    mp4_path = None
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        seq = args.out_dir / "motion_seq"
        seq.mkdir(parents=True, exist_ok=True)
        for i, p in enumerate(panels):
            p.save(seq / f"seq_{i:04d}.png")
        mp4_path = args.out_dir / "g4_motion.mp4"
        proc = subprocess.run(
            [ffmpeg, "-y", "-framerate", "8", "-i", str(seq / "seq_%04d.png"),
             "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p",
             str(mp4_path)], capture_output=True)
        if not mp4_path.exists():
            print("ffmpeg failed:", proc.stderr.decode("utf-8", "replace")[-400:],
                  flush=True)
            mp4_path = None
        else:
            print("wrote", mp4_path, flush=True)
    else:
        print("没有 ffmpeg，只出 GIF", flush=True)

    # 8 帧联系表，2 列 × 4 行；每帧面板缩到 800×300（两半各 400×300）
    sheet_panels = {}
    for frame in SHEET:
        if frame not in frames:
            continue
        p = panels[frames.index(frame)]
        sheet_panels[frame] = p.resize((800, 320), Image.LANCZOS)
    sheet_w, sheet_h = 1600, 4 * 320
    sheet = Image.new("RGB", (sheet_w, sheet_h), (250, 250, 250))
    for i, frame in enumerate(SHEET):
        p = sheet_panels[frame]
        sheet.paste(p, ((i % 2) * 800, (i // 2) * 320))
    args.image_dir.mkdir(parents=True, exist_ok=True)
    sheet_path = args.image_dir / "g4_motion.png"
    sheet.save(sheet_path, optimize=True, compress_level=9)
    print("wrote", sheet_path, flush=True)

    stats = {
        "clip": "look_around", "source_fps": 24.0, "frames": frames,
        "per_frame": rows,
        "iou_min": min(r["iou"] for r in rows),
        "iou_mean": float(np.mean([r["iou"] for r in rows])),
        "mae_mean": float(np.mean([r["color_mae"] for r in rows])),
        "delta_e_mean": float(np.mean([r["delta_e"] for r in rows])),
        "gif": str(gif_path), "mp4": str(mp4_path) if mp4_path else None,
        "sheet": str(sheet_path),
    }
    out = args.out_dir / "g4_motion.json"
    out.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: stats[k] for k in
                      ("iou_min", "iou_mean", "mae_mean", "delta_e_mean")},
                     indent=1, ensure_ascii=False))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
