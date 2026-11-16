#!/usr/bin/env python
"""M3.3 金模型离线渲染 Motion State 片段。

  python scripts/m3_3_render_clip.py                       # look_around 90 帧
  python scripts/m3_3_render_clip.py --clip blink_talk --frames 60
  python scripts/m3_3_render_clip.py --no-video

输出：
  tmp/m3_3_clip_frames/frame_XXXX.png   帧序列（不入仓库）
  tmp/m3_3_clip.gif                     GIF（没有 ffmpeg）
  docs/images/m3_3_clip_sheet.png       8 帧联系表（入仓库）
  tmp/m3_3_clip.json                    每帧耗时与统计
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from sru import clips  # noqa: E402
from sru import control_update as C  # noqa: E402
from sru import motion as M  # noqa: E402
from sru import spring as SP  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.raster import Camera, look_at  # noqa: E402
import m3_1_dims as S  # noqa: E402

DEFAULT_ASSET = REPO / "tmp" / "mingyue_5000.sru"
BUST_CAM = ((0.0, 1.35, 1.45), (0.0, 1.30, 0.0), 30.0)
SIZE = (400, 300)
WARMUP = 120


def render_textured(asset, ctrl, cam, maps) -> np.ndarray:
    """带位移与烘焙颜色的一帧（纯底色，不加光照），背景浅灰。"""
    from sru import golden, quantize
    dm, cm = maps
    frame = golden.render_stencil(
        np.asarray(ctrl, dtype=np.int64),
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights, quantize.quantize_camera(cam, rate=1.0),
        stencil_frac_bits=int(asset.stencil_frac_bits),
        double_sided=np.asarray(asset.patch_double_sided),
        flip=np.asarray(asset.patch_flip), visibility="microquad",
        disp_map=dm, disp_step_q16=np.asarray(asset.bake_disp_step_q16, dtype=np.int64),
    )
    rgb, keep = golden.deferred_color(frame, color_map=cm, ambient=255, diffuse=0)
    img = np.full(rgb.shape, 235, np.uint8)
    img[keep] = np.asarray(rgb, np.uint8)[keep]
    return img


def render_sequence(asset, data, pose, rig, motion, fps, size, out_dir,
                    limit=None, maps=None) -> list[dict]:
    sim = SP.SpringSimulator(rig)
    # 用片段第一帧做预热，避免开场从 mesh rest 跳到碰撞平衡。
    first = np.asarray(motion[0], dtype=np.float64)
    for _ in range(WARMUP):
        sim.advance(first, 1.0 / 60.0)

    cam = Camera(width=size[0], height=size[1], fov_y_deg=BUST_CAM[2],
                 view=look_at(BUST_CAM[0], BUST_CAM[1]))
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    total_frames = int(motion.shape[0]) if limit is None else min(int(limit), int(motion.shape[0]))
    dt = 1.0 / float(fps)
    for frame in range(total_frames):
        m = np.asarray(motion[frame], dtype=np.float64)
        t0 = time.perf_counter()
        skin = pose.skin_matrices_float(m, sim, dt)
        t1 = time.perf_counter()
        weights = M.expression_weight_vector(m, asset.expression_names)
        weights_q = M.quantize_expression_weights(weights)
        rot, trans = M.quantize_skin_matrices(skin)
        ctrl = C.update(data, weights_q, rot, trans)
        t2 = time.perf_counter()
        image = (render_textured(asset, ctrl, cam, maps) if maps is not None
                 else S.render_gold(asset, ctrl, cam))
        t3 = time.perf_counter()
        path = out_dir / f"frame_{frame:04d}.png"
        Image.fromarray(image).save(path)
        rows.append({"frame": frame, "image": str(path),
                     "spring_s": round(t1 - t0, 5),
                     "control_update_s": round(t2 - t1, 5),
                     "render_s": round(t3 - t2, 5),
                     "total_s": round(t3 - t0, 5)})
        if frame % 10 == 0 or frame == total_frames - 1:
            print(f"  frame {frame + 1}/{total_frames} "
                  f"update {(t2 - t1) * 1000:.2f} ms render {t3 - t2:.2f} s", flush=True)
    return rows


def make_sheet(rows, fps, path: Path, columns: int = 4):
    picks = np.linspace(0, len(rows) - 1, 8).round().astype(int).tolist()
    picks = list(dict.fromkeys(picks))
    w, h = SIZE
    pad = 18
    cols = min(columns, len(picks))
    rws = int(np.ceil(len(picks) / cols))
    canvas = Image.new("RGB", (cols * w, pad + rws * (h + pad)), (250, 250, 250))
    draw = ImageDraw.Draw(canvas)
    for i, idx in enumerate(picks):
        row = rows[idx]
        image = Image.open(row["image"]).convert("RGB")
        x = (i % cols) * w
        y = pad + (i // cols) * (h + pad)
        draw.text((x + 4, y + 2), f"frame {row['frame']}  ({row['frame'] / fps:.2f} s)",
                  fill=(20, 20, 20))
        canvas.paste(image, (x, y + pad))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    return path, picks


def make_gif(rows, fps, path: Path, scale_w: int = 200):
    frames = []
    for row in rows:
        image = Image.open(row["image"]).convert("RGB")
        h = int(round(image.height * scale_w / image.width))
        frames.append(image.resize((scale_w, h), Image.LANCZOS))
    duration = max(20, int(round(1000.0 / max(1e-6, fps))))
    frames[0].save(path, save_all=True, append_images=frames[1:],
                   duration=duration, loop=0, optimize=True)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="M3.3 金模型片段渲染")
    ap.add_argument("--asset", type=Path, default=DEFAULT_ASSET)
    ap.add_argument("--clip", default="look_around",
                    help="内置片段名（blink_talk / look_around / expression_combo）或 JSON")
    ap.add_argument("--frames", type=int, default=90, help="最多渲染帧数")
    ap.add_argument("--size", type=int, nargs=2, default=SIZE, metavar=("W", "H"))
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--gif-width", type=int, default=200)
    ap.add_argument("--textured", action="store_true",
                    help="用烘焙的位移和颜色贴图出图（默认按类别着色）")
    ap.add_argument("--out-dir", type=Path, default=REPO / "tmp")
    ap.add_argument("--image-dir", type=Path, default=REPO / "docs" / "images")
    args = ap.parse_args(argv)
    if not args.asset.exists():
        raise SystemExit(f"缺少资产 {args.asset}")

    motion, fps, meta = clips.clip_argument(args.clip)
    print(f"clip {args.clip}: {motion.shape[0]} frames @ {fps:g} fps", flush=True)
    asset = read_sru(args.asset)
    data = C.ControlUpdateData.from_asset(asset)
    pose = M.PoseRig.from_asset(asset)
    rig = SP.SpringRig(pose, asset.spring_data, asset.bone_nodes)

    t0 = time.perf_counter()
    frame_dir = args.out_dir / "m3_3_clip_frames"
    if frame_dir.exists():
        shutil.rmtree(frame_dir)
    maps = None
    if args.textured:
        import m2_5_eval as E
        dm, cm, _am = E.dense_maps(asset)
        maps = (dm, cm)
    rows = render_sequence(asset, data, pose, rig, motion, fps, tuple(args.size),
                           frame_dir, limit=args.frames, maps=maps)
    total = time.perf_counter() - t0

    gif = None
    if not args.no_video:
        gif = make_gif(rows, fps, args.out_dir / "m3_3_clip.gif", scale_w=args.gif_width)
        print("wrote", gif, flush=True)
    sheet, picks = make_sheet(rows, fps, args.image_dir / "m3_3_clip_sheet.png")
    print("wrote", sheet, flush=True)

    # 若系统里有 ffmpeg，再出一份 mp4；没有就只用 GIF/PNG 序列。
    ffmpeg = shutil.which("ffmpeg")
    mp4 = None
    if ffmpeg and not args.no_video:
        mp4 = args.out_dir / "m3_3_clip.mp4"
        subprocess.run([ffmpeg, "-y", "-framerate", str(fps), "-i",
                        str(frame_dir / "frame_%04d.png"), "-pix_fmt", "yuv420p",
                        str(mp4)], check=False, capture_output=True)
        if mp4.exists():
            print("wrote", mp4, flush=True)
        else:
            mp4 = None

    stats = {
        "clip": str(args.clip),
        "frames": len(rows),
        "fps": float(fps),
        "size": list(args.size),
        "total_seconds": round(total, 2),
        "mean_render_s": float(np.mean([r["render_s"] for r in rows])),
        "mean_control_update_s": float(np.mean([r["control_update_s"] for r in rows])),
        "mean_spring_s": float(np.mean([r["spring_s"] for r in rows])),
        "max_render_s": float(np.max([r["render_s"] for r in rows])),
        "gif": str(gif) if gif else None,
        "mp4": str(mp4) if mp4 else None,
        "sheet": str(sheet),
        "sheet_frames": picks,
        "per_frame": rows,
    }
    out = args.out_dir / "m3_3_clip.json"
    out.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out} ({total:.1f} s total, "
          f"{stats['mean_render_s']:.2f} s/frame)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
