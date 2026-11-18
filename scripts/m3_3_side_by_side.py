#!/usr/bin/env python
"""M3.3/M3.5 收尾：查看器截图与金模型同机位并排 + 数字。

前提：金模型帧由 `scripts/m3_3_render_clip.py --picks ... --save-masks` 渲染；
查看器帧由浏览器 capture 模式 POST 到 `scripts/m3_3_shot_server.py`，文件名
`<tag>_<frame:04d>.png` / `_mask.png` / `.json`。

  python scripts/m3_3_side_by_side.py --clip look_around \
      --gold-dir tmp/m3b/gold/look_around --viewer-dir tmp/m3b/capture \
      --tag look_around --out-dir tmp/m3b

输出：
  docs/images/m3_3_side_<tag>_<frame>.png   逐帧并排（左查看器 / 右金模型）
  docs/images/m3_3_side_<tag>_sheet.png     联系表
  tmp/m3b/m3_3_side_<tag>.gif               并排 GIF
  tmp/m3b/m3_3_side_<tag>.json              每帧数字
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from sru import clips, control_update as C, motion as M, quantize, spring as SP
from sru.asset.format import read_sru
from sru.raster import Camera, look_at
import m3_3_render_clip as RC

DEFAULT_ASSET = REPO / "tmp" / "mingyue_5000.sru"
BUST_CAM = ((0.0, 1.35, 1.45), (0.0, 1.30, 0.0), 30.0)
FULL_CAM = ((0.0, 1.20, 4.40), (0.0, 1.10, 0.0), 34.0)
VIEWER_WEIGHTS = (
    "detail_blink_L", "detail_blink_R", "detail_brow_surprised", "detail_brow_angry",
    "detail_aa", "detail_happy_mouth", "detail_sad_mouth", "detail_oh", "detail_ou",
    "detail_ih", "lookLeft", "lookRight", "lookUp", "lookDown",
)


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    r = a.T @ b
    c = (float(np.trace(r)) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def project(cam: Camera, point) -> tuple[float, float, float]:
    v = np.asarray(cam.view, dtype=np.float64)
    p = np.asarray(point, dtype=np.float64)
    vv = v[:3, :3] @ p + v[:3, 3]
    z = -float(vv[2])
    f = float(cam.focal)
    return (cam.width * 0.5 + f * vv[0] / z, cam.height * 0.5 - f * vv[1] / z, z)


def region_mask(shape, cx, cy, radius):
    h, w = shape
    yy, xx = np.ogrid[:h, :w]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="并排对比与 M2.5 口径数字")
    ap.add_argument("--clip", required=True)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--picks", required=True, help="逗号分隔帧号")
    ap.add_argument("--gold-dir", type=Path, required=True)
    ap.add_argument("--viewer-dir", type=Path, required=True)
    ap.add_argument("--asset", type=Path, default=DEFAULT_ASSET)
    ap.add_argument("--size", type=int, nargs=2, default=(800, 600))
    ap.add_argument("--camera", type=float, nargs=7, default=None,
                    metavar=("EX", "EY", "EZ", "TX", "TY", "TZ", "FOV"))
    ap.add_argument("--motion-camera", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=REPO / "tmp" / "m3b")
    ap.add_argument("--image-dir", type=Path, default=REPO / "docs" / "images")
    args = ap.parse_args(argv)

    tag = args.tag or args.clip.replace(".json", "")
    picks = [int(x) for x in args.picks.split(",") if x.strip()]
    motion, fps, meta = clips.clip_argument(args.clip)
    body_frames = np.asarray(meta["body"], dtype=np.float64) if meta.get("body") else None
    root_frames = meta.get("root")
    asset = read_sru(args.asset)
    data = C.ControlUpdateData.from_asset(asset)
    pose_rig = M.PoseRig.from_asset(asset)
    srig = SP.SpringRig(pose_rig, asset.spring_data, asset.bone_nodes)
    base_cam = RC.make_camera(tuple(args.size), args.camera)

    # 逐帧姿态（弹簧只为与渲染同步推进；头/眼不受弹簧影响）。
    sim = SP.SpringSimulator(srig)
    first = np.asarray(motion[0], dtype=np.float64)
    for _ in range(RC.WARMUP):
        sim.advance(first, 1.0 / 60.0,
                    body=body_frames[0] if body_frames is not None else None,
                    root=root_frames[0] if root_frames is not None else None)
    poses = {}
    for frame in range(max(picks) + 1):
        m = np.asarray(motion[frame], dtype=np.float64)
        b = body_frames[frame] if body_frames is not None else None
        r = root_frames[frame] if root_frames else None
        sim.advance(m, 1.0 / float(fps), body=b, root=r)
        poses[frame] = pose_rig.pose_world(m, body=b, root=r)

    rows = []
    panels = []
    for frame in picks:
        gold_path = args.gold_dir / f"frame_{frame:04d}.png"
        gold_mask_path = args.gold_dir / f"frame_{frame:04d}_mask.png"
        viewer_path = args.viewer_dir / f"{tag}_{frame:04d}.png"
        viewer_mask_path = args.viewer_dir / f"{tag}_{frame:04d}_mask.png"
        viewer_state_path = args.viewer_dir / f"{tag}_{frame:04d}.json"
        for path in (gold_path, viewer_path, viewer_mask_path, viewer_state_path):
            if not path.exists():
                raise SystemExit(f"缺少 {path}")
        gold = np.asarray(Image.open(gold_path).convert("RGB"))
        viewer = np.asarray(Image.open(viewer_path).convert("RGB"))
        if gold.shape != viewer.shape:
            raise SystemExit(f"尺寸不一致：gold {gold.shape} viewer {viewer.shape}")
        gmask = (np.asarray(Image.open(gold_mask_path).convert("L")) > 127
                 if gold_mask_path.exists() else np.any(gold != 235, axis=2))
        vmask = np.asarray(Image.open(viewer_mask_path).convert("L")) > 127
        inter = np.count_nonzero(gmask & vmask)
        union = np.count_nonzero(gmask | vmask)
        iou = inter / union if union else 1.0
        vstate = json.loads(viewer_state_path.read_text(encoding="utf-8"))

        m = np.asarray(motion[frame], dtype=np.float64)
        pose = poses[frame]
        head = int(pose_rig.humanoid["head"])
        rest_head = pose_rig.rest[head][:3, :3]
        g_rot = pose[head][:3, :3] @ rest_head.T
        v_rot = np.asarray(vstate["head_rot"], dtype=np.float64).reshape(3, 3).T
        d_head = angle_deg(g_rot, v_rot)

        g_weights = M.expression_weights(m)
        v_weights = vstate.get("weights", {})
        names = list(dict.fromkeys(list(VIEWER_WEIGHTS) + list(g_weights)))
        d_weights = max(abs(float(g_weights.get(n, 0.0)) - float(v_weights.get(n, 0.0)))
                        for n in names)

        cam = RC.frame_camera(m, frame, meta, tuple(args.size), base_cam,
                              args.motion_camera)
        eye_l = pose[int(pose_rig.humanoid["leftEye"])][:3, 3]
        eye_r = pose[int(pose_rig.humanoid["rightEye"])][:3, 3]
        eye_px = project(cam, 0.5 * (eye_l + eye_r))
        head_pos = pose[head][:3, 3]
        mouth_world = head_pos + pose[head][:3, :3] @ np.array([0.0, -0.045, 0.09])
        mouth_px = project(cam, mouth_world)
        eye_mask = region_mask(gold.shape[:2], eye_px[0], eye_px[1],
                               float(cam.focal) * 0.070 / eye_px[2])
        mouth_mask = region_mask(gold.shape[:2], mouth_px[0], mouth_px[1],
                                 float(cam.focal) * 0.048 / mouth_px[2])
        both = gmask & vmask
        common_eye = eye_mask & both
        common_mouth = mouth_mask & both
        diff = np.abs(gold.astype(np.float64) - viewer.astype(np.float64)).mean(axis=2)
        eye_mae = float(diff[common_eye].mean()) if common_eye.any() else float("nan")
        mouth_mae = float(diff[common_mouth].mean()) if common_mouth.any() else float("nan")
        row = {
            "frame": int(frame), "time_s": round(frame / float(fps), 3),
            "iou": float(iou), "head_deg": d_head, "weights_max": float(d_weights),
            "mouth_mae": mouth_mae, "eye_mae": eye_mae,
            "mouth_px": int(common_mouth.sum()), "eye_px": int(common_eye.sum()),
            "gold_px": int(gmask.sum()), "viewer_px": int(vmask.sum()),
            "camera": [round(float(x), 5) for x in (cam.fov_y_deg,)],
        }
        rows.append(row)

        # 并排图
        pad = 30
        canvas = Image.new("RGB", (gold.shape[1] * 2, gold.shape[0] + pad), (250, 250, 250))
        canvas.paste(Image.fromarray(viewer), (0, pad))
        canvas.paste(Image.fromarray(gold), (gold.shape[1], pad))
        draw = ImageDraw.Draw(canvas)
        draw.text((4, 8), f"viewer (three-vrm)  frame {frame}  {frame / fps:.2f}s",
                  fill=(20, 20, 20))
        draw.text((gold.shape[1] + 4, 8),
                  f"SRU golden  IoU {iou:.4f}  head {d_head:.2f} deg  "
                  f"expr {d_weights:.2e}", fill=(20, 20, 20))
        out = args.image_dir / f"m3_3_side_{tag}_{frame:04d}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out)
        panels.append((row, canvas))

    # 联系表 4 列 + GIF
    cols = 4
    cw, ch = panels[0][1].size
    rows_n = int(np.ceil(len(panels) / cols))
    sheet = Image.new("RGB", (cw * min(cols, len(panels)), ch * rows_n), (250, 250, 250))
    for i, (_row, panel) in enumerate(panels):
        sheet.paste(panel, ((i % cols) * cw, (i // cols) * ch))
    sheet_path = args.image_dir / f"m3_3_side_{tag}_sheet.png"
    sheet.save(sheet_path)

    gif_frames = []
    for _row, panel in panels:
        gif_frames.append(panel.resize((400, int(panel.height * 400 / panel.width)),
                                      Image.LANCZOS))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    gif_path = args.out_dir / f"m3_3_side_{tag}.gif"
    gif_frames[0].save(gif_path, save_all=True, append_images=gif_frames[1:],
                       duration=max(40, int(round(1000.0 / max(1.0, float(fps))))), loop=0)

    stats = {
        "clip": str(args.clip), "tag": tag, "fps": float(fps), "picks": picks,
        "size": list(args.size), "frames": rows,
        "iou_min": min(r["iou"] for r in rows),
        "iou_mean": float(np.mean([r["iou"] for r in rows])),
        "head_deg_max": max(r["head_deg"] for r in rows),
        "weights_max": max(r["weights_max"] for r in rows),
        "mouth_mae_mean": float(np.nanmean([r["mouth_mae"] for r in rows])),
        "eye_mae_mean": float(np.nanmean([r["eye_mae"] for r in rows])),
        "sheet": str(sheet_path), "gif": str(gif_path),
    }
    out = args.out_dir / f"m3_3_side_{tag}.json"
    out.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: stats[k] for k in ("iou_min", "iou_mean", "head_deg_max",
                                            "weights_max", "mouth_mae_mean",
                                            "eye_mae_mean")}, indent=1))
    for r in rows:
        print(f"frame {r['frame']:3d} IoU {r['iou']:.4f} head {r['head_deg']:.3f} deg "
              f"expr {r['weights_max']:.2e} mouth {r['mouth_mae']:.2f} eye {r['eye_mae']:.2f}")
    print("wrote", out, sheet_path, gif_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
