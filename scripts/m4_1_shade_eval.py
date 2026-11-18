#!/usr/bin/env python
"""M4.1：金模型 G-buffer + 新着色 vs 查看器 vs 旧平光。

  # 先渲染金模型两种出图（查看器图由 capture 模式 POST 到 tmp/m41/capture）
  python scripts/m4_1_shade_eval.py --tag face --camera 0 1.5 0.55 0 1.5 0 25 \
      --viewer-dir tmp/m41/capture --size 800 600

  # 运动帧（body_twist 第 40 帧）
  python scripts/m4_1_shade_eval.py --tag body_twist_0040 --clip body_twist \
      --frame 40 --viewer-dir tmp/m41/capture

输出：
  tmp/m41/<tag>_flat.png / _shade.png / _shade_lit_eyes.png / _stroke.png
  docs/images/m4_1_<tag>.png        三联图（查看器 | 新着色 | 平光）
  tmp/m41/<tag>.json                每材质 MAE / ΔE、IoU、描边像素
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from sru import golden, quantize, shade  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.render import dense_maps, render_kwargs  # noqa: E402
from sru.raster import Camera, look_at  # noqa: E402

DEFAULT_ASSET = REPO / "tmp" / "mingyue_5000.sru"
DEFAULT_MATERIALS = REPO / "tmp" / "m41" / "materials.json"
BG = 235


# --------------------------------------------------------------------------- #
# 相机 / 渲染
# --------------------------------------------------------------------------- #


def make_camera(size, spec):
    if spec is None:
        raise SystemExit("需要 --camera ex ey ez tx ty tz fov")
    ex, ey, ez, tx, ty, tz, fov = [float(x) for x in spec]
    return Camera(width=int(size[0]), height=int(size[1]), fov_y_deg=fov,
                  view=look_at((ex, ey, ez), (tx, ty, tz)))


def control_points_for(asset, args):
    """静止 T-pose 或片段里的某一帧（与 m3_3_render_clip 同一条控制点更新路径）。"""
    if not args.clip:
        return np.asarray(asset.control_points, dtype=np.int64), None
    import m3_3_render_clip as RC
    from sru import clips, control_update as C, motion as M, spring as SP
    motion, fps, meta = clips.clip_argument(args.clip)
    body = np.asarray(meta["body"], dtype=np.float64) if meta.get("body") else None
    root = meta.get("root")
    data = C.ControlUpdateData.from_asset(asset)
    pose = M.PoseRig.from_asset(asset)
    rig = SP.SpringRig(pose, asset.spring_data, asset.bone_nodes)
    base_cam = make_camera(args.size, args.camera)
    last = None
    for frame, ctrl, _s, _c, cam in RC.control_frames(
            asset, data, pose, rig, motion, fps, limit=int(args.frame) + 1,
            meta=meta, size=tuple(args.size), base_cam=base_cam,
            picks=[int(args.frame)]):
        last = (frame, ctrl, cam)
    if last is None:
        raise SystemExit(f"片段没有第 {args.frame} 帧")
    return np.asarray(last[1], dtype=np.int64), last[2]


def render_frame(asset, ctrl, cam, disp_map):
    return golden.render_stencil(
        ctrl, asset.patch_neighbors, asset.patch_row_template,
        asset.patch_row_local, asset.stencil_weights,
        quantize.quantize_camera(cam, rate=1.0),
        stencil_frac_bits=int(asset.stencil_frac_bits),
        double_sided=np.asarray(asset.patch_double_sided),
        flip=np.asarray(asset.patch_flip), visibility="microquad",
        **render_kwargs(asset, disp_map=disp_map))


# --------------------------------------------------------------------------- #
# 数字（离线工具，允许浮点）
# --------------------------------------------------------------------------- #


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    x = np.asarray(rgb, dtype=np.float64) / 255.0
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = lin @ m.T
    white = np.array([0.95047, 1.0, 1.08883])
    t = xyz / white
    d = 6.0 / 29.0
    f = np.where(t > d ** 3, np.cbrt(t), t / (3 * d * d) + 4.0 / 29.0)
    lab = np.empty_like(f)
    lab[..., 0] = 116.0 * f[..., 1] - 16.0
    lab[..., 1] = 500.0 * (f[..., 0] - f[..., 1])
    lab[..., 2] = 200.0 * (f[..., 1] - f[..., 2])
    return lab


def panel(viewer, shade_img, flat, tag, meta):
    h, w = viewer.shape[:2]
    pad = 22
    canvas = Image.new("RGB", (w * 3, h + pad), (250, 250, 250))
    canvas.paste(Image.fromarray(viewer), (0, pad))
    canvas.paste(Image.fromarray(shade_img), (w, pad))
    canvas.paste(Image.fromarray(flat), (w * 2, pad))
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 6), "viewer (three-vrm MToon)", fill=(20, 20, 20))
    draw.text((w + 4, 6), "SRU shade", fill=(20, 20, 20))
    draw.text((2 * w + 4, 6), "SRU flat (ambient 255)", fill=(20, 20, 20))
    if meta:
        draw.text((4, h + 8), meta, fill=(20, 20, 20))
    return canvas


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="M4.1 着色对比")
    ap.add_argument("--asset", type=Path, default=DEFAULT_ASSET)
    ap.add_argument("--materials", type=Path, default=DEFAULT_MATERIALS,
                    help="材质参数表 JSON（build_shade_materials 的输出）")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--camera", type=float, nargs=7, default=None,
                    metavar=("EX", "EY", "EZ", "TX", "TY", "TZ", "FOV"))
    ap.add_argument("--size", type=int, nargs=2, default=(800, 600))
    ap.add_argument("--viewer-dir", type=Path, default=REPO / "tmp" / "m41" / "capture")
    ap.add_argument("--viewer-name", default=None,
                    help="查看器文件名前缀（默认与 --tag 相同）")
    ap.add_argument("--viewer-frame", type=int, default=0,
                    help="查看器文件名里的帧号（片段回放用）")
    ap.add_argument("--no-panel", action="store_true",
                    help="不写 docs/images 三联图（只出数字与 tmp 图）")
    ap.add_argument("--out-dir", type=Path, default=REPO / "tmp" / "m41")
    ap.add_argument("--image-dir", type=Path, default=REPO / "docs" / "images")
    ap.add_argument("--clip", default=None)
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--lightyaw", type=float, default=0.0)
    ap.add_argument("--unlit-eyes", action="store_true",
                    help="眼睛不参与光照（M4.1 任务的固定段；默认按查看器行为照亮眼睛，"
                         "因为参考图里的眼睛是受光的）")
    ap.add_argument("--no-outline", action="store_true")
    ap.add_argument("--stride", type=int, default=64)
    args = ap.parse_args(argv)

    asset = read_sru(args.asset)
    rows = json.loads(args.materials.read_text(encoding="utf-8"))
    table = shade.ShadeTable.from_materials(rows)

    ctrl, cam = control_points_for(asset, args)
    if cam is None:
        cam = make_camera(args.size, args.camera)
    cam_q = quantize.quantize_camera(cam, rate=1.0)

    dm, cm, _am = dense_maps(asset, args.stride)
    frame = render_frame(asset, ctrl, cam, dm)
    flat = shade.flat_image(frame, cm)
    lights = shade.viewer_lights(cam_q.view, args.lightyaw)
    shaded, stroke = shade.shade(
        frame, cm, table, asset.patch_material, lights, cam_q,
        unlit_eyes=args.unlit_eyes, outline=not args.no_outline,
        return_stroke=True)
    lit_eyes = shade.shade(frame, cm, table, asset.patch_material, lights, cam_q,
                           unlit_eyes=False, outline=False) if args.unlit_eyes else shaded

    args.out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(flat).save(args.out_dir / f"{args.tag}_flat.png")
    Image.fromarray(shaded).save(args.out_dir / f"{args.tag}_shade.png")
    if args.unlit_eyes:
        Image.fromarray(lit_eyes).save(args.out_dir / f"{args.tag}_shade_lit_eyes.png")
    Image.fromarray((stroke.astype(np.uint8) * 255)).save(
        args.out_dir / f"{args.tag}_stroke.png")

    vname = args.viewer_name or args.tag
    mat_map = np.asarray(asset.patch_material, dtype=np.int64)[
        np.asarray(frame.patch_id, dtype=np.int64)]
    mat_map = np.where(np.asarray(frame.depth) != -1, mat_map, -1)
    np.save(args.out_dir / f"{args.tag}_mat.npy", mat_map.astype(np.int16))

    viewer_path = args.viewer_dir / f"{vname}_{args.viewer_frame:04d}.png"
    viewer_mask_path = args.viewer_dir / f"{vname}_{args.viewer_frame:04d}_mask.png"
    result = {"tag": args.tag, "camera": list(args.camera) if args.camera else None,
              "size": list(args.size), "lightyaw": args.lightyaw,
              "unlit_eyes": bool(args.unlit_eyes)}
    if not viewer_path.exists():
        print(f"[warn] 没有查看器图 {viewer_path}，只写金模型两种出图")
        result["viewer"] = None
    else:
        viewer = np.asarray(Image.open(viewer_path).convert("RGB"))
        if viewer.shape[:2] != shaded.shape[:2]:
            raise SystemExit(f"尺寸不一致：viewer {viewer.shape} shade {shaded.shape}")
        vmask = (np.asarray(Image.open(viewer_mask_path).convert("L")) > 127
                 if viewer_mask_path.exists() else np.any(viewer != BG, axis=2))
        gmask = np.any(shaded != BG, axis=2) & np.any(flat != BG, axis=2)
        inter = int((gmask & vmask).sum())
        union = int((gmask | vmask).sum())
        both = gmask & vmask
        mat = np.asarray(asset.patch_material, dtype=np.int64)[
            np.asarray(frame.patch_id, dtype=np.int64)]
        mat = np.where(both, mat, -1)

        diff_s = np.abs(shaded.astype(np.float64) - viewer.astype(np.float64)).mean(axis=2)
        diff_f = np.abs(flat.astype(np.float64) - viewer.astype(np.float64)).mean(axis=2)
        lab_v = srgb_to_lab(viewer)
        lab_s = srgb_to_lab(shaded)
        lab_f = srgb_to_lab(flat)
        de_s = np.sqrt(((lab_s - lab_v) ** 2).sum(axis=2))
        de_f = np.sqrt(((lab_f - lab_v) ** 2).sum(axis=2))

        per = []
        for i, r in enumerate(rows):
            mm = both & (mat == i)
            n = int(mm.sum())
            if n == 0:
                continue
            per.append({
                "material": i,
                "category": r.get("category", ""),
                "shade_class": r.get("shade_class", ""),
                "pixels": n,
                "mae_shade": round(float(diff_s[mm].mean()), 3),
                "mae_flat": round(float(diff_f[mm].mean()), 3),
                "de_shade": round(float(de_s[mm].mean()), 3),
                "de_flat": round(float(de_f[mm].mean()), 3),
            })
        # 按大类汇总
        classes = {}
        for row in per:
            c = row["shade_class"] or "other"
            e = classes.setdefault(c, {"pixels": 0, "mae_shade": 0.0, "mae_flat": 0.0,
                                       "de_shade": 0.0, "de_flat": 0.0})
            w = row["pixels"]
            e["pixels"] += w
            for k in ("mae_shade", "mae_flat", "de_shade", "de_flat"):
                e[k] += row[k] * w
        for e in classes.values():
            for k in ("mae_shade", "mae_flat", "de_shade", "de_flat"):
                e[k] = round(e[k] / max(e["pixels"], 1), 3)
        # 去掉轮廓一圈（3×3 腐蚀）后的数字，排除抗锯齿/覆盖差
        er = both.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                sp = np.zeros_like(er)
                ys = slice(max(0, dy), er.shape[0] + min(0, dy))
                xs = slice(max(0, dx), er.shape[1] + min(0, dx))
                yd = slice(max(0, -dy), er.shape[0] + min(0, -dy))
                xd = slice(max(0, -dx), er.shape[1] + min(0, -dx))
                sp[ys, xs] = both[yd, xd]
                er &= sp
        result.update({
            "iou": inter / union if union else 1.0,
            "pixels_both": int(both.sum()),
            "mae_shade": round(float(diff_s[both].mean()), 3),
            "mae_flat": round(float(diff_f[both].mean()), 3),
            "mae_shade_interior": round(float(diff_s[er].mean()), 3),
            "mae_flat_interior": round(float(diff_f[er].mean()), 3),
            "de_shade": round(float(de_s[both].mean()), 3),
            "de_flat": round(float(de_f[both].mean()), 3),
            "outline_pixels": int(stroke.sum()),
            "viewer_outline_pixels": 0,  # 溟月全部材质的 outlineWidthFactor = 0
            "per_material": per,
            "per_class": classes,
        })
        meta = (f"IoU {result['iou']:.4f}  MAE shade {result['mae_shade']:.2f} / "
                f"flat {result['mae_flat']:.2f}  ΔE {result['de_shade']:.2f} / "
                f"{result['de_flat']:.2f}  stroke {result['outline_pixels']} px")
        if not args.no_panel:
            canvas = panel(viewer, shaded, flat, args.tag, meta)
            args.image_dir.mkdir(parents=True, exist_ok=True)
            out_panel = args.image_dir / f"m4_1_{args.tag}.png"
            canvas.save(out_panel, optimize=True, compress_level=9)
            result["panel"] = str(out_panel)
        shutil.copyfile(viewer_path, args.out_dir / f"{args.tag}_viewer.png")
        print(json.dumps({k: result[k] for k in (
            "tag", "iou", "mae_shade", "mae_flat", "mae_shade_interior",
            "mae_flat_interior", "de_shade", "de_flat", "outline_pixels")},
            ensure_ascii=False, indent=1))
        for row in per:
            print(f"  {row['material']:2d} {row['category']:<12s} {row['shade_class']:<6s} "
                  f"{row['pixels']:6d}  MAE {row['mae_shade']:6.2f} / {row['mae_flat']:6.2f}"
                  f"  dE {row['de_shade']:6.2f} / {row['de_flat']:6.2f}")

    out = args.out_dir / f"{args.tag}.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
