#!/usr/bin/env python
"""G4 评审材料：七机位「查看器 | SRU 最终默认画面 | SRU 线框叠加」三联图。

只出图和数字，不改任何渲染、着色、阴影或资产代码：

  viewer   : vrm-viewer 的 capture 模式落盘（`?capture=1&pose=tpose&spring=0
             &shadow=1`），文件名 `<tag>_0000.png` / `_mask.png`
  SRU      : `sru.shading.lighting.render_lit` 的默认参数（DSM N=8、1024²、2×2 双线性、
             偏移 4 LSB），资产 `tmp/m41_shade.sru`（正式资产 + 材质表）
  wireframe: 同一帧的 `patch_id` 边界，叠在 SRU 画面上

七机位（M2.5 三个标准镜头 + 背面/侧面全身 + M4.1 的头发/手部特写）：

  full   (0,0.90,3.40) -> (0,0.90,0)   30°
  upper  (0,1.40,1.75) -> (0,1.40,0)   30°
  face   (0,1.50,0.55) -> (0,1.50,0)   25°
  back   (0,0.90,-3.40)-> (0,0.90,0)   30°
  side   (3.40,0.90,0) -> (0,0.90,0)   30°
  hair   (0.35,1.72,0.55) -> (-0.05,1.58,0.18) 22°   （M4.1 同一机位）
  hand   (1.02,1.33,0.80) -> (0.589,1.28,0.22) 28°   （M4.1 同一机位）

数字：
  - IoU：两边 mask（查看器 `_mask.png` >127，SRU `frame.depth != -1`）
  - 颜色 MAE / CIE76 ΔE：只算两边都覆盖的像素
  - 深度中位 / 95 分位：对原三角网格在同一相机下的 z-buffer 光栅
    （`tools/evaluate_bake.py::rasterize_ref`，M2.5 口径；不是查看器提供的深度）

静态 T-pose 的控制点完全相同，所以七张图共用一个 `light_cache`：光源通道只建
一次，其余六张直接查询。缓存是 `render_lit` 的既有参数，画面逐位相同。

  python -m tools.render_review --backend cuda
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sru.core import xp
from sru.shading import lighting, shade  # noqa: E402

from sru.asset.format import read_sru  # noqa: E402
from sru.asset.textures import dense_maps  # noqa: E402

from sru.scene.raster import Camera, look_at  # noqa: E402

from tools import evaluate_bake as E  # noqa: E402

DEFAULT_ASSET = REPO / "tmp" / "m41_shade.sru"
BG = 235


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB（0..255）-> CIE76 用的 Lab（D65）。离线工具，允许浮点。"""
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


# 放大细节页：(标题, shot, (x0,y0,x1,y1), 看点)
DETAILS = [
    ("1. 脸皮与鼻子", "face", (220, 340, 540, 540),
     "整体明暗接近；SRU 鼻子右侧多一道查看器没有的斜向明暗分界（M4.1 遗留），红点两边都有。"),
    ("2. 眼睛（左眼）", "face", (60, 120, 380, 320),
     "形状与明暗最不容易挑出问题的一处：虹膜/高光/睫毛对得上，只有睫毛与眼白交界略硬。"),
    ("3. 刘海与发梢在脸皮上的影子", "face", (300, 180, 620, 380),
     "发梢边缘是台阶状（每片一个发片），影子是 1 个阴影纹素的方块。"),
    ("4. 头发轮廓与头饰褶边", "hair", (480, 40, 800, 240),
     "头发高光有横向色带，头饰白褶边边缘是锯齿；查看器平滑。"),
    ("5. 手指", "hand", (360, 260, 680, 460),
     "SRU 手指偏白、细节过曝，下缘有 1–2 px 的小鼓包，指尖轮廓有台阶。"),
    ("6. 裙摆褶边", "back", (340, 380, 660, 580),
     "褶边形状对得上，SRU 裙摆与尾巴整体暗一档（背光/边缘光差）。"),
]


def write_details(viewer_dir: Path, sru_dir: Path, out: Path) -> Path:
    """六个局部「查看器 | SRU 默认画面」，每格 2×。只看已有帧，不重新渲染。"""
    cw, ch = 320, 200
    scale = 2
    pw, ph = cw * scale, ch * scale
    left, top = 10, 12
    gap = 12
    title_h = 30
    label_h = 24
    note_h = 24
    cell_h = title_h + label_h + ph + note_h + gap
    width = left * 2 + pw * 2 + gap
    height = top * 2 + cell_h * len(DETAILS)
    canvas = Image.new("RGB", (width, height), (250, 250, 250))
    draw = ImageDraw.Draw(canvas)
    for i, (title, shot, box, note) in enumerate(DETAILS):
        vp = viewer_dir / f"g4_{shot}_0000.png"
        sp = sru_dir / f"{shot}.png"
        if not vp.exists() or not sp.exists():
            raise SystemExit(f"缺少帧：{vp} / {sp}")
        viewer = Image.open(vp).convert("RGB").crop(box)
        sru = Image.open(sp).convert("RGB").crop(box)
        viewer = viewer.resize((pw, ph), Image.LANCZOS)
        sru = sru.resize((pw, ph), Image.LANCZOS)
        y = top + i * cell_h
        draw.text((left, y), f"{title}   [{shot} 机位, 原图 {box[2]-box[0]}×{box[3]-box[1]} px, ×{scale}]",
                  fill=(15, 15, 20), font=font(19, True))
        draw.text((left, y + title_h), "viewer (three-vrm MToon, ?shadow=1)",
                  fill=(35, 35, 45), font=font(15, True))
        draw.text((left + pw + gap, y + title_h),
                  "SRU default (MToon + DSM N=8)", fill=(35, 35, 45),
                  font=font(15, True))
        canvas.paste(viewer, (left, y + title_h + label_h))
        canvas.paste(sru, (left + pw + gap, y + title_h + label_h))
        draw.text((left, y + title_h + label_h + ph + 1), note,
                  fill=(70, 70, 80), font=font(14))
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, optimize=True, compress_level=9)
    print("wrote", out, canvas.size, flush=True)
    return out

# name -> (eye, target, fov, 中文标签)
SHOTS = {
    "full": ((0.0, 0.90, 3.40), (0.0, 0.90, 0.0), 30.0, "全身 full"),
    "upper": ((0.0, 1.40, 1.75), (0.0, 1.40, 0.0), 30.0, "上半身 upper"),
    "face": ((0.0, 1.50, 0.55), (0.0, 1.50, 0.0), 25.0, "脸部 face"),
    "back": ((0.0, 0.90, -3.40), (0.0, 0.90, 0.0), 30.0, "背面全身 back"),
    "side": ((3.40, 0.90, 0.0), (0.0, 0.90, 0.0), 30.0, "侧面全身 side"),
    "hair": ((0.35, 1.72, 0.55), (-0.05, 1.58, 0.18), 22.0, "头发特写 hair"),
    "hand": ((1.02, 1.33, 0.80), (0.589, 1.28, 0.22), 28.0, "手部特写 hand"),
}
ORDER = ["full", "upper", "face", "back", "side", "hair", "hand"]

FONT = "C:/Windows/Fonts/msyh.ttc"
FONT_B = "C:/Windows/Fonts/msyhbd.ttc"


def font(size: int, bold: bool = False):
    path = FONT_B if bold and Path(FONT_B).exists() else FONT
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


def camera(name: str, size) -> Camera:
    eye, target, fov, _label = SHOTS[name]
    return Camera(width=int(size[0]), height=int(size[1]), fov_y_deg=float(fov),
                  view=look_at(eye, target))


def boundary_masks(pid: np.ndarray):
    """面片编号图的内部边界与轮廓（与 `tools/wireframe.py` 同一规则）。"""
    pid = np.asarray(pid, dtype=np.int64)
    covered = pid >= 0
    interior = np.zeros(pid.shape, dtype=bool)
    silhouette = np.zeros(pid.shape, dtype=bool)
    h, w = pid.shape
    if w >= 2:
        diff = pid[:, :-1] != pid[:, 1:]
        both = covered[:, :-1] & covered[:, 1:]
        interior[:, :-1] |= diff & both
        silhouette[:, :-1] |= covered[:, :-1] & ~covered[:, 1:]
        silhouette[:, 1:] |= covered[:, 1:] & ~covered[:, :-1]
    if h >= 2:
        diff = pid[:-1, :] != pid[1:, :]
        both = covered[:-1, :] & covered[1:, :]
        interior[:-1, :] |= diff & both
        silhouette[:-1, :] |= covered[:-1, :] & ~covered[1:, :]
        silhouette[1:, :] |= covered[1:, :] & ~covered[:-1, :]
    return interior & ~silhouette, silhouette


def overlay_wire(rgb: np.ndarray, pid: np.ndarray) -> np.ndarray:
    """同一帧上叠 1 像素面片边界（内部线 45%，轮廓 75%）。"""
    interior, silhouette = boundary_masks(pid)
    out = np.asarray(rgb, dtype=np.float32).copy()
    line = np.array([26, 30, 44], dtype=np.float32)
    out[interior] = out[interior] * 0.55 + line * 0.45
    out[silhouette] = out[silhouette] * 0.25 + np.array([8, 8, 14], np.float32) * 0.75
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def metrics(viewer: np.ndarray, vmask: np.ndarray, sru: np.ndarray,
            frame, ref_depth: np.ndarray | None):
    gmask = np.asarray(frame.depth) != -1
    inter = np.count_nonzero(gmask & vmask)
    union = np.count_nonzero(gmask | vmask)
    both = gmask & vmask
    out = {
        "iou": float(inter / union) if union else 1.0,
        "viewer_px": int(vmask.sum()),
        "sru_px": int(gmask.sum()),
        "both_px": int(both.sum()),
    }
    if both.any():
        d = np.abs(viewer[both].astype(np.float64) - sru[both].astype(np.float64))
        out["color_mae"] = float(d.mean())
        lab_v = srgb_to_lab(viewer[both])
        lab_s = srgb_to_lab(sru[both])
        out["delta_e"] = float(np.linalg.norm(lab_v - lab_s, axis=-1).mean())
    else:
        out["color_mae"] = float("nan")
        out["delta_e"] = float("nan")
    if ref_depth is not None:
        gd = np.asarray(frame.depth, dtype=np.float64) / 65536.0
        m = both & np.isfinite(ref_depth) & (ref_depth > 0)
        if m.any():
            dd = np.abs(gd[m] - ref_depth[m]) * 1000.0
            out["depth_median_mm"] = float(np.median(dd))
            out["depth_p95_mm"] = float(np.percentile(dd, 95))
            out["depth_px"] = int(m.sum())
        else:
            out["depth_median_mm"] = float("nan")
            out["depth_p95_mm"] = float("nan")
            out["depth_px"] = 0
    return out, gmask


def panel(viewer, sru, wire, name, row, timings):
    h, w = viewer.shape[:2]
    head = 64
    foot = 54
    canvas = Image.new("RGB", (w * 3, h + head + foot), (250, 250, 250))
    canvas.paste(Image.fromarray(viewer), (0, head))
    canvas.paste(Image.fromarray(sru), (w, head))
    canvas.paste(Image.fromarray(wire), (w * 2, head))
    draw = ImageDraw.Draw(canvas)
    label = SHOTS[name][3]
    draw.text((6, 4), f"{name}  ({label})  800x600  T-pose  spring=0",
              fill=(18, 18, 22), font=font(20, True))
    f = font(17, True)
    draw.text((6, 36), "viewer (three-vrm MToon, ?shadow=1)",
              fill=(30, 30, 40), font=f)
    draw.text((w + 6, 36),
              "SRU default (render_lit: MToon + DSM N=8, 1024²)",
              fill=(30, 30, 40), font=f)
    draw.text((w * 2 + 6, 36),
              "SRU wireframe (same frame, patch edges)", fill=(30, 30, 40), font=f)
    eye, target, fov, _ = SHOTS[name]
    line1 = (f"camera eye=({eye[0]:.2f},{eye[1]:.2f},{eye[2]:.2f}) "
             f"target=({target[0]:.2f},{target[1]:.2f},{target[2]:.2f}) fov={fov:g}°")
    line2 = (f"IoU {row['iou']:.4f}   color MAE {row['color_mae']:.2f}   "
             f"ΔE {row['delta_e']:.2f}   "
             f"depth median {row.get('depth_median_mm', float('nan')):.3f} mm "
             f"(p95 {row.get('depth_p95_mm', float('nan')):.2f} mm, "
             f"vs original-mesh raster)")
    line3 = (f"SRU {timings.get('total_s', 0):.1f} s/frame "
             f"(camera {timings.get('camera_s', 0):.2f}, "
             f"light build {timings.get('light_build_s', 0):.2f}, "
             f"compress {timings.get('compress_s', 0):.2f}, "
             f"query {timings.get('query_s', 0):.2f}, shade {timings.get('shade_s', 0):.2f})"
             + ("   [light cache hit: static T-pose]" if row.get("cache_hit") else ""))
    draw.text((6, h + head + 3), line1, fill=(45, 45, 52), font=font(15))
    draw.text((6, h + head + 18), line2, fill=(20, 20, 28), font=font(15, True))
    draw.text((6, h + head + 33), line3, fill=(70, 70, 80), font=font(14))
    return canvas


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="G4 七机位三联图")
    out_root = REPO / "tmp" / "render_review"
    ap.add_argument("--asset", type=Path, default=DEFAULT_ASSET)
    ap.add_argument("--viewer-dir", type=Path, default=REPO / "tmp" / "g4" / "viewer")
    ap.add_argument("--out-dir", type=Path, default=out_root)
    ap.add_argument("--image-dir", type=Path, default=out_root / "images")
    ap.add_argument("--details-only", action="store_true",
                    help="只按已有帧重排放大细节页")
    ap.add_argument("--shots", nargs="+", default=ORDER)
    ap.add_argument("--size", type=int, nargs=2, default=(800, 600))
    ap.add_argument("--backend", default="cuda", choices=["cpu", "cuda"])
    ap.add_argument("--no-depth", action="store_true")
    ap.add_argument("--panels-only", action="store_true",
                    help="只按已有 tmp/g4/sru/*.png 与 g4_static.json 重排三联图")
    args = ap.parse_args(argv)

    if args.details_only:
        write_details(args.viewer_dir, args.out_dir / "sru",
                      args.image_dir / "g4_details.png")
        return 0
    if args.panels_only:
        data = json.loads((args.out_dir / "g4_static.json").read_text(encoding="utf-8"))
        args.image_dir.mkdir(parents=True, exist_ok=True)
        for name in args.shots:
            row = data["shots"][name]
            viewer = np.asarray(Image.open(
                args.viewer_dir / f"g4_{name}_0000.png").convert("RGB"))
            vmask = np.asarray(Image.open(
                args.viewer_dir / f"g4_{name}_0000_mask.png").convert("L")) > 127
            sru = np.asarray(Image.open(args.out_dir / "sru" / f"{name}.png").convert("RGB"))
            wire = np.asarray(Image.open(
                args.out_dir / "sru" / f"{name}_wire.png").convert("RGB"))
            row["viewer_px"] = int(vmask.sum())
            out = args.image_dir / f"g4_{name}.png"
            panel(viewer, sru, wire, name, row, row["timings"]).save(
                out, optimize=True, compress_level=9)
            print("panel", out, flush=True)
        return 0

    if args.backend == "cuda":
        try:
            used = xp.set_backend("cuda")
        except Exception as exc:  # noqa: BLE001
            print(f"CUDA 不可用（{exc}），退回 CPU", flush=True)
            used = xp.set_backend("cpu")
    else:
        used = xp.set_backend("cpu")
    print("backend", used, flush=True)

    asset = read_sru(args.asset)
    table = shade.table_from_asset(asset)
    t0 = time.perf_counter()
    dm, cm, am = dense_maps(asset)
    print(f"dense_maps {time.perf_counter() - t0:.1f} s", flush=True)

    ref = None
    if not args.no_depth:
        t0 = time.perf_counter()
        model = E.load_model(E.DEFAULT_MODEL)
        units = E.build_unit_set(model).units
        cats, _ = E.category_table()
        uvtex = E._unit_uv_and_tex(units, model)
        print(f"reference mesh {len(units)} units, {time.perf_counter() - t0:.1f} s",
              flush=True)
        ref = (units, cats, uvtex)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = args.out_dir / "sru"
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache: dict = {}
    rows = {}
    for name in args.shots:
        cam = camera(name, args.size)
        t0 = time.perf_counter()
        lit = lighting.render_lit(asset, asset.control_points, cam,
                                  disp_map=dm, color_map=cm, alpha_map=am,
                                  table=table, light_cache=cache)
        sru = lit.rgb
        wire = overlay_wire(sru, lit.frame.patch_id)
        Image.fromarray(sru).save(raw_dir / f"{name}.png")
        Image.fromarray(wire).save(raw_dir / f"{name}_wire.png")

        viewer_path = args.viewer_dir / f"g4_{name}_0000.png"
        mask_path = args.viewer_dir / f"g4_{name}_0000_mask.png"
        if not viewer_path.exists() or not mask_path.exists():
            raise SystemExit(f"缺少查看器截图 {viewer_path} / {mask_path}")
        viewer = np.asarray(Image.open(viewer_path).convert("RGB"))
        vmask = np.asarray(Image.open(mask_path).convert("L")) > 127
        if viewer.shape != sru.shape:
            raise SystemExit(f"尺寸不一致：viewer {viewer.shape} sru {sru.shape}")

        ref_depth = None
        if ref is not None:
            units, cats, uvtex = ref
            t1 = time.perf_counter()
            _rm, _rc, rdepth, _rgb = E.rasterize_ref(units, cam, cats, uvtex)
            ref_depth = rdepth
            print(f"  reference raster {time.perf_counter() - t1:.1f} s", flush=True)

        row, _gmask = metrics(viewer, vmask, sru, lit.frame, ref_depth)
        row.update({
            "shot": name,
            "label": SHOTS[name][3],
            "camera": {"eye": list(SHOTS[name][0]), "target": list(SHOTS[name][1]),
                       "fov": SHOTS[name][2]},
            "cache_hit": bool(lit.cache_hit),
            "render_s": round(time.perf_counter() - t0, 3),
            "timings": {k: round(float(v), 3) for k, v in lit.timings.items()},
            "stats": {k: v for k, v in lit.stats.items()
                      if k in ("camera_samples", "light_samples", "nodes",
                               "bytes_per_texel", "storage_bits")},
        })
        rows[name] = row
        args.image_dir.mkdir(parents=True, exist_ok=True)
        out = args.image_dir / f"g4_{name}.png"
        panel(viewer, sru, wire, name, row, lit.timings).save(
            out, optimize=True, compress_level=9)
        print(f"{name}: IoU {row['iou']:.4f} MAE {row['color_mae']:.2f} "
              f"dE {row['delta_e']:.2f} depth {row.get('depth_median_mm', float('nan')):.3f} mm "
              f"cache={row['cache_hit']} {row['render_s']:.1f} s -> {out}",
              flush=True)

    write_details(args.viewer_dir, args.out_dir / "sru",
                  args.image_dir / "g4_details.png")
    out = args.out_dir / "g4_static.json"
    out.write_text(json.dumps({"backend": used, "asset": str(args.asset),
                               "size": list(args.size), "shots": rows},
                              indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
