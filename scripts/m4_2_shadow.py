#!/usr/bin/env python
"""M4.2 阴影深度图：金模型出图、光向扫描、漏光统计、运动帧。

  # 单帧三联（查看器带阴影 | 金模型带阴影 | 金模型无阴影）
  python scripts/m4_2_shadow.py single --tag upper --camera 0 1.4 1.75 0 1.4 0 30

  # 光向扫描：8 个偏航 × 3 个俯仰，和查看器比阴影掩码
  python scripts/m4_2_shadow.py sweep --viewer-dir tmp/m42/cap

  # 漏光 / 错误自阴影（需要 scripts/m4_2_truth.py 先算真值）
  python scripts/m4_2_shadow.py leak

  # body_twist 6 帧
  python scripts/m4_2_shadow.py motion

输出：tmp/m42/*.png / *.json，docs/images/m4_2_*.png（单张 ≤ 2400 宽）。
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

from sru import golden, quantize, shade  # noqa: E402
from sru import shadow as SH  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.render import dense_maps, render_kwargs  # noqa: E402
from sru.raster import Camera, look_at  # noqa: E402

ASSET = REPO / "tmp" / "m41_shade.sru"
MATERIALS = REPO / "tmp" / "m41" / "materials.json"
OUT = REPO / "tmp" / "m42"
IMAGES = REPO / "docs" / "images"
BG = 235

# 机位（与 M4.1 同一组，便于和上一轮的图对照）
CAMS = {
    "full": (0.0, 0.9, 3.4, 0.0, 0.9, 0.0, 30.0),
    "upper": (0.0, 1.4, 1.75, 0.0, 1.4, 0.0, 30.0),
    "face": (0.0, 1.5, 0.55, 0.0, 1.5, 0.0, 25.0),
    "hair": (0.35, 1.72, 0.55, -0.05, 1.58, 0.18, 22.0),
    "hand": (1.02, 1.33, 0.80, 0.589, 1.28, 0.22, 28.0),
    "skirt": (0.0, 0.78, 1.45, 0.0, 0.66, 0.18, 30.0),
}

# 查看器 main.js 的 key 光位置（M4.1 结果文档 1.3 节）
KEY_POS = np.array([1.4, 2.8, 3.2], dtype=np.float64)


def key_dir(yaw_deg: float = 0.0, pitch_deg: float = 0.0) -> np.ndarray:
    """查看器 `?lightyaw=`/`?lightpitch=` 的同一套旋转（先 Y 后 X）。"""
    p = KEY_POS / np.linalg.norm(KEY_POS)
    a = np.radians(float(yaw_deg))
    c, s = np.cos(a), np.sin(a)
    x, y, z = p
    x, z = c * x + s * z, -s * x + c * z
    a = np.radians(float(pitch_deg))
    c, s = np.cos(a), np.sin(a)
    y, z = c * y - s * z, s * y + c * z
    return np.array([x, y, z], dtype=np.float64)


def make_camera(spec, size) -> Camera:
    ex, ey, ez, tx, ty, tz, fov = [float(v) for v in spec]
    return Camera(width=int(size[0]), height=int(size[1]), fov_y_deg=fov,
                  view=look_at((ex, ey, ez), (tx, ty, tz)))


class Scene:
    """资产 + 贴图 + 材质表，只读一次。"""

    def __init__(self, asset_path=ASSET, stride: int = 64):
        self.asset = read_sru(asset_path)
        self.ctrl = np.asarray(self.asset.control_points, dtype=np.int64)
        self.dm, self.cm, self.am = dense_maps(self.asset, stride)
        rows = json.loads(MATERIALS.read_text(encoding="utf-8"))
        self.table = shade.ShadeTable.from_materials(rows)

    def camera_pass(self, cam, ctrl=None):
        a = self.asset
        camq = quantize.quantize_camera(cam, rate=1.0)
        ctrl = self.ctrl if ctrl is None else np.asarray(ctrl, dtype=np.int64)
        frame = golden.render_stencil(
            ctrl, a.patch_neighbors, a.patch_row_template, a.patch_row_local,
            a.stencil_weights, camq, stencil_frac_bits=int(a.stencil_frac_bits),
            double_sided=np.asarray(a.patch_double_sided),
            flip=np.asarray(a.patch_flip), visibility="microquad",
            **render_kwargs(a, disp_map=self.dm))
        return frame, camq

    def shadow(self, camq, yaw, pitch, res, params, disp=True, ctrl=None):
        ctrl = self.ctrl if ctrl is None else np.asarray(ctrl, dtype=np.int64)
        frustum = SH.fit_light_camera(ctrl, key_dir(yaw, pitch), res)
        light = SH.render_light_depth(self.asset, ctrl, frustum,
                                      disp_map=(self.dm if disp else None),
                                      g_px=16)
        return frustum, light

    def images(self, frame, camq, light, yaw, pitch, params):
        vis, hit = SH.query(frame, camq, light, params)
        lights = shade.viewer_lights(camq.view, yaw, pitch)
        common = dict(unlit_eyes=False, outline=False)
        no = shade.shade(frame, self.cm, self.table, self.asset.patch_material,
                         lights, camq, **common)
        yes = shade.shade(frame, self.cm, self.table, self.asset.patch_material,
                          lights, camq, shadow=vis, **common)
        return dict(vis=vis, vis8=SH.to_u8(vis), hit=hit, no_shadow=no,
                    shadow=yes, lights=lights)


# --------------------------------------------------------------------------- #
# 掩码 / 边界距离
# --------------------------------------------------------------------------- #


def diff_mask(a, b, thr=8):
    d = np.abs(np.asarray(a, np.int16) - np.asarray(b, np.int16)).max(axis=2)
    return d > thr


def boundary(mask):
    from scipy.ndimage import binary_erosion
    return mask & ~binary_erosion(mask)


def mask_metrics(a, b):
    from scipy.ndimage import distance_transform_edt
    inter = int((a & b).sum())
    union = int((a | b).sum())
    out = {"iou": (inter / union) if union else 1.0, "pixels_a": int(a.sum()),
           "pixels_b": int(b.sum())}
    ea, eb = boundary(a), boundary(b)
    if ea.any() and eb.any():
        d = distance_transform_edt(~eb)[ea]
        out["boundary_mean_px"] = float(d.mean())
        out["boundary_p95_px"] = float(np.percentile(d, 95))
    else:
        out["boundary_mean_px"] = 0.0
        out["boundary_p95_px"] = 0.0
    return out


def ndl_q8(frame, yaw, pitch):
    """每像素 N·L（Q8，0..256），和查询里斜率偏移用的是同一套解码。"""
    d = golden.unpack_gbuffer(np.asarray(frame.gbuffer))
    n9 = np.asarray(d["normal"], dtype=np.int64)
    flip = n9[..., 2] < 0
    n9 = np.where(flip[..., None], -n9, n9)
    n = shade._normalize_normals(n9, np)
    w = np.rint(key_dir(yaw, pitch) * 4096.0).astype(np.int64)
    # n 是 Q1.14、w 是 Q12：点积 Q26 右移 10 位 -> Q16，再右移 8 -> Q8
    dot = (n[..., 0] * w[0] + n[..., 1] * w[1] + n[..., 2] * w[2]) >> 10
    return np.clip(dot >> 8, 0, 256)


def load_viewer(directory: Path, name: str):
    p = Path(directory) / f"{name}_0000.png"
    if not p.exists():
        return None
    return np.asarray(Image.open(p).convert("RGB"))


def panel(images, labels, path: Path, meta: str, width=2400):
    ims = [Image.fromarray(np.asarray(im, dtype=np.uint8)) for im in images]
    total = sum(im.width for im in ims)
    scale = min(1.0, width / float(total))
    ims = [im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
           for im in ims]
    h = ims[0].height
    pad = 22
    canvas = Image.new("RGB", (sum(im.width for im in ims), h + pad), (250, 250, 250))
    draw = ImageDraw.Draw(canvas)
    x = 0
    for im, lab in zip(ims, labels):
        canvas.paste(im, (x, pad))
        draw.text((x + 4, 5), lab, fill=(20, 20, 20))
        x += im.width
    draw.text((4, h + 6), meta, fill=(20, 20, 20))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, optimize=True, compress_level=9)
    return path


# --------------------------------------------------------------------------- #
# 子命令
# --------------------------------------------------------------------------- #


def cmd_single(sc: Scene, args) -> int:
    size = tuple(args.size)
    cam = make_camera(args.camera, size)
    frame, camq = sc.camera_pass(cam)
    params = SH.ShadowParams(const_bias_lsb=args.bias, pcf=args.pcf,
                             slope=not args.no_slope)
    frustum, light = sc.shadow(camq, args.lightyaw, args.lightpitch, args.res, params,
                               disp=not args.no_disp_light)
    im = sc.images(frame, camq, light, args.lightyaw, args.lightpitch, params)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = args.tag
    for name, im_ in (("shadow", im["shadow"]), ("noshadow", im["no_shadow"]),
                      ("vis", np.repeat(im["vis8"][..., None], 3, axis=2))):
        Image.fromarray(np.asarray(im_, np.uint8)).save(OUT / f"{tag}_{name}.png")
    viewer = load_viewer(args.viewer_dir, args.viewer_name or tag)
    labels = ["SRU shadow", "SRU no shadow"]
    images = [im["shadow"], im["no_shadow"]]
    if viewer is not None:
        labels.insert(0, "viewer (three.js key shadow 4096²)")
        images.insert(0, viewer)
    meta = (f"res {args.res}²  bias {args.bias} LSB  PCF {args.pcf}×{args.pcf}  "
            f"yaw {args.lightyaw:g}° pitch {args.lightpitch:g}°  light samples "
            f"{light.stats.get('samples', 0)}  shadowed "
            f"{float((np.asarray(im['vis']) < 128).mean()) * 100:.1f}% of frame")
    out = IMAGES / f"m4_2_{tag}.png"
    if not args.no_panel:
        panel(images, labels, out, meta)
    result = {"tag": tag, "camera": list(args.camera), "size": list(size),
              "res": args.res, "bias_lsb": args.bias, "pcf": args.pcf,
              "lightyaw": args.lightyaw, "lightpitch": args.lightpitch,
              "frustum": frustum.as_dict(),
              "light_stats": {k: light.stats.get(k) for k in
                              ("samples", "patches_visible", "g_px_x100",
                               "stitched", "shadow_covered")},
              "camera_samples": int(frame.stats.get("samples", 0)),
              "shadowed_frac": float((np.asarray(im["vis"]) < 128).mean()),
              "panel": str(out)}
    (OUT / f"{tag}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False),
                                     encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 0


SWEEP_YAW = (0, 45, 90, 135, 180, 225, 270, 315)
SWEEP_PITCH = (-30, 0, 30)


def cmd_sweep(sc: Scene, args) -> int:
    size = tuple(args.size)
    cam = make_camera(CAMS["upper"], size)
    frame, camq = sc.camera_pass(cam)
    params = SH.ShadowParams(const_bias_lsb=args.bias, pcf=args.pcf,
                             slope=not args.no_slope)
    from m4_2_diag import viewer_visibility
    rows, tiles = [], []
    for pitch in SWEEP_PITCH:
        for yaw in SWEEP_YAW:
            ndl = ndl_q8(frame, yaw, pitch)
            cov = np.asarray(frame.depth) != -1
            region = cov & (ndl > 26)
            frustum, light = sc.shadow(camq, yaw, pitch, args.res, params)
            im = sc.images(frame, camq, light, yaw, pitch, params)
            vis = np.asarray(im["vis"])
            gmask = vis < 128
            name = f"m42s_{'p' if pitch >= 0 else 'm'}{abs(pitch):02d}_y{yaw:03d}"
            vv = viewer_visibility(args.viewer_dir, name)
            row = {"yaw": yaw, "pitch": pitch,
                   "golden_mask_px": int((gmask & region).sum()),
                   "light_samples": int(light.stats.get("samples", 0))}
            if vv is not None:
                m = mask_metrics(gmask & region, (vv < 0.5) & region)
                row.update({"iou": m["iou"],
                            "boundary_mean_px": m["boundary_mean_px"],
                            "boundary_p95_px": m["boundary_p95_px"],
                            "area_ratio": m["pixels_a"] / max(m["pixels_b"], 1),
                            "viewer_mask_px": m["pixels_b"]})
                # 同时给出旧默认偏移 2 LSB + 3×3 最近邻的数字（对照）
                vis0 = np.asarray(SH.query(frame, camq, light,
                                           SH.ShadowParams(const_bias_lsb=2,
                                                           pcf=3,
                                                           bilinear=False))[0])
                m0 = mask_metrics((vis0 < 128) & region, (vv < 0.5) & region)
                row.update({"iou_bias2": m0["iou"],
                            "boundary_mean_px_bias2": m0["boundary_mean_px"],
                            "area_ratio_bias2": m0["pixels_a"]
                            / max(m0["pixels_b"], 1)})
            else:
                row["iou"] = None
            rows.append(row)
            vis_show = np.where(region, vis, 256)
            tiles.append(np.repeat(SH.to_u8(vis_show)[..., None], 3, axis=2))
            print(json.dumps(row, ensure_ascii=False), flush=True)
    (OUT / "sweep.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False),
                                    encoding="utf-8")
    tw, th = size
    sheet = Image.new("RGB", (tw * 8, th * 3), (250, 250, 250))
    for i, img in enumerate(tiles):
        sheet.paste(Image.fromarray(np.asarray(img, np.uint8)),
                    ((i % 8) * tw, (i // 8) * th))
    if not args.no_panel:
        sheet.resize((1920, 540), Image.LANCZOS).save(
            IMAGES / "m4_2_sweep.png", optimize=True, compress_level=9)
    frames = [Image.fromarray(np.asarray(im, np.uint8)).resize((320, 240),
                                                               Image.LANCZOS)
              for im in tiles]
    gif = OUT / "m4_2_sweep.gif"
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=260,
                   loop=0, optimize=True)
    print("wrote", OUT / "sweep.json", gif)
    return 0


def cmd_leak(sc: Scene, args) -> int:
    """三档分辨率 × 三档偏移：和离线光线投射真值比漏光与错误自阴影。

    真值存的是**最近命中距离**（米）。分类（见结果文档第 6 节）：
    - 没有命中或 `t < 2 mm`：没有别的几何遮挡（2 mm 以内是面片拟合/位移差的自交），
      这一组必须**受光**，我们判成阴影就是错误自阴影；
    - `t >= 20 mm`：确定被别的几何挡住，必须落在阴影里，否则计漏光；
    - `2 mm <= t < 20 mm`：薄片/发丝/位移敏感区，单独报数，不计入漏光率。
    """
    size = (400, 300)
    cam = make_camera(CAMS["upper"], size)
    frame, camq = sc.camera_pass(cam)
    dist = np.load(OUT / "truthdist_upper.npy").astype(np.float64)
    cov = np.asarray(frame.depth) != -1
    ndl = ndl_q8(frame, args.lightyaw, args.lightpitch)
    usable = cov & (ndl > 26)                     # N·L > 0.1：真正受 key 光照
    hit = np.isfinite(dist)
    definite = usable & hit & (dist >= 0.020)
    ambiguous = usable & hit & (dist >= 0.002) & (dist < 0.020)
    free = usable & (~hit | (dist < 0.002))
    rows = []
    print(f"usable {int(usable.sum())}  definite {int(definite.sum())}  "
          f"ambiguous {int(ambiguous.sum())}  free {int(free.sum())}", flush=True)
    for res in (512, 1024, 2048):
        for bias in (0, 2, 4):
            params = SH.ShadowParams(const_bias_lsb=bias, pcf=1, slope=True)
            frustum, light = sc.shadow(camq, args.lightyaw, args.lightpitch, res,
                                       params)
            vis, _hit = SH.query(frame, camq, light, params)
            ours = np.asarray(vis) < 128
            leak = (~ours) & definite
            false_sh = ours & free
            rows.append({
                "res": res, "bias_lsb": bias,
                "usable_px": int(usable.sum()),
                "definite_occluded_px": int(definite.sum()),
                "leak_px": int(leak.sum()),
                "leak_frac": float(leak.sum() / max(int(definite.sum()), 1)),
                "free_px": int(free.sum()),
                "false_shadow_px": int(false_sh.sum()),
                "false_shadow_frac": float(false_sh.sum() / max(int(free.sum()), 1)),
                "ambiguous_px": int(ambiguous.sum()),
                "ambiguous_shadowed_frac": float((ours & ambiguous).sum()
                                                 / max(int(ambiguous.sum()), 1)),
            })
            print(json.dumps(rows[-1]), flush=True)
    (OUT / "leak.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


def cmd_motion(sc: Scene, args) -> int:
    import m3_3_render_clip as RC
    from sru import clips, control_update as C, motion as M, spring as SP

    size = tuple(args.size)
    motion, fps, meta = clips.clip_argument("body_twist")
    if meta.get("body") is not None:
        meta["body"] = np.asarray(meta["body"], dtype=np.float64)
    data = C.ControlUpdateData.from_asset(sc.asset)
    pose = M.PoseRig.from_asset(sc.asset)
    rig = SP.SpringRig(pose, sc.asset.spring_data, sc.asset.bone_nodes)
    base = make_camera(CAMS["upper"], size)
    frames = [0, 6, 12, 18, 24, 30]
    params = SH.ShadowParams(const_bias_lsb=args.bias, pcf=args.pcf)
    out, prev = [], None
    for fr, ctrl, _s, _c, cam in RC.control_frames(
            sc.asset, data, pose, rig, motion, fps, meta=meta, size=size,
            base_cam=base, picks=frames):
        frame, camq = sc.camera_pass(cam, ctrl=ctrl)
        frustum, light = sc.shadow(camq, args.lightyaw, args.lightpitch, args.res,
                                   params, ctrl=ctrl)
        im = sc.images(frame, camq, light, args.lightyaw, args.lightpitch, params)
        vis = np.asarray(im["vis"])
        row = {"frame": int(fr), "shadowed_frac": float((vis < 128).mean()),
               "frustum_texel_q12": int(frustum.texel_q12),
               "frustum_u0": int(frustum.u0_q12), "frustum_v0": int(frustum.v0_q12),
               "light_samples": int(light.stats.get("samples", 0))}
        if prev is not None:
            row["mask_flip_px"] = int(((prev < 128) != (vis < 128)).sum())
            row["mask_flip_frac"] = float(((prev < 128) != (vis < 128)).mean())
        prev = vis
        out.append(row)
        Image.fromarray(np.asarray(im["shadow"], np.uint8)).save(
            OUT / f"motion_{fr:04d}.png")
        print(json.dumps(row), flush=True)
    (OUT / "motion.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="M4.2 阴影")
    ap.add_argument("mode", choices=("single", "sweep", "leak", "motion"))
    ap.add_argument("--asset", type=Path, default=ASSET)
    ap.add_argument("--tag", default="upper")
    ap.add_argument("--camera", type=float, nargs=7, default=None)
    ap.add_argument("--size", type=int, nargs=2, default=(800, 600))
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--bias", type=int, default=SH.DEFAULT_CONST_BIAS_LSB)
    ap.add_argument("--pcf", type=int, default=SH.DEFAULT_PCF)
    ap.add_argument("--no-slope", action="store_true")
    ap.add_argument("--no-disp-light", action="store_true",
                    help="光源通道不读位移贴图（对照用）")
    ap.add_argument("--lightyaw", type=float, default=0.0)
    ap.add_argument("--lightpitch", type=float, default=0.0)
    ap.add_argument("--viewer-dir", type=Path, default=OUT / "cap")
    ap.add_argument("--viewer-name", default=None)
    ap.add_argument("--no-panel", action="store_true")
    args = ap.parse_args(argv)
    if args.camera is None:
        args.camera = list(CAMS[args.tag if args.tag in CAMS else "upper"])
    sc = Scene(args.asset)
    OUT.mkdir(parents=True, exist_ok=True)
    return {"single": cmd_single, "sweep": cmd_sweep, "leak": cmd_leak,
            "motion": cmd_motion}[args.mode](sc, args)


if __name__ == "__main__":
    raise SystemExit(main())
