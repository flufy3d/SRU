#!/usr/bin/env python
"""M4.4 半透明：数值验证、图、闪烁与影子统计。

  .venv/Scripts/python.exe scripts/m4_4_alpha.py

产物：
  tmp/m44/alpha_demo.sru      合成测试资产（不入库）
  tmp/m44/m4_4.json           全部统计
  tmp/m44/m4_4_flicker.gif    相机绕行 8 帧（alpha 图案）
  docs/images/m4_4_demo.png   金模型随机覆盖 | 忽略 alpha | 只留主光的影子
  docs/images/m4_4_noise.png  均匀 alpha=0.5 的 1×/2×2/4×4 放大对比
  docs/images/m4_4_shadow.png 带 alpha 的影子 vs 忽略 alpha（灰板）
  docs/images/m4_4_flicker.png 8 帧翻转统计图

测试资产来自 `sru.asset.alpha_demo`（程序生成，6×2 面片 + 后方灰板）。
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from sru import lighting, shade  # noqa: E402
from sru.asset.alpha_demo import build_demo_asset  # noqa: E402
from sru.asset.format import read_sru, write_sru  # noqa: E402
from sru.asset.render import dense_maps, bake_bytes  # noqa: E402
from sru.raster import Camera, look_at  # noqa: E402

OUT = REPO / "tmp" / "m44"
IMAGES = REPO / "docs" / "images"
FORMAL = REPO / "tmp" / "mingyue_5000.sru"
SHADE = REPO / "tmp" / "m41_shade.sru"
FORMAL_MD5 = "f399d243c28851d43e8111feb4805bf7"


def panel(images, labels, path: Path, meta: str, width=2400):
    ims = [Image.fromarray(np.asarray(im, np.uint8)) for im in images]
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


def save_sru(asset, cmap, amap, path: Path):
    """把合成资产写成 .sru（BAKE 里颜色/alpha 与位移分表，0.5.0 布局）。"""
    P = asset.num_patches
    L = int(cmap.shape[1])
    lv = int(round(np.log2(L)))
    asset.bake_level_log2 = np.full(P, lv, dtype=np.uint8)
    asset.bake_disp_level_log2 = np.zeros(P, dtype=np.uint8)
    asset.bake_disp_step_q16 = np.full(P, 1, dtype=np.int32)
    asset.bake_disp = [np.full((1, 1), 128, np.uint8) for _ in range(P)]
    asset.bake_color = [np.asarray(cmap[p], np.uint16) for p in range(P)]
    asset.bake_alpha = [np.asarray(amap[p], np.uint8) for p in range(P)]
    flags = np.zeros(P, dtype=np.uint8)
    flags |= 1                                   # 位移常数
    for p in range(P):
        if bool((np.asarray(amap[p]) == 255).all()):
            flags[p] |= 4                        # alpha 常数
        if bool((np.asarray(cmap[p]) == cmap[0, 0, 0]).all()):
            flags[p] |= 2
    asset.bake_flags = flags
    path.parent.mkdir(parents=True, exist_ok=True)
    write_sru(path, asset)


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    stats: dict = {}
    asset, cmap, amap = build_demo_asset()
    table = shade.table_from_asset(asset)
    ctrl = np.asarray(asset.control_points, dtype=np.int64)
    cam = Camera(width=700, height=480, fov_y_deg=36.0,
                 view=look_at((0.35, 0.25, 1.60), (0.0, -0.05, -0.20)))
    kw = dict(disp_map=None, color_map=cmap, alpha_map=amap, table=table)

    # ---- 资产侧：写出 / 读回 / 逐位对照 ----
    sru = OUT / "alpha_demo.sru"
    save_sru(asset, cmap, amap, sru)
    back = read_sru(sru)
    dm, cm2, am2 = dense_maps(back)
    stats["asset"] = {
        "path": str(sru), "bytes": int(sru.stat().st_size),
        "patches": int(back.num_patches),
        "chunks_match_colors": bool(np.array_equal(np.asarray(cmap), cm2)),
        "chunks_match_alpha": bool(np.array_equal(np.asarray(amap), am2)),
        "bake_bytes": bake_bytes(back),
        "alpha_modes": [int(sum(1 for m in back.materials
                                if (m.get("runtime") or {}).get("alpha_mode") == i))
                        for i in range(3)],
    }
    alpha_bits = int(sum(int((np.asarray(a) < 255).sum()) for a in back.bake_alpha)) * 8
    stats["asset"]["alpha_non255_bits"] = alpha_bits
    stats["asset"]["alpha_non255_texels"] = int(alpha_bits // 8)

    # ---- 画面：随机覆盖 / 忽略 alpha / 只看主光的影子 ----
    t0 = time.time()
    on = lighting.render_lit(asset, ctrl, cam, shadow="dsm", res=512, subsample=2,
                             layers=3, g_px=4, light_pitch=30.0, **kw)
    off = lighting.render_lit(asset, ctrl, cam, shadow="dsm", res=512, subsample=2,
                              layers=3, g_px=4, light_pitch=30.0, alpha=False, **kw)
    scam = Camera(width=700, height=480, fov_y_deg=36.0,
                  view=look_at((0.0, -0.45, 1.30), (0.0, -0.35, -0.20)))
    key = lighting.render_lit(asset, ctrl, scam, shadow="dsm", res=512, subsample=2,
                              layers=3, g_px=4, light_pitch=30.0,
                              key_only=True, **kw)
    key_off = lighting.render_lit(asset, ctrl, scam, shadow="dsm", res=512,
                                  subsample=2, layers=3, g_px=4,
                                  light_pitch=30.0, key_only=True, alpha=False,
                                  **kw)
    stats["demo_seconds"] = round(time.time() - t0, 2)
    panel([on.rgb, off.rgb, key.rgb],
          ["SRU stochastic alpha (8x8 Bayer)", "SRU ignore alpha (M4.1 path)",
           "SRU stochastic + shadows, key only"],
          IMAGES / "m4_4_demo.png",
          "synthetic 6x2 plane: MASK (left 3 cols) / BLEND (right 3) + gray receiver; "
          "1024-style DSM res 512, N=8", width=2100)
    pid = np.asarray(key.frame.patch_id)
    vis_on = np.asarray(key.vis)
    vis_off = np.asarray(key_off.vis)
    recv = pid >= 12
    stats["shadow"] = {
        "receiver_px": int(recv.sum()),
        "shadow_px_stochastic": int(((vis_on < 200) & recv).sum()),
        "shadow_px_ignore_alpha": int(((vis_off < 200) & recv).sum()),
        "mean_vis_stochastic": float(vis_on[recv].mean() / 256.0),
        "mean_vis_ignore_alpha": float(vis_off[recv].mean() / 256.0),
        "min_vis_stochastic": int(vis_on[recv].min()),
    }

    # ---- 噪点：均匀 alpha=0.5，与理想 50% 混合比 ----
    flat_asset, fcm, fam = build_demo_asset(with_receiver=False)
    fcam = Camera(width=800, height=400, fov_y_deg=40.0,
                  view=look_at((0.0, 0.0, 1.05), (0.0, 0.0, 0.0)))
    foff = lighting.render_lit(flat_asset, np.asarray(flat_asset.control_points),
                               fcam, shadow=None, disp_map=None, color_map=fcm,
                               alpha_map=fam, alpha=False,
                               table=shade.table_from_asset(flat_asset))
    fon = lighting.render_lit(flat_asset, np.asarray(flat_asset.control_points),
                              fcam, shadow=None, disp_map=None, color_map=fcm,
                              alpha_map=fam, table=shade.table_from_asset(flat_asset))
    fpid = np.asarray(foff.frame.patch_id)
    region = (fpid == 3) & (np.asarray(foff.frame.depth) != -1)
    # 去掉轮廓 3 像素
    from scipy.ndimage import binary_erosion
    region = binary_erosion(region, np.ones((7, 7), bool))
    obj = foff.rgb.astype(np.float64)[region]
    ideal = 0.5 * obj + 0.5 * 235.0
    got = fon.rgb.astype(np.float64)[region]
    stats["noise"] = {
        "region_px": int(region.sum()),
        "mae_1x": float(np.abs(got - ideal).mean()),
        "coverage": float((np.asarray(fon.frame.depth)[region] != -1).mean()),
    }
    # k×k 块平均：只统计完全落在区域内的块，和理想 50% 混合的块均值比
    def block_mae(rgb_on, rgb_off, mask, k):
        h, w = mask.shape
        hh, ww = (h // k) * k, (w // k) * k
        m = mask[:hh, :ww].reshape(hh // k, k, ww // k, k)
        cnt = m.sum(axis=(1, 3))
        all_in = cnt == k * k
        if not bool(all_in.any()):
            return 0.0
        on = rgb_on[:hh, :ww].reshape(hh // k, k, ww // k, k, 3).sum(axis=(1, 3))
        off = rgb_off[:hh, :ww].reshape(hh // k, k, ww // k, k, 3).sum(axis=(1, 3))
        on = on[all_in] / float(k * k)
        off = off[all_in] / float(k * k)
        ide = 0.5 * off + 0.5 * 235.0
        return float(np.abs(on - ide).mean())

    stats["noise"]["mae_2x2"] = block_mae(fon.rgb.astype(np.float64),
                                          foff.rgb.astype(np.float64), region, 2)
    stats["noise"]["mae_4x4"] = block_mae(fon.rgb.astype(np.float64),
                                          foff.rgb.astype(np.float64), region, 4)

    # 放大三段：1×、2×2 块平均、4×4 块平均（只展示均匀 BLEND 片）
    h, w = fpid.shape
    ys, xs = np.nonzero(region)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = fon.rgb[y0:y1, x0:x1]

    def block_img(arr, k):
        hh, ww = (arr.shape[0] // k) * k, (arr.shape[1] // k) * k
        b = arr[:hh, :ww].reshape(hh // k, k, ww // k, k, 3).mean(axis=(1, 3))
        im = Image.fromarray(np.clip(np.rint(b), 0, 255).astype(np.uint8))
        return np.asarray(im.resize((crop.shape[1] * 2, crop.shape[0] * 2),
                                    Image.NEAREST))

    panels = [np.asarray(Image.fromarray(crop).resize(
                  (crop.shape[1] * 2, crop.shape[0] * 2), Image.NEAREST)),
              block_img(crop, 2), block_img(crop, 4)]
    panel(panels, ["stochastic alpha=0.5 (1x)", "2x2 block average", "4x4 block average"],
          IMAGES / "m4_4_noise.png",
          "uniform BLEND patch, identical lighting; ideal is a 50% mix "
          f"(MAE 1x {stats['noise']['mae_1x']:.2f}, 2x2 {stats['noise']['mae_2x2']:.2f}, "
          f"4x4 {stats['noise']['mae_4x4']:.2f} /255)", width=1800)

    # ---- 闪烁：相机绕行 8 帧 ----
    def run_flicker(space: str):
        flips_local = {"blend_uniform": [], "blend_lace": [], "mask_lace": [],
                       "blend_grad": [], "mask_disc": [],
                       "opaque": [], "opaque_geom": [], "blend_uniform_geom": [],
                       "blend_lace_geom": [], "mask_lace_geom": [],
                       "blend_grad_geom": [], "mask_disc_geom": []}
        prev = None
        prev_off = None
        prev_masks = {}
        prev_cov_off = None
        gif_frames = []
        for i in range(8):
            a = np.radians(-14.0 + i * 4.0)
            eye = (0.9 * np.sin(a) + 0.25, 0.15, 1.75 * np.cos(a))
            c = Camera(width=480, height=320, fov_y_deg=36.0,
                       view=look_at(eye, (0.0, -0.05, -0.15)))
            f_on = lighting.render_lit(asset, ctrl, c, shadow=None, disp_map=None,
                                       color_map=cmap, alpha_map=amap, table=table,
                                       alpha_dither=space)
            f_off = lighting.render_lit(asset, ctrl, c, shadow=None, disp_map=None,
                                        color_map=cmap, alpha_map=amap, table=table,
                                        alpha=False)
            gif_frames.append(Image.fromarray(f_on.rgb).resize((240, 160),
                                                               Image.LANCZOS))
            p_off = np.asarray(f_off.frame.patch_id)
            cov_off = np.asarray(f_off.frame.depth) != -1
            masks = {
                "blend_uniform": (p_off == 3) & cov_off,
                "blend_lace": (p_off == 5) & cov_off,
                "mask_lace": (p_off == 1) & cov_off,
                "blend_grad": (p_off == 4) & cov_off,
                "mask_disc": (p_off == 0) & cov_off,
                "opaque": (p_off == 2) & cov_off,
            }
            if prev is not None:
                for name, m in masks.items():
                    both = m & prev_masks[name]
                    if int(both.sum()) == 0:
                        continue
                    a_rgb = f_on.rgb[both].astype(np.int16)
                    b_rgb = prev[both].astype(np.int16)
                    thr = 12
                    flips_local[name].append(
                        float((np.abs(a_rgb - b_rgb).max(axis=1) > thr).mean()))
                    if name != "opaque" and prev_off is not None:
                        g0 = f_off.rgb[both].astype(np.int16)
                        g1 = prev_off[both].astype(np.int16)
                        flips_local[name + "_geom"].append(
                            float((np.abs(g0 - g1).max(axis=1) > thr).mean()))
                both_geom = cov_off & prev_cov_off
                if int(both_geom.sum()):
                    a_rgb = f_off.rgb[both_geom].astype(np.int16)
                    b_rgb = prev_off[both_geom].astype(np.int16)
                    flips_local["opaque_geom"].append(
                        float((np.abs(a_rgb - b_rgb).max(axis=1) > 12).mean()))
            prev = f_on.rgb
            prev_off = f_off.rgb
            prev_masks = masks
            prev_cov_off = cov_off
        return ({k: (float(np.mean(v)) if v else 0.0) for k, v in flips_local.items()},
                {k: [round(x, 4) for x in v] for k, v in flips_local.items()},
                gif_frames)

    stats["flicker_screen"], stats["flicker_frames_screen"], gif_frames = \
        run_flicker("screen")
    stats["flicker_uv"], stats["flicker_frames_uv"], _ = run_flicker("uv")
    stats["flicker"] = stats["flicker_screen"]
    stats["flicker_frames"] = stats["flicker_frames_screen"]
    stats["static_flip"] = 0.0
    # 静止相机两帧逐位相同
    s1 = lighting.render_lit(asset, ctrl, cam, shadow=None, disp_map=None,
                             color_map=cmap, alpha_map=amap, table=table)
    s2 = lighting.render_lit(asset, ctrl, cam, shadow=None, disp_map=None,
                             color_map=cmap, alpha_map=amap, table=table)
    stats["static_flip"] = float((np.abs(s1.rgb.astype(np.int16)
                                         - s2.rgb.astype(np.int16)).max(axis=2) > 12).mean())
    gif = OUT / "m4_4_flicker.gif"
    gif_frames[0].save(gif, save_all=True, append_images=gif_frames[1:],
                       duration=160, loop=0, optimize=True)
    # 闪烁柱状图
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = ["blend_uniform", "blend_lace", "mask_lace", "opaque"]
    vals = [stats["flicker"][n] * 100.0 for n in names]
    fig, ax = plt.subplots(figsize=(6.4, 3.0), dpi=150)
    ax.bar(names, vals, color=["#c060a0", "#a050c0", "#40a0c0", "#808080"])
    ax.set_ylabel("changed pixels between frames (%)")
    ax.set_title("camera orbit 8 frames (threshold >12/255)")
    ax.grid(True, axis="y", alpha=0.3)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.2, f"{v:.2f}%", ha="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(IMAGES / "m4_4_flicker.png", dpi=150)
    plt.close(fig)

    # ---- 影子对比图（灰板上的 key only） ----
    panel([key.rgb, key_off.rgb], ["stochastic alpha + DSM shadow",
                                   "ignore alpha + DSM shadow"],
          IMAGES / "m4_4_shadow.png",
          "gray receiver behind the alpha plane; the cutouts let light through, "
          "BLEND parts cast partial shadows", width=1800)

    # ---- 溟月：正式资产开 M4.4 后画面逐位不变 ----
    if SHADE.exists():
        a = read_sru(SHADE)
        dm, cm, am = dense_maps(a)
        cam2 = Camera(width=400, height=300, fov_y_deg=25.0,
                      view=look_at((0.0, 1.5, 0.55), (0.0, 1.5, 0.0)))
        t = shade.table_from_asset(a)
        r_on = lighting.render_lit(a, np.asarray(a.control_points), cam2,
                                   shadow=None, disp_map=dm, color_map=cm,
                                   alpha_map=am, table=t)
        r_off = lighting.render_lit(a, np.asarray(a.control_points), cam2,
                                    shadow=None, disp_map=dm, color_map=cm,
                                    alpha_map=am, table=t, alpha=False)
        stats["mingyue"] = {
            "asset": str(SHADE),
            "alpha_patches": r_on.stats.get("alpha_patches"),
            "bit_identical": bool(np.array_equal(r_on.rgb, r_off.rgb)),
            "alpha_map_all_255": bool((np.asarray(am) == 255).all()),
        }
    stats["formal"] = {
        "path": str(FORMAL), "md5": md5(FORMAL) if FORMAL.exists() else None,
        "expected_md5": FORMAL_MD5,
    }
    (OUT / "m4_4.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False),
                                   encoding="utf-8")
    print(json.dumps(stats, indent=1, ensure_ascii=False)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
