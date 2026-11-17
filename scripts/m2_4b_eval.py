#!/usr/bin/env python
"""M2.4b 验收度量：三个镜头的 IoU、类别图一致率、深度差、分部件曲面距离、并排图。

  python scripts/m2_4b_eval.py --budgets 5000 4000 3000
  python scripts/m2_4b_eval.py --budgets 5000 --images-only

参考 = 原三角网格（VRM 静止姿态）在同一相机下的 z-buffer 光栅化（离线对照用，
不是产品通路）。类别图 = 每个像素看到哪一类部件；参考的类别来自部件分类，
金模型的类别来自面片材质（与 compile.py 的 CATEGORY_COLOR 同一张表）。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sru import golden, quantize  # noqa: E402
from sru.asset.cage import load_units  # noqa: E402
from sru.asset.compile import CATEGORY_COLOR, load_fitted_units  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset import trim as trimmod  # noqa: E402
from sru.asset.parts import build_unit_set, load_model  # noqa: E402
from sru.raster import Camera, look_at  # noqa: E402

DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"
PRESETS = {
    "full": ((0.0, 0.90, 3.40), (0.0, 0.90, 0.0), 30.0),
    # 胸像取景：整个头部 + 头饰，下到腰部（y 0.93..1.87）。
    "upper": ((0.0, 1.40, 1.75), (0.0, 1.40, 0.0), 30.0),
    "face": ((0.0, 1.50, 0.55), (0.0, 1.50, 0.0), 25.0),
}
# 上半身镜头的主验收组；类别图按这些组统计
CAT_GROUPS = ["脸皮", "眼睛-眼白", "眼睛-虹膜", "眼睛-高光", "眉毛", "睫毛",
              "口内-内壁", "口内-牙", "口内-舌", "口内-唇",
              "头发-主发块", "头发-摇摆束", "衣服-上身", "衣服-下身", "衣服-裙摆",
              "身体皮肤", "头部-后脑皮肤", "配饰-鲸尾", "配饰-丝带", "配饰"]


def make_camera(preset, w=800, h=600):
    eye, target, fov = PRESETS[preset]
    return Camera(width=w, height=h, fov_y_deg=fov, view=look_at(eye, target))


def category_table():
    cats = list(CAT_GROUPS) + ["其它"]
    colors = np.array([CATEGORY_COLOR.get(c, (128, 128, 128)) for c in cats], dtype=np.uint8)
    return cats, colors


def project(cam, verts):
    h, w = int(cam.height), int(cam.width)
    vh = np.concatenate([verts, np.ones((verts.shape[0], 1))], axis=1)
    vv = (vh @ np.asarray(cam.view, dtype=np.float64).T)[:, :3]
    depth = -vv[:, 2]
    focal = float(cam.focal)
    safe = np.where(depth > cam.near, depth, 1.0)
    x = w / 2.0 + focal * vv[:, 0] / safe
    y = h / 2.0 - focal * vv[:, 1] / safe
    return x, y, depth


def rasterize_ref(units, cam, cats):
    """原三角网格 -> (mask, cat_id, depth_m)。面填充 + z-buffer。"""
    h, w = int(cam.height), int(cam.width)
    invd = np.zeros((h, w), dtype=np.float64)
    cat = np.full((h, w), -1, dtype=np.int32)
    cat_id = {c: i for i, c in enumerate(cats)}
    for u in units:
        verts = np.asarray(u.positions, dtype=np.float64)
        tris = np.asarray(u.triangles, dtype=np.int64)
        if tris.size == 0:
            continue
        cid = cat_id.get(u.category, len(cats) - 1)
        x, y, depth = project(cam, verts)
        ok = depth[tris].min(axis=1) > cam.near
        sel = np.nonzero(ok)[0]
        if sel.size == 0:
            continue
        X0, X1 = x[tris[sel]], x[tris[sel]]
        Y0 = y[tris[sel]]
        xmin = np.clip(np.floor(np.minimum.reduce([x[tris[sel, 0]], x[tris[sel, 1]], x[tris[sel, 2]]])), 0, w - 1).astype(np.int64)
        xmax = np.clip(np.ceil(np.maximum.reduce([x[tris[sel, 0]], x[tris[sel, 1]], x[tris[sel, 2]]])), 0, w - 1).astype(np.int64)
        ymin = np.clip(np.floor(np.minimum.reduce([y[tris[sel, 0]], y[tris[sel, 1]], y[tris[sel, 2]]])), 0, h - 1).astype(np.int64)
        ymax = np.clip(np.ceil(np.maximum.reduce([y[tris[sel, 0]], y[tris[sel, 1]], y[tris[sel, 2]]])), 0, h - 1).astype(np.int64)
        for k, ti in enumerate(sel):
            xs, xe = int(xmin[k]), int(xmax[k])
            ys, ye = int(ymin[k]), int(ymax[k])
            if xe <= xs or ye <= ys:
                continue
            p0 = np.array([x[tris[ti, 0]], y[tris[ti, 0]]])
            p1 = np.array([x[tris[ti, 1]], y[tris[ti, 1]]])
            p2 = np.array([x[tris[ti, 2]], y[tris[ti, 2]]])
            X, Y = np.meshgrid(np.arange(xs, xe + 1) + 0.5, np.arange(ys, ye + 1) + 0.5)
            d = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
            if abs(d) < 1e-12:
                continue
            uu = ((p1[1] - p2[1]) * (X - p2[0]) + (p2[0] - p1[0]) * (Y - p2[1])) / d
            vv = ((p2[1] - p0[1]) * (X - p2[0]) + (p0[0] - p2[0]) * (Y - p2[1])) / d
            ww = 1.0 - uu - vv
            inside = (uu >= -1e-9) & (vv >= -1e-9) & (ww >= -1e-9)
            if not inside.any():
                continue
            inv = (uu / depth[tris[ti, 0]] + vv / depth[tris[ti, 1]]
                   + ww / depth[tris[ti, 2]])
            sub = invd[ys:ye + 1, xs:xe + 1]
            take = inside & (inv > sub)
            if not take.any():
                continue
            sub[take] = inv[take]
            cat[ys:ye + 1, xs:xe + 1][take] = cid
    mask = invd > 0
    depth = np.zeros_like(invd)
    depth[mask] = 1.0 / invd[mask]
    return mask, cat, depth


def recolor(frame, asset):
    if not asset.materials or frame.patch_id.size == 0:
        return np.zeros((int(frame.depth.shape[0]), int(frame.depth.shape[1]), 3), np.uint8)
    base = np.zeros((len(asset.materials), 3), dtype=np.int64)
    for i, m in enumerate(asset.materials):
        base[i] = m.get("color", [180, 180, 180])
    pid = np.asarray(frame.patch_id, dtype=np.int64)
    covered = pid >= 0
    lum = np.asarray(frame.color, dtype=np.int64)
    out = np.zeros_like(lum)
    pmat = np.asarray(asset.patch_material, dtype=np.int64)
    cols = base[pmat[pid[covered]]]
    out[covered] = (lum[covered] * cols) // 255
    return np.clip(out, 0, 255).astype(np.uint8)


def render_golden(asset, cam, rate=1.0):
    """纯几何渲染（不带烘焙位移）。资产带共享边块时这条通路不受影响：
    没有 disp_map 就没有位移，边界规则不参与（见 `sru.asset.render.render_kwargs`）。"""
    cam_q = quantize.quantize_camera(cam, rate=rate)
    return golden.render_stencil(
        np.asarray(asset.control_points, dtype=np.int64),
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights, cam_q, stencil_frac_bits=int(asset.stencil_frac_bits),
        double_sided=np.asarray(asset.patch_double_sided),
        flip=np.asarray(asset.patch_flip), visibility="microquad",
    )


def golden_cat(frame, asset, cats):
    """金模型每个像素的类别编号（来自面片材质 -> 材质类别名）。"""
    pid = np.asarray(frame.patch_id, dtype=np.int64)
    cat_of_mat = {}
    for i, m in enumerate(asset.materials):
        cat_of_mat[i] = m.get("category", "其它")
    cat_id = {c: i for i, c in enumerate(cats)}
    out = np.full(pid.shape, -1, dtype=np.int32)
    cov = pid >= 0
    pmat = np.asarray(asset.patch_material, dtype=np.int64)
    names = np.array([cat_id.get(cat_of_mat.get(int(i), "其它"), len(cats) - 1)
                      for i in range(len(asset.materials))], dtype=np.int32)
    out[cov] = names[pmat[pid[cov]]]
    return out


def clip_cat(pid, asset, cats):
    """裁剪参考光栅的每像素类别（与 golden_cat 同一张材质表）。"""
    pid = np.asarray(pid, dtype=np.int64)
    cat_of_mat = {i: m.get("category", "其它") for i, m in enumerate(asset.materials)}
    cat_id = {c: i for i, c in enumerate(cats)}
    out = np.full(pid.shape, -1, dtype=np.int32)
    cov = pid >= 0
    pmat = np.asarray(asset.patch_material, dtype=np.int64)
    names = np.array([cat_id.get(cat_of_mat.get(int(i), "其它"), len(cats) - 1)
                      for i in range(len(asset.materials))], dtype=np.int32)
    out[cov] = names[pmat[pid[cov]]]
    return out



HAIR_CATS = ("头发-主发块", "头发-摇摆束")


def hair_merged_agreement(gcat, ref_cat, both, cats):
    """并列指标：两类头发算同一类后的类别一致率（原指标保留，不用它替换）。

    主发块与摇摆束的归属本来就互相渗透（同一个发丝壳既有主发块也有摇摆束），
    两边画的是同一个形状，只是归类不同。这个指标量的是「头发整体形状对不对」。
    """
    if int(both.sum()) == 0:
        return 0.0
    idx = {c: i for i, c in enumerate(cats)}
    lohi = [idx[c] for c in HAIR_CATS if c in idx]
    if len(lohi) < 2:
        return float((gcat[both] == ref_cat[both]).mean())
    lo, hi = min(lohi), max(lohi)
    g = gcat[both].astype(np.int32)
    r = ref_cat[both].astype(np.int32)
    g[(g == lo) | (g == hi)] = -2
    r[(r == lo) | (r == hi)] = -2
    return float((g == r).mean())


def shot_metrics(gold_mask, gcat, gold_depth, ref_mask, ref_cat, ref_depth, cats):
    inter = int((gold_mask & ref_mask).sum())
    union = int((gold_mask | ref_mask).sum())
    iou = inter / max(union, 1)
    both = gold_mask & ref_mask
    agree = int((gcat[both] == ref_cat[both]).sum())
    cat_agree = agree / max(int(both.sum()), 1)
    same = both & (gcat == ref_cat) & (np.abs(ref_depth) > 0)
    dd = np.abs(gold_depth[same] - ref_depth[same]) * 1000.0
    ncat = len(cats)
    ref_px = np.bincount(ref_cat[ref_mask].astype(np.int64), minlength=ncat)
    gold_px = np.bincount(gcat[gold_mask].astype(np.int64), minlength=ncat)
    inter_px = np.bincount(ref_cat[both & (gcat == ref_cat)].astype(np.int64),
                           minlength=ncat)
    split = {}
    for i, c in enumerate(cats):
        r, g, k = int(ref_px[i]), int(gold_px[i]), int(inter_px[i])
        if r + g < 50:
            continue
        split[c] = {"ref_px": r, "gold_px": g, "inter_px": k,
                    "iou": k / max(r + g - k, 1),
                    "recall": k / max(r, 1), "precision": k / max(g, 1),
                    "lost_px": r - k}
    pair = ref_cat[ref_mask].astype(np.int64) * (ncat + 1) + (gcat[ref_mask] + 1)
    cnt = np.bincount(pair, minlength=ncat * (ncat + 1))
    pairs = []
    for i in range(ncat):
        for j in range(-1, ncat):
            if i == j:
                continue
            v = int(cnt[i * (ncat + 1) + (j + 1)])
            if v >= 50:
                pairs.append({"ref": cats[i],
                              "gold": "未覆盖" if j < 0 else cats[j],
                              "pixels": v})
    pairs.sort(key=lambda d: -d["pixels"])
    return {"iou": float(iou), "category_agreement": float(cat_agree),
            "category_agreement_merged_hair": hair_merged_agreement(
                gcat, ref_cat, both, cats),
            "both_pixels": int(both.sum()), "reference_pixels": int(ref_mask.sum()),
            "golden_pixels": int(gold_mask.sum()),
            "depth_median_mm": float(np.median(dd)) if dd.size else 0.0,
            "depth_p95_mm": float(np.percentile(dd, 95)) if dd.size else 0.0,
            "category_split": split, "confusion_top5": pairs[:5]}


def colorize_cat(cat, cats, colors=None):
    cats_list, cols = category_table()
    h, w = cat.shape
    img = np.zeros((h, w, 3), np.uint8)
    for i in range(len(cats_list)):
        m = cat == i
        if m.any():
            img[m] = cols[i]
    return img


def part_error(budget, fit_root):
    p = fit_root / str(budget) / "_summary.json"
    if not p.exists():
        return {}
    d = json.loads(p.read_text(encoding="utf-8"))
    by = {}
    for r in d["units"]:
        g = r.get("group", "other")
        a = by.setdefault(g, {"points": 0, "units": 0, "med": [], "p95": [], "max": []})
        a["points"] += int(r["control_points"])
        a["units"] += 1
        a["med"].append(float(r["forward_median_mm"]))
        a["p95"].append(float(r["forward_p95_mm"]))
        a["max"].append(float(r["forward_max_mm"]))
    out = {}
    for g, a in by.items():
        out[g] = {"units": a["units"], "control_points": a["points"],
                  "median_mm": float(np.median(a["med"])),
                  "p95_of_units_mm": float(np.percentile(a["med"], 95)),
                  "worst_unit_median_mm": float(np.max(a["med"])),
                  "max_mm": float(np.max(a["max"]))}
    return out


def evaluate_budget(budget, model_units, images_only=False, out_dir=None,
                    asset_path=None):
    if asset_path is None:
        asset_path = REPO / "tmp" / f"mingyue_{budget}.sru"
    asset_path = Path(asset_path)
    if not asset_path.exists():
        print("missing", asset_path)
        return None
    asset = read_sru(asset_path)
    fit_root = REPO / "tmp" / "fit"
    cats, _ = category_table()
    out_dir = Path(out_dir) if out_dir else (REPO / "docs" / "images")
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {"budget": int(budget), "control_points": int(asset.num_control_points),
           "patches": int(asset.num_patches), "visibility": "microquad", "shots": {}}
    # 裁剪参考光栅需要拟合后的面片控制点（离线参考，用浮点拟合结果）
    ctrl_world = None
    if int(getattr(asset, "trim_N", 0)) > 0 and np.asarray(asset.trim_data).size:
        ctrl_world = trimmod.control_points_from_units(load_fitted_units(budget))
    for preset in ("upper", "face", "full"):
        cam = make_camera(preset)
        t0 = time.time()
        frame = render_golden(asset, cam, rate=1.0)
        dt = time.time() - t0
        color = recolor(frame, asset)
        ref_mask, ref_cat, ref_depth = rasterize_ref(model_units, cam, cats)
        gold_mask = np.asarray(frame.depth) != -1
        gold_depth = np.asarray(frame.depth, dtype=np.float64) / 65536.0
        gcat = golden_cat(frame, asset, cats)
        inter = int((gold_mask & ref_mask).sum())
        union = int((gold_mask | ref_mask).sum())
        iou = inter / max(union, 1)
        both = gold_mask & ref_mask
        agree = int((gcat[both] == ref_cat[both]).sum())
        cat_agree = agree / max(int(both.sum()), 1)
        cat_agree_mh = hair_merged_agreement(gcat, ref_cat, both, cats)
        same = both & (gcat == ref_cat) & (np.abs(ref_depth) > 0)
        dd = np.abs(gold_depth[same] - ref_depth[same]) * 1000.0
        depth_med = float(np.median(dd)) if dd.size else 0.0
        depth_p95 = float(np.percentile(dd, 95)) if dd.size else 0.0
        # ---- 带裁剪的离线参考（不经过金模型）----
        clipped = None
        if ctrl_world is not None:
            view_ctrl = trimmod.to_view(ctrl_world, cam)
            cr = trimmod.render_clipped(view_ctrl, cam, np.asarray(asset.trim_data),
                                        np.asarray(asset.trim_all_keep),
                                        float(asset.trim_range_mm), steps=40)
            cmask = np.isfinite(cr["depth"])
            ccat = clip_cat(cr["patch"], asset, cats)
            cdepth = np.where(cmask, cr["depth"], 0.0)
            clipped = shot_metrics(cmask, ccat, cdepth,
                                   ref_mask, ref_cat, ref_depth, cats)
        st = dict(frame.stats)
        for k in ("k_histogram", "ku_histogram", "kv_histogram"):
            st.pop(k, None)
        stats = {k: st.get(k) for k in ("patches", "patches_visible", "subpatches", "samples",
                                       "covered_pixels", "samples_per_covered_pixel_x100",
                                       "dicer_bits", "stencil_macs", "stencil_terms")}
        stats["render_s"] = round(dt, 3)
        stats["hole_rate_vs_rate2"] = None
        if not images_only:
            hf = render_golden(asset, cam, rate=2.0)
            hi = np.asarray(hf.depth) != -1
            stats["hole_rate_vs_rate2"] = float((hi & ~gold_mask).sum() / max(int(hi.sum()), 1))
            stats["high_density_samples"] = int(hf.stats.get("samples", 0))
        # 每类像素数与类别一致的细分
        per_cat = {}
        for i, c in enumerate(cats):
            m = both & (ref_cat == i)
            if int(m.sum()) < 50:
                continue
            per_cat[c] = {"pixels": int(m.sum()),
                          "agree": float((gcat[m] == ref_cat[m]).mean())}
        # 按类别拆分：参考像素 / 金模型像素 / 交集 / 该类自身 IoU
        ncat = len(cats)
        ref_px = np.bincount(ref_cat[ref_mask].astype(np.int64), minlength=ncat)
        gold_px = np.bincount(gcat[gold_mask].astype(np.int64), minlength=ncat)
        inter_px = np.bincount(ref_cat[both & (gcat == ref_cat)].astype(np.int64),
                               minlength=ncat)
        split = {}
        for i, c in enumerate(cats):
            r, g, k = int(ref_px[i]), int(gold_px[i]), int(inter_px[i])
            if r + g < 50:
                continue
            split[c] = {"ref_px": r, "gold_px": g, "inter_px": k,
                        "iou": k / max(r + g - k, 1),
                        "recall": k / max(r, 1), "precision": k / max(g, 1),
                        "lost_px": r - k}
        # 混淆矩阵：参考类别 -> 金模型类别（-1 = 未覆盖），取非对角最大的 5 项
        pair = ref_cat[ref_mask].astype(np.int64) * (ncat + 1) + (gcat[ref_mask] + 1)
        cnt = np.bincount(pair, minlength=ncat * (ncat + 1))
        pairs = []
        for i in range(ncat):
            for j in range(-1, ncat):
                if i == j:
                    continue
                v = int(cnt[i * (ncat + 1) + (j + 1)])
                if v >= 50:
                    pairs.append({"ref": cats[i],
                                  "gold": "未覆盖" if j < 0 else cats[j],
                                  "pixels": v})
        pairs.sort(key=lambda d: -d["pixels"])
        res["shots"][preset] = {
            "iou": float(iou), "category_agreement": float(cat_agree),
            "category_agreement_merged_hair": float(cat_agree_mh),
            "both_pixels": int(both.sum()), "reference_pixels": int(ref_mask.sum()),
            "golden_pixels": int(gold_mask.sum()),
            "depth_median_mm": depth_med, "depth_p95_mm": depth_p95,
            "per_category": per_cat, "category_split": split,
            "confusion_top5": pairs[:5], **stats,
        }
        if clipped is not None:
            res["shots"][preset]["clipped"] = clipped
            print(f"[{budget}] {preset}: clipped IoU {clipped['iou']:.3f} "
                  f"cat {clipped['category_agreement']:.3f} "
                  f"depth med {clipped['depth_median_mm']:.2f} "
                  f"p95 {clipped['depth_p95_mm']:.2f} mm")
        print(f"  [{preset}] category split (ref_px / gold_px / inter / IoU / lost):")
        for c, d in sorted(split.items(), key=lambda kv: -kv[1]["lost_px"]):
            print(f"    {c:14s} {d['ref_px']:7d} {d['gold_px']:7d} {d['inter_px']:7d} "
                  f"{d['iou']:5.2f} {d['lost_px']:7d}")
        print(f"  [{preset}] top confusion:")
        for d in pairs[:5]:
            print(f"    {d['ref']} -> {d['gold']}: {d['pixels']} px")
        # 图：参考 | 金模型
        ref_img = np.full((int(cam.height), int(cam.width), 3), 235, np.uint8)
        ref_rgb = colorize_cat(ref_cat, cats)
        ref_img[ref_mask] = ref_rgb[ref_mask]
        gap = 8
        ncol = 3 if clipped is not None else 2
        canvas = Image.new("RGB", (int(cam.width) * ncol + gap * (ncol - 1),
                                   int(cam.height)), (255, 255, 255))
        canvas.paste(Image.fromarray(ref_img), (0, 0))
        canvas.paste(Image.fromarray(color), (int(cam.width) + gap, 0))
        if clipped is not None:
            cimg = colorize_cat(np.where(cmask, ccat, -1), cats)
            cimg[~cmask] = (235, 235, 235)
            canvas.paste(Image.fromarray(cimg),
                         (2 * (int(cam.width) + gap), 0))
        draw = ImageDraw.Draw(canvas)
        draw.text((6, 6), "original mesh (reference)", fill=(20, 20, 20))
        draw.text((int(cam.width) + gap + 6, 6),
                  f"SRU patches, {asset.num_control_points} control points", fill=(20, 20, 20))
        if clipped is not None:
            draw.text((2 * (int(cam.width) + gap) + 6, 6),
                      "clipped patches (reference raster)", fill=(20, 20, 20))
        canvas.save(out_dir / f"m2_4b_{preset}.png")
        # 类别图并排
        gimg = colorize_cat(np.where(gold_mask, gcat, -1), cats)
        canvas2 = Image.new("RGB", (int(cam.width) * ncol + gap * (ncol - 1),
                                    int(cam.height)), (0, 0, 0))
        canvas2.paste(Image.fromarray(ref_rgb), (0, 0))
        canvas2.paste(Image.fromarray(gimg), (int(cam.width) + gap, 0))
        if clipped is not None:
            cimg2 = colorize_cat(np.where(cmask, ccat, -1), cats)
            canvas2.paste(Image.fromarray(cimg2),
                          (2 * (int(cam.width) + gap), 0))
        d2 = ImageDraw.Draw(canvas2)
        d2.text((6, 6), "reference category map", fill=(255, 255, 255))
        d2.text((int(cam.width) + gap + 6, 6),
                f"golden category map, IoU {iou:.3f}, cat {cat_agree:.3f}", fill=(255, 255, 255))
        if clipped is not None:
            d2.text((2 * (int(cam.width) + gap) + 6, 6),
                    f"clipped category map, IoU {clipped['iou']:.3f}, "
                    f"cat {clipped['category_agreement']:.3f}", fill=(255, 255, 255))
        canvas2.save(out_dir / f"m2_4b_{preset}_cat.png")
        tail = ""
        if clipped is not None:
            tail = f" | clipped IoU {clipped['iou']:.3f} cat {clipped['category_agreement']:.3f}"
        print(f"[{budget}] {preset}: IoU {iou:.3f} cat {cat_agree:.3f} "
              f"cat(合并头发) {cat_agree_mh:.3f} "
              f"depth med {depth_med:.2f} p95 {depth_p95:.2f} mm{tail}")
    res["part_error"] = part_error(budget, fit_root)
    if not images_only:
        (REPO / "tmp" / f"m2_4b_eval_{budget}.json").write_text(
            json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--budgets", type=int, nargs="+", default=[5000, 4000, 3000])
    ap.add_argument("--asset", type=Path, default=None,
                    help="只评估这一个资产（默认按 budget 取 tmp/mingyue_<budget>.sru）")
    ap.add_argument("--images-only", action="store_true")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--out-dir", type=Path, default=REPO / "docs" / "images")
    a = ap.parse_args(argv)
    model = load_model(a.model)
    units = build_unit_set(model).units
    all_res = {}
    for b in a.budgets:
        r = evaluate_budget(b, units, images_only=a.images_only, out_dir=a.out_dir,
                            asset_path=a.asset)
        if r:
            all_res[str(b)] = r
    if not a.images_only:
        (REPO / "tmp" / "m2_4b_eval_all.json").write_text(
            json.dumps(all_res, indent=1, ensure_ascii=False), encoding="utf-8")
        print("\n=== summary ===")
        for b, r in all_res.items():
            s = r["shots"]
            print(f"{b:>5s} pts={r['control_points']:4d} "
                  f"upper IoU {s['upper']['iou']:.3f}/cat {s['upper']['category_agreement']:.3f}  "
                  f"face IoU {s['face']['iou']:.3f}/cat {s['face']['category_agreement']:.3f} "
                  f"/cat合并 {s['face']['category_agreement_merged_hair']:.3f}  "
                  f"full IoU {s['full']['iou']:.3f}")


if __name__ == "__main__":
    main()
