#!/usr/bin/env python
"""M2.5 验收度量：三个镜头 × （无位移 / 加位移 / 加位移加颜色）。

  python scripts/m2_5_eval.py                     # 5000 档，全部镜头
  python scripts/m2_5_eval.py --shots upper face  # 只跑部分镜头

参考 = 原三角网格在同一相机下的 z-buffer 光栅化（离线对照，不是产品通路）。
颜色差只在「两边都覆盖且类别一致」的像素上统计，参考颜色用原网格顶点的 UV
双线性读原贴图（最近邻采样，避免额外滤波影响对比）。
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
from sru.asset import bake as bakemod  # noqa: E402
from sru.asset.compile import CATEGORY_COLOR  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.parts import build_unit_set, load_model  # noqa: E402
from sru.raster import Camera, look_at  # noqa: E402

DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"
# 与 m2_4b_eval.py 相同的镜头；胸像是主验收镜头
PRESETS = bakemod.PRESETS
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


def _unit_uv_and_tex(units, model):
    cache = {}
    out = []
    for u in units:
        tris = np.asarray(u.triangles, dtype=np.int64).reshape(-1, 3)
        ov = np.asarray(u.positions, dtype=np.float64)
        mesh_name, node_name, prim_i = u.mesh_name, u.node_name, int(u.prim_index)
        if tris.size == 0:
            out.append((np.zeros_like(ov[:, :2]), None))
            continue
        tri_uv, _m = bakemod._prim_uv_tris(model, mesh_name, node_name, prim_i, ov, tris)
        vuv = np.zeros((ov.shape[0], 2), dtype=np.float64)
        seen = np.zeros(ov.shape[0], dtype=bool)
        for k, t in enumerate(tris):
            for a in range(3):
                if not seen[t[a]]:
                    vuv[t[a]] = tri_uv[k, a]
                    seen[t[a]] = True
        mi = next((i for i, m in enumerate(model.meshes) if m.name == mesh_name), None)
        mat = (model.meshes[mi].primitives[prim_i].material
               if mi is not None and prim_i < len(model.meshes[mi].primitives) else None)
        tex = bakemod._material_texture(model, mat, cache)
        # 第三项是每个三角形三个角点各自的 UV：UV 接缝两侧、以及每个三角形单独占一小块贴图的零件
        # （嘴唇 525 个三角形里 523 个如此）不能按顶点共用一个 UV。
        out.append((vuv, tex, tri_uv))
    return out


def rasterize_ref(units, cam, cats, uvtex=None):
    """原三角网格 -> (mask, cat, depth_m, rgb)。rgb 无贴图时用类别色。"""
    h, w = int(cam.height), int(cam.width)
    invd = np.zeros((h, w), dtype=np.float64)
    cat = np.full((h, w), -1, dtype=np.int32)
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    cat_id = {c: i for i, c in enumerate(cats)}
    _, cat_colors = category_table()
    for ui, u in enumerate(units):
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
        base_col = cat_colors[cid].astype(np.int64)
        vuv = None
        tex = None
        if uvtex is not None:
            vuv, tex = uvtex[ui][0], uvtex[ui][1]
            tuv = uvtex[ui][2] if len(uvtex[ui]) > 2 else None
            if tex is None or tex[0] is None:
                tex = None
        for ti in sel:
            t = tris[ti]
            xs = int(np.clip(np.floor(x[t].min()), 0, w - 1))
            xe = int(np.clip(np.ceil(x[t].max()), 0, w - 1))
            ys = int(np.clip(np.floor(y[t].min()), 0, h - 1))
            ye = int(np.clip(np.ceil(y[t].max()), 0, h - 1))
            if xe <= xs or ye <= ys:
                continue
            p0 = np.array([x[t[0]], y[t[0]]])
            p1 = np.array([x[t[1]], y[t[1]]])
            p2 = np.array([x[t[2]], y[t[2]]])
            X, Y = np.meshgrid(np.arange(xs, xe + 1) + 0.5, np.arange(ys, ye + 1) + 0.5)
            det = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
            if abs(det) < 1e-12:
                continue
            uu = ((p1[1] - p2[1]) * (X - p2[0]) + (p2[0] - p1[0]) * (Y - p2[1])) / det
            vv = ((p2[1] - p0[1]) * (X - p2[0]) + (p0[0] - p2[0]) * (Y - p2[1])) / det
            ww = 1.0 - uu - vv
            inside = (uu >= -1e-9) & (vv >= -1e-9) & (ww >= -1e-9)
            if not inside.any():
                continue
            inv = (uu / depth[t[0]] + vv / depth[t[1]] + ww / depth[t[2]])
            sub = invd[ys:ye + 1, xs:xe + 1]
            take = inside & (inv > sub)
            if not take.any():
                continue
            sub[take] = inv[take]
            cat[ys:ye + 1, xs:xe + 1][take] = cid
            if tex is not None and vuv is not None:
                c0, c1, c2 = ((tuv[ti, 0], tuv[ti, 1], tuv[ti, 2]) if tuv is not None
                              else (vuv[t[0]], vuv[t[1]], vuv[t[2]]))
                uvs = uu[..., None] * c0 + vv[..., None] * c1 + ww[..., None] * c2
                hh, ww2 = tex[0].shape[:2]
                px = np.mod((uvs[..., 0] % 1.0) * ww2, ww2).astype(np.int64)
                py = np.mod((uvs[..., 1] % 1.0) * hh, hh).astype(np.int64)
                col = tex[0][py, px].astype(np.int64)
                subrgb = rgb[ys:ye + 1, xs:xe + 1]
                subrgb[take] = col[take]
            else:
                subrgb = rgb[ys:ye + 1, xs:xe + 1]
                subrgb[take] = base_col
    mask = invd > 0
    depth = np.zeros_like(invd)
    depth[mask] = 1.0 / invd[mask]
    return mask, cat, depth, rgb


def recolor_material(frame, asset):
    """无颜色贴图时的着色：Lambert 灰阶 × 材质类别色。"""
    pid = np.asarray(frame.patch_id, dtype=np.int64)
    cov = pid >= 0
    base = np.zeros((len(asset.materials), 3), dtype=np.int64)
    for i, m in enumerate(asset.materials):
        base[i] = m.get("color", [180, 180, 180])
    pmat = np.asarray(asset.patch_material, dtype=np.int64)
    lum = np.asarray(frame.color, dtype=np.int64)
    out = np.zeros_like(lum)
    out[cov] = (lum[cov] * base[pmat[pid[cov]]]) // 255
    return np.clip(out, 0, 255).astype(np.uint8)


def cat_image(cat, cats):
    h, w = cat.shape
    _, cols = category_table()
    img = np.zeros((h, w, 3), np.uint8)
    for i in range(len(cats)):
        m = cat == i
        if m.any():
            img[m] = cols[i]
    return img


def golden_cat(frame, asset, cats):
    pid = np.asarray(frame.patch_id, dtype=np.int64)
    cat_of_mat = {i: m.get("category", "其它") for i, m in enumerate(asset.materials)}
    cat_id = {c: i for i, c in enumerate(cats)}
    names = np.array([cat_id.get(cat_of_mat.get(int(i), "其它"), len(cats) - 1)
                      for i in range(len(asset.materials))], dtype=np.int32)
    pmat = np.asarray(asset.patch_material, dtype=np.int64)
    out = np.full(pid.shape, -1, dtype=np.int32)
    cov = pid >= 0
    out[cov] = names[pmat[pid[cov]]]
    return out


def metrics(gmask, gcat, gdepth, rmask, rcat, rdepth, cats):
    both = gmask & rmask
    iou = float((gmask & rmask).sum() / max((gmask | rmask).sum(), 1))
    cat_agree = float((gcat[both] == rcat[both]).mean()) if both.any() else 0.0
    same = both & (gcat == rcat) & (rdepth > 0)
    dd = np.abs(gdepth[same] - rdepth[same]) * 1000.0
    ncat = len(cats)
    ref_px = np.bincount(rcat[rmask].astype(np.int64), minlength=ncat)
    gold_px = np.bincount(gcat[gmask].astype(np.int64), minlength=ncat)
    inter_px = np.bincount(rcat[both & (gcat == rcat)].astype(np.int64), minlength=ncat)
    split = {}
    per_depth = {}
    for i, c in enumerate(cats):
        r, g, k = int(ref_px[i]), int(gold_px[i]), int(inter_px[i])
        if r + g < 50:
            continue
        split[c] = {"ref_px": r, "gold_px": g, "inter_px": k,
                    "iou": k / max(r + g - k, 1),
                    "recall": k / max(r, 1), "precision": k / max(g, 1)}
        # 按类别（参考类别，只算类别一致的像素）的深度误差
        m = same & (rcat == i)
        dd_c = np.abs(gdepth[m] - rdepth[m]) * 1000.0
        if dd_c.size >= 50:
            per_depth[c] = {"pixels": int(dd_c.size),
                            "depth_median_mm": float(np.median(dd_c)),
                            "depth_p95_mm": float(np.percentile(dd_c, 95))}
    return {
        "iou": iou, "category_agreement": cat_agree,
        "both_pixels": int(both.sum()), "reference_pixels": int(rmask.sum()),
        "golden_pixels": int(gmask.sum()),
        "depth_median_mm": float(np.median(dd)) if dd.size else 0.0,
        "depth_p95_mm": float(np.percentile(dd, 95)) if dd.size else 0.0,
        "category_split": split,
        "depth_by_category": per_depth,
    }


def color_mae_shift(rgb, ref_rgb, mask, ref_mask, radius=1):
    """允许 radius 像素错位的颜色误差（已定事项 24）。

    mask 内每个像素，在参考图的 (2r+1)² 邻域里（只看参考有覆盖的像素）取与它最接近的颜色，
    误差是三通道绝对差的均值；再对 mask 内像素取平均。radius=0 就是原口径。
    贴图细节位置差不到一个像素时原口径会给出很大的误差，这个口径量的是「颜色对不对」。
    """
    g = np.asarray(rgb, dtype=np.float64)
    r = np.asarray(ref_rgb, dtype=np.float64)
    h, w = mask.shape
    best = np.full((h, w), np.inf)
    R = int(radius)
    rp = np.pad(r, ((R, R), (R, R), (0, 0)), mode="edge")
    mp = np.pad(np.asarray(ref_mask, dtype=bool), ((R, R), (R, R)), constant_values=False)
    for dy in range(2 * R + 1):
        for dx in range(2 * R + 1):
            d = np.abs(g - rp[dy:dy + h, dx:dx + w]).mean(axis=-1)
            d[~mp[dy:dy + h, dx:dx + w]] = np.inf
            best = np.minimum(best, d)
    sel = np.asarray(mask, dtype=bool) & np.isfinite(best)
    return float(best[sel].mean()) if sel.any() else 0.0


def dense_maps(asset, stride=64):
    P = int(asset.num_patches)
    levels = (1 << np.asarray(asset.bake_level_log2, dtype=np.int64)).reshape(P)
    dm = np.zeros((P, stride, stride), dtype=np.int64)
    cm = np.zeros((P, stride, stride), dtype=np.int64)
    am = np.full((P, stride, stride), 255, dtype=np.int64)
    for p in range(P):
        L = int(levels[p])
        li = (np.arange(stride) * L) // stride
        dm[p] = np.asarray(asset.bake_disp[p]).reshape(L, L)[li][:, li]
        cm[p] = np.asarray(asset.bake_color[p]).reshape(L, L)[li][:, li]
        am[p] = np.asarray(asset.bake_alpha[p]).reshape(L, L)[li][:, li]
    return dm, cm, am


def _stored_bytes(asset):
    lv = (1 << np.asarray(asset.bake_level_log2, dtype=np.int64)).reshape(-1)
    L2 = lv ** 2
    f = (np.asarray(asset.bake_flags, dtype=np.int64).reshape(-1)
         if np.asarray(asset.bake_flags).size else np.zeros(L2.size, np.int64))
    nd = np.where(f & 1, 1, L2)
    nc = np.where(f & 2, 1, L2)
    na = np.where(f & 4, 0, L2)
    return int((nd + 2 * nc + na).sum())


def seam_metrics(frame):
    """接缝带孔：公共边两侧 2 像素带内、8 邻域多数被覆盖而自己没被覆盖的像素。"""
    depth = np.asarray(frame.depth, dtype=np.int64)
    pid = np.asarray(frame.patch_id, dtype=np.int64)
    cov = depth != -1
    band = np.zeros_like(cov)
    h, w = cov.shape
    for dy in (-2, -1, 1, 2):
        for dx in (-2, -1, 1, 2):
            sp = np.zeros_like(pid)
            sc = np.zeros_like(cov)
            ys = slice(max(0, dy), h + min(0, dy))
            xs = slice(max(0, dx), w + min(0, dx))
            yd = slice(max(0, -dy), h + min(0, -dy))
            xd = slice(max(0, -dx), w + min(0, -dx))
            sp[ys, xs] = pid[yd, xd]
            sc[ys, xs] = cov[yd, xd]
            band |= cov & sc & (sp != pid) & (pid >= 0) & (sp >= 0)
    # 8 邻域覆盖计数
    cnt = np.zeros((h, w), dtype=np.int64)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            ys = slice(max(0, dy), h + min(0, dy))
            xs = slice(max(0, dx), w + min(0, dx))
            yd = slice(max(0, -dy), h + min(0, -dy))
            xd = slice(max(0, -dx), w + min(0, -dx))
            cnt[ys, xs] += cov[yd, xd]
    hole = (~cov) & (cnt >= 6)
    band2 = band.copy()
    for _ in range(2):
        b = band2.copy()
        b[1:, :] |= band2[:-1, :]; b[:-1, :] |= band2[1:, :]
        b[:, 1:] |= band2[:, :-1]; b[:, :-1] |= band2[:, 1:]
        band2 = b
    return {"seam_band_px": int(band.sum()),
            "seam_holes": int((hole & band2).sum()),
            "interior_holes": int(hole.sum())}


def render(asset, cam, disp_map=None, steps=None, alpha_map=None,
           normal_mode="keep", rate=1.0):
    cam_q = quantize.quantize_camera(cam, rate=rate)
    from sru.asset.render import render_kwargs
    return golden.render_stencil(
        np.asarray(asset.control_points, dtype=np.int64),
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights, cam_q, stencil_frac_bits=int(asset.stencil_frac_bits),
        double_sided=np.asarray(asset.patch_double_sided),
        flip=np.asarray(asset.patch_flip), visibility="microquad",
        **render_kwargs(asset, disp_map=disp_map, alpha_map=alpha_map,
                        normal_after_disp=normal_mode),
    )


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=5000)
    ap.add_argument("--asset", type=Path, default=None,
                    help="资产路径（默认 tmp/mingyue_<budget>.sru）")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--shots", nargs="+", default=["upper", "face", "full"])
    ap.add_argument("--out-dir", type=Path, default=REPO / "docs" / "images")
    ap.add_argument("--skip-alpha", action="store_true")
    ap.add_argument("--normal-mode", default="keep", choices=["keep", "diff"])
    a = ap.parse_args(argv)

    path = a.asset if a.asset is not None else (REPO / "tmp" / f"mingyue_{a.budget}.sru")
    asset = read_sru(path)
    model = load_model(a.model)
    units = build_unit_set(model).units
    cats, _ = category_table()
    uvtex = _unit_uv_and_tex(units, model)
    dm, cm, am = dense_maps(asset)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {"budget": a.budget, "control_points": int(asset.num_control_points),
           "patches": int(asset.num_patches),
           "bake_bytes": int(_stored_bytes(asset)),
           "level_hist": {int(v): int((np.asarray(asset.bake_level_log2) == v).sum())
                          for v in range(7)},
           "disp_const": int((np.asarray(asset.bake_flags, dtype=int) & 1).sum())
           if np.asarray(asset.bake_flags).size else 0,
           "color_const": int((np.asarray(asset.bake_flags, dtype=int) & 2).sum())
           if np.asarray(asset.bake_flags).size else 0,
           "shots": {}}
    for preset in a.shots:
        cam = make_camera(preset)
        t0 = time.time()
        rmask, rcat, rdepth, rrgb = rasterize_ref(units, cam, cats, uvtex)
        t_ref = time.time() - t0
        imgs = {}
        stats = {}
        for name, use_disp, use_color in (("nodisp", False, False),
                                          ("disp", True, False),
                                          ("dispcolor", True, True)):
            t0 = time.time()
            frame = render(asset, cam, disp_map=dm if use_disp else None,
                           normal_mode=a.normal_mode,
                           alpha_map=(None if a.skip_alpha else am))
            gmask = np.asarray(frame.depth) != -1
            gdepth = np.asarray(frame.depth, dtype=np.float64) / 65536.0
            gcat = golden_cat(frame, asset, cats)
            m = metrics(gmask, gcat, gdepth, rmask, rcat, rdepth, cats)
            if use_color:
                # 两边都无光照：金模型 ambient=255/diffuse=0，参考是原贴图颜色
                rgb, keep = golden.deferred_color(frame, color_map=cm,
                                                  alpha_map=None,
                                                  ambient=255, diffuse=0)
                bothc = keep & rmask & (gcat == rcat)
                m["color_mae"] = float(np.abs(
                    rgb[bothc].astype(np.float64)
                    - rrgb[bothc].astype(np.float64)).mean()) if bothc.any() else 0.0
                m["color_mae_1px"] = color_mae_shift(rgb, rrgb, bothc, rmask, radius=1)
                per = {}
                for i, cname in enumerate(cats):
                    mm = bothc & (rcat == i)
                    if int(mm.sum()) < 50:
                        continue
                    per[cname] = {"pixels": int(mm.sum()),
                                  "color_mae": float(np.abs(
                                      rgb[mm].astype(np.float64)
                                      - rrgb[mm].astype(np.float64)).mean())}
                m["color_by_category"] = per
                imgs["dispcolor"] = rgb
                m["keep_pixels"] = int(keep.sum())
            else:
                imgs[name] = recolor_material(frame, asset)
            m.update(seam_metrics(frame))
            hf = render(asset, cam, disp_map=dm if use_disp else None,
                        normal_mode=a.normal_mode, alpha_map=None, rate=2.0)
            hi = np.asarray(hf.depth) != -1
            m["hole_rate_vs_rate2"] = float((hi & ~gmask).sum() / max(int(hi.sum()), 1))
            m["render_s"] = round(time.time() - t0, 3)
            m["samples"] = int(frame.stats.get("samples", 0))
            m["subpatches"] = int(frame.stats.get("subpatches", 0))
            m["covered_pixels"] = int(gmask.sum())
            stats[name] = m
            print(f"[{a.budget}] {preset:5s} {name:9s} IoU {m['iou']:.4f} "
                  f"cat {m['category_agreement']:.4f} "
                  f"depth {m['depth_median_mm']:.3f}/{m['depth_p95_mm']:.2f} mm"
                  + (f" colorMAE(1px) {m.get('color_mae_1px', 0):.2f}"
                     f" colorMAE(原口径) {m.get('color_mae', 0):.2f}" if use_color else ""))
        res["shots"][preset] = {"reference_s": round(t_ref, 3), **stats}
        # 并排图：参考（带贴图）| 金模型加位移加颜色
        gap = 8
        ref_img = np.full((int(cam.height), int(cam.width), 3), 235, np.uint8)
        ref_img[rmask] = rrgb[rmask]
        canvas = Image.new("RGB", (int(cam.width) * 2 + gap, int(cam.height)), (255, 255, 255))
        canvas.paste(Image.fromarray(ref_img), (0, 0))
        canvas.paste(Image.fromarray(imgs["dispcolor"]), (int(cam.width) + gap, 0))
        d = ImageDraw.Draw(canvas)
        d.text((6, 6), "original mesh + texture (reference)", fill=(20, 20, 20))
        d.text((int(cam.width) + gap + 6, 6),
               f"SRU patches: displacement + baked color (IoU {stats['dispcolor']['iou']:.3f})",
               fill=(20, 20, 20))
        canvas.save(out_dir / f"m2_5_{preset}.png")
        if preset == "face":
            canvas2 = Image.new("RGB", (int(cam.width) * 2 + gap, int(cam.height)), (20, 20, 20))
            canvas2.paste(Image.fromarray(imgs["nodisp"]), (0, 0))
            canvas2.paste(Image.fromarray(imgs["disp"]), (int(cam.width) + gap, 0))
            d2 = ImageDraw.Draw(canvas2)
            d2.text((6, 6), "no displacement", fill=(255, 255, 255))
            d2.text((int(cam.width) + gap + 6, 6), "displacement", fill=(255, 255, 255))
            canvas2.save(out_dir / "m2_5_face_disp_compare.png")
    # 按部件拆分的汇总（胸像镜头）
    if "upper" in res["shots"]:
        res["category_split_upper"] = res["shots"]["upper"]["dispcolor"]["category_split"]
    out = REPO / "tmp" / (f"m2_5_eval_{a.budget}.json" if a.asset is None
                          else f"m2_5_eval_{Path(a.asset).stem}.json")
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"bake storage {res['bake_bytes']} B "
          f"({res['bake_bytes'] * 8 / 1e6:.2f} Mb, {res['bake_bytes'] / 1e6:.2f} MB), "
          f"levels {res['level_hist']}, const disp {res['disp_const']} / "
          f"color {res['color_const']}")
    print("wrote", out)


if __name__ == "__main__":
    main()
