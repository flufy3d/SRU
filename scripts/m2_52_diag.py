#!/usr/bin/env python
"""M2.52 A：裙摆「单零件口径颜色不变、整套全身镜头颜色变差」的逐像素归因。

对两个只差裙摆档位的资产（例如 `tmp/m248_d1.sru` 裙摆 1.0 对 `tmp/m248_a.sru`
裙摆 0.8），在全身镜头下把**裙摆类别里颜色误差变大的像素**找出来，按四类归因：

  1. 跨层（几何）：我们这个像素看到的面片属于裙摆的哪个连通分量，原模型同一像素
     看到的是哪个分量。不同 → 内层衬裙穿出来 / 外层被压到另一层上。
  2. 同层但贴图糊：我们像素的三维点投到原网格的最近三角形仍属于**本分量**，但
     「理想取色」（直接用该点取原贴图）比烘焙贴图的误差小很多；同时给出该片在这一
     视角的烘焙等级与「每纹素盖多少像素」。
  3. 同层但取色落到另一层：最近三角形不属于本分量（烘焙时取色被限制在本分量的
     三角形里，但点的位置已经在另一层附近）。
  4. 装配问题：把混合装配出来的裙摆与单零件实验台的同一档笼逐位比较（控制点），
     并在同一相机下比较两者渲染的几何（深度）；颜色对照受烘焙等级影响，单列。

用法：

    python scripts/m2_52_diag.py --a tmp/m248_d1.sru --b tmp/m248_a.sru \
        --unit skirt_Spring_59_skirt_p0 --shot full --out tmp/m252_diag

`--a` 是「裙摆 1.0」的参照资产，`--b` 是「裙摆 0.8」。参考图与逐三角形编号缓存在
`<out>/ref_<shot>.npz`。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from sru import golden, quantize  # noqa: E402
from sru.asset import bake as bakemod  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.parts import build_unit_set, load_model  # noqa: E402

import m2_5_eval as E  # noqa: E402
import m2_48_eval as E48  # noqa: E402

DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"


# --------------------------------------------------------------------------- #
# 原网格参考：类别 / 颜色（复用 m2_5_eval） + 逐三角形分量编号
# --------------------------------------------------------------------------- #

def rasterize_tri_ids(unit, cam, cat_id):
    """只光栅化一个单元，返回 (tri_id, cat, depth)。tri_id = 单元内三角形下标。"""
    h, w = int(cam.height), int(cam.width)
    invd = np.zeros((h, w), dtype=np.float64)
    tri = np.full((h, w), -1, dtype=np.int64)
    verts = np.asarray(unit.positions, dtype=np.float64)
    tris = np.asarray(unit.triangles, dtype=np.int64)
    if tris.size == 0:
        return tri, np.full((h, w), -1, np.int32), np.zeros((h, w))
    x, y, depth = E.project(cam, verts)
    ok = depth[tris].min(axis=1) > cam.near
    for ti in np.nonzero(ok)[0]:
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
        tri[ys:ye + 1, xs:xe + 1][take] = int(ti)
    mask = invd > 0
    dep = np.zeros_like(invd)
    dep[mask] = 1.0 / invd[mask]
    cat = np.where(mask, int(cat_id), -1).astype(np.int32)
    return tri, cat, dep


def nearest_tri(points, ov, ot, k=12):
    """点到原网格的最近三角形（返回 tri 下标、重心坐标、距离）。"""
    from scipy.spatial import cKDTree
    from sru.asset.bake import _closest_bary
    a = ov[ot[:, 0]]
    b = ov[ot[:, 1]]
    c = ov[ot[:, 2]]
    cen = (a + b + c) / 3.0
    tree = cKDTree(cen)
    k = int(min(max(k, 1), len(ot)))
    _d, idx = tree.query(np.asarray(points, np.float64), k=k)
    if k == 1:
        idx = idx[:, None]
    idx = np.asarray(idx, np.int64)
    tp = ov[ot[idx]]
    pb = np.asarray(points, np.float64)[:, None, :]
    bary = _closest_bary(pb, tp[:, :, 0], tp[:, :, 1], tp[:, :, 2])
    q = (bary[..., 0:1] * tp[:, :, 0] + bary[..., 1:2] * tp[:, :, 1]
         + bary[..., 2:3] * tp[:, :, 2])
    d2 = ((q - pb) ** 2).sum(-1)
    pick = d2.argmin(axis=1)
    rows = np.arange(points.shape[0])
    return idx[rows, pick], bary[rows, pick], np.sqrt(d2[rows, pick])


def sample_texture(tex, uv):
    tex_rgb, tex_mask = tex[0], tex[1]
    hh, ww = tex_rgb.shape[:2]
    px = np.mod((np.asarray(uv)[:, 0] % 1.0) * ww, ww).astype(np.int64)
    py = np.mod((np.asarray(uv)[:, 1] % 1.0) * hh, hh).astype(np.int64)
    return tex_rgb[py, px].astype(np.int64)


# --------------------------------------------------------------------------- #
# 资产：patch -> (单元, 分量)，渲染，逐像素
# --------------------------------------------------------------------------- #

def patch_comp_map(asset, unit_name):
    """返回 (patch_offset, comp_of_patch) —— 只覆盖目标单元；其余为 -1。"""
    from sru.asset.cage import load_units
    cage_dir = (asset.metadata or {}).get("cage_dir")
    if not cage_dir:
        raise SystemExit("资产 META 里没有 cage_dir，无法定位裙摆单元的 cage_comp")
    units = load_units(int((asset.metadata or {}).get("budget", 5000)), root=Path(cage_dir))
    off = 0
    out = None
    for u in units:
        n = int(np.asarray(u.quads).shape[0])
        if u.safe_name == unit_name:
            q = np.asarray(u.quads, np.int64)
            cc = (np.asarray(u.cage_comp, np.int64) if u.cage_comp is not None
                  else np.zeros(len(u.vertices), np.int64))
            comp = cc[q[:, 0]]
            bad = np.any(cc[q] != comp[:, None], axis=1)
            out = (off, np.where(bad, -1, comp))
        off += n
    if out is None:
        raise SystemExit(f"笼目录里没有单元 {unit_name}")
    return out


def render_asset(asset, cam):
    dm, cm, am = E.dense_maps(asset)
    fr = golden.render_stencil(
        np.asarray(asset.control_points, dtype=np.int64),
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights, quantize.quantize_camera(cam, rate=1.0),
        stencil_frac_bits=int(asset.stencil_frac_bits),
        double_sided=np.asarray(asset.patch_double_sided),
        flip=np.asarray(asset.patch_flip), visibility="microquad",
        disp_map=dm, disp_step_q16=np.asarray(asset.bake_disp_step_q16, np.int64),
        alpha_map=am, alpha_threshold=128, normal_after_disp="keep",
        disp_edge=asset.disp_edge)
    rgb, keep = golden.deferred_color(fr, color_map=cm, alpha_map=None,
                                      ambient=255, diffuse=0)
    return fr, np.asarray(rgb, np.uint8), np.asarray(keep, bool), dm, cm


def pixel_points(cam, ys, xs, depth):
    """像素中心 + 视空间深度 -> 世界坐标点。"""
    h, w = int(cam.height), int(cam.width)
    z = np.asarray(depth, np.float64)
    focal = float(cam.focal)
    xv = (np.asarray(xs) + 0.5 - w / 2.0) * z / focal
    yv = -(np.asarray(ys) + 0.5 - h / 2.0) * z / focal
    vv = np.stack([xv, yv, -z], 1)
    R = np.asarray(cam.view, np.float64)[:3, :3]
    t = np.asarray(cam.view, np.float64)[:3, 3]
    return (vv - t) @ R          # R 正交：world = R^T (v - t)


def analyze_pair(a_path, b_path, unit_name, shot, out_dir, model_path, extra_paths=()):
    model = load_model(model_path)
    units = list(build_unit_set(model).units)
    cats, _ = E.category_table()
    cat_id = {c: i for i, c in enumerate(cats)}
    uvtex = E._unit_uv_and_tex(units, model)
    unit_by_name = {u.safe_name: u for u in units}
    unit = unit_by_name[unit_name]
    ui = units.index(unit)
    cam = E.make_camera(shot, 800, 600)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_path = out_dir / f"ref_{shot}.npz"
    if ref_path.exists():
        z = np.load(ref_path)
        rmask, rcat, rdepth, rrgb = (np.asarray(z["mask"], bool), np.asarray(z["cat"], np.int32),
                                     np.asarray(z["depth"], np.float64), np.asarray(z["rgb"], np.uint8))
    else:
        rmask, rcat, rdepth, rrgb = E.rasterize_ref(units, cam, cats, uvtex)
        np.savez(ref_path, mask=rmask, cat=rcat, depth=rdepth.astype(np.float32), rgb=rrgb)
    tri_path = out_dir / f"tri_{unit_name}_{shot}.npz"
    if tri_path.exists():
        z = np.load(tri_path)
        tri_id = np.asarray(z["tri"], np.int64)
    else:
        tri_id, _c, _d = rasterize_tri_ids(unit, cam, cat_id["衣服-裙摆"])
        np.savez(tri_path, tri=tri_id)
    # 逐顶点分量编号：按 components 的顶点顺序拼回去（parts.py 的 Unit 保证顺序一致）
    tri_comp = np.concatenate([np.full(len(c.positions), int(c.index), np.int64)
                               for c in unit.components])
    tris = np.asarray(unit.triangles, np.int64)
    tri_comp_of = tri_comp[tris[:, 0]]
    skirt_cat = cat_id["衣服-裙摆"]

    res = {"shot": shot, "unit": unit_name, "assets": {}, "pixels": {}}
    infos = {}
    pairs = [("a", a_path), ("b", b_path)] + list(extra_paths)
    for tag, path in pairs:
        asset = read_sru(path)
        fr, rgb, keep, dm, cm = render_asset(asset, cam)
        gcat = E.golden_cat(fr, asset, cats)
        gdepth = np.asarray(fr.depth, np.float64) / 65536.0
        pid = np.asarray(fr.patch_id, np.int64)
        cov = np.asarray(fr.depth) != -1
        pcomp_full = np.full(int(asset.num_patches), -1, np.int64)
        if tag in ("a", "b"):
            off, pcomp = patch_comp_map(asset, unit_name)
            pcomp_full[off:off + len(pcomp)] = pcomp
        level = (1 << np.asarray(asset.bake_level_log2, np.int64)).reshape(-1)
        both = keep & rmask & (gcat == rcat)
        best = E48.color_shift_map(rgb, rrgb, rmask, radius=1)
        err = np.where(both & np.isfinite(best), best, np.nan)
        m_skirt = both & (gcat == skirt_cat)
        # 每片在本视角的像素数
        vc = np.bincount(pid[cov].ravel(), minlength=int(asset.num_patches))
        infos[tag] = {"asset": asset, "rgb": rgb, "gcat": gcat, "gdepth": gdepth,
                      "pid": pid, "cov": cov, "err": err, "both": both,
                      "pcomp": pcomp_full, "level": level, "px": vc}
        ea = err[m_skirt]
        res["assets"][tag] = {
            "path": str(path), "patches": int(asset.num_patches),
            "control_points": int(asset.num_control_points),
            "size_bytes": int(Path(path).stat().st_size),
            "skirt_pixels": int(m_skirt.sum()),
            "skirt_color_1px": float(np.nanmean(ea)) if ea.size else 0.0,
            "skirt_color_mae": float(np.abs(
                rgb[m_skirt].astype(np.float64) - rrgb[m_skirt].astype(np.float64)).mean())
            if m_skirt.any() else 0.0,
        }

    # ---- 变差的像素 ----
    ea = infos["a"]["err"]
    eb = infos["b"]["err"]
    base_m = (~np.isnan(ea)) & (~np.isnan(eb)) & (infos["a"]["both"]) & (infos["b"]["both"]) \
        & (infos["a"]["gcat"] == skirt_cat) & (infos["b"]["gcat"] == skirt_cat)
    d = np.where(base_m, eb - ea, np.nan)
    worsen = base_m & (d > 10.0)
    same = base_m & (np.abs(d) <= 10.0)
    better = base_m & (d < -10.0)
    res["pixels"]["base"] = int(base_m.sum())
    res["pixels"]["worsen_gt10"] = int(worsen.sum())
    res["pixels"]["same_le10"] = int(same.sum())
    res["pixels"]["better_lt-10"] = int(better.sum())
    res["pixels"]["worsen_mean_delta"] = float(np.nanmean(d[worsen])) if worsen.any() else 0.0
    # 整幅 / 裙摆类别
    res["pixels"]["delta_sum"] = float(np.nansum(d))

    # ---- 逐像素：我们的分量、参考的分量、理想取色 ----
    ys, xs = np.nonzero(worsen)
    depth = infos["b"]["gdepth"][ys, xs]
    world = pixel_points(cam, ys, xs, depth)
    tri_n, bary, dist = nearest_tri(world, np.asarray(unit.positions, np.float64), tris, k=12)
    near_comp = tri_comp_of[tri_n]
    tuv = uvtex[ui][2]
    tex = (uvtex[ui][1][0], uvtex[ui][1][1])
    uv = np.einsum("nc,ncd->nd", bary, tuv[tri_n])
    ideal = sample_texture(tex, uv)
    ref_pix = rrgb[ys, xs].astype(np.int64)
    baked = infos["b"]["rgb"][ys, xs].astype(np.int64)
    ideal_err = np.abs(ideal - ref_pix).mean(axis=1)
    baked_err = np.abs(baked - ref_pix).mean(axis=1)
    our_comp = infos["b"]["pcomp"][infos["b"]["pid"][ys, xs]]
    ref_comp = tri_comp_of[tri_id[ys, xs]]
    lev = infos["b"]["level"][infos["b"]["pid"][ys, xs]]
    px_per_texel = infos["b"]["px"][infos["b"]["pid"][ys, xs]] / np.maximum(lev.astype(np.float64) ** 2, 1)

    # 我们这个点与参考同一像素看到的三维点相距多远（判断「图案错位」还是「同一处取色不准」）
    ref_world = pixel_points(cam, ys, xs, rdepth[ys, xs])
    pt_dist_mm = np.linalg.norm(world - ref_world, axis=1) * 1000.0
    res["pixels"]["our_vs_ref_point_mm_p50"] = float(np.median(pt_dist_mm))
    res["pixels"]["our_vs_ref_point_mm_p95"] = float(np.percentile(pt_dist_mm, 95))
    res["pixels"]["point_close_1mm"] = int((pt_dist_mm <= 1.0).sum())
    res["pixels"]["point_far_3mm"] = int((pt_dist_mm > 3.0).sum())
    res["pixels"]["same_layer_point_close_baked_bad"] = int(
        ((our_comp == ref_comp) & (pt_dist_mm <= 1.0) & (baked_err > 40)).sum())
    res["pixels"]["same_layer_point_close_ideal_bad"] = int(
        ((our_comp == ref_comp) & (pt_dist_mm <= 1.0) & (ideal_err > 25)).sum())

    def frac(mask):
        return float(mask.mean()) if mask.size else 0.0

    tags = {
        "cross_layer(our!=ref)": our_comp != ref_comp,
        "same_layer": our_comp == ref_comp,
    }
    sub = np.zeros(len(ys), bool)
    for name, mask in tags.items():
        res["pixels"][name] = int(mask.sum())
        sub = sub | mask
    # 同层：贴图糊 vs 取色落到另一层
    same_layer = our_comp == ref_comp
    res["pixels"]["same_layer_pick_other_layer"] = int((same_layer & (near_comp != our_comp)).sum())
    res["pixels"]["same_layer_same_pick_blur"] = int(
        (same_layer & (near_comp == our_comp) & (baked_err > 40) & (ideal_err < 25)).sum())
    res["pixels"]["same_layer_same_pick_bad_ideal"] = int(
        (same_layer & (near_comp == our_comp) & ~((baked_err > 40) & (ideal_err < 25))).sum())
    res["pixels"]["baked_err_mean_worsen"] = float(baked_err.mean())
    res["pixels"]["ideal_err_mean_worsen"] = float(ideal_err.mean())
    res["pixels"]["ideal_err_median_worsen"] = float(np.median(ideal_err))
    res["pixels"]["near_dist_p50_mm"] = float(np.median(dist) * 1000.0)
    res["pixels"]["px_per_texel_p50"] = float(np.median(px_per_texel))

    # 分量对（我们的分量 <- 参考的分量）
    pair = {}
    for oc, rc in zip(our_comp, ref_comp):
        key = f"{int(oc)}<-{int(rc)}"
        pair[key] = pair.get(key, 0) + 1
    res["pixels"]["comp_pairs"] = dict(sorted(pair.items(), key=lambda kv: -kv[1]))
    # 变差像素的烘焙等级分布、每纹素像素数分桶
    res["pixels"]["level_hist"] = {int(k): int(v) for k, v in
                                   zip(*np.unique(lev, return_counts=True))}
    res["pixels"]["px_per_texel_hist"] = {
        "<=1": int((px_per_texel <= 1).sum()), "1-2": int(((px_per_texel > 1) & (px_per_texel <= 2)).sum()),
        "2-4": int(((px_per_texel > 2) & (px_per_texel <= 4)).sum()),
        ">4": int((px_per_texel > 4).sum())}
    # 同层里再分：取色落到另一层 / 同一处但烘焙贴图糊 / 点本身错开了
    res["pixels"]["same_layer_pick_other_layer"] = int(
        (same_layer & (near_comp != our_comp)).sum())
    res["pixels"]["same_layer_same_pick_close_point"] = int(
        (same_layer & (near_comp == our_comp) & (pt_dist_mm <= 1.0)).sum())
    res["pixels"]["same_layer_same_pick_far_point"] = int(
        (same_layer & (near_comp == our_comp) & (pt_dist_mm > 1.0)).sum())
    # 同层再按「我们的点上取到的颜色对不对」分成：贴图糊（理想取色是对的） / 点错开
    res["pixels"]["same_layer_ideal_ok"] = int((same_layer & (ideal_err <= 25.0)).sum())
    res["pixels"]["same_layer_ideal_bad"] = int((same_layer & (ideal_err > 25.0)).sum())
    # 跨层像素上我们的面比参考面近多少（mm，正值 = 我们的层在参考层前面）
    res["pixels"]["cross_layer_ours_in_front_mm_p50"] = (
        float(np.median((rdepth[ys, xs] - infos["b"]["gdepth"][ys, xs])[~same_layer] * 1000.0))
        if (~same_layer).any() else 0.0)

    # 全裙摆像素（不只变差）的同层统计，用来对照
    m_all = base_m
    ys2, xs2 = np.nonzero(m_all)
    world2 = pixel_points(cam, ys2, xs2, infos["b"]["gdepth"][ys2, xs2])
    tri_n2, bary2, dist2 = nearest_tri(world2, np.asarray(unit.positions, np.float64), tris, k=12)
    our2 = infos["b"]["pcomp"][infos["b"]["pid"][ys2, xs2]]
    ref2 = tri_comp_of[tri_id[ys2, xs2]]
    res["pixels"]["all_cross_layer"] = int((our2 != ref2).sum())
    res["pixels"]["all_same_layer_pick_other"] = int(
        ((our2 == ref2) & (tri_comp_of[tri_n2] != our2)).sum())
    res["pixels"]["all_pixels"] = int(m_all.sum())

    # 分量几何画像（哪一层）+ 变差像素 / 参考颜色 / 两个资产看到的像素数
    rpx = rrgb[ys2, xs2]
    upx = infos["b"]["rgb"][ys2, xs2]
    comps = []
    for c in unit.components:
        ci = int(c.index)
        pos = np.asarray(c.positions, np.float64)
        r = np.linalg.norm(pos[:, [0, 2]] - pos[:, [0, 2]].mean(0), axis=1)
        m_ref = ref2 == ci
        m_our = our2 == ci
        comps.append({"comp": ci, "verts": int(pos.shape[0]),
                      "tris": int(np.asarray(c.triangles).shape[0]),
                      "bbox": [float(v) for v in (pos.max(0) - pos.min(0))],
                      "centroid": [float(v) for v in pos.mean(0)],
                      "radius_p50_mm": float(np.median(r) * 1000.0),
                      "y_range_mm": [float(pos[:, 1].min() * 1000.0), float(pos[:, 1].max() * 1000.0)],
                      "ref_pixels": int(m_ref.sum()), "our_pixels_b": int(m_our.sum()),
                      "worsen_pixels_seeing_this_ref_comp": int((ref_comp == ci).sum()),
                      "worsen_pixels_from_this_our_comp": int((our_comp == ci).sum()),
                      "ref_mean_rgb": ([float(v) for v in rpx[m_ref].mean(0)]
                                       if m_ref.any() else None),
                      "our_mean_rgb_b": ([float(v) for v in upx[m_our].mean(0)]
                                         if m_our.any() else None)})
    res["components"] = comps

    # ---- 装配对照：控制点 vs rd47 单零件笼 ----
    cage_dir = (infos["b"]["asset"].metadata or {}).get("cage_dir")
    rd = REPO / "tmp" / "rd47" / "shared" / "衣服-裙摆" / "0.8" / "cage.npz"
    asm = {}
    if cage_dir:
        from sru.asset.cage import load_units
        us = load_units(5000, root=Path(cage_dir))
        u = next(x for x in us if x.safe_name == unit_name)
        asm["control_points"] = int(len(u.vertices))
        asm["patches"] = int(len(u.quads))
        asm["cage_dir"] = str(cage_dir)
        if rd.exists():
            z = np.load(rd)
            rv = np.asarray(z["vertices"], np.float64)
            asm["rd47_points"] = int(len(rv))
            asm["control_points_identical"] = bool(
                rv.shape == u.vertices.shape and np.array_equal(rv, np.asarray(u.vertices, np.float64)))
            asm["rd47_quads"] = int(np.asarray(z["quads"]).shape[0])
    res["assembly"] = asm
    # 两个资产里逐分量的点数 / 片数（看减点落在哪个分量上）
    cpts = {}
    for tag in ("a", "b"):
        cd = (infos[tag]["asset"].metadata or {}).get("cage_dir")
        f = Path(cd) / f"{unit_name}.npz" if cd else None
        if f is not None and f.exists():
            d = np.load(f)
            cc = np.asarray(d["cage_comp"], np.int64)
            q = np.asarray(d["quads"], np.int64)
            cpts[tag] = {
                "points": {int(k): int(v) for k, v in zip(*np.unique(cc, return_counts=True))},
                "quads": {int(k): int(v) for k, v in zip(*np.unique(cc[q[:, 0]], return_counts=True))}}
    res["assembly"]["comp_points"] = cpts

    # 单零件资产在同相机下的几何 / 颜色（装配漏没漏东西）
    single = REPO / "tmp" / "rd47" / "shared" / "衣服-裙摆" / "0.8" / "asset.sru"
    if single.exists():
        sasset = read_sru(single)
        sfr, srgb, skeep, _dm, _cm = render_asset(sasset, cam)
        sdepth = np.asarray(sfr.depth, np.float64) / 65536.0
        scov = np.asarray(sfr.depth) != -1
        # 只看我们裙摆类别覆盖的像素（单零件资产只有裙摆）
        m = scov & cov & (infos["b"]["gcat"] == skirt_cat)
        res["assembly"]["single_pixels"] = int(scov.sum())
        res["assembly"]["single_vs_assembled_depth_p50_mm"] = (
            float(np.median(np.abs(sdepth[m] - infos["b"]["gdepth"][m]) * 1000.0)) if m.any() else 0.0)
        res["assembly"]["single_vs_assembled_depth_p95_mm"] = (
            float(np.percentile(np.abs(sdepth[m] - infos["b"]["gdepth"][m]) * 1000.0, 95)) if m.any() else 0.0)
        res["assembly"]["single_vs_assembled_color_1px"] = float(
            E.color_mae_shift(srgb, infos["b"]["rgb"], m, np.asarray(sfr.depth) != -1, radius=1))
        lev_s = (1 << np.asarray(sasset.bake_level_log2, np.int64)).reshape(-1)
        res["assembly"]["level_hist_single"] = {int(k): int(v) for k, v in
                                                zip(*np.unique(lev_s[sfr.patch_id[sfr.patch_id >= 0]],
                                                               return_counts=True))}
        lev_b = infos["b"]["level"][infos["b"]["pid"][cov & (infos["b"]["gcat"] == skirt_cat)]]
        res["assembly"]["level_hist_assembled"] = {int(k): int(v) for k, v in
                                                   zip(*np.unique(lev_b, return_counts=True))}
        res["assembly"]["single_asset"] = str(single)

    # 同一批变差像素在别的资产上（例如把贴图等级上限从 32 放到 64 的重编译）
    res["extra_probe"] = {}
    for tag, path in extra_paths:
        ast = read_sru(path)
        fr2, rgb2, keep2, _dm2, _cm2 = render_asset(ast, cam)
        diff2 = np.abs(rgb2.astype(np.int64) - rrgb.astype(np.int64)).mean(axis=2)
        e_all = diff2[base_m].mean() if base_m.any() else 0.0
        e2 = diff2[ys, xs]
        pid2 = np.asarray(fr2.patch_id, np.int64)
        lev2 = (1 << np.asarray(ast.bake_level_log2, np.int64)).reshape(-1)[pid2[ys, xs]]
        res["extra_probe"][tag] = {
            "asset": str(path), "patches": int(ast.num_patches),
            "skirt_color_px_on_all": float(e_all),
            "on_worsen_mask": float(e2.mean()),
            "on_worsen_same_layer": float(e2[same_layer].mean()) if same_layer.any() else None,
            "on_worsen_cross_layer": float(e2[~same_layer].mean()) if (~same_layer).any() else None,
            "on_worsen_same_layer_ideal_ok": float(e2[same_layer & (ideal_err <= 25.0)].mean())
            if (same_layer & (ideal_err <= 25.0)).any() else None,
            "on_worsen_same_layer_ideal_bad": float(e2[same_layer & (ideal_err > 25.0)].mean())
            if (same_layer & (ideal_err > 25.0)).any() else None,
            "level_hist_on_worsen": {int(k): int(v) for k, v in
                                     zip(*np.unique(lev2, return_counts=True))}}

    (out_dir / "diag.json").write_text(json.dumps(res, indent=1, ensure_ascii=False),
                                       encoding="utf-8")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="M2.52 裙摆颜色变差的逐像素归因")
    ap.add_argument("--a", type=Path, required=True, help="裙摆 1.0 的参照资产")
    ap.add_argument("--b", type=Path, required=True, help="裙摆 0.8 的资产")
    ap.add_argument("--unit", default="skirt_Spring_59_skirt_p0")
    ap.add_argument("--shot", default="full")
    ap.add_argument("--out", type=Path, default=REPO / "tmp" / "m252_diag")
    ap.add_argument("--extra", nargs="+", default=[], metavar="TAG=PATH",
                    help="额外资产（例如把贴图上限放到 64 的那份），只在这些变差像素上比较")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    a = ap.parse_args(argv)
    extra = []
    for item in a.extra:
        tag, _, path = item.partition("=")
        extra.append((tag, Path(path)))
    res = analyze_pair(a.a, a.b, a.unit, a.shot, a.out, a.model, extra)
    print(json.dumps({k: res[k] for k in ("assets", "pixels", "assembly")},
                     indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
