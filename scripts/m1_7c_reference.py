"""M1.7 第三轮：像素中心口径的参考帧，重新判定微面元填充的孔洞率。

用法：
    .venv/Scripts/python.exe scripts/m1_7c_reference.py
    .venv/Scripts/python.exe scripts/m1_7c_reference.py --scenes mingyue_upper --no-images
    .venv/Scripts/python.exe scripts/m1_7c_reference.py --self-check

输出：
    tmp/m1_7c_metrics.json                    全部数字（新/旧两种参考各一份）
    docs/images/m1_7c_<scene>_rim.png         轮廓带放大：新参考轮廓叠加在方案掩码上
    docs/images/m1_7c_<scene>_thin.png        细条部件放大：参考 | 点采样 | C | C+半像素外扩

参考帧有两种口径：
    old = `reference.render_reference_patches`（点采样：采样点落入的像素就算覆盖，
          等于把轮廓向外膨胀约半个像素）；
    new = `reference.render_reference_centers`（像素中心落在真实投影内才算覆盖，
          每片自适应细分成屏幕间距 ≤ spacing 像素的网格，逐三角形做中心的精确判定）。

溟月固定用 `tmp/m1_7_mingyue_5000.sru`（第一轮 `tmp/mingyue_5000.sru` 的冻结副本），
不受资产重新生成的影响。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import m1_7_microquad as base  # noqa: E402
from sru import golden, quantize, reference  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.experimental import microquad as mq  # noqa: E402
from sru.raster import Camera, look_at  # noqa: E402
from sru.scenes import SCENES  # noqa: E402

OUT_IMAGES = ROOT / "docs" / "images"
OUT_JSON = ROOT / "tmp" / "m1_7c_metrics.json"
BUDGET = 2_500_000
SPACING = 0.4

PLANS = [
    ("point(safety3)", dict(rule="point", stitch=False, dilate_q4=0, normal="interp")),
    ("C", dict(rule="exact_interp", stitch=False, dilate_q4=0, normal="interp")),
    ("C+stitch", dict(rule="exact_interp", stitch=True, dilate_q4=0, normal="interp")),
    ("C+d8", dict(rule="exact_interp", stitch=False, dilate_q4=8, normal="interp")),
    ("C+stitch+d8", dict(rule="exact_interp", stitch=True, dilate_q4=8, normal="interp")),
]


# ---------------------------------------------------------------- 场景

def scene_case(name):
    """与 m1_7_microquad.scene_case 相同，但不跑 golden.render（本实验不需要）。"""
    scene = SCENES[name]()
    cam = Camera(width=800, height=600, view=look_at((0.0, 2.2, 4.0), (0, 0, 0)))
    ctrl_q, index, basis = quantize.quantize_scene(scene)
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    view_ctrl = (golden.view_transform(ctrl_q, cam_q.view).astype(np.float64)
                 / (1 << 12))[index]
    return base.Case(name, cam, ctrl_q, index, basis, view_ctrl, None,
                     base.REF_STEPS[name])


def mingyue_cases(preset_names, asset_path=None):
    """溟月三个镜头。asset_path 默认用冻结的旧资产（已有文档/测试的数字依赖它）。"""
    path = ROOT / "tmp" / "m1_7_mingyue_5000.sru" if asset_path is None else Path(asset_path)
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        print("跳过溟月：%s 不存在" % path)
        return []
    asset = read_sru(path)
    ctrl_q = np.asarray(asset.control_points, dtype=np.int64)
    term_idx, term_w, _kmax = golden.build_stencil_terms(
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights)
    C = golden.apply_stencils(ctrl_q, term_idx, term_w,
                              frac_bits=asset.stencil_frac_bits)
    P = C.shape[0]
    index = np.arange(P * 16, dtype=np.int64).reshape(P, 4, 4)
    cases = []
    for preset in preset_names:
        eye, target, fov = base.PRESETS[preset]
        cam = Camera(width=800, height=600, fov_y_deg=fov, view=look_at(eye, target))
        cam_q = quantize.quantize_camera(cam, rate=1.0)
        view_ctrl = (golden.view_transform(C.reshape(P * 16, 3), cam_q.view)
                     .astype(np.float64) / (1 << 12)).reshape(P, 4, 4, 3)
        cases.append(base.Case("mingyue_" + preset, cam, C.reshape(P * 16, 3), index,
                               "bezier", view_ctrl, None, base.REF_STEPS["mingyue"]))
    return cases


# ---------------------------------------------------------------- 掩码工具

def dilate4(mask, r=1):
    out = mask.copy()
    for _ in range(int(r)):
        cur = out.copy()
        out[1:, :] |= cur[:-1, :]
        out[:-1, :] |= cur[1:, :]
        out[:, 1:] |= cur[:, :-1]
        out[:, :-1] |= cur[:, 1:]
    return out


def erode4(mask, r=1):
    return ~dilate4(~mask, r)


def boundary(mask):
    return mask & ~erode4(mask, 1)


def ref_region(ref, accepted):
    """参考覆盖且其最近面片被方案接受（剔除口径与第二轮一致）。

    返回 (区域掩码, 被剔除的像素掩码)。被剔除的像素既不算孔洞、也不算多涂。
    """
    cov = np.asarray(ref["coverage"], dtype=bool)
    rp = np.asarray(ref["patch"], dtype=np.int64)
    ex = ~np.asarray(accepted, dtype=bool)
    safe = np.clip(rp, 0, max(ex.shape[0] - 1, 0))
    bad = cov & (rp >= 0) & ex[safe]
    return cov & ~bad, bad


def rim_split(mask, rc):
    """孔洞 / 多涂按「是否贴着参考轮廓」二分：4 邻域里有参考未覆盖的像素。"""
    bg = ~rc
    nb = bg.copy()
    nb[1:, :] |= bg[:-1, :]
    nb[:-1, :] |= bg[1:, :]
    nb[:, 1:] |= bg[:, :-1]
    nb[:, :-1] |= bg[:, 1:]
    return mask & nb, mask & ~nb


def signed_distance(mask):
    from scipy import ndimage
    din = ndimage.distance_transform_edt(mask)
    dout = ndimage.distance_transform_edt(~mask)
    return din - dout


def thin_mask(rc, size=3):
    """`size x size` 开运算会去掉的部分：3x3 = 宽度 ≤2 像素，5x5 = ≤4 像素。"""
    from scipy import ndimage
    opened = ndimage.binary_opening(rc, structure=np.ones((size, size), dtype=bool))
    return rc & ~opened


def cycles(row):
    """与第一轮 4.1 / 第二轮 9.4 同一个串行模型：顶点 1、四边形 setup 12、像素 1/2。"""
    pix = 1 if row["normal_mode"] == "flat" else 2
    if row["rule"] == "point":
        return int(row["vertices"])
    # 缝合三角形的 setup 也是 12 拍（与第二轮 cycle_model 在 stitch_setup=12 时相同）
    return int(row["vertices"] + row["quads"] * 12 + row["writes"] * pix)


def metrics_for(frame, ref, rc, zone, sd_ref, thin, narrow=None, bad=None):
    """一套（场景，方案，参考口径）的覆盖/深度/多涂三分 + 属性 + 细条 + 偏移。"""
    cov = np.asarray(frame.depth != -1, dtype=bool)
    holes = rc & ~cov
    rim, interior = rim_split(holes, rc)
    seam = interior & zone
    both = rc & cov
    diff_depth = (frame.depth.astype(np.float64) / 65536.0)[both] - \
        np.asarray(ref["depth"])[both]
    n_depth_holes = int((diff_depth > 0.1).sum())
    over = cov & ~rc
    if bad is not None:
        over = over & ~bad
    over_rim, over_other = rim_split(over, rc)
    n_rc = int(rc.sum())
    out = {
        "ref_covered": n_rc,
        "covered": int(cov.sum()),
        "holes": int(holes.sum()),
        "rim_holes": int(rim.sum()),
        "interior_holes": int(interior.sum()),
        "seam_holes": int(seam.sum()),
        "nonseam_holes": int((holes & ~seam).sum()),
        "hole_rate": float(holes.sum()) / max(n_rc, 1),
        "rim_hole_rate": float(rim.sum()) / max(n_rc, 1),
        "interior_hole_rate": float(interior.sum()) / max(n_rc, 1),
        "seam_hole_rate": float(seam.sum()) / max(n_rc, 1),
        "depth_holes": n_depth_holes,
        "depth_hole_rate": float(n_depth_holes) / max(n_rc, 1),
        "overdraw": int(over.sum()),
        "overdraw_rim": int(over_rim.sum()),
        "overdraw_other": int(over_other.sum()),
        "overdraw_rate": float(over.sum()) / max(int(cov.sum()), 1),
        "overdraw_rim_rate": float(over_rim.sum()) / max(int(cov.sum()), 1),
    }
    # 细条命中（只在新参考上统计）
    if thin is None:
        out["thin_pixels"] = 0
        out["thin_hits"] = 0
        out["thin_hit_rate"] = 0.0
        out["rest_hit_rate"] = 0.0
    else:
        n_thin = int(thin.sum())
        rest = rc & ~thin
        out["thin_pixels"] = n_thin
        out["thin_hits"] = int((cov & thin).sum())
        out["thin_hit_rate"] = (float((cov & thin).sum()) / n_thin) if n_thin else 0.0
        out["rest_hit_rate"] = (float((cov & rest).sum()) / int(rest.sum())
                                if int(rest.sum()) else 0.0)
    if narrow is None:
        out["narrow_pixels"] = 0
        out["narrow_hit_rate"] = 0.0
    else:
        n_nar = int(narrow.sum())
        out["narrow_pixels"] = n_nar
        out["narrow_hit_rate"] = (float((cov & narrow).sum()) / n_nar) if n_nar else 0.0
    # 有符号轮廓偏移（相对新参考）
    if sd_ref is not None:
        sd_plan = signed_distance(cov)
        band = np.abs(sd_ref) <= 2.5
        diff = (sd_plan - sd_ref)[band]
        per = max(int(boundary(rc).sum()), 1)
        out["offset_band_pixels"] = int(band.sum())
        out["offset_perimeter"] = per
        out["offset_mean_px"] = float(diff.mean()) if diff.size else 0.0
        out["offset_median_px"] = float(np.median(diff)) if diff.size else 0.0
        out["offset_p10_px"] = float(np.percentile(diff, 10)) if diff.size else 0.0
        out["offset_p90_px"] = float(np.percentile(diff, 90)) if diff.size else 0.0
        out["offset_in_05_per_px"] = float((diff < -0.5).sum()) / per
        out["offset_out_05_per_px"] = float((diff > 0.5).sum()) / per
        out["offset_frac_within_05"] = (float((np.abs(diff) <= 0.5).mean())
                                        if diff.size else 0.0)
        out["offset_hist"] = np.histogram(
            diff, bins=[-4, -1.5, -1.0, -0.5, -0.25, 0.25, 0.5, 1.0, 1.5, 4])[0].tolist()
    return out


# ---------------------------------------------------------------- 主流程

def run_case(case, g_list, spacing, do_images, thin_experiments):
    print("\n=== %s ===" % case.name, flush=True)
    t0 = time.time()
    ref_old = reference.render_reference_patches(case.view_ctrl, case.basis, case.cam,
                                                 steps=case.ref_steps)
    print("旧参考（点采样 %d 步）：%d 像素，%.1fs"
          % (case.ref_steps, ref_old["covered_count"], time.time() - t0), flush=True)
    t0 = time.time()
    ref_new = reference.render_reference_centers(case.view_ctrl, case.basis, case.cam,
                                                 spacing=spacing)
    print("新参考（像素中心，间距 %.2f px）：%d 像素，%d 三角形，最大间距 %.3f px，%.1fs"
          % (spacing, ref_new["covered_count"], ref_new["triangles"],
             ref_new["max_spacing_px"], time.time() - t0), flush=True)

    old_cov = np.asarray(ref_old["coverage"], dtype=bool)
    new_cov = np.asarray(ref_new["coverage"], dtype=bool)
    print("  参考差：旧 %d / 新 %d；旧有新无 %d，新有旧无 %d；新/旧 = %.3f%%"
          % (old_cov.sum(), new_cov.sum(), int((old_cov & ~new_cov).sum()),
             int((new_cov & ~old_cov).sum()),
             100.0 * new_cov.sum() / max(old_cov.sum(), 1)), flush=True)

    rows = []
    frames = {}
    prep_c = prep_s = None
    zone = np.zeros(new_cov.shape, dtype=bool)

    def add(frame, label, g_q4, cfg, prep, ref_info):
        row = {
            "case": case.name, "label": label, "g_q4": int(g_q4),
            "g": g_q4 / 16.0, "dilate_q4": int(cfg["dilate_q4"]),
            "stitched": bool(cfg["stitch"]), "normal_mode": cfg["normal"],
            "rule": cfg["rule"],
            "vertices": int(prep.n_vertices), "quads": int(prep.n_quads),
            "seam_quads": int(prep.qseam.sum()) if getattr(prep, "qseam", None) is not None else 0,
            "writes": int(frame.stats.get("writes", 0)),
            "subpatches": int(prep.stats["subpatches"]),
            "dicer_bits": int(prep.stats["dicer_bits"]),
            "accepted": int(np.asarray(prep.accepted).sum()),
        }
        if cfg["rule"] == "point":
            row["quads"] = 0
            row["seam_quads"] = 0
        row["cycles"] = cycles(row)
        row["budget_ratio"] = row["cycles"] / BUDGET
        row["fill_units"] = int(np.ceil(row["cycles"] / BUDGET))
        for kind, (ref, rc, sd_ref, thin_, narrow_, bad_) in ref_info.items():
            row[kind] = metrics_for(frame, ref, rc, zone, sd_ref, thin_, narrow_, bad_)
            if kind == "new":
                m = reference.compare_render(
                    frame.depth, frame.patch_id, frame.u_q16, frame.v_q16,
                    frame.normal, ref,
                    exclude_patches=~np.asarray(prep.accepted, dtype=bool))
                for k in ("normal_angle_median", "normal_angle_p999",
                          "uv_texel_median", "uv_texel_p999", "attr_pixels",
                          "depth_abs_median"):
                    if k in m:
                        row["new"][k] = float(m[k])
        rows.append(row)
        return row

    prep0 = mq.prepare(case.ctrl_q, case.index, case.basis, case.cam_q,
                       mq.density_safety(3, 16))
    f0 = mq.render_prepared(prep0, rule="point")
    print("点采样基线：顶点 %d 写入 %d" % (prep0.n_vertices, f0.stats["writes"]), flush=True)
    frames[0] = {"point(safety3)": (f0, prep0)}

    absd = np.asarray(prep0.accepted, bool)
    rc_old, bad_old = ref_region(ref_old, absd)
    rc_new, bad_new = ref_region(ref_new, absd)
    print("  剔除口径：旧参考排除 %d → %d；新参考排除 %d → %d"
          % (int(bad_old.sum()), int(rc_old.sum()), int(bad_new.sum()),
             int(rc_new.sum())), flush=True)
    sd_new = signed_distance(rc_new)
    thin_new = thin_mask(rc_new, 3)
    narrow_new = thin_mask(rc_new, 5)
    print("  细条：≤2px %d 像素（%.2f%%），≤4px %d 像素"
          % (int(thin_new.sum()), 100.0 * thin_new.sum() / max(int(rc_new.sum()), 1),
             int(narrow_new.sum())), flush=True)
    ref_info = {
        "old": (ref_old, rc_old, None, None, None, bad_old),
        "new": (ref_new, rc_new, sd_new, thin_new, narrow_new, bad_new),
    }

    r = add(f0, "point(safety3)", 0, PLANS[0][1], prep0, ref_info)
    print("  point(safety3) 新口径：孔洞 %d (%.4f%%) 轮廓 %d 内部 %d | 多涂 %.3f%% 细条命中 %.1f%%"
          % (r["new"]["holes"], r["new"]["hole_rate"] * 100, r["new"]["rim_holes"],
             r["new"]["interior_holes"], r["new"]["overdraw_rate"] * 100,
             r["new"]["thin_hit_rate"] * 100), flush=True)

    for g_q4 in g_list:
        t0 = time.time()
        prep_c = mq.prepare(case.ctrl_q, case.index, case.basis, case.cam_q,
                            mq.density_from_g(g_q4))
        prep_s = mq.prepare(case.ctrl_q, case.index, case.basis, case.cam_q,
                            mq.density_from_g(g_q4))
        info = mq.stitch_prepared(prep_s)
        zone = _tri_zone(prep_s)
        print("g=%.1f prepare %.1fs 子片 %d 顶点 %d 四边形 %d(+%d) 位宽 %d"
              % (g_q4 / 16.0, time.time() - t0, prep_c.subpatches, prep_c.n_vertices,
                 prep_c.n_quads, info["triangles"], prep_c.stats["dicer_bits"]), flush=True)
        g_frames = {}
        for label, cfg in PLANS[1:]:
            prep = prep_s if cfg["stitch"] else prep_c
            fr = mq.render_prepared(prep, rule=cfg["rule"],
                                    normal_mode=cfg["normal"],
                                    dilate_q4=cfg["dilate_q4"])
            row = add(fr, label, g_q4, cfg, prep, ref_info)
            g_frames[label] = (fr, prep)
            n, o = row["new"], row["old"]
            print("   %-13s 写入 %7d | 新 孔 %.4f%% (轮 %4d 内 %3d 缝 %2d) 多涂 %.3f%% 深度 %.4f%% "
                  "细条 %.1f%% | 旧 孔 %.4f%% (轮 %4d) 周期 %7d 单元 %d"
                  % (label, row["writes"], n["hole_rate"] * 100, n["rim_holes"],
                     n["interior_holes"], n["seam_holes"], n["overdraw_rate"] * 100,
                     n["depth_hole_rate"] * 100, n["thin_hit_rate"] * 100,
                     o["hole_rate"] * 100, o["rim_holes"], row["cycles"],
                     row["fill_units"]), flush=True)
        if thin_experiments and g_q4 == 64 and case.name in ("mingyue_upper", "mingyue_face"):
            for ratio in (32, 64, 128):
                for gq in (4, 8):
                    fr = mq.render_prepared(prep_s, rule="exact_interp",
                                            dilate_q4=0, grazing_q4=gq,
                                            grazing_ratio_q8=ratio)
                    cfg = dict(rule="exact_interp", stitch=True, dilate_q4=0,
                               normal="interp")
                    label = "C+stitch+graze%d/r%d" % (gq, ratio)
                    row = add(fr, label, g_q4, cfg, prep_s, ref_info)
                    n = row["new"]
                    print("   %-22s 写入 %7d | 新 孔 %.4f%% (轮 %4d 内 %3d) 多涂 %.3f%% 细条 %.1f%% 周期 %7d 单元 %d"
                          % (label, row["writes"], n["hole_rate"] * 100, n["rim_holes"],
                             n["interior_holes"], n["overdraw_rate"] * 100,
                             n["thin_hit_rate"] * 100, row["cycles"], row["fill_units"]),
                          flush=True)
                    g_frames[label] = (fr, prep_s)
        frames[g_q4] = g_frames

    if do_images:
        make_images(case, ref_new, rc_new, thin_new, narrow_new, frames, spacing,
                    bad_new)
    refstats = {
        "case": case.name,
        "old": {"covered": int(old_cov.sum()), "excluded": int(bad_old.sum()),
                "region": int(rc_old.sum()), "steps": int(case.ref_steps)},
        "new": {"covered": int(new_cov.sum()), "excluded": int(bad_new.sum()),
                "region": int(rc_new.sum()), "spacing": spacing,
                "triangles": int(ref_new["triangles"]),
                "samples": int(ref_new["samples"]),
                "edge_px_median": ref_new["edge_px_median"],
                "edge_px_p999": ref_new["edge_px_p999"],
                "edge_px_max": ref_new["edge_px_max"],
                "thin_pixels": int(thin_new.sum()),
                "narrow_pixels": int(narrow_new.sum()),
                "perimeter": int(boundary(rc_new).sum())},
        "old_only": int((old_cov & ~new_cov).sum()),
        "new_only": int((new_cov & ~old_cov).sum()),
    }
    return rows, refstats


def _tri_zone(prep, dil=1):
    """缝合三角形的包围盒并集（膨胀 dil 像素）——接缝带。"""
    H, W = prep.height, prep.width
    zone = np.zeros((H, W), dtype=bool)
    idx = np.nonzero(prep.qseam)[0]
    if idx.size == 0:
        return zone
    for k in range(0, idx.size, 4096):
        ids = idx[k:k + 4096]
        xq = np.stack([prep.vx[prep.q0[ids]], prep.vx[prep.q1[ids]],
                       prep.vx[prep.q2[ids]]], axis=1) // 16
        yq = np.stack([prep.vy[prep.q0[ids]], prep.vy[prep.q1[ids]],
                       prep.vy[prep.q2[ids]]], axis=1) // 16
        for j in range(ids.size):
            x0, x1 = int(xq[j].min()), int(xq[j].max())
            y0, y1 = int(yq[j].min()), int(yq[j].max())
            zone[max(0, y0):y1 + 1, max(0, x0):x1 + 1] = True
    return dilate4(zone, dil) if dil else zone


# ---------------------------------------------------------------- 图

def _mask_panel(cov, rc, kind="mask", bad=None):
    from PIL import Image  # noqa: F401
    img = np.zeros((rc.shape[0], rc.shape[1], 3), dtype=np.uint8)
    if kind == "ref":
        img[rc] = (235, 235, 235)
        return img
    img[cov] = (70, 70, 70)
    # 先画参考轮廓，再画孔洞/多涂：轮廓上的孔洞与多涂要盖住绿线，否则会被绿线藏起来
    img[boundary(rc)] = (40, 220, 120)
    over = cov & ~rc
    if bad is not None:
        over = over & ~bad
    img[over] = (230, 210, 50)
    img[rc & ~cov] = (235, 50, 50)
    return img


def _crop_center(mask, wh=(80, 60), margin=0):
    ww, hh = wh
    ii = np.cumsum(np.cumsum(mask.astype(np.int64), axis=0), axis=1)
    tot = ii[hh:, ww:] - ii[:-hh, ww:] - ii[hh:, :-ww] + ii[:-hh, :-ww]
    if margin:
        # 只考虑离画面边缘至少 margin 像素的窗口（避开画面边框）
        tot[:margin, :] = 0
        tot[-margin:, :] = 0
        tot[:, :margin] = 0
        tot[:, -margin:] = 0
    k = int(np.argmax(tot))
    yy, xx = divmod(k, tot.shape[1])
    return yy + hh // 2, xx + ww // 2, int(tot[yy, xx])


def _save_row(panels, path, scale=4):
    from PIL import Image, ImageDraw
    imgs = [Image.fromarray(np.asarray(img)).resize(
        (np.asarray(img).shape[1] * scale, np.asarray(img).shape[0] * scale),
        Image.NEAREST) for img, _lab in panels]
    out = Image.new("RGB", (sum(i.width for i in imgs), imgs[0].height), (0, 0, 0))
    dr = ImageDraw.Draw(out)
    x = 0
    for im, (_img, lab) in zip(imgs, panels):
        out.paste(im, (x, 0))
        tw = dr.textlength(lab)
        dr.rectangle([x, 0, x + tw + 6, 14], fill=(0, 0, 0))
        dr.text((x + 3, 2), lab, fill=(255, 255, 255))
        x += im.width
    out.save(path)
    print("  图：", path)


def make_images(case, ref_new, rc_new, thin_new, narrow_new, frames, spacing, bad=None):
    from PIL import Image  # noqa: F401
    OUT_IMAGES.mkdir(parents=True, exist_ok=True)
    g4 = frames.get(64) or {}
    g0 = frames.get(0) or {}
    if not g4:
        return

    def frame_of(label):
        item = g4.get(label) or g0.get(label)
        return item[0] if item else None

    # 1) 轮廓带放大：新参考轮廓叠加在方案掩码上
    fr_c = frame_of("C")
    if fr_c is None:
        return
    cov_c = np.asarray(fr_c.depth != -1, dtype=bool)
    over_c = cov_c & ~rc_new
    if bad is not None:
        over_c = over_c & ~bad
    if rc_new.sum() < 0.95 * rc_new.size:
        target = (rc_new & ~cov_c) | over_c
    else:
        # 取景把画面填满（脸部特写）时参考没有轮廓：改为对准「点采样漏掉的像素」
        target = np.zeros_like(rc_new)
        for lab in ("point(safety3)", "C"):
            fr = frame_of(lab)
            if fr is not None:
                target |= rc_new & ~np.asarray(fr.depth != -1, dtype=bool)
    cy, cx, _ = _crop_center(target, (80, 60))
    hh, ww = 60, 80
    y0 = max(0, min(rc_new.shape[0] - hh, cy - hh // 2))
    x0 = max(0, min(rc_new.shape[1] - ww, cx - ww // 2))
    panels = []
    for lab, short in (("point(safety3)", "point(safety3)"),
                       ("C", "C g=4"), ("C+stitch", "C+stitch g=4"), ("C+d8", "C+d8")):
        fr = frame_of(lab)
        if fr is None:
            continue
        cov = np.asarray(fr.depth != -1, dtype=bool)
        img = _mask_panel(cov, rc_new, "mask", bad)[y0:y0 + hh, x0:x0 + ww]
        lab_txt = ("%s red=hole yellow=over green=ref" % short
                   if lab == "point(safety3)" else short)
        panels.append((img, lab_txt))
    if panels:
        _save_row(panels, OUT_IMAGES / ("m1_7c_%s_rim.png" % case.name), scale=4)

    # 2) 细条放大：参考 | 点采样 | C | C+d8
    if int(thin_new.sum()) < 20:
        return
    cy, cx, cnt = _crop_center(narrow_new, (40, 30), margin=20)
    if cnt < 6:
        return
    # 把裁剪窗对准窄条本身的质心（窗口中心可能偏到边角）
    sub = narrow_new[max(0, cy - 15):cy + 16, max(0, cx - 20):cx + 21]
    ys_, xs_ = np.nonzero(sub)
    if ys_.size:
        cy = max(0, cy - 15) + int(round(float(ys_.mean())))
        cx = max(0, cx - 20) + int(round(float(xs_.mean())))
    print("  细条窗口中心 (%d,%d)：≤4px %d 像素，其中 ≤2px %d 像素"
          % (cy, cx, cnt, int(thin_new[cy - 15:cy + 16, cx - 20:cx + 21].sum())),
          flush=True)
    hh, ww = 30, 40
    y0 = max(0, min(rc_new.shape[0] - hh, cy - hh // 2))
    x0 = max(0, min(rc_new.shape[1] - ww, cx - ww // 2))
    panels = []
    sub_thin = thin_new[y0:y0 + hh, x0:x0 + ww]
    sub_narrow = narrow_new[y0:y0 + hh, x0:x0 + ww]
    sub_ref = rc_new[y0:y0 + hh, x0:x0 + ww]
    sub_bad = bad[y0:y0 + hh, x0:x0 + ww] if bad is not None else None
    img = _mask_panel(sub_ref, sub_ref, "ref")
    img[sub_narrow] = (60, 120, 220)
    img[sub_thin] = (235, 80, 235)
    panels.append((img, "reference magenta<=2px blue<=4px"))
    for lab, short in (("point(safety3)", "point(safety3)"),
                       ("C", "C g=4"), ("C+d8", "C+d8")):
        fr = frame_of(lab)
        if fr is None:
            continue
        cov = np.asarray(fr.depth != -1, dtype=bool)[y0:y0 + hh, x0:x0 + ww]
        img = _mask_panel(cov, sub_ref, "mask", sub_bad)
        img[cov & sub_thin] = (120, 235, 120)
        lab_txt = ("%s green=thin hit" % short if lab == "point(safety3)"
                   else short)
        panels.append((img, lab_txt))
    if len(panels) > 1:
        _save_row(panels, OUT_IMAGES / ("m1_7c_%s_thin.png" % case.name), scale=10)


# ---------------------------------------------------------------- 自检

def self_check(spacing=SPACING):
    print("\n=== 自检 1：解析圆盘（半径 120 px，像素中心判定）===")
    W, H = 800, 600
    cx, cy, r = 301.37, 199.81, 120.0
    yy, xx = np.mgrid[0:H, 0:W]
    d = np.hypot(xx + 0.5 - cx, yy + 0.5 - cy)
    ana = d <= r
    out = {"disk": {"analytic_pixels": int(ana.sum())}}
    print("解析中心覆盖 %d 像素" % int(ana.sum()))
    for n in (180, 720, 2880):
        th = 0.13 + np.arange(n + 1) * (2 * np.pi / n)
        rim = np.stack([cx + r * np.cos(th), cy + r * np.sin(th)], axis=1)
        tris = np.stack([np.broadcast_to(np.array([[cx, cy]]), (n, 2)),
                         rim[:-1], rim[1:]], axis=1)
        m = reference.rasterize_center(tris, W, H)
        sag = r * (1 - np.cos(np.pi / n))
        out["disk"]["%d_gon" % n] = {
            "sag_px": float(sag), "pixels": int(m.sum()),
            "diff": int(m.sum() - ana.sum()),
            "extra": int((m & ~ana).sum()), "missing": int((ana & ~m).sum())}
        print("  %4d 边形（弦高 %.2e px）：%d，差 %+d（多 %d 少 %d）"
              % (n, sag, int(m.sum()), int(m.sum() - ana.sum()),
                 int((m & ~ana).sum()), int((ana & ~m).sum())))
    for sp in (0.5, 0.25, 0.1):
        g = np.arange(-r, r + 1e-9, sp)
        gx, gy = np.meshgrid(g, g)
        ins = gx * gx + gy * gy <= r * r
        px = np.floor(cx + gx[ins]).astype(int)
        py = np.floor(cy + gy[ins]).astype(int)
        ok = (px >= 0) & (px < W) & (py >= 0) & (py < H)
        m = np.zeros((H, W), bool)
        m[py[ok], px[ok]] = True
        out["disk"]["point_%.2f" % sp] = {
            "pixels": int(m.sum()), "diff": int(m.sum() - ana.sum()),
            "rate": float(m.sum() - ana.sum()) / ana.sum()}
        print("  点采样间距 %.2f px：%d，差 %+d（%+.3f%%）"
              % (sp, int(m.sum()), int(m.sum() - ana.sum()),
                 100.0 * (m.sum() - ana.sum()) / ana.sum()))
    print("\n=== 自检 2：参考帧随细分间距收敛（溟月上半身）===")
    cases = mingyue_cases(["upper"])
    if cases:
        case = cases[0]
        masks = {}
        for sp in (0.8, 0.4, 0.2):
            t0 = time.time()
            ref = reference.render_reference_centers(case.view_ctrl, case.basis,
                                                     case.cam, spacing=sp,
                                                     want_attributes=False)
            masks[sp] = np.asarray(ref["coverage"], bool)
            out.setdefault("convergence", {})["spacing_%.1f" % sp] = {
                "pixels": int(masks[sp].sum()), "triangles": int(ref["triangles"]),
                "seconds": round(time.time() - t0, 1)}
            print("  间距 %.1f px：%d 像素，%d 三角形，%.1f s"
                  % (sp, int(masks[sp].sum()), ref["triangles"], time.time() - t0),
                  flush=True)
        for a, b in ((0.8, 0.4), (0.4, 0.2)):
            diff = int((masks[a] ^ masks[b]).sum())
            out["convergence"]["diff_%.1f_%.1f" % (a, b)] = diff
            print("  差值 %.1f vs %.1f：%d 像素（%.4f%%）"
                  % (a, b, diff, 100.0 * diff / max(int(masks[b].sum()), 1)), flush=True)
    return out


# ---------------------------------------------------------------- 主函数

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="*", default=None,
                    help="teapot torus mingyue_full mingyue_upper mingyue_face")
    ap.add_argument("--g", nargs="*", type=float, default=[2.0, 3.0, 4.0])
    ap.add_argument("--spacing", type=float, default=SPACING)
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--no-thin", action="store_true", help="不做细窄四边形外扩的附加实验")
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--asset", default=None,
                    help="溟月资产路径（默认 tmp/m1_7_mingyue_5000.sru）")
    ap.add_argument("--json", type=Path, default=OUT_JSON)
    args = ap.parse_args(argv)
    g_list = [int(round(g * 16)) for g in args.g]

    payload = {"spacing": args.spacing, "budget": BUDGET, "rows": [],
               "refs": [], "self_check": None}
    if args.self_check:
        payload["self_check"] = self_check(args.spacing)
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                             encoding="utf-8")

    if args.no_images:
        global make_images
        make_images = lambda *a, **k: None

    wanted = args.scenes
    cases = []
    if wanted is None or "teapot" in wanted:
        cases.append(scene_case("teapot"))
    if wanted is None or "torus" in wanted:
        cases.append(scene_case("torus"))
    if wanted is None or any(s.startswith("mingyue") for s in wanted):
        presets = ["full", "upper", "face"]
        if wanted is not None:
            presets = [s.split("_", 1)[1] for s in wanted if s.startswith("mingyue")]
        cases.extend(mingyue_cases(presets, asset_path=args.asset))

    all_rows = []
    refstats = []
    for case in cases:
        rows, rstat = run_case(case, g_list, args.spacing,
                               not args.no_images, not args.no_thin)
        all_rows.extend(rows)
        refstats.append(rstat)
    payload["rows"] = all_rows
    payload["refs"] = refstats
    print_summary(all_rows)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                         encoding="utf-8")
    print("\n数字：", args.json)
    return 0


def print_summary(rows):
    for case in sorted({r["case"] for r in rows}):
        print("\n--- %s ---" % case)
        print("%-22s %3s %7s %8s %7s %7s %6s %6s %6s %7s %6s %7s %6s %5s %6s"
              % ("方案", "g", "顶点", "写入", "新孔%", "轮廓%", "内部%", "接缝%",
                 "多涂%", "深度孔%", "细条%", "旧孔%", "偏移px", "单元", "法线°"))
        for r in rows:
            if r["case"] != case:
                continue
            n, o = r["new"], r["old"]
            print("%-22s %3.0f %7d %8d %7.4f %7.4f %6.3f %6.3f %6.3f %7.4f %6.2f %7.4f %6.2f %5d %6.3f"
                  % (r["label"], r["g"], r["vertices"], r["writes"],
                     n["hole_rate"] * 100, n["rim_hole_rate"] * 100,
                     n["interior_hole_rate"] * 100, n["seam_hole_rate"] * 100,
                     n["overdraw_rate"] * 100, n["depth_hole_rate"] * 100,
                     n["thin_hit_rate"] * 100, o["hole_rate"] * 100,
                     n.get("offset_mean_px", 0.0), r["fill_units"],
                     n.get("normal_angle_median", 0.0)))


if __name__ == "__main__":
    raise SystemExit(main())
