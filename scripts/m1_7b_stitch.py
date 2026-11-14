"""M1.7 第二轮：接缝缝合（stitch）的实测脚本。

用法：
    .venv/Scripts/python.exe scripts/m1_7b_stitch.py
    .venv/Scripts/python.exe scripts/m1_7b_stitch.py --scenes mingyue_upper --no-images
    .venv/Scripts/python.exe scripts/m1_7b_stitch.py --g 2 3 4

输出：
    tmp/m1_7b_metrics.json                      全部数字
    docs/images/m1_7b_<scene>_compare.png        C 不外扩 | C 0.5px 外扩 | C+缝合
    docs/images/m1_7b_<scene>_seams.png          接缝孔 / 非接缝孔 / 缝合条带 / 多涂
    docs/images/m1_7b_<scene>_zoom.png           同一区域的 4 倍放大

溟月用 `tmp/m1_7_mingyue_5000.sru`（第一轮 `tmp/mingyue_5000.sru` 的冻结副本），
这样资产被别的代理重新生成也不影响两轮的可比性。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import m1_7_microquad as base  # noqa: E402  复用 Case/scene_case/参考帧/画图工具
from sru import golden, quantize, reference, zbuffer  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.experimental import microquad as mq  # noqa: E402
from sru.raster import Camera, look_at  # noqa: E402

OUT_IMAGES = ROOT / "docs" / "images"
OUT_JSON = ROOT / "tmp" / "m1_7b_metrics.json"
BUDGET = 2_500_000

PLAN = [
    ("C", dict(stitch=False, dilate_q4=0, normal="interp")),
    ("C+stitch", dict(stitch=True, dilate_q4=0, normal="interp")),
    ("C+d8", dict(stitch=False, dilate_q4=8, normal="interp")),
    ("C+stitch+d8", dict(stitch=True, dilate_q4=8, normal="interp")),
    ("C+d8 flat", dict(stitch=False, dilate_q4=8, normal="flat")),
    ("C+stitch+d8 flat", dict(stitch=True, dilate_q4=8, normal="flat")),
]


def mingyue_cases(presets):
    path = ROOT / "tmp" / "m1_7_mingyue_5000.sru"
    if not path.exists():
        print("跳过溟月：%s 不存在" % path)
        return []
    asset = base.read_sru_compat(path)
    ctrl_q = np.asarray(asset.control_points, dtype=np.int64)
    term_idx, term_w, _kmax = golden.build_stencil_terms(
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights)
    C = golden.apply_stencils(ctrl_q, term_idx, term_w, frac_bits=asset.stencil_frac_bits)
    P = C.shape[0]
    index = np.arange(P * 16, dtype=np.int64).reshape(P, 4, 4)
    cases = []
    for preset in presets:
        eye, target, fov = base.PRESETS[preset]
        cam = Camera(width=800, height=600, fov_y_deg=fov, view=look_at(eye, target))
        cam_q = quantize.quantize_camera(cam, rate=1.0)
        view_ctrl = (golden.view_transform(C.reshape(P * 16, 3), cam_q.view).astype(np.float64)
                     / (1 << 12)).reshape(P, 4, 4, 3)
        gframe = golden.render_stencil(
            ctrl_q, asset.patch_neighbors, asset.patch_row_template,
            asset.patch_row_local, asset.stencil_weights, cam_q,
            stencil_frac_bits=int(asset.stencil_frac_bits),
            double_sided=np.asarray(asset.patch_double_sided),
            flip=np.asarray(asset.patch_flip))
        cases.append(base.Case("mingyue_" + preset, cam, C.reshape(P * 16, 3), index,
                               "bezier", view_ctrl, gframe, base.REF_STEPS["mingyue"]))
    return cases


def dilate_mask(mask, r):
    out = mask.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy == 0 and dx == 0:
                continue
            out |= np.roll(np.roll(mask, dy, axis=0), dx, axis=1)
    return out


def tri_bbox_zone(prep, dil=2):
    """缝合三角形的包围盒并集（再膨胀 dil 像素）——「接缝带」。"""
    H, W = prep.height, prep.width
    zone = np.zeros((H, W), dtype=bool)
    idx = np.nonzero(prep.qseam)[0]
    if idx.size == 0:
        return zone
    xs_all = prep.vx[:, None]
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
    del xs_all
    if dil:
        zone = dilate_mask(zone, dil)
    return zone


def seam_normal_stats(prep):
    """公共参数点上两侧法线的夹角（度）。这是真正的接缝法线不连续量。"""
    pair = getattr(prep, "seam_pairs", None)
    if pair is None:
        return {}
    a, b = pair
    if a.size == 0:
        return {}
    n1 = np.stack([prep.vnx[a], prep.vny[a], prep.vnz[a]], axis=1).astype(np.float64)
    n2 = np.stack([prep.vnx[b], prep.vny[b], prep.vnz[b]], axis=1).astype(np.float64)
    ok = (np.abs(n1).sum(axis=1) > 0) & (np.abs(n2).sum(axis=1) > 0)
    if not bool(ok.any()):
        return {}
    n1, n2 = n1[ok], n2[ok]
    n1 /= np.maximum(np.linalg.norm(n1, axis=1, keepdims=True), 1e-12)
    n2 /= np.maximum(np.linalg.norm(n2, axis=1, keepdims=True), 1e-12)
    ang = np.degrees(np.arccos(np.clip((n1 * n2).sum(axis=1), -1.0, 1.0)))
    return {
        "seam_normal_pairs": int(ang.size),
        "seam_normal_median": float(np.median(ang)),
        "seam_normal_p90": float(np.percentile(ang, 90.0)),
        "seam_normal_p99": float(np.percentile(ang, 99.0)),
        "seam_normal_max": float(ang.max()),
    }


def cycle_model(row, stitch_setup=12):
    """与第一轮同一个串行模型：顶点 1 拍、四边形 setup 12 拍、像素 1/2 拍。

    缝合三角形已经计入 `quads` 和 `writes`（每像素成本与四边形相同），所以基式是
    `vertices + quads*12 + writes*pix`；如果给三角形专用路径按 8 拍算，减掉
    `seam_quads*(12-stitch_setup)`。normal_mode="flat" 时每像素 1 拍（法线取最近
    角点，不做插值+归一化），否则 2 拍（M1.4 的块浮点 + rsqrt 归一化）。
    """
    pix = 1 if row.get("normal_mode") == "flat" else 2
    cyc = row["vertices"] + row["quads"] * 12 + row["writes"] * pix
    cyc -= row["seam_quads"] * (12 - int(stitch_setup))
    return int(cyc)


def run_case(case, g_list, collect_images):
    print("\n=== %s ===" % case.name, flush=True)
    t0 = time.time()
    ref = reference.render_reference_patches(case.view_ctrl, case.basis, case.cam,
                                             steps=case.ref_steps)
    print("参考帧：%d 像素覆盖，%.1fs" % (ref["covered_count"], time.time() - t0), flush=True)
    raw_cov = np.asarray(ref["coverage"], dtype=bool)
    rows = []
    images = {}

    def add(prep, frame, label, g_q4, dilate, stitched, seam_info, zone,
            normal_mode="interp", is_point=False, seam_norm=None):
        ex = ~np.asarray(prep.accepted, dtype=bool)
        rp = np.asarray(ref["patch"], dtype=np.int64)
        safe = np.clip(rp, 0, max(ex.shape[0] - 1, 0))
        ex_px = raw_cov & ex[safe]
        rc = raw_cov & ~ex_px
        holes = rc & (frame.depth == -1)
        cov = np.asarray(frame.depth != -1, dtype=bool)
        # 参考轮廓外一圈：孔洞的 4 邻域里有「参考未覆盖」的像素
        bg = ~rc
        bg_nb = bg.copy()
        bg_nb[1:, :] |= bg[:-1, :]
        bg_nb[:-1, :] |= bg[1:, :]
        bg_nb[:, 1:] |= bg[:, :-1]
        bg_nb[:, :-1] |= bg[:, 1:]
        rim = holes & bg_nb
        interior = holes & ~bg_nb
        d = np.where(cov, frame.depth, 0)
        ref_d = np.asarray(ref["depth"])
        both = rc & cov
        dh = both & ((d.astype(np.float64) / 65536.0 - ref_d) > 0.1)
        over = cov & ~raw_cov
        seam_h = interior & zone
        row = {
            "case": case.name, "label": label, "g": g_q4 / 16.0, "g_q4": int(g_q4),
            "dilate_q4": int(dilate), "stitched": bool(stitched),
            "normal_mode": normal_mode,
            "vertices": int(prep.n_vertices), "quads": int(prep.n_quads),
            "seam_quads": int(prep.qseam.sum()),
            "writes": int(frame.stats.get("writes", 0)),
            "seam_writes": int(frame.stats.get("seam_writes", 0)),
            "seam_pixels": int(frame.stats.get("seam_pixels", 0)),
            "covered": int(cov.sum()), "ref_covered": int(rc.sum()),
            "holes": int(holes.sum()),
            "rim_holes": int(rim.sum()),
            "interior_holes": int(interior.sum()),
            "seam_holes": int(seam_h.sum()),
            "nonseam_holes": int((holes & ~seam_h).sum()),
            "depth_holes": int(dh.sum()),
            "seam_depth_holes": int((dh & zone).sum()),
            "hole_rate": float(holes.sum()) / max(int(rc.sum()), 1),
            "rim_hole_rate": float(rim.sum()) / max(int(rc.sum()), 1),
            "interior_hole_rate": float(interior.sum()) / max(int(rc.sum()), 1),
            "seam_hole_rate": float(seam_h.sum()) / max(int(rc.sum()), 1),
            "depth_hole_rate": float(dh.sum()) / max(int(rc.sum()), 1),
            "overdraw": int(over.sum()),
            "overdraw_rate": float(over.sum()) / max(int(cov.sum()), 1),
            "subpatches": int(prep.stats["subpatches"]),
            "dicer_bits": int(prep.stats["dicer_bits"]),
            "_is_point": bool(is_point),
            "discarded": int(prep.stats["discarded"]),
            "undersampled": int(prep.stats["undersampled_patches"]),
        }
        row["seam_pixels"] = int(frame.stats.get("seam_pixels", 0))
        if stitched:
            row["stitch"] = dict(seam_info or prep.stitch)
        if is_point:
            # 点采样：周期全在采样流水线（每拍 1 点），没有填充单元
            row["quads"] = 0
            row["seam_quads"] = 0
            row["seam_writes"] = 0
            row["cycles"] = row["vertices"]
        else:
            row["cycles"] = cycle_model(row)
        row["budget_ratio"] = row["cycles"] / BUDGET
        row["fill_units"] = int(np.ceil(row["cycles"] / BUDGET))
        m = reference.compare_render(frame.depth, frame.patch_id, frame.u_q16,
                                     frame.v_q16, frame.normal, ref,
                                     exclude_patches=~np.asarray(prep.accepted, dtype=bool))
        for k in ("normal_angle_median", "normal_angle_p999", "uv_texel_median",
                  "uv_texel_p999", "attr_pixels", "depth_abs_median"):
            if k in m:
                row[k] = float(m[k])
        hits = zbuffer.pixel_hit_stats(frame.emit_pixels)
        row["hit_rate_lag1"] = float(hits["hit_rate_lag1"])
        if seam_norm:
            row.update(seam_norm)
        rows.append(row)
        return row

    # --- 点采样基线 ---
    prep0 = mq.prepare(case.ctrl_q, case.index, case.basis, case.cam_q,
                       mq.density_safety(3, 16))
    f0 = mq.render_prepared(prep0, rule="point")
    add(prep0, f0, "point(safety3)", 0, 0, False, None, np.zeros_like(raw_cov),
        is_point=True, seam_norm=None)
    print("基线：顶点 %d 写入 %d 孔洞 %.4f%%"
          % (prep0.n_vertices, f0.stats["writes"], rows[-1]["hole_rate"] * 100), flush=True)

    for g_q4 in g_list:
        t0 = time.time()
        prep_c = mq.prepare(case.ctrl_q, case.index, case.basis, case.cam_q,
                            mq.density_from_g(g_q4))
        prep_s = mq.prepare(case.ctrl_q, case.index, case.basis, case.cam_q,
                            mq.density_from_g(g_q4))
        info = mq.stitch_prepared(prep_s)
        seam_norm = seam_normal_stats(prep_s)
        zone = tri_bbox_zone(prep_s, 1)
        print("g=%.1f prepare %.1fs 子片 %d 顶点 %d 四边形 %d(+%d 缝合) 位宽 %d 接口 %d"
              % (g_q4 / 16.0, time.time() - t0, prep_c.subpatches, prep_c.n_vertices,
                 prep_c.n_quads, info["triangles"], prep_c.stats["dicer_bits"],
                 info["interfaces"]), flush=True)
        images[g_q4] = (prep_c, prep_s, zone, {})
        frames_for_images = images[g_q4][3]
        for label, cfg in PLAN:
            prep = prep_s if cfg["stitch"] else prep_c
            fr = mq.render_prepared(prep, rule="exact_interp",
                                    normal_mode=cfg["normal"],
                                    dilate_q4=cfg["dilate_q4"])
            if label in ("C", "C+d8", "C+stitch"):
                frames_for_images[label] = fr
            row = add(prep, fr, label, g_q4, cfg["dilate_q4"], cfg["stitch"],
                      info if cfg["stitch"] else None, zone, cfg["normal"],
                      seam_norm=seam_norm)
            print("   %-14s 写入 %8d 覆盖 %7d 孔洞 %5d (%.4f%%) 轮廓孔 %4d "
                  "内部孔 %3d 接缝孔 %2d 多涂 %5d 周期 %8d 单元 %d"
                  % (label, row["writes"], row["covered"], row["holes"],
                     row["hole_rate"] * 100, row["rim_holes"],
                     row["interior_holes"], row["seam_holes"], row["overdraw"],
                     row["cycles"], row["fill_units"]), flush=True)
    return rows, ref, images


def _shade(frame):
    return np.asarray(frame.color, dtype=np.uint8).copy()


def _mask_panel(frame, ref, zone, accept, kind):
    h, w = frame.height, frame.width
    cov = np.asarray(frame.depth != -1, dtype=bool)
    ex = ~np.asarray(accept, dtype=bool)
    raw = np.asarray(ref["coverage"], dtype=bool)
    rp = np.asarray(ref["patch"], dtype=np.int64)
    safe = np.clip(rp, 0, max(ex.shape[0] - 1, 0))
    rc = raw & ~(raw & ex[safe])
    img = np.zeros((h, w, 3), dtype=np.uint8)
    if kind == "shade":
        return _shade(frame)
    img[cov] = (70, 70, 70)
    holes = rc & ~cov
    img[holes & zone] = (235, 50, 50)
    img[holes & ~zone] = (40, 110, 235)
    img[cov & ~raw] = (230, 210, 50)
    if kind == "seam":
        sm = np.asarray(frame.seam_mask, dtype=bool)
        img[cov & sm] = (40, 220, 120)
    return img


def make_images(name, ref, images, accept_by_g):
    from PIL import Image
    OUT_IMAGES.mkdir(parents=True, exist_ok=True)
    g_q4 = 64
    if g_q4 not in images:
        return
    prep_c, prep_s, zone, frames = images[g_q4]
    panels = []
    for label in ("C", "C+d8", "C+stitch"):
        if label == "C+stitch":
            img = _mask_panel(frames[label], ref, zone, prep_s.accepted, "shade")
            txt = "C + stitch g=4"
        elif label == "C+d8":
            img = _mask_panel(frames[label], ref, zone, prep_c.accepted, "shade")
            txt = "C + 0.5px dilation g=4"
        else:
            img = _mask_panel(frames[label], ref, zone, prep_c.accepted, "shade")
            txt = "C exact g=4"
        panels.append(base._label(img, txt))
    w = sum(p.width for p in panels)
    h = max(p.height for p in panels)
    out = Image.new("RGB", (w, h), (0, 0, 0))
    x = 0
    for p in panels:
        out.paste(p, (x, 0))
        x += p.width
    path = OUT_IMAGES / ("m1_7b_%s_compare.png" % name)
    out.save(path)
    print("  图：", path)

    panels = []
    for label in ("C", "C+d8", "C+stitch"):
        accept = prep_s.accepted if label == "C+stitch" else prep_c.accepted
        img = _mask_panel(frames[label], ref, zone, accept, "seam")
        panels.append(base._label(img,
                                  "%s  red=seam hole blue=other hole green=stitch" % label))
    w = sum(p.width for p in panels)
    out = Image.new("RGB", (w, h), (0, 0, 0))
    x = 0
    for p in panels:
        out.paste(p, (x, 0))
        x += p.width
    path = OUT_IMAGES / ("m1_7b_%s_seams.png" % name)
    out.save(path)
    print("  图：", path)

    # 4 倍放大：取孔洞最密的一块（优先接缝带内，其次轮廓）
    raw = np.asarray(ref["coverage"], dtype=bool)
    holes = raw & (frames["C"].depth == -1)
    cy = cx = None
    for mask in (holes & zone, holes, zone):
        if not bool(mask.any()):
            continue
        ii = np.cumsum(np.cumsum(mask.astype(np.int64), axis=0), axis=1)
        h, w = mask.shape
        hh, ww = 60, 80
        tot = ii[hh:, ww:] - ii[:-hh, ww:] - ii[hh:, :-ww] + ii[:-hh, :-ww]
        k = int(np.argmax(tot))
        yy, xx = divmod(k, tot.shape[1])
        if int(tot[yy, xx]) > 0:
            cy, cx = int(yy) + hh // 2, int(xx) + ww // 2
            break
    if cy is None:
        return
    y0 = max(0, min(600 - 60, cy - 30))
    x0 = max(0, min(800 - 80, cx - 40))
    crops = []
    for label in ("C", "C+d8", "C+stitch"):
        accept = prep_s.accepted if label == "C+stitch" else prep_c.accepted
        img = _mask_panel(frames[label], ref, zone, accept, "seam")
        crops.append(base._label(np.asarray(Image.fromarray(
            img[y0:y0 + 60, x0:x0 + 80]).resize((320, 240), Image.NEAREST)), label))
    out = Image.new("RGB", (960, 240), (0, 0, 0))
    for i, p in enumerate(crops):
        out.paste(p, (i * 320, 0))
    path = OUT_IMAGES / ("m1_7b_%s_zoom.png" % name)
    out.save(path)
    print("  图：", path, "crop", (y0, x0))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="*", default=None,
                    help="teapot torus mingyue_full mingyue_upper mingyue_face")
    ap.add_argument("--g", nargs="*", type=float, default=[2.0, 3.0, 4.0])
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--json", type=Path, default=OUT_JSON)
    args = ap.parse_args(argv)
    g_list = [int(round(g * 16)) for g in args.g]

    wanted = args.scenes
    cases = []
    if wanted is None or "teapot" in wanted:
        cases.append(base.scene_case("teapot"))
    if wanted is None or "torus" in wanted:
        cases.append(base.scene_case("torus"))
    if wanted is None or any(s.startswith("mingyue") for s in wanted):
        presets = ["full", "upper", "face"]
        if wanted is not None:
            presets = [s.split("_", 1)[1] for s in wanted if s.startswith("mingyue")]
        cases.extend(mingyue_cases(presets))

    all_rows = []
    for case in cases:
        rows, ref, images = run_case(case, g_list, not args.no_images)
        all_rows.extend(rows)
        if not args.no_images:
            make_images(case.name, ref, images, None)
        del ref, images

    print("\n--- 汇总（g=4，按场景）---")
    print("%-22s %-14s %7s %8s %8s %8s %8s %8s %6s"
          % ("场景", "方案", "顶点", "写入", "孔洞%", "轮廓孔%", "接缝孔%", "多涂%", "单元"))
    for r in all_rows:
        if abs(r["g"] - 4.0) < 1e-6:
            print("%-22s %-14s %7d %8d %8.4f %8.4f %8.4f %8.4f %6d"
                  % (r["case"], r["label"], r["vertices"], r["writes"],
                     r["hole_rate"] * 100, r["rim_hole_rate"] * 100,
                     r["seam_hole_rate"] * 100,
                     r["overdraw_rate"] * 100, r["fill_units"]))

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps({"budget": BUDGET, "rows": all_rows},
                                    ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n数字：", args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
