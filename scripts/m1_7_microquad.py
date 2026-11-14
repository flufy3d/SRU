"""M1.7 微面元对比实验：复现结果文档里的表和图。

用法：
    .venv/Scripts/python.exe scripts/m1_7_microquad.py
    .venv/Scripts/python.exe scripts/m1_7_microquad.py --scenes teapot --no-images

输出：
    tmp/m1_7_metrics.json                     全部数字
    docs/images/m1_7_<scene>_compare.png      点采样 vs 方案 C 的 g=2/g=4
    docs/images/m1_7_<scene>_masks.png        孔洞/多涂掩码
    docs/images/m1_7_curves.png               采样点/填充/孔洞/误差 随 g 的曲线
控制台按场景打印表格。

场景：茶壶默认视角、圆环默认视角、溟月 tmp/mingyue_5000.sru 的 full/upper/face
预设（资产不存在时跳过，并在报告里注明）。
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sru import golden, quantize, reference, zbuffer
from sru.asset.format import FORMAT_VERSION, MAGIC, SruFormatError, read_sru
from sru.experimental import microquad as mq
from sru.raster import Camera, look_at
from sru.scenes import SCENES, teapot, torus  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
OUT_IMAGES = ROOT / "docs" / "images"
OUT_JSON = ROOT / "tmp" / "m1_7_metrics.json"

PRESETS = {
    "full": ((0.0, 0.90, 3.40), (0.0, 0.90, 0.0), 30.0),
    "upper": ((0.0, 1.25, 1.35), (0.0, 1.25, 0.0), 30.0),
    "face": ((0.0, 1.50, 0.55), (0.0, 1.50, 0.0), 25.0),
}
REF_STEPS = {"teapot": 256, "torus": 96, "mingyue": 128}


def read_sru_compat(path):
    """读 .sru。M2.6 把 FORMAT_VERSION 升到 0x20001，旧资产只是少几个 JSON 字段；
    读失败时把版本号改写后读同一份数据（写到 tmp/，不改原文件）。"""
    path = Path(path)
    try:
        return read_sru(path)
    except SruFormatError:
        raw = bytearray(path.read_bytes())
        if bytes(raw[:4]) != MAGIC:
            raise
        old = struct.unpack("<I", bytes(raw[4:8]))[0]
        raw[4:8] = struct.pack("<I", FORMAT_VERSION)
        compat = path.with_name(path.stem + "_v%x.sru" % old)
        compat.write_bytes(bytes(raw))
        print("  [compat] %s: %#x -> %#x（副本 %s）" % (path.name, old, FORMAT_VERSION, compat.name))
        return read_sru(compat)


class Case:
    def __init__(self, name, cam, ctrl_q, index, basis, view_ctrl, golden_frame,
                 ref_steps, note=""):
        self.name = name
        self.cam = cam
        self.cam_q = quantize.quantize_camera(cam, rate=1.0)
        self.ctrl_q = ctrl_q
        self.index = index
        self.basis = basis
        self.view_ctrl = view_ctrl
        self.golden = golden_frame
        self.ref_steps = ref_steps
        self.note = note


def scene_case(name):
    scene = SCENES[name]()
    cam = Camera(width=800, height=600, view=look_at((0.0, 2.2, 4.0), (0, 0, 0)))
    ctrl_q, index, basis = quantize.quantize_scene(scene)
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    view_ctrl = (golden.view_transform(ctrl_q, cam_q.view).astype(np.float64) / (1 << 12))[index]
    gframe = golden.render(ctrl_q, index, basis, cam_q)
    return Case(name, cam, ctrl_q, index, basis, view_ctrl, gframe, REF_STEPS[name])


def mingyue_cases(preset_names):
    path = ROOT / "tmp" / "mingyue_5000.sru"
    if not path.exists():
        print("跳过溟月：%s 不存在" % path)
        return []
    asset = read_sru_compat(path)
    ctrl_q = np.asarray(asset.control_points, dtype=np.int64)
    term_idx, term_w, _kmax = golden.build_stencil_terms(
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights)
    C = golden.apply_stencils(ctrl_q, term_idx, term_w, frac_bits=asset.stencil_frac_bits)
    P = C.shape[0]
    index = np.arange(P * 16, dtype=np.int64).reshape(P, 4, 4)
    cases = []
    for preset in preset_names:
        eye, target, fov = PRESETS[preset]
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
        cases.append(Case("mingyue_" + preset, cam, C.reshape(P * 16, 3), index, "bezier",
                          view_ctrl, gframe, REF_STEPS["mingyue"]))
    return cases


def run_case(case, g_values, with_dilation, collect_images, no_dilation16=False):
    print("\n=== %s ===" % case.name, flush=True)
    t0 = time.time()
    ref = reference.render_reference_patches(case.view_ctrl, case.basis, case.cam,
                                             steps=case.ref_steps)
    print("参考帧：%d 像素覆盖，%.1fs" % (ref["covered_count"], time.time() - t0), flush=True)
    if "patch" in ref:
        print("  参考帧最近面片编号覆盖 %d 个面片" % len(np.unique(ref["patch"][ref["coverage"]])),
              flush=True)

    rows = []

    def add_row(prep, frame, rule, g_q4, dilate, normal_mode="interp", label=None,
                g_value=None):
        region = np.asarray(prep.accepted, dtype=bool)
        m = reference.compare_render(frame.depth, frame.patch_id, frame.u_q16,
                                     frame.v_q16, frame.normal, ref,
                                     exclude_patches=~region)
        seam = mq.seam_stats(frame, ref["coverage"] & _region_from_ref(ref, region))
        hits = zbuffer.pixel_hit_stats(frame.emit_pixels)
        row = {
            "case": case.name,
            "label": label or rule,
            "rule": rule,
            "g": (g_q4 / 16.0) if g_value is None else float(g_value),
            "g_q4": int(g_q4),
            "dilate_q4": int(dilate),
            "normal_mode": normal_mode,
            "vertices": int(prep.n_vertices),
            "vertices_onscreen": int(prep.stats["vertices_onscreen"]),
            "quads": int(prep.n_quads),
            "writes": int(frame.stats.get("writes", 0)),
            "covered": int(frame.stats.get("covered_pixels", 0)),
            "subpatches": int(prep.stats["subpatches"]),
            "dicer_bits": int(prep.stats["dicer_bits"]),
            "discarded": int(prep.stats["discarded"]),
            "undersampled": int(prep.stats["undersampled_patches"]),
            "k_histogram": prep.stats["k_histogram"],
            "accepted_patches": int(prep.accepted.sum()),
            "hit_rate_lag1": float(hits["hit_rate_lag1"]),
            "hit_rate_lag2": float(hits["hit_rate_lag2"]),
            "hit_rate_lag8": float(hits["hit_rate_lag8"]),
            "longest_run": int(hits["longest_run"]),
        }
        row.update({k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                    for k, v in m.items()})
        row.update({k: int(v) for k, v in seam.items()})
        row["dt"] = 0.0
        rows.append(row)
        return row

    # ---- 现状基线：golden 默认（safety=3）+ 计划书记录的 safety=4 ----
    for safety in ((3,) if case.name.startswith("mingyue") else (3, 4)):
        prep = mq.prepare(case.ctrl_q, case.index, case.basis, case.cam_q,
                          mq.density_safety(safety, 16))
        t0 = time.time()
        frame = mq.render_prepared(prep, rule="point")
        dt = time.time() - t0
        same = bool(np.array_equal(frame.depth, case.golden.depth))
        row = add_row(prep, frame, "point", 0, 0,
                      label="baseline_point_safety%d" % safety, g_value=0.0)
        row["dt"] = dt
        row["golden_bitwise_equal"] = same
        print("基线 safety=%d：vertices %d  covered %d  孔洞 %.4f%%+%.4f%%  spcp %.2f  "
              "与 golden 逐位相同=%s  子片 %d"
              % (safety, prep.n_vertices, frame.stats["covered_pixels"],
                 row["coverage_hole_rate"] * 100, row["depth_hole_rate"] * 100,
                 prep.n_vertices / max(frame.stats["covered_pixels"], 1), same,
                 prep.subpatches), flush=True)

    # ---- 各 g 的各填充规则 ----
    frames_for_images = {}
    for g_q4 in g_values:
        t0 = time.time()
        prep = mq.prepare(case.ctrl_q, case.index, case.basis, case.cam_q,
                          mq.density_from_g(g_q4))
        dt_prep = time.time() - t0
        print("g=%.2f：prepare %.2fs  子片 %d  顶点 %d  四边形 %d  位宽 %d"
              % (g_q4 / 16.0, dt_prep, prep.subpatches, prep.n_vertices,
                 prep.n_quads, prep.stats["dicer_bits"]), flush=True)
        for rule, nm in (("point", "interp"), ("bbox", "flat"),
                         ("exact_flat", "flat"), ("exact_interp", "interp")):
            t0 = time.time()
            frame = mq.render_prepared(prep, rule=rule, normal_mode=nm)
            row = add_row(prep, frame, rule, g_q4, 0, normal_mode=nm)
            row["dt"] = time.time() - t0
            print("   %-12s %5.1fs  writes %8d  covered %7d  孔洞 %.4f%%+%.4f%%  "
                  "多涂 %.3f%%  法线 %.3f/%.2f  uv %.3f/%.2f  接缝孔洞 %d"
                  % (rule, row["dt"], row["writes"], row["covered"],
                     row["coverage_hole_rate"] * 100, row["depth_hole_rate"] * 100,
                     row["overdraw_rate_of_covered"] * 100,
                     row["normal_angle_median"], row["normal_angle_p999"],
                     row["uv_texel_median"], row["uv_texel_p999"], row["seam_holes"]),
                  flush=True)
            if collect_images and g_q4 in (32, 64) and rule == "exact_interp":
                frames_for_images[g_q4] = (frame, _region_from_ref(ref, prep.accepted))
        if with_dilation:
            dils = (8, 16) if (g_q4 in (32, 64) and not no_dilation16) else (8,)
            for dil in dils:
                t0 = time.time()
                frame = mq.render_prepared(prep, rule="exact_interp", dilate_q4=dil)
                row = add_row(prep, frame, "exact_interp", g_q4, dil)
                row["dt"] = time.time() - t0
                print("   exact_interp+d%-2d %4.1fs  writes %8d  孔洞 %.4f%%+%.4f%%  "
                      "多涂 %.3f%%  法线 %.3f/%.2f  uv %.3f/%.2f  接缝孔洞 %d"
                      % (dil, row["dt"], row["writes"],
                         row["coverage_hole_rate"] * 100, row["depth_hole_rate"] * 100,
                         row["overdraw_rate_of_covered"] * 100,
                         row["normal_angle_median"], row["normal_angle_p999"],
                         row["uv_texel_median"], row["uv_texel_p999"], row["seam_holes"]),
                      flush=True)
                if collect_images and dil == 8 and g_q4 in (32, 64):
                    frames_for_images[g_q4] = (frame, _region_from_ref(ref, prep.accepted))
    return rows, ref, frames_for_images


def _region_from_ref(ref, accepted):
    """参考帧里「最近面片被接受」的像素区域。"""
    cov = np.asarray(ref["coverage"], dtype=bool)
    if "patch" not in ref:
        return cov
    rp = np.asarray(ref["patch"], dtype=np.int64)
    safe = np.clip(rp, 0, max(accepted.shape[0] - 1, 0))
    ok = np.zeros(rp.shape, dtype=bool)
    ok[cov] = accepted[safe[cov]]
    return ok


# ---------------------------------------------------------------- 打印

def print_tables(all_rows):
    for case in sorted({r["case"] for r in all_rows}):
        rows = [r for r in all_rows if r["case"] == case]
        print("\n--- %s ---" % case)
        print("%-26s %4s %3s %9s %8s %9s %8s %8s %9s %9s %8s %7s %6s"
              % ("方案", "g", "d", "顶点", "四边形", "写入", "覆盖", "孔洞%",
                 "深度孔%", "多涂%", "法线°中", "uv中", "子片"))
        for r in rows:
            print("%-26s %4.1f %3d %9d %8d %9d %8d %8.4f %9.4f %9.3f %8.3f %7.3f %6d"
                  % (r["label"], r["g"], r["dilate_q4"], r["vertices"], r["quads"],
                     r["writes"], r["covered"], r["coverage_hole_rate"] * 100,
                     r["depth_hole_rate"] * 100, r["overdraw_rate_of_covered"] * 100,
                     r["normal_angle_median"], r["uv_texel_median"], r["subpatches"]))


# ---------------------------------------------------------------- 图

def _panel(frame, ref, kind, region=None):
    """kind: 'shade' 或 'mask'。region 为 None 时只按参考覆盖。"""
    h, w = frame.height, frame.width
    if kind == "shade":
        img = np.asarray(frame.color, dtype=np.uint8).copy()
        return img
    cov = frame.covered
    ref_cov = np.asarray(ref["coverage"], dtype=bool)
    if region is not None:
        ref_cov = ref_cov & region
    img = np.zeros((h, w, 3), dtype=np.uint8)
    if bool(cov.any()):
        d = np.where(cov, frame.depth, 0)
        lo = int(d[cov].min())
        hi = int(d[cov].max())
        span = max(hi - lo, 1)
        gray = (90 - ((d - lo) * 70) // span).clip(0, 255).astype(np.uint8)
        img[cov] = gray[cov][:, None]
    hole = ref_cov & ~cov
    over = cov & ~ref_cov
    depth_hole = np.zeros_like(cov)
    both = ref_cov & cov
    if bool(both.any()):
        g_depth = frame.depth.astype(np.float64) / 65536.0
        depth_hole[both] = (g_depth[both] - np.asarray(ref["depth"])[both]) > 0.1
    img[hole] = (220, 40, 40)
    img[depth_hole] = (40, 90, 230)
    img[over] = (230, 210, 60)
    return img


def _label(img, text):
    from PIL import Image, ImageDraw
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, 260, 14], fill=(0, 0, 0))
    dr.text((3, 2), text, fill=(255, 255, 255))
    return im


def make_images(case, rows, ref, frames):
    from PIL import Image
    OUT_IMAGES.mkdir(parents=True, exist_ok=True)
    base = [r for r in rows if r["label"].startswith("baseline_point_safety3")]
    if not base:
        return
    # 基线帧重新渲染一次（point safety=3）
    prep0 = mq.prepare(case.ctrl_q, case.index, case.basis, case.cam_q,
                       mq.density_safety(3, 16))
    f_base = mq.render_prepared(prep0, rule="point")
    base_region = _region_from_ref(ref, prep0.accepted)
    panels = [_label(_panel(f_base, ref, "shade", base_region), "point baseline safety=3")]
    for g_q4 in (32, 64):
        item = frames.get(g_q4)
        if item is None:
            continue
        fr, region = item
        panels.append(_label(_panel(fr, ref, "shade", region),
                             "exact_interp g=%.1f d=0.5px" % (g_q4 / 16.0)))
    if len(panels) > 1:
        w = sum(p.width for p in panels)
        h = max(p.height for p in panels)
        out = Image.new("RGB", (w, h), (0, 0, 0))
        x = 0
        for p in panels:
            out.paste(p, (x, 0))
            x += p.width
        path = OUT_IMAGES / ("m1_7_%s_compare.png" % case.name)
        out.save(path)
        print("  图：", path)

    mask_panels = []
    for g_q4 in (32, 64):
        item = frames.get(g_q4)
        if item is None:
            continue
        fr, region = item
        mask_panels.append(_label(_panel(fr, ref, "mask", region),
                                  "g=%.1f d=0.5px  red=coverage hole  blue=depth hole  yellow=overdraw" % (g_q4 / 16.0)))
    if mask_panels:
        w = sum(p.width for p in mask_panels)
        h = max(p.height for p in mask_panels)
        out = Image.new("RGB", (w, h), (0, 0, 0))
        x = 0
        for p in mask_panels:
            out.paste(p, (x, 0))
            x += p.width
        path = OUT_IMAGES / ("m1_7_%s_masks.png" % case.name)
        out.save(path)
        print("  图：", path)


def make_curves(all_rows):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        print("matplotlib 不可用，跳过曲线：", exc)
        return
    cases = ["teapot", "torus", "mingyue_full", "mingyue_upper", "mingyue_face"]
    cases = [c for c in cases if any(r["case"] == c for r in all_rows)]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    ax = axes.ravel()
    for case in cases:
        rows0 = [r for r in all_rows
                 if r["case"] == case and r["rule"] == "exact_interp" and r["dilate_q4"] == 0
                 and not r["label"].startswith("baseline")]
        rows8 = [r for r in all_rows
                 if r["case"] == case and r["rule"] == "exact_interp" and r["dilate_q4"] == 8
                 and not r["label"].startswith("baseline")]
        if not rows0:
            continue
        gs0 = [r["g"] for r in rows0]
        ax[0].plot(gs0, [r["vertices"] for r in rows0], marker="o", label=case)
        ax[1].plot(gs0, [r["writes"] for r in rows0], marker="o", label=case + " d=0")
        if rows8:
            ax[1].plot([r["g"] for r in rows8], [r["writes"] for r in rows8],
                       marker="s", linestyle="--", label=case + " d=0.5px")
            ax[2].plot([r["g"] for r in rows8],
                       [(r["coverage_hole_rate"] + r["depth_hole_rate"]) * 100 for r in rows8],
                       marker="o", label=case)
        ax[3].plot(gs0, [(r["coverage_hole_rate"] + r["depth_hole_rate"]) * 100 for r in rows0],
                   marker="s", linestyle="--", label=case)
        ax[4].plot(gs0, [r["normal_angle_median"] for r in rows0], marker="o", label=case)
        ax[5].plot(gs0, [r["uv_texel_median"] for r in rows0], marker="o", label=case)
    ax[0].set_title("vertices per frame (C, no dilation)")
    ax[1].set_title("z-buffer writes per frame")
    ax[2].set_title("hole rate % (C + 0.5px dilation)")
    ax[3].set_title("hole rate % (C, no dilation: seam holes)")
    ax[4].set_title("normal error median (deg, no dilation)")
    ax[5].set_title("u/v error median (texels @64x64, no dilation)")
    for a in ax:
        a.set_xlabel("target spacing g (px)")
        a.grid(True)
        a.legend(fontsize=7)
    ax[0].set_yscale("log")
    ax[1].set_yscale("log")
    ax[3].set_yscale("log")
    ax[2].set_yscale("log")
    fig.tight_layout()
    path = OUT_IMAGES / "m1_7_curves.png"
    fig.savefig(path, dpi=110)
    print("  图：", path)


# ---------------------------------------------------------------- 硬件纸面估算

HW_ASSUMPTIONS = {
    "clock_mhz": 150,
    "budget_cycles_per_frame": 2_500_000,
    "sample_pipeline": "1 采样点/拍（单条切分/透视/法线流水线）",
    "fill_pixel_cycles": {"bbox": 1, "exact_flat": 1, "exact_interp": 2,
                          "exact_interp_flatnormal": 1},
    "fill_setup_cycles": {"bbox": 2, "exact_flat": 6, "exact_interp": 12,
                          "exact_interp_flatnormal": 12},
}


def hw_rows(all_rows):
    out = []
    for r in all_rows:
        if r["label"].startswith("baseline"):
            key = "exact_interp"
            setup = 0
            pix = 0
        elif r["rule"] == "point":
            key = "exact_interp"
            setup = 0
            pix = 0
        else:
            key = r["rule"]
            setup = HW_ASSUMPTIONS["fill_setup_cycles"][key]
            pix = HW_ASSUMPTIONS["fill_pixel_cycles"][key]
        for variant, ppix in (("", pix), ("_flatnormal", min(pix, 1))):
            if variant and key != "exact_interp":
                continue
            cycles = r["vertices"] + r["quads"] * setup + r["writes"] * ppix
            out.append({
                "case": r["case"],
                "label": r["label"] + variant,
                "g": r["g"],
                "dilate_q4": r["dilate_q4"],
                "cycles": int(cycles),
                "budget_ratio": cycles / HW_ASSUMPTIONS["budget_cycles_per_frame"],
                "fill_units_needed": int(np.ceil(cycles / HW_ASSUMPTIONS["budget_cycles_per_frame"])),
            })
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="*", default=None,
                    help="teapot torus mingyue_full mingyue_upper mingyue_face")
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--no-dilation16", action="store_true")
    ap.add_argument("--json", type=Path, default=OUT_JSON)
    args = ap.parse_args(argv)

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
        cases.extend(mingyue_cases(presets))

    all_rows = []
    hw = []
    for case in cases:
        g_values = mq.G_VALUES
        rows, ref, frames = run_case(case, g_values, True, not args.no_images,
                                     no_dilation16=args.no_dilation16)
        all_rows.extend(rows)
        hw.extend(hw_rows(rows))
        if not args.no_images:
            make_images(case, rows, ref, frames)
        del ref, frames

    print_tables(all_rows)
    print("\n硬件纸面估算（假设：%d MHz、1 采样点/拍、单条填充单元、预算 %d 拍/帧）"
          % (HW_ASSUMPTIONS["clock_mhz"], HW_ASSUMPTIONS["budget_cycles_per_frame"]))
    print("%-24s %5s %3s %12s %8s %6s" % ("方案", "g", "d", "周期/帧", "预算比", "填充单元"))
    for r in hw:
        if r["case"] in ("teapot", "mingyue_upper"):
            print("%-24s %5.1f %3d %12d %8.2f %6d"
                  % (r["case"] + "/" + r["label"], r["g"], r["dilate_q4"],
                     r["cycles"], r["budget_ratio"], r["fill_units_needed"]))

    if not args.no_images:
        make_curves(all_rows)

    args.json.parent.mkdir(parents=True, exist_ok=True)
    payload = {"assumptions": HW_ASSUMPTIONS, "rows": all_rows, "hw": hw}
    args.json.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n数字：", args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
