"""M1.8 验收：按「微面元填充（规则 C + 缝合）」重做 M1.3–M1.6。

用法：
    .venv/Scripts/python.exe scripts/m1_8_acceptance.py
    .venv/Scripts/python.exe scripts/m1_8_acceptance.py --scenes teapot torus
    .venv/Scripts/python.exe scripts/m1_8_acceptance.py --scenes mingyue_upper --g 4

参考帧一律用第三轮的像素中心口径（`reference.render_reference_centers`）。
输出：tmp/m1_8_acceptance.json + 控制台表格。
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

import m1_7c_reference as ref3  # noqa: E402  复用场景构造与掩码工具
from sru import golden, quantize, reference  # noqa: E402
from sru.raster import Camera, look_at  # noqa: E402

OUT_JSON = ROOT / "tmp" / "m1_8_acceptance.json"
BUDGET = 2_500_000


def scene_case(name):
    return ref3.scene_case(name)


def mingyue_cases(presets, asset_path=None):
    return ref3.mingyue_cases(presets, asset_path=asset_path)


def split_holes(holes, rc):
    return ref3.rim_split(holes, rc)


def offset_stats(cov, rc):
    """轮廓的有符号偏移：新参考边界带（|sd|<=2.5）内 sd(方案)-sd(参考) 的均值与 |d| 的 95 分位。"""
    sd_ref = ref3.signed_distance(rc)
    sd = ref3.signed_distance(cov)
    band = np.abs(sd_ref) <= 2.5
    diff = (sd - sd_ref)[band]
    if diff.size == 0:
        return 0.0, 0.0
    return float(diff.mean()), float(np.percentile(np.abs(diff), 95))


def measure(frame, ref, rc):
    cov = np.asarray(frame.depth != -1, dtype=bool)
    holes = rc & ~cov
    rim, interior = split_holes(holes, rc)
    both = rc & cov
    dd = (frame.depth.astype(np.float64) / 65536.0)[both] - np.asarray(ref["depth"])[both]
    over = cov & ~rc
    n = max(int(rc.sum()), 1)
    u_true = getattr(frame, "u_true", frame.u)
    v_true = getattr(frame, "v_true", frame.v)
    m = reference.compare_render(frame.depth, frame.patch_id, u_true, v_true,
                                 frame.normal, ref)
    off_mean, off_p95 = offset_stats(cov, rc)
    return {
        "offset_mean_px": off_mean,
        "offset_abs_p95_px": off_p95,
        "covered": int(cov.sum()),
        "ref_covered": int(rc.sum()),
        "holes": int(holes.sum()),
        "rim_holes": int(rim.sum()),
        "interior_holes": int(interior.sum()),
        "hole_rate": float(holes.sum()) / n,
        "rim_hole_rate": float(rim.sum()) / n,
        "interior_hole_rate": float(interior.sum()) / n,
        "depth_holes": int((dd > 0.1).sum()),
        "depth_hole_rate": float((dd > 0.1).sum()) / n,
        "overdraw": int(over.sum()),
        "overdraw_rate": float(over.sum()) / max(int(cov.sum()), 1),
        "normal_angle_median": float(m.get("normal_angle_median", 0.0)),
        "normal_angle_p999": float(m.get("normal_angle_p999", 0.0)),
        "uv_texel_median": float(m.get("uv_texel_median", 0.0)),
        "uv_texel_p999": float(m.get("uv_texel_p999", 0.0)),
        "attr_pixels": int(m.get("attr_pixels", 0)),
    }


def run_case(case, g_list):
    print("\n=== %s ===" % case.name, flush=True)
    t0 = time.time()
    ref = reference.render_reference_centers(case.view_ctrl, case.basis, case.cam,
                                             spacing=0.4)
    print("参考帧（像素中心）：%d 像素，%.1fs" % (ref["covered_count"], time.time() - t0),
          flush=True)
    rc = np.asarray(ref["coverage"], dtype=bool)
    rows = []
    for vis, label, kw in (
        ("point", "point(safety4)", dict(density_safety=4)),
        ("microquad", "microquad g=4", dict(g_px=4.0)),
        ("microquad", "microquad g=3", dict(g_px=3.0)),
        ("microquad", "microquad g=2", dict(g_px=2.0)),
        ("microquad", "microquad g=4+hiz", dict(g_px=4.0, cull_hiz=True, hiz_block=8)),
    ):
        if label.startswith("microquad") and (g_list and "=" in label
                                              and float(label.split("=")[1].split("+")[0]) not in g_list):
            continue
        t0 = time.time()
        fr = golden.render(case.ctrl_q, case.index, case.basis, case.cam_q,
                           visibility=vis, **kw)
        dt = time.time() - t0
        row = {"case": case.name, "label": label, "visibility": vis,
               "g_px": fr.stats.get("g_px_x100", 0) / 100.0,
               "vertices": int(fr.stats.get("samples", 0)),
               "quads": int(fr.stats.get("quads", 0)),
               "seam_quads": int(fr.stats.get("seam_quads", 0)),
               "writes": int(fr.stats.get("writes", 0)),
               "subpatches": int(fr.stats.get("subpatches", 0)),
               "dicer_bits": int(fr.stats.get("dicer_bits", 0)),
               "writes_per_px": float(fr.stats.get("writes", 0))
               / max(int((fr.depth != -1).sum()), 1),
               "seconds": round(dt, 2)}
        row.update(measure(fr, ref, rc))
        px = fr.stats.get("writes", 0)
        cycles = (row["vertices"] + 12 * (row["quads"] + row["seam_quads"])
                  + 2 * px) if vis == "microquad" else row["vertices"]
        if vis == "microquad" and kw.get("cull_hiz"):
            row["hiz_culled_quads"] = int(fr.stats.get("hiz_culled_quads", 0))
            row["hiz_saved_writes"] = int(fr.stats.get("hiz_saved_writes", 0))
        row["hit_rate_lag1"] = float(fr.stats.get("hit_rate_lag1", 0.0))
        row["longest_run"] = int(fr.stats.get("longest_run", 0))
        row["cycles"] = int(cycles)
        row["fill_units"] = int(np.ceil(cycles / BUDGET))
        rows.append(row)
        print("  %-15s 顶点 %7d 四边形 %6d 写入 %7d 孔洞 %.4f%%（轮 %4d 内 %3d）"
              " 多涂 %.3f%% 深度 %.4f%% 法线 %.3f/%.2f° uv %.3f 写入/px %.2f 周期 %8d 单元 %d %.1fs"
              % (label, row["vertices"], row["quads"], row["writes"],
                 row["hole_rate"] * 100, row["rim_holes"], row["interior_holes"],
                 row["overdraw_rate"] * 100, row["depth_hole_rate"] * 100,
                 row["normal_angle_median"], row["normal_angle_p999"],
                 row["uv_texel_median"], row["writes_per_px"], row["cycles"],
                 row["fill_units"], dt), flush=True)
    return rows, ref


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--g", nargs="*", type=float, default=[2.0, 3.0, 4.0])
    ap.add_argument("--json", type=Path, default=OUT_JSON)
    ap.add_argument("--asset", default=None,
                    help="溟月资产路径（默认 tmp/m1_7_mingyue_5000.sru）")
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
        cases.extend(mingyue_cases(presets, asset_path=args.asset))
    rows = []
    payload = {"budget": BUDGET, "ref": "pixel-center (M1.7 round 3)", "rows": [],
               "scene_info": {}}
    for case in cases:
        r, _ref = run_case(case, args.g)
        rows.extend(r)
        payload["scene_info"][case.name] = {
            "patches": int(case.ctrl_q.shape[0] // 16),
            "camera": [int(case.cam.width), int(case.cam.height)],
        }
        payload["rows"] = rows
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                             encoding="utf-8")
    print("\n数字：", args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
