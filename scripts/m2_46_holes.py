#!/usr/bin/env python
"""M2.46：整套资产的不裂度量（M3.4 口径），新旧并排。

    .venv/Scripts/python.exe -X utf8 scripts/m2_46_holes.py \
        --asset tmp/m246_shared.sru --tag shared --shots upper face full \
        --out tmp/m246_holes_shared.json

三项：
1. **内部 / 接缝破洞率**（`docs/results/m3_4_motion_holes.md` 的口径）：参考 = 同一批
   （变形后的）面片控制点的像素中心覆盖，`sru.reference.render_reference_centers`；
   孔洞 = 参考覆盖但金模型深度为 -1，贴参考背景的算轮廓孔、其余算内部孔，
   内部孔里落在面片边界一圈（4 邻域面片号不同）的算接缝孔。
2. **公共边错位**（`docs/results/m3_4_seam_cracks.md` 的口径）：`fill.prepare` 打开位移后
   取缝合实际配对的公共参数点，检查两侧 (x, y, depth) 的偏差（Q4 / Q16），
   再报 M3.4 的「公共行逐位相同」（按行模板号 + 顶点序列分组）。
3. 每帧统计（顶点/微四边形/子片/写入），便于和旧数字对照。

资产带共享边块时自动走新模式（`sru.asset.render.render_kwargs`）；`--no-edge`
可以强制关掉（用于在同一份烘焙数据上做 A/B）。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from sru import fill, golden, quantize  # noqa: E402
from sru import reference  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.render import render_kwargs  # noqa: E402
from sru.raster import Camera, look_at  # noqa: E402
import m2_5_eval as E  # noqa: E402
import m3_4_motion_holes as M34  # noqa: E402


def make_camera(preset, w, h):
    eye, target, fov = E.PRESETS[preset]
    return Camera(width=w, height=h, fov_y_deg=fov, view=look_at(eye, target))


def render(asset, cam, dm, use_edge=True):
    kw = render_kwargs(asset, disp_map=dm)
    if not use_edge:
        kw.pop("disp_edge", None)
    return golden.render_stencil(
        np.asarray(asset.control_points, dtype=np.int64),
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights, quantize.quantize_camera(cam, rate=1.0),
        stencil_frac_bits=int(asset.stencil_frac_bits),
        double_sided=np.asarray(asset.patch_double_sided),
        flip=np.asarray(asset.patch_flip), visibility="microquad", **kw)


def reference_for(asset, cam, cam_q, terms):
    ti, tw, _ = terms
    Cq = golden.apply_stencils(np.asarray(asset.control_points, dtype=np.int64),
                               ti, tw, frac_bits=int(asset.stencil_frac_bits))
    vc = golden.view_transform(Cq, cam_q.view).astype(np.float64) / 4096.0
    return reference.render_reference_centers(
        vc.reshape(-1, 4, 4, 3), "bezier", cam, spacing=1.0, max_steps=128)


def seam_dev(asset, cam_q, dm, use_edge=True):
    """缝合实际配对的公共参数点两侧位置/深度偏差 + M3.4 公共行逐位检查。"""
    P = int(asset.num_patches)
    ti, tw, _ = golden.build_stencil_terms(
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights)
    Cq = golden.apply_stencils(np.asarray(asset.control_points, dtype=np.int64),
                               ti, tw, frac_bits=int(asset.stencil_frac_bits))
    kw = render_kwargs(asset, disp_map=dm)
    if not use_edge:
        kw.pop("disp_edge", None)
    prep = fill.prepare(Cq.reshape(-1, 3),
                        np.arange(P * 16, dtype=np.int64).reshape(P, 4, 4), "bezier",
                        cam_q, fill.density_from_g(4 * 16, 0), **kw)
    fill.stitch_prepared(prep)
    out = {"subpatches": int(prep.subpatches),
           "vertices": int(prep.n_vertices)}
    pairs = getattr(prep, "seam_pairs", None)
    if pairs is not None and len(pairs[0]):
        ii, jj = pairs
        dev = (np.abs(prep.vx[ii] - prep.vx[jj]) + np.abs(prep.vy[ii] - prep.vy[jj]))
        ddepth = np.abs(prep.vd[ii] - prep.vd[jj])
        cross = prep.vpatch[ii] != prep.vpatch[jj]
        out["seam_pairs"] = int(ii.size)
        out["seam_xy_dev_max_q4"] = int(dev.max())
        out["seam_xy_dev_nonzero"] = int((dev != 0).sum())
        out["seam_depth_dev_max_q16"] = int(ddepth.max())
        out["seam_depth_dev_nonzero"] = int((ddepth != 0).sum())
        # 跨面片（真正的笼边公共边）与同面片子片分界点分开统计：后者是 0.4.0 就有的
        # 切分幂次取整差，与共享边规则无关（M2.44 第 5.1 节第 2 条）。
        out["cross_patch_pairs"] = int(cross.sum())
        out["cross_patch_xy_dev_max_q4"] = int(dev[cross].max()) if bool(cross.any()) else 0
        out["cross_patch_xy_dev_nonzero"] = int((dev[cross] != 0).sum())
        out["same_patch_pairs"] = int((~cross).sum())
        out["same_patch_xy_dev_max_q4"] = int(dev[~cross].max()) if bool((~cross).any()) else 0
        out["same_patch_xy_dev_nonzero"] = int((dev[~cross] != 0).sum())
    st = dict(prep.stats)
    out["shared_edge_fixed"] = int(st.get("shared_edge_fixed", 0))
    out["shared_edge_vertices"] = int(st.get("shared_edge_vertices", 0))
    out["pre_copy_dev_max_q4"] = int(st.get("shared_edge_dev_max_q4", 0))
    groups = M34.row_groups(asset, ti, tw)
    # row_groups 给出 (patch, k)，k 是 16 个 Bézier 控制点里的行号；这里把 Cq 按
    # (P,16) 重排成 (P,16,3) 再比较（Cq 原本是 (P*16,3)）。
    out["common_rows"] = M34.check_common_rows(
        Cq.reshape(-1, 16, 3), groups)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset", type=Path, required=True)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--shots", nargs="+", default=["upper", "face", "full"])
    ap.add_argument("--width", type=int, default=800)
    ap.add_argument("--height", type=int, default=600)
    ap.add_argument("--no-edge", action="store_true",
                    help="强制关掉共享边块（同一份烘焙数据上做 A/B）")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    tag = a.tag or a.asset.stem
    asset = read_sru(a.asset)
    dm, _cm, _am = E.dense_maps(asset)
    terms = M34.build_terms(asset)
    res = {"asset": str(a.asset), "tag": tag,
           "patches": int(asset.num_patches),
           "control_points": int(asset.num_control_points),
           "has_disp_edge": bool(asset.has_disp_edge),
           "use_edge": (not a.no_edge) and bool(asset.has_disp_edge),
           "size": [a.width, a.height], "shots": {}}
    for preset in a.shots:
        cam = make_camera(preset, a.width, a.height)
        cam_q = quantize.quantize_camera(cam, rate=1.0)
        t0 = time.time()
        ref = reference_for(asset, cam, cam_q, terms)
        t_ref = time.time() - t0
        t0 = time.time()
        fr = render(asset, cam, dm, use_edge=res["use_edge"])
        t_rend = time.time() - t0
        m = M34.frame_metrics(asset, fr, ref, cam)
        t0 = time.time()
        seam = seam_dev(asset, cam_q, dm, use_edge=res["use_edge"])
        t_seam = time.time() - t0
        res["shots"][preset] = {
            **{k: m[k] for k in (
                "ref_covered", "golden_covered", "internal_hole_pixels",
                "internal_hole_rate", "seam_hole_pixels", "seam_hole_rate",
                "nonseam_hole_pixels", "nonseam_hole_rate", "rim_hole_pixels",
                "total_hole_pixels", "total_hole_rate", "contour_offset_mean_px",
                "contour_offset_p95_abs_px", "vertices", "microquads", "writes",
                "subpatches")},
            "seam": seam,
            "reference_s": round(t_ref, 2), "render_s": round(t_rend, 3),
            "seam_s": round(t_seam, 2),
        }
        print(f"[{tag}] {preset:5s} internal {m['internal_hole_rate'] * 100:.4f}% "
              f"seam {m['seam_hole_rate'] * 100:.4f}% "
              f"contour {m['contour_offset_mean_px']:+.3f} px | "
              f"seam xy dev max {seam.get('seam_xy_dev_max_q4', -1)} Q4 / "
              f"{seam.get('seam_xy_dev_nonzero', -1)} nonzero | "
              f"common rows mismatched "
              f"{seam['common_rows']['mismatched']}/{seam['common_rows']['shared_rows']}",
              flush=True)
    out = a.out or (REPO / "tmp" / f"m246_holes_{tag}.json")
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
