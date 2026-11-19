#!/usr/bin/env python
"""M3.4 运动中的接缝与孔洞。

  python -m tools.check_motion_holes                # 4 段片段 x 2 镜头 x 4 帧
  python -m tools.check_motion_holes --frames 3
  python -m tools.check_motion_holes --disp         # 读资产的位移贴图/边列再渲染（M2.63）

口径（计划书「七、已定事项」第 16 条）：
  (a) 内部孔洞率（参考覆盖但金模型没写、且不在参考轮廓一圈上）< 0.05%
  (b) 轮廓相对像素中心口径参考帧的平均有符号偏移 <= 0.25 像素
参考是**同一帧、同一组变形后的面片**的理想渲染（sru.scene.reference.render_reference_centers），
不是原网格。分辨率 400×300（计划书写 800×600，见结果文档的偏差说明），相机为胸像和脸部。

位移口径（M2.63）：默认**不读**资产里的位移贴图与共享边块，量的是几何 + 模板 + 缝合；
加 `--disp` 后经 `sru.asset.render.render_kwargs` 把位移与公共边样本传进金模型，参考仍是
未位移的面片曲面（带位移时孔洞率会系统性地高一点，两个数字要并排看）。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sru.core import golden, quantize
from sru.scene import reference
from sru.rig import clips, control_update as C, motion as M, spring as SP
from sru.asset.format import read_sru
from sru.asset.textures import dense_disp, render_kwargs
from sru.scene.raster import Camera, look_at
from tools import check_spring as S2
from tools import check_dims as S1

ASSET = REPO / "tmp" / "mingyue_5000.sru"
SIZE = (400, 300)
CAMS = {
    "bust": ((0.0, 1.35, 1.45), (0.0, 1.30, 0.0), 30.0),
    "face": ((0.0, 1.47, 0.95), (0.0, 1.47, 0.0), 32.0),
    "full": ((0.0, 0.90, 3.40), (0.0, 0.90, 0.0), 30.0),
}


def dilate4(mask, r=1):
    out = np.asarray(mask, dtype=bool).copy()
    for _ in range(int(r)):
        cur = out.copy()
        out[1:, :] |= cur[:-1, :]
        out[:-1, :] |= cur[1:, :]
        out[:, 1:] |= cur[:, :-1]
        out[:, :-1] |= cur[:, 1:]
    return out


def erode4(mask, r=1):
    return ~dilate4(~np.asarray(mask, dtype=bool), r)


def boundary(mask):
    m = np.asarray(mask, dtype=bool)
    return m & ~erode4(m, 1)


def signed_distance(mask):
    from scipy import ndimage

    m = np.asarray(mask, dtype=bool)
    din = ndimage.distance_transform_edt(m)
    dout = ndimage.distance_transform_edt(~m)
    return din - dout


def clip_frames(name: str):
    """返回 (motions, fps, label, body, root)；turn 是本轮 M3.2 的 90 帧转头+低头。"""
    if name == "turn":
        return np.stack([S2.clip_motion(i) for i in range(90)]), 24.0, "turn", None, None
    motion, fps, meta = clips.clip_argument(name)
    body = np.asarray(meta["body"], dtype=np.float64) if meta.get("body") else None
    root = meta.get("root")
    return motion, fps, name, body, root


def make_camera(name: str) -> Camera:
    eye, target, fov = CAMS[name]
    return Camera(width=SIZE[0], height=SIZE[1], fov_y_deg=fov,
                  view=look_at(eye, target))


def build_terms(asset):
    return golden.build_stencil_terms(asset.patch_neighbors, asset.patch_row_template,
                                      asset.patch_row_local, asset.stencil_weights)


def row_groups(asset, term_idx, term_w):
    """按（行模板号, 全局顶点序列）分组；相邻片的公共边会落在同一组。"""
    groups = {}
    P = int(asset.patch_row_template.shape[0])
    neigh = asset.patch_neighbors
    for p in range(P):
        for k in range(16):
            rid = int(asset.patch_row_template[p, k])
            w = term_w[p, k]
            nz = np.nonzero(w != 0)[0]
            if nz.size == 0:
                continue
            idx = tuple(int(term_idx[p, k, j]) for j in nz)
            key = (rid, idx)
            groups.setdefault(key, []).append((p, k))
    return groups


def check_common_rows(C, groups) -> dict:
    """同一（模板, 顶点序列）的行必须逐位相同——相邻片公共边即属此类。"""
    checked = 0
    shared = 0
    bad = 0
    for key, rows in groups.items():
        if len(rows) < 2:
            continue
        checked += len(rows)
        base = C[rows[0][0], rows[0][1]]
        for p, k in rows[1:]:
            shared += 1
            if not np.array_equal(C[p, k], base):
                bad += 1
    return {"rows": checked, "shared_rows": shared, "mismatched": bad}


def patch_zone(ref) -> np.ndarray:
    """参考图上「相邻像素属于不同面片」的一圈（含面片边界，4 邻域）。"""
    pid = np.asarray(ref["patch"], dtype=np.int64)
    zone = np.zeros(pid.shape, dtype=bool)
    diff = pid[:, 1:] != pid[:, :-1]
    zone[:, 1:] |= diff
    zone[:, :-1] |= diff
    diff = pid[1:, :] != pid[:-1, :]
    zone[1:, :] |= diff
    zone[:-1, :] |= diff
    return zone & (pid >= 0)


def frame_metrics(asset, frame, ref, camera) -> dict:
    g_cov = np.asarray(frame.depth) != -1
    ref_cov = np.asarray(ref["coverage"], dtype=bool)
    holes = ref_cov & ~g_cov
    # M1.7c 的 rim_split：贴着参考背景的算轮廓孔，其余算内部孔；
    # 内部孔里落在面片边界一圈的算接缝孔。
    bg = ~ref_cov
    nb = bg.copy()
    nb[1:, :] |= bg[:-1, :]
    nb[:-1, :] |= bg[1:, :]
    nb[:, 1:] |= bg[:, :-1]
    nb[:, :-1] |= bg[:, 1:]
    rim_holes = holes & nb
    internal = holes & ~nb
    seam = internal & patch_zone(ref)
    nonseam = internal & ~seam
    ref_n = max(int(ref_cov.sum()), 1)
    sd_ref = signed_distance(ref_cov)
    sd_gold = signed_distance(g_cov)
    band = np.abs(sd_ref) <= 2.5
    off = (sd_gold - sd_ref)[band]
    stats = frame.stats
    return {
        "ref_covered": int(ref_cov.sum()),
        "golden_covered": int(g_cov.sum()),
        "internal_hole_pixels": int(internal.sum()),
        "internal_hole_rate": float(internal.sum()) / ref_n,
        "seam_hole_pixels": int(seam.sum()),
        "seam_hole_rate": float(seam.sum()) / ref_n,
        "nonseam_hole_pixels": int(nonseam.sum()),
        "nonseam_hole_rate": float(nonseam.sum()) / ref_n,
        "rim_hole_pixels": int(rim_holes.sum()),
        "rim_hole_rate": float(rim_holes.sum()) / ref_n,
        "total_hole_pixels": int(holes.sum()),
        "total_hole_rate": float(holes.sum()) / ref_n,
        "contour_offset_mean_px": float(off.mean()) if off.size else 0.0,
        "contour_offset_p95_abs_px": float(np.percentile(np.abs(off), 95)) if off.size else 0.0,
        "contour_offset_band_pixels": int(off.size),
        "vertices": int(stats.get("samples", 0)),
        "microquads": int(stats.get("quads", 0)),
        "writes": int(stats.get("writes", 0)),
        "subpatches": int(stats.get("subpatches", 0)),
        "cycles": int(stats.get("vertices", 0) + stats.get("quads", 0) * 12
                      + stats.get("writes", 0) * 2),
        "dicer_bits": int(stats.get("dicer_bits", 0)),
        "bitwidth_splits": int(stats.get("bitwidth_splits", 0)),
        "adjacent_power_diff_edges": int(stats.get("adjacent_power_diff_edges", 0)),
    }


def render_gold(asset, ctrl_q, camera, cam_q, disp_kw=None):
    frame = golden.render_stencil(
        np.asarray(ctrl_q, dtype=np.int64), asset.patch_neighbors,
        asset.patch_row_template, asset.patch_row_local, asset.stencil_weights,
        cam_q, stencil_frac_bits=int(asset.stencil_frac_bits),
        double_sided=np.asarray(asset.patch_double_sided),
        flip=np.asarray(asset.patch_flip),
        **(disp_kw or {}))
    return frame


def reference_for(asset, ctrl_q, camera, cam_q, terms):
    ti, tw, _ = terms
    Cq = golden.apply_stencils(np.asarray(ctrl_q, dtype=np.int64), ti, tw,
                               frac_bits=int(asset.stencil_frac_bits))
    vc = golden.view_transform(Cq, cam_q.view).astype(np.float64) / 4096.0
    vc = vc.reshape(-1, 4, 4, 3)
    ref = reference.render_reference_centers(vc, "bezier", camera, spacing=1.0,
                                             max_steps=128)
    return Cq, ref


def temporal_stability(asset, data, pose_rig, srig, motions, camera, cam_q, terms,
                      disp_kw=None):
    """相邻帧：控制点没动的区域内 G-buffer 是否逐位不变。"""
    sim = SP.SpringSimulator(srig)
    first = np.asarray(motions[0], dtype=np.float64)
    for _ in range(120):
        sim.advance(first, 1.0 / 60.0)
    frames = []
    cps = []
    for f in range(min(3, len(motions))):
        m = np.asarray(motions[f], dtype=np.float64)
        skin = sim.advance(m, 1.0 / 60.0)
        weights = M.expression_weight_vector(m, asset.expression_names)
        wq = M.quantize_expression_weights(weights)
        rot, trans = M.quantize_skin_matrices(skin)
        cp = C.update(data, wq, rot, trans)
        frame = render_gold(asset, cp, camera, cam_q, disp_kw)
        frames.append(frame)
        cps.append(cp)
    result = {"pairs": [], "static_region_pixels": 0, "static_region_changed": 0,
              "flicker_pixels": 0}
    for f in range(len(frames) - 1):
        a, b = frames[f], frames[f + 1]
        moved = np.any(cps[f] != cps[f + 1], axis=1)
        pmat = np.asarray(asset.patch_material)
        # 逐片是否移动：片内邻域任一控制点移动
        patch_moved = np.zeros(asset.patch_row_template.shape[0], dtype=bool)
        for p, neigh in enumerate(asset.patch_neighbors):
            patch_moved[p] = bool(moved[np.asarray(neigh, dtype=np.int64)].any())
        pa = np.asarray(a.patch_id)
        pb = np.asarray(b.patch_id)
        valid = (pa >= 0) & (pb >= 0)
        static = valid.copy()
        good = np.nonzero(valid)
        static[good] = ~patch_moved[pa[good]]
        changed = (a.depth != b.depth) | (a.patch_id != b.patch_id) | \
                  (a.u != b.u) | (a.v != b.v)
        flicker = valid & (pa != pb) & ~patch_moved[np.clip(pa, 0, len(patch_moved) - 1)] & \
            ~patch_moved[np.clip(pb, 0, len(patch_moved) - 1)]
        result["pairs"].append({
            "frame": f,
            "static_pixels": int(static.sum()),
            "static_changed": int((static & changed).sum()),
            "flicker_pixels": int(flicker.sum()),
        })
        result["static_region_pixels"] += int(static.sum())
        result["static_region_changed"] += int((static & changed).sum())
        result["flicker_pixels"] += int(flicker.sum())
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="M3.4 运动中的接缝与孔洞")
    ap.add_argument("--frames", type=int, default=4, help="每段每镜头的抽样帧数")
    ap.add_argument("--clips", nargs="+", default=["turn", "look_around", "blink_talk", "expression_combo"])
    ap.add_argument("--asset", type=Path, default=ASSET)
    ap.add_argument("--disp", action="store_true",
                    help="读资产的位移贴图与共享边块再渲染（经 sru.asset.render.render_kwargs）；"
                         "默认不读位移（只量几何 + 模板 + 缝合），M2.63")
    ap.add_argument("--out-dir", type=Path, default=REPO / "tmp" / "check_motion_holes")
    ap.add_argument("--image-dir", type=Path, default=REPO / "tmp" / "check_motion_holes" / "images")
    args = ap.parse_args(argv)

    asset = read_sru(args.asset)
    disp_kw = None
    if args.disp:
        disp_kw = render_kwargs(asset, disp_map=dense_disp(asset))
    data = C.ControlUpdateData.from_asset(asset)
    pose_rig = M.PoseRig.from_asset(asset)
    srig = SP.SpringRig(pose_rig, asset.spring_data, asset.bone_nodes)
    terms = build_terms(asset)
    groups = row_groups(asset, terms[0], terms[1])
    report = {"asset": str(args.asset), "size": list(SIZE), "frames_per_clip": args.frames,
              "clips": {}, "common_rows": {"rows_checked": 0, "shared_rows": 0, "mismatched": 0},
              "temporal": {}, "disp": bool(args.disp)}
    worst_frames = []
    t_all = time.perf_counter()

    for clip_name in args.clips:
        motions, fps, label, body_frames, root_frames = clip_frames(clip_name)
        sim = SP.SpringSimulator(srig)
        first = np.asarray(motions[0], dtype=np.float64)
        for _ in range(120):
            sim.advance(first, 1.0 / 60.0,
                        body=body_frames[0] if body_frames is not None else None,
                        root=root_frames[0] if root_frames is not None else None)
        skins, cps, deltas = [], [], [0.0]
        for f in range(len(motions)):
            m = np.asarray(motions[f], dtype=np.float64)
            body = body_frames[f] if body_frames is not None else None
            root = root_frames[f] if root_frames is not None else None
            skin = sim.advance(m, 1.0 / 60.0, body=body, root=root)
            weights = M.expression_weight_vector(m, asset.expression_names)
            wq = M.quantize_expression_weights(weights)
            rot, trans = M.quantize_skin_matrices(skin)
            cp = C.update(data, wq, rot, trans)
            skins.append(skin)
            cps.append(cp)
            if f:
                deltas.append(float(np.abs(cp - cps[-2]).max()))
        # 均匀抽样 + 运动最剧烈的帧
        count = max(2, int(args.frames))
        picks = sorted(set(np.linspace(0, len(motions) - 1, count).round().astype(int).tolist()
                           + [int(np.argmax(deltas))]))
        clip_report = {"fps": float(fps), "frames": picks,
                       "max_frame_delta_q12": float(max(deltas)), "cameras": {}}
        for cam_name in CAMS:
            camera = make_camera(cam_name)
            cam_q = quantize.quantize_camera(camera, rate=1.0)
            rows = []
            for f in picks:
                t0 = time.perf_counter()
                frame = render_gold(asset, cps[f], camera, cam_q, disp_kw)
                Cq, ref = reference_for(asset, cps[f], camera, cam_q, terms)
                metrics = frame_metrics(asset, frame, ref, camera)
                metrics["frame"] = int(f)
                metrics["seconds"] = round(time.perf_counter() - t0, 2)
                rows.append(metrics)
                chk = check_common_rows(Cq.reshape(-1, 16, 3), groups)
                report["common_rows"]["rows_checked"] += chk["rows"]
                report["common_rows"]["shared_rows"] += chk["shared_rows"]
                report["common_rows"]["mismatched"] += chk["mismatched"]
                worst_frames.append((metrics["internal_hole_rate"], clip_name, cam_name, f,
                                     frame, ref, float(deltas[f])))
                print(f"[{clip_name}/{cam_name}] frame {f}: internal "
                      f"{metrics['internal_hole_rate'] * 100:.4f}% seam "
                      f"{metrics['seam_hole_rate'] * 100:.4f}% total "
                      f"{metrics['total_hole_rate'] * 100:.4f}% offset "
                      f"{metrics['contour_offset_mean_px']:+.3f}px", flush=True)
            clip_report["cameras"][cam_name] = rows
        # 时间稳定性：blink_talk 的相邻前 3 帧（脸动、衣服不动）
        if clip_name in ("blink_talk", "look_around"):
            camera = make_camera("bust")
            cam_q = quantize.quantize_camera(camera, rate=1.0)
            report["temporal"][clip_name] = temporal_stability(
                asset, data, pose_rig, srig, motions, camera, cam_q, terms, disp_kw)
        report["clips"][clip_name] = clip_report
        print(f"[{clip_name}] done", flush=True)

    # 汇总
    summary = {}
    for clip_name, cr in report["clips"].items():
        for cam_name, rows in cr["cameras"].items():
            key = f"{clip_name}/{cam_name}"
            summary[key] = {
                "internal_hole_rate_max": max(r["internal_hole_rate"] for r in rows),
                "internal_hole_rate_mean": float(np.mean([r["internal_hole_rate"] for r in rows])),
                "seam_hole_rate_max": max(r["seam_hole_rate"] for r in rows),
                "total_hole_rate_max": max(r["total_hole_rate"] for r in rows),
                "contour_offset_mean_abs_max": max(abs(r["contour_offset_mean_px"]) for r in rows),
                "contour_offset_p95_abs_max": max(r["contour_offset_p95_abs_px"] for r in rows),
                "bitwidth_splits": max(r["bitwidth_splits"] for r in rows),
                "adjacent_power_diff_edges": max(r["adjacent_power_diff_edges"] for r in rows),
                "dicer_bits": max(r["dicer_bits"] for r in rows),
            }
    # 静止帧对照：每段任务的第一帧（中性/起始帧）单独给一条
    report["summary"] = summary
    report["common_rows"]["ok"] = report["common_rows"]["mismatched"] == 0
    report["seconds"] = round(time.perf_counter() - t_all, 1)

    # 最差 2 帧的孔洞掩码
    worst_frames.sort(key=lambda x: -x[0])
    masks = []
    for i, (rate, clip_name, cam_name, f, frame, ref, delta) in enumerate(worst_frames[:2]):
        g_cov = np.asarray(frame.depth) != -1
        ref_cov = np.asarray(ref["coverage"], dtype=bool)
        holes = ref_cov & ~g_cov
        img = np.zeros((*holes.shape, 3), dtype=np.uint8)
        img[ref_cov] = (70, 70, 70)
        img[holes] = (255, 40, 40)
        img[holes & dilate4(boundary(ref_cov), 1)] = (255, 200, 0)
        up = np.kron(img, np.ones((3, 3, 1), dtype=np.uint8))
        path = args.image_dir / f"m3_4_holes_{i + 1}_{clip_name}_{cam_name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(up).save(path)
        masks.append({"path": str(path), "clip": clip_name, "camera": cam_name,
                      "frame": int(f), "internal_rate": rate,
                      "frame_delta_q12": delta})
    report["masks"] = masks

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "m3_4_motion_holes.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    print("common rows:", report["common_rows"])
    print("temporal:", report["temporal"])
    print("wrote", out, "masks", [m["path"] for m in masks], f"({report['seconds']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
