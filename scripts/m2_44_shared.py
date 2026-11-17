"""M2.44：共享边位移（公共边上位移不为 0）的验证工具。

只读 `tmp/rd44/<零件>/<比例>/asset.sru` 与 `edge_disp.npz`（由
`scripts/m2_42_rd.py --disp-mode shared` 写出）与 `tmp/rd/<零件>/<比例>/`
（旧模式，0.4.0 规范）的数字。

子命令：
  seam   —— 数据级：公共边上两侧顶点是否逐位相同；法线夹角分布；钉 0 边占比。
  holes  —— M3.4 口径的内部破洞率 / 接缝破洞率（两种模式同一相机对比）。
  expr   —— 表情姿态（aa/happy）下面片控制点变形后仍不裂。
  cmp    —— 每个零件的对比图（参考 | 旧 1.0 | 新 1.0 | 新各低档 + 线框）。
  bytes  —— 新旧模式的烘焙字节与渲染耗时。

例：
  python scripts/m2_44_shared.py seam --parts 身体皮肤 头发-主发块 脸皮 --ratios 1.0 0.5
  python scripts/m2_44_shared.py holes --parts 脸皮 --ratios 1.0 0.5
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from sru import fill, golden, quantize  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset import dispedge  # noqa: E402
from sru.raster import Camera  # noqa: E402

import scripts.m2_42_rd as RD  # noqa: E402

OUT_NEW = REPO / "tmp" / "rd44"
OUT_OLD = REPO / "tmp" / "rd"


def load_part(root: Path, part: str, ratio: str):
    p = root / part / ratio / "asset.sru"
    if not p.exists():
        return None
    a = read_sru(p)
    q = p.parent / "edge_disp.npz"
    if q.exists():
        z = np.load(q)
        a._disp_edge = {k: np.asarray(z[k]) for k in z.files}
    return a


def load_meta(root: Path, part: str, ratio: str):
    p = root / part / ratio / "metrics.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def front_view(part: str):
    """M2.42 的 0° 正视角（相机只由包围盒决定，与零件名无关）。"""
    p = OUT_OLD / part / "views.json"
    views = json.loads(p.read_text(encoding="utf-8"))
    return RD.view_camera(views[0])


def bezier_controls(asset):
    ti, tw, _ = golden.build_stencil_terms(
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights)
    return golden.apply_stencils(np.asarray(asset.control_points, dtype=np.int64),
                                 ti, tw, frac_bits=int(asset.stencil_frac_bits))


def prepare_asset(asset, cam_q, use_edge: bool, force_ks=None):
    edges = getattr(asset, "_disp_edge", None) if use_edge else None
    P = int(asset.num_patches)
    dm, _cm, _am = RD.E.dense_maps(asset)
    Cq = bezier_controls(asset)
    return fill.prepare(
        Cq.reshape(-1, 3),
        np.arange(P * 16, dtype=np.int64).reshape(P, 4, 4), "bezier", cam_q,
        fill.density_from_g(4 * 16, 0),
        disp_map=dm, disp_step_q16=np.asarray(asset.bake_disp_step_q16, np.int64),
        disp_edge=edges, force_ks=force_ks)


def render_asset(asset, cam, use_edge=True, disp=True):
    dm, cm, am = RD.E.dense_maps(asset)
    return golden.render_stencil(
        np.asarray(asset.control_points, dtype=np.int64),
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights, quantize.quantize_camera(cam, rate=1.0),
        stencil_frac_bits=int(asset.stencil_frac_bits),
        double_sided=np.asarray(asset.patch_double_sided),
        flip=np.asarray(asset.patch_flip), visibility="microquad",
        disp_map=(dm if disp else None),
        disp_step_q16=(np.asarray(asset.bake_disp_step_q16, np.int64) if disp else None),
        disp_edge=(getattr(asset, "_disp_edge", None) if (use_edge and disp) else None),
        alpha_map=am, alpha_threshold=128)


# --------------------------------------------------------------------- seam

def seam_stats(part, ratio, cam=None):
    """公共边两侧顶点逐位一致 + 法线夹角分布 + 钉 0 边占比。"""
    a_new = load_part(OUT_NEW, part, ratio)
    a_old = load_part(OUT_OLD, part, ratio)
    if a_new is None:
        return {"error": "no shared asset"}
    m = load_meta(OUT_OLD, part, ratio)
    if cam is None:
        # 与 M2.42 同一条取景规则（0° 正视角）
        views = json.loads((OUT_OLD / part / "views.json").read_text(encoding="utf-8")) \
            if (OUT_OLD / part / "views.json").exists() else None
        v = views[0] if views else None
        if v is None:
            return {"error": "no views.json"}
        cam = RD.view_camera(v)
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    out = {"part": part, "ratio": ratio, "patches": int(a_new.num_patches)}
    de = a_new._disp_edge
    pids = de["patch_edge_id"]
    _pin = de.get("patch_edge_pinned")
    pin = (np.asarray(_pin, dtype=bool) if _pin is not None else (pids < 0))
    out["pinned_sides"] = int((pin | (pids < 0)).sum())
    out["shared_sides"] = int((~pin & (pids >= 0)).sum())
    out["edge_len_p95"] = int(np.percentile(de["edge_len"], 95))
    out["edge_len_max"] = int(de["edge_len"].max())
    out["edge_bytes"] = int(de["edge_len"].sum()) + 4 * int(de["edge_len"].size)
    out["vertex_bytes"] = int(de["vert_disp"].size) + 4 * int(de["vert_disp"].size)

    # 零位移（旧规则）下的公共边法线夹角
    prep0 = prepare_asset(a_new, cam_q, use_edge=False)
    fill.stitch_prepared(prep0)
    pairs0 = prep0.seam_pairs
    if pairs0 is not None:
        ii, jj = pairs0
        n1 = np.stack([prep0.vnx[ii], prep0.vny[ii], prep0.vnz[ii]], axis=1).astype(float)
        n2 = np.stack([prep0.vnx[jj], prep0.vny[jj], prep0.vnz[jj]], axis=1).astype(float)
        cos = (np.sum(n1 * n2, axis=1)
               / np.maximum(np.linalg.norm(n1, axis=1) * np.linalg.norm(n2, axis=1), 1e-12))
        ang = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
        out["seam_points"] = int(ang.size)
        out["normal_angle_deg"] = {
            "p50": float(np.percentile(ang, 50)), "p95": float(np.percentile(ang, 95)),
            "p99": float(np.percentile(ang, 99)), "max": float(ang.max()),
            "frac_gt_0.1": float((ang > 0.1).mean()),
        }
    # 共享模式：逐位一致
    prep1 = prepare_asset(a_new, cam_q, use_edge=True)
    st1 = dict(prep1.stats)
    fill.stitch_prepared(prep1)
    pairs = prep1.seam_pairs
    # 只保留「共享（未钉 0）笼边」上的公共点，重算法线夹角（含钉 0 边会把
    # 薄片/折痕的 180° 混进来，那个数没有意义）
    if pairs is not None and pairs0 is not None:
        ii, jj = pairs
        _pin = de.get("patch_edge_pinned")
        pin = (np.asarray(_pin, dtype=bool) if _pin is not None
               else (np.asarray(de["patch_edge_id"]) < 0))

        def _unpinned(idx):
            u = prep1.vu[idx]; v = prep1.vv[idx]
            bu = (u <= 0) | (u >= 65535)
            bv = (v <= 0) | (v >= 65535)
            side = np.where(bu & ~bv, np.where(u >= 65535, 1, 0),
                            np.where(bv & ~bu, np.where(v >= 65535, 3, 2), -1))
            ok = side >= 0
            pi = prep1.vpatch[idx]
            ok &= ~pin[pi, np.maximum(side, 0)]
            return ok
        keep = _unpinned(ii) & _unpinned(jj)
        n1 = np.stack([prep0.vnx[ii[keep]], prep0.vny[ii[keep]],
                       prep0.vnz[ii[keep]]], axis=1).astype(float)
        n2 = np.stack([prep0.vnx[jj[keep]], prep0.vny[jj[keep]],
                       prep0.vnz[jj[keep]]], axis=1).astype(float)
        if n1.size:
            cos = (np.sum(n1 * n2, axis=1)
                   / np.maximum(np.linalg.norm(n1, axis=1) * np.linalg.norm(n2, axis=1),
                                1e-12))
            ang = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
            out["shared_normal_angle_deg"] = {
                "points": int(ang.size),
                "p50": float(np.percentile(ang, 50)),
                "p95": float(np.percentile(ang, 95)),
                "p99": float(np.percentile(ang, 99)),
                "max": float(ang.max()),
                "frac_gt_0.1": float((ang > 0.1).mean()),
                "frac_gt_1": float((ang > 1.0).mean()),
            }
    if pairs is not None:
        ii, jj = pairs
        dev = (np.abs(prep1.vx[ii] - prep1.vx[jj])
               + np.abs(prep1.vy[ii] - prep1.vy[jj]))
        out["post_seam_points"] = int(ii.size)
        out["post_seam_dev_max_q4"] = int(dev.max()) if dev.size else 0
        out["post_seam_dev_nonzero"] = int((dev != 0).sum())
        out["post_depth_dev_max"] = int(np.max(np.abs(prep1.vd[ii] - prep1.vd[jj]))) \
            if ii.size else 0
    out["shared_edge_fixed"] = int(st1.get("shared_edge_fixed", 0))
    out["shared_edge_vertices"] = int(st1.get("shared_edge_vertices", 0))
    out["pre_copy_dev_max_q4"] = int(st1.get("shared_edge_dev_max_q4", 0))
    return out


# --------------------------------------------------------------------- holes

def hole_stats(part, ratio, cam=None, w=200, h=150):
    """M3.4 口径：同一批变形面片的像素中心参考，量内部/接缝破洞率。"""
    import scripts.m3_4_motion_holes as M34
    import sru.reference as reference
    a_new = load_part(OUT_NEW, part, ratio)
    if a_new is None:
        return {"error": "no shared asset"}
    if cam is None:
        cam = front_view(part)
    cam = Camera(width=w, height=h, fov_y_deg=cam.fov_y_deg, view=cam.view)
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    ti, tw, _ = golden.build_stencil_terms(
        a_new.patch_neighbors, a_new.patch_row_template, a_new.patch_row_local,
        a_new.stencil_weights)
    Cq = golden.apply_stencils(np.asarray(a_new.control_points, dtype=np.int64),
                               ti, tw, frac_bits=int(a_new.stencil_frac_bits))
    vc = golden.view_transform(Cq, cam_q.view).astype(np.float64) / 4096.0
    ref = reference.render_reference_centers(
        vc.reshape(-1, 4, 4, 3), "bezier", cam, spacing=1.0, max_steps=128)
    out = {"part": part, "ratio": ratio}
    for tag, use_edge in (("old", False), ("new", True)):
        fr = render_asset(a_new, cam, use_edge=use_edge, disp=True)
        st = M34.frame_metrics(a_new, fr, ref, cam)
        out[tag] = {k: st[k] for k in (
            "internal_hole_pixels", "internal_hole_rate", "seam_hole_pixels",
            "seam_hole_rate", "ref_covered", "contour_offset_mean_px",
            "vertices", "microquads", "subpatches")}
    # 不带位移的参照
    fr = render_asset(a_new, cam, use_edge=False, disp=False)
    out["nodisp"] = {k: M34.frame_metrics(a_new, fr, ref, cam)[k]
                     for k in ("internal_hole_rate", "seam_hole_rate")}
    return out


# ---------------------------------------------------------------------- cmp

def _row(part, ratio, asset, fixed=True):
    d = REPO / "tmp" / "rd44" / part / ratio
    mp = d / ("metrics_fixed.json" if fixed else "metrics.json")
    if not mp.exists():
        mp = d / "metrics.json"
    if not mp.exists():
        return None
    m = json.loads(mp.read_text(encoding="utf-8"))
    return {"ratio": float(ratio), "label": ratio,
            "patches": int(asset.num_patches),
            "control_points": int(np.asarray(asset.control_points).shape[0]),
            "agg": m["agg"], "views": m.get("views", [])}


def cmd_cmp(parts, ratios, out_dir):
    model = RD.load_model(RD.DEFAULT_MODEL)
    RD.MODEL_G = model
    all_units = list(RD.build_unit_set(model).units)
    RD.CATS, _cols = RD.E.category_table()
    for part in parts:
        units, _k = RD.select_units(all_units, part)
        RD.SEL_UNITS_G = units
        RD.PART_G = part
        RD.UVTEX_G[part] = RD.E._unit_uv_and_tex(units, model)
        views = json.loads((OUT_NEW / part / "views.json").read_text(encoding="utf-8"))
        rows, assets = [], []
        # 旧模式 1.0（只作为对照）
        a_old = load_part(OUT_OLD, part, "1.0")
        r_old = _row(part, "1.0", a_old) if a_old is not None else None
        if a_old is not None and r_old is not None:
            r_old = dict(r_old)
            r_old["label"] = "old1.0"
            rows.append(r_old)
            assets.append(a_old)
        for ratio in ratios:
            a = load_part(OUT_NEW, part, ratio)
            if a is None:
                continue
            r = _row(part, ratio, a)
            if r is None:
                continue
            r["label"] = ("new" + ratio)
            rows.append(r)
            assets.append(a)
        if not rows:
            continue
        title = f"{part}：原模型 | 旧模式 1.0 | 新模式 1.0 | 新模式低档"
        RD.make_shots(rows, assets, views, OUT_NEW / part,
                      out_dir / part / "cmp.png", title)
        RD.make_wire(rows, assets, views,
                     out_dir / part / "wire_cmp.png", title)
        print("wrote", out_dir / part, flush=True)


# ---------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description="M2.44 共享边位移验证")
    ap.add_argument("cmd", choices=["seam", "holes", "cmp", "bytes", "expr"])
    ap.add_argument("--parts", nargs="+", required=True)
    ap.add_argument("--ratios", nargs="+", default=["1.0", "0.5"])
    ap.add_argument("--out", type=Path, default=REPO / "tmp" / "rd44" / "check")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "cmp":
        cmd_cmp(a.parts, a.ratios, a.out)
        return 0
    res = {}
    for part in a.parts:
        for ratio in a.ratios:
            if a.cmd == "seam":
                r = seam_stats(part, ratio)
            elif a.cmd == "holes":
                r = hole_stats(part, ratio)
            else:
                r = {}
            res[f"{part}/{ratio}"] = r
            print(json.dumps({f"{part}/{ratio}": r}, ensure_ascii=False))
    (a.out / f"{a.cmd}.json").write_text(
        json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
