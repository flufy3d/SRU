#!/usr/bin/env python
"""M2.59 B：Spot 上比较三条建笼路线（quadsimp | QuadriFlow | 理想笼）。

流程：
  1. QuadriFlow 一次 Blender 调用里跑 120/180/244/300/400/600 六个目标面数；
  2. 每个结果当控制笼，跑「极限曲面贴回原表面」（`cage_from_quads`）再编译
     `tmp/spot/q_<N>.sru`（`--disp-edge shared`，其余与 M2.57 相同）；
  3. 用 M2.57 的同一套评估（16 视角 + 两个特写）量 q_* 与旧资产，按 M2.57 第 4 节的
     四条判据判「过线」；
  4. 出对照图：正 / 侧 / 背 / 俯，原三角网格 | quadsimp 同片数 | QuadriFlow | 理想 244；
     以及标出非规则点（价数 ≠ 4）的线框图。

不修改 `sru/` 与已有脚本；旧资产只读。

    python scripts/m2_59_spot.py --targets 120 180 244 300 400 600 \
        --out-json tmp/spot/q_summary.json --images
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import m2_59_quadriflow as QF  # noqa: E402
from sru.asset import generic  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.stencil import build_stencils, patch_control_points  # noqa: E402

import m2_57_eval as E57  # noqa: E402
import m2_41_wireframe as W  # noqa: E402

OBJ = E57.DEFAULT_OBJ
TEX = E57.DEFAULT_TEX
SPOT = REPO / "tmp" / "spot"
IDEAL = SPOT / "spot_ideal180.sru"
OLD = {120: SPOT / "spot_120.sru", 180: SPOT / "spot_180.sru",
       300: SPOT / "spot_300.sru", 600: SPOT / "spot_600.sru"}
# M2.57 第 4 节的四条判据（先定后看，不改）
CRIT = {"iou_mean": 0.98, "iou_worst": 0.97, "depth_p95_rel": 0.007,
        "color_mae_1px": 2.5, "color_dots": 200.0}


def _jsonable(o):
    return QF._jsonable(o)


# --------------------------------------------------------------------------- #
# 建笼 + 编译
# --------------------------------------------------------------------------- #

def build_spot(targets, rebuild=True, blender=None, verbose=True):
    obj = generic.load_obj(OBJ, TEX)
    jobs = [{"name": f"spot_{n}", "vertices": obj.positions,
             "triangles": obj.triangles, "target_faces": int(n),
             "preserve_boundary": True} for n in targets]
    t0 = time.time()
    recs = QF.quadriflow_batch(jobs, blender=blender, verbose=verbose)
    if verbose:
        print(f"[quadriflow] {len(recs)} 个目标，{time.time() - t0:.1f}s", flush=True)
    out = []
    for n, rec in zip(targets, recs):
        row = {"target": int(n), "status": rec.get("status"),
               "reason": rec.get("reason", ""),
               "quadriflow": {k: v for k, v in rec.items()
                              if k not in ("vertices", "faces")}}
        if rec.get("status") != "ok":
            out.append(row)
            continue
        V, Qm, st = QF.cage_from_quads(rec["vertices"], rec["faces"],
                                       obj.positions, obj.triangles)
        row["cage"] = {k: v for k, v in st.items()
                       if not isinstance(v, np.ndarray)}
        row["cage"]["points"] = int(len(V))
        row["cage"]["quads"] = int(len(Qm))
        if rebuild:
            sru = SPOT / f"q_{n}.sru"
            t1 = time.time()
            asset, _o, meta = QF.compile_quad_cage(
                OBJ, V, Qm, TEX, out=sru, disp_edge="shared", level=32,
                cap_max_mm=48.0, same_face_hits=False, verbose=False,
                source_note="Keenan Crane model repository, public domain")
            row["compile_s"] = round(time.time() - t1, 1)
            row["patches"] = meta["patches"]
            row["control_points"] = meta["control_points"]
            row["file_bytes"] = meta.get("size_bytes")
            row["patch_check"] = meta["patch_check"]
            row["bake"] = meta["bake"]
            np.savez(SPOT / f"q_{n}_cage.npz", vertices=V, quads=Qm,
                     stats=np.array([json.dumps(row["cage"], ensure_ascii=False)]))
            (SPOT / f"q_{n}_stats.json").write_text(
                json.dumps(_jsonable(row), indent=1, ensure_ascii=False),
                encoding="utf-8")
        out.append(row)
    return out


# --------------------------------------------------------------------------- #
# 非规则点与它们附近的曲面误差
# --------------------------------------------------------------------------- #

def _sample_patch_distances(asset, quads, obj, n=8):
    """每片 n×n 个极限曲面点到原网格的距离（mm），返回 (P, n*n) 与点云。"""
    from sru.asset.bake import patch_grid_color_points
    from scipy.spatial import cKDTree
    V = np.asarray(asset.control_points, np.float64) / float(1 << int(asset.ctrl_frac_bits))
    st = build_stencils(V, np.asarray(quads, np.int64))
    C = patch_control_points(V, st)
    tri = obj.positions[obj.triangles]
    tree = cKDTree(tri.mean(axis=1))
    P = C.shape[0]
    dist = np.zeros((P, n * n), np.float64)
    pts = np.zeros((P, n * n, 3), np.float64)
    for p in range(P):
        g = patch_grid_color_points(C[p], n)
        pts[p] = g.reshape(-1, 3)
        dist[p] = E57._dist_to_tris(pts[p], tri, tree, k=8)
    return dist, pts, V


def irregular_report(asset, quads, obj):
    q = np.asarray(quads, np.int64).reshape(-1, 4)
    n = int(np.max(q)) + 1
    e = np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]], 0)
    e = e[e[:, 0] != e[:, 1]]
    e = np.unique(np.sort(e, 1), axis=0)
    deg = np.bincount(e.ravel(), minlength=n)
    irr = np.nonzero(deg != 4)[0]
    dist, pts, V = _sample_patch_distances(asset, q, obj, n=8)
    per_patch_p95 = np.percentile(dist, 95, axis=1)
    global_p95 = float(np.percentile(dist, 95))
    near = []
    patch_of_vertex = {}
    for pi, row in enumerate(q):
        for vid in row:
            patch_of_vertex.setdefault(int(vid), []).append(pi)
    for vid in irr.tolist():
        pis = patch_of_vertex.get(vid, [])
        vals = per_patch_p95[pis] if pis else np.zeros(0)
        near.append({"vertex": int(vid), "valence": int(deg[vid]),
                     "pos_mm": (V[vid] * 1000.0).round(1).tolist(),
                     "patches": len(pis),
                     "patch_surface_p95_mm": float(vals.max()) if vals.size else None})
    # 按位置聚类（简单的网格聚类，只为在报告里描述「角/耳/腿根」）
    clusters = []
    for rec in near:
        p = np.asarray(rec["pos_mm"], np.float64)
        placed = False
        for c in clusters:
            if np.linalg.norm(p - c["center_mm"]) < 90.0:
                c["members"].append(rec["vertex"])
                c["center_mm"] = np.mean([near[irr.tolist().index(x)]["pos_mm"]
                                          for x in c["members"]], axis=0)
                placed = True
                break
        if not placed:
            clusters.append({"center_mm": p, "members": [rec["vertex"]]})
    for c in clusters:
        c["center_mm"] = [float(x) for x in np.round(c["center_mm"], 1)]
        c["count"] = len(c["members"])
    return {"irregular_count": int(len(irr)),
            "irregular_frac": float(len(irr) / max(n, 1)),
            "valence_hist": {int(k): int(v) for k, v in zip(*np.unique(deg, return_counts=True))},
            "all_patch_surface_p95_mm": global_p95,
            "irregular_patch_surface_p95_mean_mm": float(
                np.mean([x["patch_surface_p95_mm"] for x in near
                         if x["patch_surface_p95_mm"] is not None])),
            "irregular_patch_surface_p95_max_mm": float(
                np.max([x["patch_surface_p95_mm"] for x in near
                        if x["patch_surface_p95_mm"] is not None])),
            "clusters": clusters, "vertices": near}


# --------------------------------------------------------------------------- #
# 判据与表
# --------------------------------------------------------------------------- #

def judge(rec):
    agg = rec["agg"]
    geo = rec["geom"]
    checks = {
        "iou_mean": agg.get("iou_mean", 0.0) >= CRIT["iou_mean"],
        "iou_worst": agg.get("iou_worst", 0.0) >= CRIT["iou_worst"],
        "depth_p95_rel": agg.get("depth_p95_mean", 1e9) / max(geo["bbox_diag_mm"], 1e-9)
        <= CRIT["depth_p95_rel"],
        "color_mae_1px": agg.get("color_mae_1px_mean", 1e9) <= CRIT["color_mae_1px"],
        "color_dots": agg.get("color_dots_mean", 1e9) <= CRIT["color_dots"],
    }
    return bool(all(checks.values())), checks


def row_of(label, rec):
    agg = rec["agg"]
    geo = rec["geom"]
    ok, checks = judge(rec)
    return {"label": label, "patches": int(rec["patches"]),
            "control_points": int(rec["control_points"]),
            "file_bytes": int(rec["file_bytes"]),
            "iou_mean": agg.get("iou_mean"), "iou_worst": agg.get("iou_worst"),
            "depth_p50": agg.get("depth_p50_mean"),
            "depth_p95": agg.get("depth_p95_mean"),
            "depth_p95_rel": agg.get("depth_p95_mean") / geo["bbox_diag_mm"],
            "color_1px": agg.get("color_mae_1px_mean"),
            "color_dots": agg.get("color_dots_mean"),
            "surface_p50": geo.get("disp_median_mm"),
            "surface_p95": geo.get("disp_p95_mm"),
            "surface_max": geo.get("disp_max_mm"),
            "nodisp_iou": agg.get("iou_nodisp_mean"),
            "nodisp_p95": agg.get("depth_p95_nodisp_mean"),
            "pass": ok, "checks": checks}


def load_eval(path):
    if not Path(path).exists():
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def own_ref_cache(cache_dir=SPOT / "q_ref"):
    """把 `m2_57_eval.ref_view` 的参考图缓存换到本工具自己的目录。

    原来的 `tmp/spot/_ref/s512/closeup_head.npz` 是旧的取景留下的（同一文件被不同
    相机复用），直接读会让所有资产在头部特写上量出约 1 m 的深度差（实测 spot_180
    的 IoU 0.955 -> 0.517）。本工具统一用一份新缓存，并把旧资产也一起重测，
    保证三条曲线是同一个参考。
    """
    import m2_5_eval as E

    def ref_view(units, uvtex, cam, _cache_dir, tag, force=False):
        d = Path(cache_dir) / "s512"
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{tag}.npz"
        if p.exists() and not force:
            z = np.load(p)
            return (np.asarray(z["mask"], bool), np.asarray(z["depth"], np.float64),
                    np.asarray(z["rgb"], np.uint8))
        mask, _cat, depth, rgb = E.rasterize_ref(units, cam, E57.CATS, uvtex)
        np.savez(p, mask=mask, depth=depth.astype(np.float32), rgb=rgb)
        return mask, depth, rgb

    E57.ref_view = ref_view
    return ref_view


# --------------------------------------------------------------------------- #
# 图
# --------------------------------------------------------------------------- #

def _strip(panels, out, header):
    W.compose_strip(panels, out, header, True)


def make_images(sets, out_dir=SPOT, directions=("front", "side", "back", "top"),
                doc_dir=None, doc_n=None):
    """sets = [(N, [(label, sru_path), ...])]；每个 N 出一组正/侧/背/俯对照图。"""
    obj, units, uvtex = E57.scene()
    import m2_5_eval as E
    made = []
    for n, tags in sets:
        assets = [(label, *E57.asset_of(p)) for label, p in tags if Path(p).exists()]
        for direction in directions:
            cam = E57.named_view(obj, direction)["cam"]
            rmask, _rc, _rd, rrgb = E.rasterize_ref(units, cam, E57.CATS, uvtex)
            ref_img = np.full((cam.height, cam.width, 3), 235, np.uint8)
            ref_img[rmask] = rrgb[rmask]
            panels = [(ref_img, "原三角网格 + 贴图", f"{obj.triangles.shape[0]} 三角形")]
            for label, a, _q in assets:
                panels.append((E57.image_asset(a, cam, E57.maps_of(a), textured=True),
                               label, f"{a.num_patches} 片 / {a.num_control_points} 点"))
            out = Path(out_dir) / f"q_cmp_{n}_{direction}.png"
            _strip(panels, out, f"Spot QuadriFlow {n}  {direction}")
            made.append(str(out))
            wpan = [(E57.image_wire_panel(obj, units, uvtex, cam), "原三角网格",
                     f"{obj.triangles.shape[0]} 三角形")]
            for label, a, q in assets:
                wpan.append((E57.image_asset(a, cam, E57.maps_of(a), textured=False),
                             label, f"{a.num_patches} 片 / {a.num_control_points} 点"))
            wout = Path(out_dir) / f"q_wire_{n}_{direction}.png"
            _strip(wpan, wout, f"Spot 线框（QuadriFlow {n}）  {direction}")
            made.append(str(wout))
            if doc_dir is not None and n == doc_n:
                shutil.copy2(out, Path(doc_dir) / f"m2_59_cmp_{direction}.png")
                shutil.copy2(wout, Path(doc_dir) / f"m2_59_wire_{direction}.png")
        for v in E57.closeup_views(obj):
            cam = v["cam"]
            rmask, _rc, _d, rrgb = E.rasterize_ref(units, cam, E57.CATS, uvtex)
            ref_img = np.full((cam.height, cam.width, 3), 235, np.uint8)
            ref_img[rmask] = rrgb[rmask]
            panels = [(ref_img, "原三角网格 + 贴图", v["name"])]
            for label, a, _q in assets:
                panels.append((E57.image_asset(a, cam, E57.maps_of(a), textured=True),
                               label, f"{a.num_patches} 片"))
            out = Path(out_dir) / f"q_cmp_{n}_{v['name']}.png"
            _strip(panels, out, f"Spot QuadriFlow {n}  {v['name']}")
            made.append(str(out))
    return made


def irregular_image(sru_path, out_path, obj, direction="side", size=512):
    from PIL import Image, ImageDraw
    import m2_5_eval as E
    asset, quads = E57.asset_of(Path(sru_path))
    cam = E57.named_view(obj, direction, size=size)["cam"]
    units = [type("U", (), {"positions": obj.positions, "triangles": obj.triangles,
                            "category": "mesh", "name": "mesh"})()]
    images = []
    from sru import golden
    fr = E57.render(asset, cam, maps=E57.maps_of(asset), disp=True)
    pid = np.asarray(fr.patch_id, np.int64)
    depth = np.asarray(fr.depth, np.float64) / 65536.0
    V = np.asarray(asset.control_points, np.float64) / float(1 << int(asset.ctrl_frac_bits))
    q = np.asarray(quads, np.int64).reshape(-1, 4)
    n = int(q.max()) + 1
    e = np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]], 0)
    e = np.unique(np.sort(e[e[:, 0] != e[:, 1]], 1), axis=0)
    deg = np.bincount(e.ravel(), minlength=n)
    irr = np.nonzero(deg != 4)[0]
    img = E57.image_asset(asset, cam, E57.maps_of(asset), textured=False)
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    x, y, z = E.project(cam, V)
    for vid in irr.tolist():
        xi, yi = int(round(x[vid])), int(round(y[vid]))
        if not (0 <= xi < cam.width and 0 <= yi < cam.height) or z[vid] <= cam.near:
            continue
        if pid[yi, xi] < 0:
            continue
        if abs(depth[yi, xi] - z[vid]) > 0.02:
            continue
        r = 4
        dr.ellipse([xi - r, yi - r, xi + r, yi + r], outline=(220, 30, 40), width=2)
    im.save(out_path)
    return str(out_path), int(len(irr))


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #

def write_markdown(path, rows, curve, extra):
    L = ["# M2.59 Spot：三条建笼曲线", "",
         "| 路线 | 目标 | 片 | 点 | IoU均 | IoU最差 | 深度p50 | 深度p95 | p95/对角 "
         "| 颜色1px | 色点 | 曲面p50 | 曲面p95 | 过线 |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        L.append(f"| {r['label']} | {r.get('target', '')} | {r['patches']} "
                 f"| {r['control_points']} | {r['iou_mean']:.4f} | {r['iou_worst']:.4f} "
                 f"| {r['depth_p50']:.2f} | {r['depth_p95']:.2f} "
                 f"| {100 * r['depth_p95_rel']:.2f}% | {r['color_1px']:.2f} "
                 f"| {r['color_dots']:.0f} | {r['surface_p50']:.2f} "
                 f"| {r['surface_p95']:.1f} | {'是' if r['pass'] else '**否**'} |")
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description="M2.59 Spot QuadriFlow 对照")
    ap.add_argument("--targets", nargs="+", type=int,
                    default=[120, 180, 244, 300, 400, 600])
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--images", action="store_true")
    ap.add_argument("--doc-dir", type=Path, default=REPO / "docs" / "images")
    ap.add_argument("--out-json", type=Path, default=SPOT / "q_summary.json")
    ap.add_argument("--blender", default=None)
    a = ap.parse_args(argv)

    rows = []
    t_start = time.time()
    if not a.skip_build:
        rows = build_spot(a.targets, blender=a.blender)
        (SPOT / "q_build.json").write_text(
            json.dumps(_jsonable(rows), indent=1, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(_jsonable([{k: r.get(k) for k in
                                     ("target", "status", "reason", "patches",
                                      "control_points", "compile_s")} for r in rows]),
                         indent=1, ensure_ascii=False))

    # 评估：q_* + 旧的 quadsimp / 理想笼，全部用同一份新参考缓存重测
    own_ref_cache()
    evaluate = []
    for n in (40, 80, 120, 180, 300, 600):
        p = SPOT / f"spot_{n}.sru"
        if p.exists():
            evaluate.append(str(p))
    if IDEAL.exists():
        evaluate.append(str(IDEAL))
    q_assets = [SPOT / f"q_{n}.sru" for n in a.targets if (SPOT / f"q_{n}.sru").exists()]
    evaluate += [str(p) for p in q_assets]
    q_eval_path = SPOT / "q_eval_all.json"
    if not a.skip_eval and evaluate:
        E57.run(evaluate, out_json=q_eval_path, do_images=False)
    q_eval = load_eval(q_eval_path) or {"assets": []}
    old_eval = q_eval

    by_stem = {}
    for rec in old_eval["assets"]:
        by_stem[Path(rec["asset"]).stem] = rec

    def rec_of(stem):
        return by_stem.get(stem)

    rows = []
    for n in (40, 80, 120, 180, 300, 600):
        rec = rec_of(f"spot_{n}")
        if rec:
            r = row_of("quadsimp", rec)
            r["target"] = n
            rows.append(r)
    if rec_of("spot_ideal180"):
        r = row_of("理想笼", rec_of("spot_ideal180"))
        r["target"] = 244
        rows.append(r)
    for n in a.targets:
        rec = rec_of(f"q_{n}")
        if rec:
            r = row_of("QuadriFlow", rec)
            r["target"] = n
            rows.append(r)

    # 非规则点与局部曲面误差
    irregular = {}
    if q_assets:
        obj = generic.load_obj(OBJ, TEX)
        for n in a.targets:
            p = SPOT / f"q_{n}.sru"
            if not p.exists():
                continue
            asset, quads = E57.asset_of(p)
            irregular[f"q_{n}"] = irregular_report(asset, quads, obj)
    out = {"targets": a.targets, "criteria": CRIT, "rows": rows,
           "irregular": irregular,
           "build": (json.loads((SPOT / "q_build.json").read_text(encoding="utf-8"))
                     if (SPOT / "q_build.json").exists() else []),
           "seconds": round(time.time() - t_start, 1)}
    Path(a.out_json).write_text(json.dumps(_jsonable(out), indent=1, ensure_ascii=False),
                                encoding="utf-8")
    write_markdown(SPOT / "q_summary.md", rows, a.targets, irregular)
    print((SPOT / "q_summary.md").read_text(encoding="utf-8"))

    if a.images and q_assets:
        sets = []
        for n, old in ((180, SPOT / "spot_180.sru"), (244, SPOT / "spot_300.sru"),
                       (300, SPOT / "spot_300.sru"), (600, SPOT / "spot_600.sru")):
            if not (SPOT / f"q_{n}.sru").exists():
                continue
            sets.append((n, [(f"quadsimp {old.stem.split('_')[-1]}", old),
                             (f"QuadriFlow {n}", SPOT / f"q_{n}.sru"),
                             ("理想笼 244", IDEAL)]))
        make_images(sets, out_dir=SPOT, doc_dir=a.doc_dir, doc_n=244)
        # 非规则点图（侧 / 上 / 前）
        for n in (180, 244, 300):
            p = SPOT / f"q_{n}.sru"
            if not p.exists():
                continue
            for d in ("side", "front", "top"):
                op = SPOT / f"q_irregular_{n}_{d}.png"
                irregular_image(p, op, obj, direction=d)
        for d in ("side", "front", "top"):
            src = SPOT / f"q_irregular_244_{d}.png"
            if src.exists():
                shutil.copy2(src, a.doc_dir / f"m2_59_irregular_{d}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
