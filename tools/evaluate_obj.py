#!/usr/bin/env python
"""M2.57 评估：Spot 通用编译资产 vs 原三角网格。

指标口径与溟月评估一致（`tools/evaluate_bake.py`）：
  - 参考 = 原三角网格 + 贴图（纯贴图色、无光照，最近邻取样）；
  - 轮廓 IoU、深度中位/95 分位（mm，以及占包围盒对角线的比例）；
  - 颜色误差（原口径 / 1 像素口径）、孤立色点；
  - 位移后曲面到原网格的距离（中位/95/最大）。

取景（512×512，模型占画面约 80%）：水平 8 个方向 + 俯 30° 4 个 + 仰 30° 2 个，
外加头部、身体斑纹两个特写。相机距离由包围盒投影高/宽二分求解（`m2_42_rd`）。

    python -m tools.evaluate_obj --assets tmp/spot/spot_180.sru \
        --model-obj ... --texture ... --json tmp/spot/eval_180.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO,):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sru.core import golden, quantize, xp  # noqa: E402

from sru.asset import bake as B  # noqa: E402
from sru.asset import generic  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.textures import render_kwargs  # noqa: E402

from sru.scene.raster import Camera, look_at  # noqa: E402


from tools import evaluate_bake as E  # noqa: E402
from tools import wireframe as W  # noqa: E402
from tools.cage import rd as RD  # noqa: E402
from tools import evaluate_asset as E48  # noqa: E402

SPOT_ROOT = REPO.parent / "models-public" / "spot" / "spot"
DEFAULT_OBJ = SPOT_ROOT / "spot_triangulated.obj"
DEFAULT_TEX = SPOT_ROOT / "spot_texture.png"
VIEW_SIZE = 512
CATS = ["mesh"]


# --------------------------------------------------------------------------- #
# 场景：参考网格 + 资产
# --------------------------------------------------------------------------- #


def scene(obj_path=DEFAULT_OBJ, texture=DEFAULT_TEX):
    obj = generic.load_obj(obj_path, texture)
    unit = SimpleNamespace(positions=obj.positions, triangles=obj.triangles,
                           category="mesh", name="mesh")
    vuv = np.zeros((obj.positions.shape[0], 2), np.float64)
    uvtex = [(vuv, obj.texture, obj.tri_uv)]
    return obj, [unit], uvtex


def asset_of(path):
    a = read_sru(path)
    cage_path = Path(path).with_suffix(".cage.npz")
    quads = None
    if cage_path.exists():
        z = np.load(cage_path)
        quads = np.asarray(z["quads"], np.int64)
    return a, quads


def maps_of(asset):
    return E.dense_maps(asset)


def render(asset, cam, maps=None, disp=True, alpha=True, backend=None):
    dm, cm, am = maps if maps is not None else maps_of(asset)
    kw = render_kwargs(asset, disp_map=(dm if disp else None),
                       alpha_map=(am if alpha else None))
    return golden.render_stencil(
        np.asarray(asset.control_points, np.int64),
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights, quantize.quantize_camera(cam, rate=1.0),
        stencil_frac_bits=int(asset.stencil_frac_bits),
        double_sided=np.asarray(asset.patch_double_sided),
        flip=np.asarray(asset.patch_flip), visibility="microquad", **kw)


# --------------------------------------------------------------------------- #
# 取景
# --------------------------------------------------------------------------- #


def _cam_for(center, direction, bmin, bmax, fov=30.0, size=VIEW_SIZE,
             height_fraction=0.80, width_fraction=0.92, width=None, height=None):
    w = int(width or size)
    h = int(height or size)
    d = RD.solve_view_distance(center, direction, bmin, bmax, fov=fov,
                               width=w, height=h,
                               height_fraction=height_fraction,
                               width_fraction=width_fraction)
    eye = np.asarray(center, float) + np.asarray(direction, float) * d
    return Camera(width=w, height=h, fov_y_deg=fov, view=look_at(eye, center))


def main_views(obj, size=VIEW_SIZE):
    bmin, bmax = obj.bbox_min, obj.bbox_max
    c = 0.5 * (bmin + bmax)
    out = []
    dirs = [(f"h{az:03d}", az, 0.0) for az in range(0, 360, 45)]
    dirs += [(f"t{az:03d}", az, 30.0) for az in (45, 135, 225, 315)]
    dirs += [(f"b{az:03d}", az, -30.0) for az in (0, 180)]
    for name, az, el in dirs:
        v = RD.direction_vector(az, el)
        out.append({"name": name, "azimuth": az, "elevation": el,
                    "cam": _cam_for(c, v, bmin, bmax, size=size),
                    "kind": "orbit"})
    return out


def closeup_views(obj, size=VIEW_SIZE):
    """头部（-z 端）与身体斑纹（+x 侧）。Spot 的头朝 -z，y 朝上。"""
    p = obj.positions
    bmin, bmax = obj.bbox_min, obj.bbox_max
    d = bmax - bmin
    out = []
    head = (p[:, 2] < bmin[2] + 0.33 * d[2]) & (p[:, 1] > bmin[1] + 0.35 * d[1])
    hmin, hmax = p[head].min(0), p[head].max(0)
    hc = 0.5 * (hmin + hmax)
    v = RD.direction_vector(180.0, 8.0)
    out.append({"name": "closeup_head", "azimuth": 180.0, "elevation": 8.0,
                "cam": _cam_for(hc, v, hmin, hmax, fov=32.0, size=size,
                                height_fraction=0.88, width_fraction=0.92),
                "kind": "closeup"})
    body = (np.abs(p[:, 2] - 0.5 * (bmin[2] + bmax[2])) < 0.22 * d[2]) & \
           (p[:, 1] > bmin[1] + 0.35 * d[1])
    bmin2, bmax2 = p[body].min(0), p[body].max(0)
    bc = 0.5 * (bmin2 + bmax2)
    v = RD.direction_vector(90.0, 12.0)
    out.append({"name": "closeup_body", "azimuth": 90.0, "elevation": 12.0,
                "cam": _cam_for(bc, v, bmin2, bmax2, fov=32.0, size=size,
                                height_fraction=0.88, width_fraction=0.92),
                "kind": "closeup"})
    return out


def named_view(obj, name, size=VIEW_SIZE):
    """四方向/俯视固定取景（看图的 D 部分）。"""
    bmin, bmax = obj.bbox_min, obj.bbox_max
    c = 0.5 * (bmin + bmax)
    spec = {"front": (180.0, 0.0, 0.80), "side": (90.0, 0.0, 0.80),
            "back": (0.0, 0.0, 0.80), "top": (180.0, 85.0, 0.82)}[name]
    v = RD.direction_vector(spec[0], spec[1])
    if isinstance(size, (tuple, list)):
        cam = _cam_for(c, v, bmin, bmax, height_fraction=spec[2],
                       width=size[0], height=size[1])
    else:
        cam = _cam_for(c, v, bmin, bmax, size=size, height_fraction=spec[2])
    return {"name": name, "cam": cam}


# --------------------------------------------------------------------------- #
# 参考图缓存
# --------------------------------------------------------------------------- #


def ref_view(units, uvtex, cam, cache_dir: Path, tag: str, force=False):
    cache_dir.mkdir(parents=True, exist_ok=True)
    p = cache_dir / f"{tag}.npz"
    if p.exists() and not force:
        d = np.load(p)
        return (np.asarray(d["mask"], bool), np.asarray(d["depth"], np.float64),
                np.asarray(d["rgb"], np.uint8))
    mask, _cat, depth, rgb = E.rasterize_ref(units, cam, CATS, uvtex)
    np.savez(p, mask=mask, depth=depth.astype(np.float32), rgb=rgb)
    return mask, depth, rgb


# --------------------------------------------------------------------------- #
# 指标
# --------------------------------------------------------------------------- #


def color_shift_map(rgb, ref_rgb, ref_mask, radius=1):
    """逐像素「1 像素邻域内最接近的参考颜色」误差（与 m2_48 同口径）。"""
    g = np.asarray(rgb, np.float64)
    r = np.asarray(ref_rgb, np.float64)
    h, w = g.shape[:2]
    best = np.full((h, w), np.inf)
    R = int(radius)
    rp = np.pad(r, ((R, R), (R, R), (0, 0)), mode="edge")
    mp = np.pad(np.asarray(ref_mask, bool), ((R, R), (R, R)), constant_values=False)
    for dy in range(2 * R + 1):
        for dx in range(2 * R + 1):
            d = np.abs(g - rp[dy:dy + h, dx:dx + w]).mean(-1)
            d[~mp[dy:dy + h, dx:dx + w]] = np.inf
            best = np.minimum(best, d)
    return best


def measure(asset, cam, ref, maps, with_color=True, with_nodisp=True):
    rmask, rdepth, rrgb = ref
    dm, cm, am = maps
    out = {}
    frames = {}
    for tag, disp in (("", True), ("_nodisp", False)):
        if tag and not with_nodisp:
            continue
        fr = render(asset, cam, maps=maps, disp=disp)
        gmask = np.asarray(fr.depth) != -1
        gdepth = np.asarray(fr.depth, np.float64) / 65536.0
        both = gmask & rmask
        out["iou" + tag] = float(both.sum() / max((gmask | rmask).sum(), 1))
        d = np.abs(gdepth[both] - rdepth[both]) * 1000.0
        out["depth_p50" + tag] = float(np.median(d)) if d.size else 0.0
        out["depth_p95" + tag] = float(np.percentile(d, 95)) if d.size else 0.0
        out["pixels" + tag] = int(both.sum())
        if disp and with_color:
            rgb, keep = golden.deferred_color(fr, color_map=cm, ambient=255, diffuse=0)
            rgb = np.asarray(rgb, np.uint8)
            keep = np.asarray(keep, bool) & gmask
            bothc = keep & rmask
            out["color_mae"] = (float(np.abs(rgb[bothc].astype(np.float64)
                                             - rrgb[bothc].astype(np.float64)).mean())
                                if bothc.any() else 0.0)
            out["color_mae_1px"] = E.color_mae_shift(rgb, rrgb, bothc, rmask, radius=1)
            dots, _by = E48.isolated_color_dots(
                rgb, rrgb, bothc, rmask, np.zeros(bothc.shape, np.int32), CATS)
            out["color_dots"] = int(dots)
            frames["rgb"] = rgb
            frames["keep"] = keep
        frames["pid"] = np.asarray(fr.patch_id, np.int64)
        frames["mask"] = gmask
        frames["depth_q16"] = np.asarray(fr.depth, np.int64)
        frames["frame"] = fr
    out["render_s"] = 0.0
    return out, frames


def _dist_to_tris(points, tri, tree, k=8):
    from sru.asset.bake import _closest_bary
    if points.shape[0] == 0 or tri.shape[0] == 0:
        return np.zeros(0)
    kk = int(min(k, tri.shape[0]))
    _d, idx = tree.query(points, k=kk)
    if kk == 1:
        idx = idx[:, None]
    tp = tri[np.asarray(idx, np.int64)]
    bary = _closest_bary(points[:, None, :], tp[:, :, 0, :], tp[:, :, 1, :], tp[:, :, 2, :])
    q = (bary[..., 0:1] * tp[:, :, 0, :] + bary[..., 1:2] * tp[:, :, 1, :]
         + bary[..., 2:3] * tp[:, :, 2, :])
    return np.linalg.norm(points[:, None, :] - q, axis=2).min(1) * 1000.0


def surface_samples(asset, obj, quads=None, disp=True, n=8, step=1):
    """每片 n×n 个格点上的曲面点（位移前 / 位移后），返回点云（米）。"""
    from sru.asset.bake import (dense_row, patch_grid_color_points,
                                patch_normal_color_points, sample_disp_code)
    from sru.asset.stencil import build_stencils, patch_control_points
    V = np.asarray(asset.control_points, np.float64) / float(1 << int(asset.ctrl_frac_bits))
    if quads is None:
        raise SystemExit("surface_samples 需要控制笼四边形（.cage.npz）")
    st = build_stencils(V, np.asarray(quads, np.int64))
    C = patch_control_points(V, st)
    maps = maps_of(asset)
    dm = maps[0]
    steps = np.asarray(asset.bake_disp_step_q16, np.int64)
    de = getattr(asset, "disp_edge", None)
    out = []
    i = np.arange(0, n, step, dtype=np.int64)
    tq = (i * 65536 + (n // 2)) // n
    for p in range(C.shape[0]):
        S = patch_grid_color_points(C[p], n)[::step, ::step]
        if disp:
            nrm = patch_normal_color_points(C[p], n)[::step, ::step]
            uq = np.repeat(tq, len(i))
            vq = np.tile(tq, len(i))
            code, st = sample_disp_code(dense_row(dm[p], 64), steps[p], p,
                                        uq, vq, de)
            d = (code.astype(np.float64) - 128.0) * st.astype(np.float64) / 65536.0
            P = S.reshape(-1, 3) + d[:, None] * nrm.reshape(-1, 3)
        else:
            P = S.reshape(-1, 3)
        out.append(P)
    return np.concatenate(out, axis=0)


def geometry(asset, obj, quads, n=8):
    from scipy.spatial import cKDTree
    tri = obj.positions[obj.triangles]
    tree = cKDTree(tri.mean(axis=1))
    diag_mm = obj.diag * 1000.0
    out = {"bbox_diag_mm": float(diag_mm)}
    for tag, disp in (("disp", True), ("base", False)):
        pts = surface_samples(asset, obj, quads=quads, disp=disp, n=n)
        d = _dist_to_tris(pts, tri, tree, k=8)
        out[f"{tag}_median_mm"] = float(np.median(d))
        out[f"{tag}_p95_mm"] = float(np.percentile(d, 95))
        out[f"{tag}_max_mm"] = float(d.max())
        out[f"{tag}_median_rel"] = float(np.median(d) / diag_mm)
        out[f"{tag}_p95_rel"] = float(np.percentile(d, 95) / diag_mm)
    return out


def byte_stats(asset):
    from sru.asset.textures import bake_bytes, level_tables
    b = bake_bytes(asset)
    de = getattr(asset, "disp_edge", None)
    edge = 0
    if de is not None:
        edge = int(np.asarray(de["edge_len"]).sum() + 4 * len(de["edge_len"])
                   + np.asarray(de["vert_disp"]).size
                   + 4 * np.asarray(de["vert_step_q16"]).size
                   + 16 * int(asset.num_patches) + 5 * int(asset.num_patches))
    lc, ld = level_tables(asset)
    return {"control_points_bytes": int(6 * asset.num_control_points),
            "disp_bytes": int(b["disp"]), "color_bytes": int(b["color"] + b["alpha"]),
            "disp_edge_bytes": edge,
            "level_table_bytes": int(b["level_tables"]),
            "bake_bytes": int(b["disp"] + b["color"] + b["alpha"]),
            "levels": {int(k): int(v) for k, v in
                       zip(*np.unique(lc, return_counts=True))},
            "disp_levels": {int(k): int(v) for k, v in
                            zip(*np.unique(ld, return_counts=True))}}


def aggregate(rows):
    out = {}
    if not rows:
        return out
    for k in rows[0]:
        vals = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
        if len(vals) != len(rows):
            continue
        if k.startswith("iou"):
            out[k + "_mean"] = float(np.mean(vals))
            out[k + "_worst"] = float(np.min(vals))
        elif k.startswith(("depth", "color", "pixels", "render")):
            out[k + "_mean"] = float(np.mean(vals))
            out[k + "_worst"] = float(np.max(vals))
    return out


# --------------------------------------------------------------------------- #
# 图
# --------------------------------------------------------------------------- #


def image_wire_panel(obj, units, uvtex, cam, side=VIEW_SIZE):
    tris, _cat, _rgb = W.rasterize_ref_tri(units, cam, CATS, None)
    img = np.full((cam.height, cam.width, 3), 255, np.uint8)
    W.draw_wire(img, tris)
    return img


def image_asset(asset, cam, maps, textured=True):
    dm, cm, am = maps
    fr = render(asset, cam, maps=maps, disp=True)
    pid = np.asarray(fr.patch_id, np.int64)
    if textured:
        rgb, keep = golden.deferred_color(fr, color_map=cm, ambient=255, diffuse=0)
        rgb = np.asarray(rgb, np.uint8)
        img = np.full((cam.height, cam.width, 3), 235, np.uint8)
        k = np.asarray(keep, bool) & (pid >= 0)
        img[k] = rgb[k]
    else:
        img = np.full((cam.height, cam.width, 3), 255, np.uint8)
        img[pid >= 0] = (246, 246, 249)
        W.draw_wire(img, pid)
    return img


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #


def run(asset_paths, out_json=None, do_images=False, out_dir=Path("tmp/spot"),
        size=VIEW_SIZE, backend="cpu", obj_path=DEFAULT_OBJ, texture=DEFAULT_TEX,
        cuda_timing=False):
    if backend == "cuda":
        print("backend", xp.set_backend("cuda"))
    obj, units, uvtex = scene(obj_path, texture)
    views = main_views(obj, size)
    closeups = closeup_views(obj, size)
    ref_cache = Path("tmp/spot/_ref") / f"s{size}"
    refs = {}
    t0 = time.time()
    for v in views + closeups:
        refs[v["name"]] = ref_view(units, uvtex, v["cam"], ref_cache, v["name"])
    print(f"参考图 {len(refs)} 张，{time.time() - t0:.1f}s", flush=True)

    diag_mm = obj.diag * 1000.0
    res = {"model": str(obj_path), "texture": str(texture), "size": int(size),
           "bbox_diag_mm": float(diag_mm),
           "orient": "y up, head -z (from mesh inspection)",
           "assets": []}
    for apath in asset_paths:
        asset, quads = asset_of(apath)
        maps = maps_of(asset)
        rows = []
        t0 = time.time()
        for v in views + closeups:
            t1 = time.time()
            m, _fr = measure(asset, v["cam"], refs[v["name"]], maps)
            m["view"] = v["name"]
            m["kind"] = v["kind"]
            m["render_s"] = round(time.time() - t1, 3)
            m["depth_p50_rel"] = m["depth_p50"] / diag_mm
            m["depth_p95_rel"] = m["depth_p95"] / diag_mm
            rows.append(m)
        agg = aggregate(rows)
        geo = geometry(asset, obj, quads)
        rec = {"asset": str(apath),
               "file_bytes": int(Path(apath).stat().st_size),
               "control_points": int(asset.num_control_points),
               "patches": int(asset.num_patches),
               "bytes": byte_stats(asset),
               "metadata": {k: v for k, v in (asset.metadata or {}).items()
                            if isinstance(v, (int, float, str, bool))},
               "views": rows, "agg": agg, "geom": geo,
               "eval_s": round(time.time() - t0, 1)}
        print(f"[{Path(apath).name}] {rec['patches']}片 "
              f"IoU {agg.get('iou_mean', 0):.4f}/{agg.get('iou_worst', 0):.4f} "
              f"depth95 {agg.get('depth_p95_mean', 0):.2f}mm "
              f"({agg.get('depth_p95_mean', 0) / diag_mm * 100:.3f}%diag) "
              f"color1px {agg.get('color_mae_1px_mean', 0):.2f} "
              f"dots {agg.get('color_dots_mean', 0):.1f} "
              f"disp {geo['disp_median_mm']:.2f}/{geo['disp_p95_mm']:.1f}mm "
              f"{time.time() - t0:.0f}s", flush=True)
        res["assets"].append(rec)

    if cuda_timing:
        # 800×600 单帧 CUDA 渲染耗时（正面视角），每份资产一条
        print("backend", xp.set_backend("cuda"), flush=True)
        cam = named_view(obj, "front", size=(800, 600))["cam"]
        for rec, apath in zip(res["assets"], asset_paths):
            a = asset_of(apath)[0]
            m = maps_of(a)
            times = []
            for _ in range(3):
                t0 = time.time()
                render(a, cam, maps=m, disp=True)
                times.append(time.time() - t0)
            rec["cuda_800x600_s"] = round(float(np.median(times)), 3)
            print(f"  cuda 800x600 {Path(apath).name}: {rec['cuda_800x600_s']:.3f}s",
                  flush=True)

    if do_images:
        res["images"] = make_images(obj, units, uvtex, asset_paths, refs, out_dir, size)

    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(res, indent=1, ensure_ascii=False),
                                 encoding="utf-8")
    return res


def make_images(obj, units, uvtex, asset_paths, refs, out_dir: Path, size=VIEW_SIZE):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    made = []
    assets = [(Path(p).stem, *asset_of(p)) for p in asset_paths]
    for direction in ("front", "side", "back", "top"):
        v = named_view(obj, direction, size=size)
        cam = v["cam"]
        # 参考面板：四方向/俯视不在 14 视角集合里，单独光栅化一次
        rmask, _rc, _rd, rrgb = E.rasterize_ref(units, cam, CATS, uvtex)
        ref_img = np.full((cam.height, cam.width, 3), 235, np.uint8)
        ref_img[rmask] = rrgb[rmask]
        panels = [(ref_img, "原三角网格 + 贴图", f"{obj.triangles.shape[0]} 三角形")]
        cages = []
        for name, a, quads in assets:
            maps = maps_of(a)
            panels.append((image_asset(a, cam, maps, textured=True), name,
                           f"{a.num_patches} 片 / {a.num_control_points} 点"))
            cages.append((name, a, quads))
        W.compose_strip(panels, out_dir / f"cmp_{direction}.png",
                        f"Spot  {direction}  {size}x{size}", True)
        made.append(str(out_dir / f"cmp_{direction}.png"))

        # 线框：原三角网格 | 80 | 180 | 理想 180 | 600
        want = ["_80", "_180", "ideal", "_600"]
        sel = []
        for k in want:
            for c in cages:
                if k in c[0] and c not in sel:
                    sel.append(c)
        wpan = [(image_wire_panel(obj, units, uvtex, cam), "原三角网格",
                 f"{obj.triangles.shape[0]} 三角形")]
        for name, a, quads in sel:
            wpan.append((image_asset(a, cam, maps_of(a), textured=False), name,
                         f"{a.num_patches} 片 / {a.num_control_points} 点"))
        W.compose_strip(wpan, out_dir / f"wire_{direction}.png",
                        f"Spot 线框  {direction}  {size}x{size}", True)
        made.append(str(out_dir / f"wire_{direction}.png"))

    # 两个特写（带贴图）：参考 + 80 + 180 + 理想 + 600
    for v in closeup_views(obj, size=size):
        cam = v["cam"]
        rmask, _rc, _d, rrgb = E.rasterize_ref(units, cam, CATS, uvtex)
        ref_img = np.full((cam.height, cam.width, 3), 235, np.uint8)
        ref_img[rmask] = rrgb[rmask]
        panels = [(ref_img, "原三角网格 + 贴图", v["name"])]
        for k in ("_80", "_180", "ideal", "_600"):
            for name, a, quads in assets:
                if k in name:
                    panels.append((image_asset(a, cam, maps_of(a), textured=True),
                                   name, f"{a.num_patches} 片"))
        W.compose_strip(panels, out_dir / f"cmp_{v['name']}.png",
                        f"Spot  {v['name']}", True)
        made.append(str(out_dir / f"cmp_{v['name']}.png"))
    return made


def main(argv=None):
    ap = argparse.ArgumentParser(description="M2.57 Spot 评估")
    ap.add_argument("--assets", nargs="+", required=True)
    ap.add_argument("--obj", default=str(DEFAULT_OBJ))
    ap.add_argument("--texture", default=str(DEFAULT_TEX))
    ap.add_argument("--json", default=None)
    ap.add_argument("--images", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=REPO / "tmp" / "evaluate_obj")
    ap.add_argument("--size", type=int, default=VIEW_SIZE)
    ap.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--cuda-timing", action="store_true")
    a = ap.parse_args(argv)
    run(a.assets, a.json, a.images, a.out_dir, a.size, a.backend, a.obj,
        a.texture, a.cuda_timing)


if __name__ == "__main__":
    main()
