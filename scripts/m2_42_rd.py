#!/usr/bin/env python
"""M2.42 单零件「面片数 — 画面误差」实验台（rate–distortion）。

对一个单元（或一个类别下的全部单元），按比例重新建控制笼（统一走弦收缩减面
quadsimp）、拟合、只烘焙这个零件的贴图，再把它渲染到 7 个自动取景的视角里，
与原网格同零件的参考图比较，量出「减到多少片画面开始变」。

  python scripts/m2_42_rd.py --parts 衣服-上身 --ratios 1.0 0.7 0.5 0.35 0.25 0.15
  python scripts/m2_42_rd.py --parts hair_main_Hair_p0 --no-quadsimp-1

输出（全部在 tmp/rd/ 下，不碰 tmp/cage_grid / tmp/fit / tmp/mingyue_5000.sru）：
  tmp/rd/<零件>/<比例>/cage.npz      该档的控制笼（未拟合 / 拟合各一份）
  tmp/rd/<零件>/<比例>/asset.sru     只含这个零件的小资产（几何 + 烘焙贴图，无骨骼/裁剪）
  tmp/rd/<零件>/<比例>/metrics.json  该档的全部指标与耗时
  tmp/rd/<零件>/rd.json              每档汇总 + 门槛判定
  tmp/rd/<零件>/rd.png               横轴面片数的 IoU / 深度 / 颜色曲线
  tmp/rd/<零件>/wire.png             各档面片线框并排
  tmp/rd/<零件>/shots.png            原模型参考 + 各档带贴图渲染并排
  tmp/rd/_cache/...                  原网格、参考渲染、KD 树（重复运行不重算）

设计约束：本文件里没有任何按单元名/类别名写死的预算或例外表。路线选择只用
几何/拓扑性质（弦收缩、折痕检测角度、面片拆分）。烘焙等级沿用 compile.py 的
现有规则（三预设镜头可见包围盒 + 类别下限），位移上限沿用 bake._fit_caps 里
生产资产的每单元上限，不随比例放大——这样「位移补不回来」才会在曲线上显形。
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import pickle
import re
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from sru import golden, quantize, xp  # noqa: E402
from sru.asset import bake as bakemod  # noqa: E402
from sru.asset import gridcage as gc  # noqa: E402
from sru.asset import meshpatch, quadsimp, ribbon  # noqa: E402
from sru.asset.cage import CageUnit  # noqa: E402
from sru.asset.compile import (  # noqa: E402
    BAKE_LEVEL_FLOORS, BAKE_LEVEL_MAX, CATEGORY_COLOR, apply_level_floors,
)
from sru.asset.fit import build_M, fit_unit, nearest_targets  # noqa: E402
from sru.asset.format import SruAsset, write_sru  # noqa: E402
from sru.asset.parts import build_unit_set, load_model  # noqa: E402
from sru.asset.stencil import (  # noqa: E402
    build_stencils, check_patch_geometry, describe_patch_problem,
    patch_control_points,
)
from sru.raster import Camera, look_at  # noqa: E402

import m2_5_eval as E  # noqa: E402
import m2_41_wireframe as W  # noqa: E402

DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"
CAGE_DIR = REPO / "tmp" / "cage_grid" / "5000"
OUT_ROOT = REPO / "tmp" / "rd"

# ---- 实验口径（不随零件变化） ----
RATIOS = (1.0, 0.7, 0.5, 0.35, 0.25, 0.15)
AZIMUTHS = (0, 60, 120, 180, 240, 300)
TOP_ELEV_DEG = 30.0
VIEW_FOV_DEG = 30.0
VIEW_SIZE = 512
HEIGHT_FRACTION = 0.80
WIDTH_FRACTION = 0.92
COLOR_PX_RADIUS = 1
COLOR_MODE_G = "nearest"     # M2.49：nearest / region（透传给 bake_asset）
COLOR_SAMPLE_G = "base"      # M2.50：base / displaced（颜色取在未位移 / 位移后的点）

# 与 scripts/m2_4b_cage.py 相同的几何门槛（不是例外表，只是几何常数）
CREASE_ANGLE = 50.0
CREASE_MIN_RATIO = 0.30
CREASE_MAX_VERTS = 150
MIN_TRIS = 4

# 验收门槛（相对 1.0 档）
TH_MEAN_IOU_DROP = 0.002
TH_WORST_IOU_DROP = 0.005
TH_DEPTH_P95_GROWTH = 0.20
TH_COLOR_1PX_GROWTH = 0.3


# ===================================================================== #
# 纯函数（tests/test_rd.py 直接测这些，不跑建笼/渲染）
# ===================================================================== #

def orbit_directions(azimuths=AZIMUTHS, top_elev_deg=TOP_ELEV_DEG):
    """返回 [(name, azimuth_deg, elevation_deg)]：水平一圈 + 一个俯视 30° 的正面。"""
    out = [(f"h{int(a):03d}", float(a), 0.0) for a in azimuths]
    out.append((f"t{int(top_elev_deg):02d}", 0.0, float(top_elev_deg)))
    return out


def direction_vector(azimuth_deg, elevation_deg):
    """从目标指向相机的单位方向。方位角 0 = +z（角色正面），90 = +x。"""
    a = math.radians(float(azimuth_deg))
    e = math.radians(float(elevation_deg))
    ce = math.cos(e)
    return np.array([ce * math.sin(a), math.sin(e), ce * math.cos(a)], dtype=np.float64)


def project_points(cam, pts):
    """与 scripts/m2_5_eval.project 相同的投影（纯 numpy，供取景求解用）。"""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    h, w = int(cam.height), int(cam.width)
    vh = np.concatenate([pts, np.ones((pts.shape[0], 1))], axis=1)
    vv = (vh @ np.asarray(cam.view, dtype=np.float64).T)[:, :3]
    depth = -vv[:, 2]
    focal = float(cam.focal)
    safe = np.where(depth > cam.near, depth, 1.0)
    x = w / 2.0 + focal * vv[:, 0] / safe
    y = h / 2.0 - focal * vv[:, 1] / safe
    return x, y, depth


def _screen_extent(center, direction, bbox_min, bbox_max, fov, w, h, distance):
    eye = np.asarray(center, float) + np.asarray(direction, float) * float(distance)
    cam = Camera(width=int(w), height=int(h), fov_y_deg=float(fov),
                 view=look_at(eye, center))
    corners = np.array([[x, y, z] for x in (bbox_min[0], bbox_max[0])
                        for y in (bbox_min[1], bbox_max[1])
                        for z in (bbox_min[2], bbox_max[2])], dtype=np.float64)
    px, py, depth = project_points(cam, corners)
    ok = depth > cam.near
    if not ok.any():
        return 0.0, 0.0
    return float(px[ok].max() - px[ok].min()), float(py[ok].max() - py[ok].min())


def solve_view_distance(center, direction, bbox_min, bbox_max,
                        fov=VIEW_FOV_DEG, width=VIEW_SIZE, height=VIEW_SIZE,
                        height_fraction=HEIGHT_FRACTION,
                        width_fraction=WIDTH_FRACTION, iterations=60):
    """二分求相机距离，使零件包围盒投影高度 ≈ height_fraction×画面高，且宽度放得下。"""
    center = np.asarray(center, dtype=np.float64)
    bbox_min = np.asarray(bbox_min, dtype=np.float64)
    bbox_max = np.asarray(bbox_max, dtype=np.float64)
    radius = float(np.linalg.norm(bbox_max - bbox_min)) * 0.5
    near = 0.05
    lo = max(radius * 0.05, near * 1.01)
    hi = max(radius * 200.0, 1.0)

    def solve(target_px):
        a, b = lo, hi
        for _ in range(int(iterations)):
            mid = 0.5 * (a + b)
            _ex, ey = _screen_extent(center, direction, bbox_min, bbox_max,
                                     fov, width, height, mid)
            if ey > target_px:
                a = mid
            else:
                b = mid
        return b

    d_h = solve(float(height_fraction) * float(height))
    d_w = solve(float(width_fraction) * float(width))
    return float(max(d_h, d_w, radius * 1.001 + near))


def make_views(center, bbox_min, bbox_max, azimuths=AZIMUTHS,
               top_elev_deg=TOP_ELEV_DEG, fov=VIEW_FOV_DEG,
               width=VIEW_SIZE, height=VIEW_SIZE):
    """生成 7 个视角的相机参数（eye/target/fov/name），距离自动取到占高约 80%。"""
    center = np.asarray(center, dtype=np.float64)
    bbox_min = np.asarray(bbox_min, dtype=np.float64)
    bbox_max = np.asarray(bbox_max, dtype=np.float64)
    views = []
    for name, az, el in orbit_directions(azimuths, top_elev_deg):
        d = direction_vector(az, el)
        dist = solve_view_distance(center, d, bbox_min, bbox_max, fov=fov,
                                   width=width, height=height)
        eye = center + d * dist
        views.append({"name": name, "azimuth": float(az), "elevation": float(el),
                      "fov": float(fov), "width": int(width), "height": int(height),
                      "eye": [float(v) for v in eye],
                      "target": [float(v) for v in center],
                      "distance": float(dist)})
    return views


def view_camera(view):
    return Camera(width=int(view["width"]), height=int(view["height"]),
                  fov_y_deg=float(view["fov"]),
                  view=look_at(tuple(view["eye"]), tuple(view["target"])))


def aggregate_views(views, keys=("iou", "depth_p50", "depth_p95",
                                 "color_mae", "color_mae_1px", "color_dots",
                                 "iou_nodisp", "depth_p50_nodisp", "depth_p95_nodisp",
                                 "color_mae_nodisp", "color_mae_1px_nodisp")):
    """把 7 个视角的指标汇总成 mean / worst（IoU 取最小，误差取最大）。"""
    out = {}
    if not views:
        return out
    for k in keys:
        vals = [float(v[k]) for v in views if k in v and v[k] is not None]
        if not vals:
            continue
        mean = float(np.mean(vals))
        worst = float(min(vals)) if k.startswith("iou") else float(max(vals))
        out[k + "_mean"] = mean
        out[k + "_worst"] = worst
    return out


def lowest_acceptable(rows, mean_iou_drop=TH_MEAN_IOU_DROP,
                      worst_iou_drop=TH_WORST_IOU_DROP,
                      depth_p95_growth=TH_DEPTH_P95_GROWTH,
                      color_1px_growth=TH_COLOR_1PX_GROWTH,
                      base_index=0):
    """在按比例从大到小排列的 rows 里找「画面基本不变」的最低档。

    门槛（相对 base_index 档）：
      平均 IoU 下降 ≤ mean_iou_drop；最差视角 IoU 下降 ≤ worst_iou_drop；
      深度 95 分位（平均）增加 ≤ depth_p95_growth×基数；
      颜色误差 1 像素口径（平均）增加 ≤ color_1px_growth（绝对）。
    返回 (index | None, details)。rows 里没有 agg 的档跳过。
    """
    if not rows or "agg" not in rows[base_index]:
        return None, {"reason": "no base"}
    base = rows[base_index]["agg"]
    best = None
    checked = []
    for i, row in enumerate(rows):
        agg = row.get("agg")
        if not agg or row.get("error"):
            continue
        d_mean = float(base["iou_mean"]) - float(agg["iou_mean"])
        d_worst = float(base["iou_worst"]) - float(agg["iou_worst"])
        d_p95 = float(agg["depth_p95_mean"]) - float(base["depth_p95_mean"])
        d_p95_rel = d_p95 / max(float(base["depth_p95_mean"]), 1e-9)
        d_col = float(agg["color_mae_1px_mean"]) - float(base["color_mae_1px_mean"])
        ok = (d_mean <= mean_iou_drop + 1e-12
              and d_worst <= worst_iou_drop + 1e-12
              and d_p95_rel <= depth_p95_growth + 1e-12
              and d_col <= color_1px_growth + 1e-12)
        rec = {"index": i, "ratio": row.get("ratio"), "ok": bool(ok),
               "mean_iou_drop": d_mean, "worst_iou_drop": d_worst,
               "depth_p95_growth": d_p95_rel, "color_1px_growth": d_col}
        checked.append(rec)
        if ok:
            best = rec          # rows 从大到小，最后一个通过的就是最低档
    if best is None:
        return None, {"checked": checked, "reason": "no ratio passes"}
    return best["index"], {"checked": checked, "chosen": best}


def metric_table_row(row, base=None):
    """给文档/控制台用的一行摘要（不参与判定）。"""
    agg = row.get("agg") or {}
    d = {
        "ratio": row.get("ratio"),
        "control_points": row.get("control_points"),
        "patches": row.get("patches"),
        "iou_mean": agg.get("iou_mean"),
        "iou_worst": agg.get("iou_worst"),
        "iou_nodisp_mean": agg.get("iou_nodisp_mean"),
        "iou_nodisp_worst": agg.get("iou_nodisp_worst"),
        "depth_p95_mean": agg.get("depth_p95_mean"),
        "depth_p95_worst": agg.get("depth_p95_worst"),
        "depth_p95_nodisp_mean": agg.get("depth_p95_nodisp_mean"),
        "color_mae_mean": agg.get("color_mae_mean"),
        "color_mae_1px_mean": agg.get("color_mae_1px_mean"),
        "geom_p95": (row.get("geom") or {}).get("both_p95_mm"),
        "at_cap": (row.get("disp") or {}).get("at_cap_frac"),
        "bake_bytes": row.get("bake_bytes"),
        "seconds": (row.get("timing_s") or {}).get("total"),
    }
    if base and agg and base.get("agg"):
        b = base["agg"]
        d["d_iou_mean"] = float(b["iou_mean"]) - float(agg["iou_mean"])
        d["d_iou_worst"] = float(b["iou_worst"]) - float(agg["iou_worst"])
    return d


# ===================================================================== #
# 零件与缓存
# ===================================================================== #

def part_key(spec: str) -> str:
    s = re.sub(r'[\\/:*?"<>|]+', "_", spec.strip())
    return s or "part"


def ratio_label(r: float) -> str:
    r = float(r)
    return f"{r:.1f}" if abs(r - round(r)) < 1e-9 else f"{r:g}"


def jsonable(o):
    """把 numpy 标量/数组递归转成 JSON 可写的 Python 类型。"""
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o



def select_units(all_units, spec):
    """spec 是类别名（该类别的全部单元）或单元 safe_name。返回 (units, kind)。"""
    by_cat = [u for u in all_units if u.category == spec]
    if by_cat:
        return by_cat, "category"
    by_name = [u for u in all_units if u.safe_name == spec]
    if by_name:
        return by_name, "unit"
    cats = sorted({u.category for u in all_units})
    raise SystemExit(f"找不到零件或类别 {spec!r}。类别有：{cats}")


def unit_current_stats(spec, units):
    """当前控制点数 / 面片数，从 tmp/cage_grid/5000 的 manifest + summary 读。"""
    man = json.loads((CAGE_DIR / "_manifest.json").read_text(encoding="utf-8"))
    sm = json.loads((CAGE_DIR / "_summary.json").read_text(encoding="utf-8"))
    names = {u.safe_name for u in units}
    pts = sum(int(r["actual"]) for r in man["units"] if r["safe_name"] in names)
    qs = sum(int(r["quads"]) for r in sm["components"] if r["unit"] in names)
    routes = sorted({r["route"] for r in sm["components"] if r["unit"] in names})
    return int(pts), int(qs), routes


def concat_unit_orig(units):
    """单元集合的原网格：顶点、三角形、每顶点/每三角形所属分量。"""
    vs, ts, vc, tc = [], [], [], []
    off = 0
    for u in units:
        for c in u.components:
            pos = np.asarray(c.positions, np.float64)
            tri = np.asarray(c.triangles, np.int64)
            vs.append(pos)
            ts.append(tri + off)
            vc.append(np.full(pos.shape[0], int(c.index), np.int32))
            tc.append(np.full(tri.shape[0], int(c.index), np.int32))
            off += pos.shape[0]
    return (np.concatenate(vs, axis=0), np.concatenate(ts, axis=0),
            np.concatenate(vc), np.concatenate(tc))


def _pickle_tree(points, path):
    from scipy.spatial import cKDTree
    if path.exists():
        try:
            with path.open("rb") as f:
                return pickle.load(f)
        except Exception:
            pass
    tree = cKDTree(np.asarray(points, dtype=np.float64))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(tree, f, protocol=4)
    return tree


# ===================================================================== #
# 重建控制笼：统一弦收缩（几何/拓扑规则，不按名字）
# ===================================================================== #

def _unique_edges(t):
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
    return len(np.unique(e, axis=0))


def _crease_candidates(pv, pt, model, mesh_name, prim_index):
    """折痕：原模型顶点法线标的硬边；没有时退回几何折痕（50°、占比≥30%、≤150 顶点）。"""
    cr = np.zeros((0, 2), np.int64)
    if model is not None and mesh_name:
        try:
            from sru.asset.parts import hard_edges_for_mesh
            he = hard_edges_for_mesh(model, mesh_name, prim_index, pv, pt)
            if he is not None and len(he):
                cr = np.asarray(he, np.int64)
        except Exception:
            cr = np.zeros((0, 2), np.int64)
    if len(cr) == 0 and pv.shape[0] <= CREASE_MAX_VERTS:
        d = quadsimp.detect_creases(pv, pt, angle_deg=CREASE_ANGLE)
        if len(d) / max(_unique_edges(pt), 1) >= CREASE_MIN_RATIO:
            cr = d
    return cr


def _current_component_points(units):
    """当前资产里每个 (单元, 分量) 的控制点数（tmp/cage_grid/5000 的 cage_comp 计数）。

    这是「比例 × 当前点数」的分母。分量在现有笼里可能被别的路线合并/拆开，
    cage_comp 仍然是逐顶点的最近原顶点分量，所以计数可用。
    """
    out = {}
    for u in units:
        p = CAGE_DIR / f"{u.safe_name}.npz"
        if not p.exists():
            continue
        d = np.load(p)
        if "cage_comp" not in d.files:
            continue
        cc = np.asarray(d["cage_comp"], np.int64)
        cnt = np.bincount(cc)
        for ci, n in enumerate(cnt):
            if n:
                out[(u.safe_name, int(ci))] = int(n)
    return out


def _spread_target(total, weights, floor_each=4):
    """把一个分量的目标点数按权重分到它的各个拆片（每片至少 floor_each）。"""
    n = len(weights)
    if n == 0:
        return []
    base = int(floor_each) * n
    total = max(int(total), base)
    remain = total - base
    w = np.asarray(weights, np.float64)
    w = w / max(float(w.sum()), 1e-12)
    add = np.floor(w * remain).astype(np.int64)
    left = remain - int(add.sum())
    if left > 0:
        for k in np.argsort(-(w * remain - add))[:left]:
            add[k] += 1
    return [int(floor_each + x) for x in add]


def build_quadsimp_cage(units, target, model=None, verbose=False, ratio=None):
    """只对一个零件（可含多个单元）做弦收缩，目标总点数 target。

    返回 (vertices, quads, cage_comp, rows, crease_edges, unit_ids) 或 None。
    unit_ids[k] 是第 k 个笼顶点所属单元在 units 里的下标（每个弦收缩网格只属于
    一个单元——单元之间不共享顶点，所以切分是精确的）。

    点数分配：每个 (单元, 分量) 的目标 = ratio × 该分量在当前资产里的点数，
    再按原顶点数分到它拆出来的各片（每片至少 4 点）。这样某个抽不动的褶边不会
    把别的分量的点抢走，也不会出现「目标 0.5 倍、总点数反而变多」。
    与 scripts/m2_4b_cage.py 的 quadsimp 路线同机制：沿非流形边拆片、折痕检测、
    三角配对、弦收缩、极限位置贴回原曲面、退化三角形写成退化四边面、开放边界
    贴回原边界、逐面朝向对齐。没有荷叶边/球/管/小件降级。
    """
    cur_pts = _current_component_points(units)
    ratio = 1.0 if ratio is None else float(ratio)
    name_to_uid = {u.safe_name: i for i, u in enumerate(units)}
    groups = {}          # (unit, comp) -> list[(pv, pt, crease)]
    order = []
    for u in units:
        for c in u.components:
            if np.asarray(c.triangles).shape[0] < MIN_TRIS:
                continue
            v0 = np.asarray(c.positions, np.float64)
            t0 = np.asarray(c.triangles, np.int64)
            key = (u.safe_name, int(c.index))
            for pv, pt in meshpatch.split_all(v0, t0):
                if pt.shape[0] < MIN_TRIS:
                    continue
                cr = _crease_candidates(pv, pt, model, c.source_mesh, c.prim_index)
                groups.setdefault(key, []).append((pv, pt, cr))
                order.append(key)
    if not groups:
        return None
    meshes, owner = [], []
    for key, patches in groups.items():
        cur = int(cur_pts.get(key, 0))
        if cur <= 0:
            # 现有笼里没有这个分量（新增/退化）：按原顶点数的比例给一个下限
            cur = max(4, int(round(len(patches) * 4)))
        tgt_comp = int(round(ratio * cur))
        weights = [int(pv.shape[0]) for pv, _pt, _cr in patches]
        tgts = _spread_target(tgt_comp, weights, floor_each=4)
        for (pv, pt, cr), tgt in zip(patches, tgts):
            q, t, _ = ribbon.pair_quads(pv, pt, forbid=cr if len(cr) else None)
            m = quadsimp.build_mesh(pv, pt, q, t, crease=cr if len(cr) else None)
            meshes.append((m, key, int(tgt)))
            owner.append((key, int(tgt)))
    before = sum(len(m.v) for m, _k, _t in meshes)
    for m, _k, tgt in meshes:
        quadsimp.simplify(m, int(tgt), floor=4)
    out_v, out_q, out_c, out_u, out_rows, out_ce = [], [], [], [], [], []
    next_id = 0
    comp_target = {}
    comp_actual = {}
    for m, (key, tgt) in zip([x[0] for x in meshes], owner):
        name, ci = key
        uid = name_to_uid[name]
        comp_target[key] = comp_target.get(key, 0) + int(tgt)
        comp_actual[key] = comp_actual.get(key, 0) + int(quadsimp._live_vertices(m))
        quadsimp._compact(m)
        if len(m.quads) == 0:
            continue
        quadsimp.fit_limit_to_surface(m)
        r = quadsimp.residual_to_original(m)
        tri = np.asarray(m.tris, np.int64).reshape(-1, 3)
        degq = (np.stack([tri[:, 0], tri[:, 1], tri[:, 2], tri[:, 2]], 1)
                if len(tri) else np.zeros((0, 4), np.int64))
        qq = np.concatenate([np.asarray(m.quads, np.int64), degq], axis=0)
        used = np.zeros(len(m.v), bool)
        used[qq.ravel()] = True
        remap = -np.ones(len(m.v), np.int64)
        remap[used] = np.arange(int(used.sum()))
        v = m.v[used]
        q = remap[qq]
        v = gc.fit_open_boundary(v, q, m.orig_v, m.orig_t)
        q = gc.orient_quads_each(v, q, m.orig_v, m.orig_t)
        ce = np.zeros((0, 2), np.int64)
        if m.crease is not None and len(m.crease):
            ce2 = remap[np.asarray(m.crease, np.int64)]
            ce = ce2[(ce2 >= 0).all(1)]
        out_v.append(v)
        out_q.append(q + next_id)
        out_c.append(np.full(len(v), ci, np.int32))
        out_u.append(np.full(len(v), uid, np.int32))
        if len(ce):
            out_ce.append(ce + next_id)
        out_rows.append({"unit": name, "comp": ci, "target": int(tgt),
                         "actual": int(len(v)), "quads": int(len(q)),
                         "route": "quadsimp",
                         "residual_median_mm": r["median_mm"],
                         "residual_p95_mm": r["p95_mm"],
                         "residual_max_mm": r["max_mm"],
                         "tris_as_quads": int(len(tri)),
                         "crease_edges": int(len(ce))})
        next_id += len(v)
    if not out_v:
        return None
    v = np.concatenate(out_v, axis=0)
    q = np.concatenate(out_q, axis=0).astype(np.int32)
    comp = np.concatenate(out_c)
    uid = np.concatenate(out_u)
    ce = (np.concatenate(out_ce, axis=0) if out_ce
          else np.zeros((0, 2), np.int64))
    if verbose:
        print(f"  quadsimp: {len(meshes)} patches {before} -> {len(v)} points "
              f"(target {target}, ratio {ratio:g})")
    floor_reached = all(comp_actual[k] > comp_target[k] for k in comp_target)
    return v, q, comp, out_rows, ce, uid, bool(floor_reached)




def load_existing_cage(units):
    """1.0 档：直接读 tmp/cage_grid/5000/<单元>.npz，拼起来（现有路线作为基准）。

    同时读回每单元的 double_sided / pin_boundary / no_fit 标记：生产管线里
    quadsimp 路线写的是 no_fit=1（笼已经 fit_limit_to_surface 过，m2_4_fit 会跳过），
    keep+pin 的脸部小件才会再拟合。1.0 档必须照这个标记走，否则基准就不是现有资产。
    """
    vs, qs, comps, ces, flags = [], [], [], [], {}
    off = 0
    for u in units:
        p = CAGE_DIR / f"{u.safe_name}.npz"
        if not p.exists():
            raise SystemExit(f"缺少现有笼 {p}")
        d = np.load(p)
        v = np.asarray(d["vertices"], np.float64)
        q = np.asarray(d["quads"], np.int64)
        cc = np.asarray(d["cage_comp"], np.int64) if "cage_comp" in d.files else None
        if cc is None:
            cc = np.zeros(len(v), np.int64)
        ce = (np.asarray(d["crease_edges"], np.int64).reshape(-1, 2)
              if "crease_edges" in d.files else np.zeros((0, 2), np.int64))
        vs.append(v)
        qs.append(q + off)
        comps.append(cc)
        if len(ce):
            ces.append(ce + off)
        flags[u.safe_name] = {
            "double_sided": bool(int(d["double_sided"])) if "double_sided" in d.files else True,
            "pin_boundary": bool(int(d["pin_boundary"])) if "pin_boundary" in d.files else False,
            "no_fit": bool(int(d["no_fit"])) if "no_fit" in d.files else False,
        }
        off += len(v)
    return (np.concatenate(vs), np.concatenate(qs).astype(np.int32),
            np.concatenate(comps),
            (np.concatenate(ces) if ces else np.zeros((0, 2), np.int64)), flags)



# ===================================================================== #
# 拟合 + 只含这个零件的小资产 + 烘焙
# ===================================================================== #

def make_cage_units(units, cage_by_name, flags):
    """把 (v,q,comp,crease) 组装成 fit_unit 用的 CageUnit。

    flags 是 {safe_name: {double_sided, pin_boundary, no_fit}}；quadsimp 路线
    全部 no_fit=True（笼顶点已按极限位置贴到原曲面，m2_4_fit 会跳过）。
    """
    out = []
    for u in units:
        v, q, cc, ce = cage_by_name[u.safe_name]
        # M2.46：这里必须是**逐顶点**的分量编号（第 3 项），不是逐三角形的（第 4 项）。
        # `bake_asset` 用 `orig_comp[tris[:, 0]]` 由它导出逐三角形的分量：
        # 传成逐三角形数组时长度与顶点数不符，索引出来的是别的三角形的分量，
        # 取色就被限制到错误的原网格分片上（主发块刘海正面因此取到内层发根的深蓝）。
        ov, ot, oc, _tc = concat_unit_orig([u])
        f = flags.get(u.safe_name, {})
        out.append(CageUnit(u.safe_name, u.category, u.group,
                            v, q, ov, ot, int(len(v)), [u.safe_name],
                            cc, oc, bool(f.get("pin_boundary", False)),
                            bool(f.get("no_fit", False)),
                            bool(f.get("double_sided", True)), ce))
    return out


def fit_units(units, n_samples=8, iterations=4):
    """照 m2_4_fit.run_fit：no_fit 的单元不做最近点拟合，直接沿用笼顶点。"""
    out = []
    stats = {}
    for u in units:
        if getattr(u, "no_fit", False):
            stats[u.safe_name] = {"skipped": True, "reason": "no_fit"}
        else:
            P, st = fit_unit(u, n_samples=n_samples, iterations=iterations,
                             verbose=False)
            u.vertices = np.asarray(P, np.float64)
            stats[u.safe_name] = st
        out.append(u)
    return out, stats



def visible_levels_part(asset, margin: int = 2):
    """compile.visible_levels 的单零件版本：某个预设镜头里一片都看不到时跳过它。

    原函数在三预设镜头上求每片可见像素包围盒；单零件（例如裙摆在脸部镜头里完全
    出画）时 golden 返回 color=None，原函数在 `np.asarray(None, uint8)` 处抛
    TypeError。规则本身不变，只把「这一镜头没有可见片」当成 0 边长。
    """
    from sru.asset.bake import PRESETS
    P = int(asset.num_patches)
    ctrl = np.asarray(asset.control_points, dtype=np.int64)
    hi = np.zeros(P, dtype=np.int64)
    for preset in ("upper", "face", "full"):
        eye, target, fov = PRESETS[preset]
        cam = Camera(width=800, height=600, fov_y_deg=fov, view=look_at(eye, target))
        cam_q = quantize.quantize_camera(cam, rate=1.0)
        try:
            f = golden.render_stencil(
                ctrl, asset.patch_neighbors, asset.patch_row_template,
                asset.patch_row_local, asset.stencil_weights, cam_q,
                stencil_frac_bits=int(asset.stencil_frac_bits),
                double_sided=np.asarray(asset.patch_double_sided),
                flip=np.asarray(asset.patch_flip), visibility="microquad")
            pid = np.asarray(f.patch_id, dtype=np.int64)
            cov = np.asarray(f.depth) != -1
        except TypeError:
            continue
        if not cov.any():
            continue
        ys, xs = np.nonzero(cov)
        ids = pid[ys, xs]
        minx = np.full(P, 1 << 30, dtype=np.int64)
        maxx = np.full(P, -1, dtype=np.int64)
        miny = np.full(P, 1 << 30, dtype=np.int64)
        maxy = np.full(P, -1, dtype=np.int64)
        np.minimum.at(minx, ids, xs)
        np.maximum.at(maxx, ids, xs)
        np.minimum.at(miny, ids, ys)
        np.maximum.at(maxy, ids, ys)
        edge = np.maximum(maxx - minx + 1, maxy - miny + 1)
        edge = np.where(maxx >= 0, edge, 0)
        hi = np.maximum(hi, edge)
    asset._vis_edge = hi
    need = np.maximum(hi * int(margin), 1)
    log2 = np.zeros(P, dtype=np.int64)
    for _b in range(6):
        log2 = np.where(need > (1 << log2), log2 + 1, log2)
    return (1 << np.clip(log2, 0, 6)).astype(np.int64)


def build_subset_asset(units, model, budget=5000, verbose=False, disp_mode="zero",
                       cap_mode=None):
    """只含这些单元的小资产：模板 + 材质 + 烘焙（无骨骼、无裁剪块）。

    m2_5_eval 的度量通路不读 trim 块，所以这里不烘焙裁剪距离场；几何与贴图
    与 compile_asset 的同名步骤一致。
    """
    vs, qs, patch_unit, crease = [], [], [], []
    off = 0
    for i, u in enumerate(units):
        vs.append(u.vertices)
        qs.append(u.quads + off)
        patch_unit.append(np.full(u.quads.shape[0], i, dtype=np.int64))
        ce = getattr(u, "crease_edges", None)
        if ce is not None and len(ce):
            crease.append(np.asarray(ce, np.int64) + off)
        off += u.vertices.shape[0]
    V = np.concatenate(vs, axis=0)
    Q = np.concatenate(qs, axis=0).astype(np.int64)
    patch_unit = np.concatenate(patch_unit)
    CR = np.concatenate(crease, axis=0) if crease else None
    st = build_stencils(V, Q, crease=CR)
    report = check_patch_geometry(V, Q, st, patch_unit=patch_unit,
                                  unit_names=[u.safe_name for u in units])
    if report["collapsed_count"]:
        raise RuntimeError("collapsed: " + describe_patch_problem(
            report["collapsed"], "collapsed") + f"（共 {report['collapsed_count']} 片）")
    if report["corner_bad_count"]:
        raise RuntimeError("corner: " + describe_patch_problem(
            report["corner_bad"], "corner") + f"（共 {report['corner_bad_count']} 片）")
    if report["nonmanifold_count"]:
        raise RuntimeError("nonmanifold: " + describe_patch_problem(
            [(nm, pi, 0.0) for nm, pi in report["nonmanifold"]], "nonmanifold")
            + f"（共 {report['nonmanifold_count']} 片）")

    ctrl_q = np.rint(V * (1 << 12)).astype(np.int64)
    cats = sorted({u.category for u in units})
    cat_id = {c: i for i, c in enumerate(cats)}
    mat_ids = np.array([cat_id[units[i].category] for i in patch_unit], dtype=np.int32)
    materials = []
    for c in cats:
        r, g, b = CATEGORY_COLOR.get(c, (128, 128, 128))
        materials.append({"category": c, "color": [int(r), int(g), int(b)]})
    P = st.num_patches
    asset = SruAsset(
        ctrl_frac_bits=12,
        control_points=ctrl_q,
        patch_indices=np.zeros((0, 4, 4), dtype=np.int64),
        patch_basis=np.zeros(P, dtype=np.int8),
        patch_material=mat_ids,
        patch_double_sided=np.array([1 if units[int(patch_unit[i])].double_sided else 0
                                     for i in range(P)], dtype=np.uint8),
        patch_flip=np.zeros(P, dtype=np.uint8),
        patch_texture_slot=np.full(P, -1, dtype=np.int32),
        patch_max_displacement=np.zeros(P, dtype=np.int32),
        materials=materials,
        metadata={"source": "DeepSeek-chan.vrm", "license": "CC BY-NC-SA 4.0",
                  "generator": "scripts/m2_42_rd.py", "budget": int(budget),
                  "num_units": len(units), "control_points": int(ctrl_q.shape[0]),
                  "patches": int(P)},
        stencil_mode=True,
        patch_neighbors=st.patch_neighbors,
        patch_row_template=st.patch_row_template.astype(np.int64),
        patch_row_local=st.patch_row_local,
        stencil_weights=[np.asarray(w, dtype=np.int64) for w in st.row_template_weights],
        stencil_slots=[np.asarray(x, dtype=np.int64) for x in (st.row_template_slots or [])],
        stencil_frac_bits=14,
    )
    levels = visible_levels_part(asset)
    vis = np.asarray(getattr(asset, "_vis_edge", np.zeros(P)), dtype=np.int64)
    cat_of_patch = [units[int(i)].category for i in patch_unit]
    levels = apply_level_floors(levels, vis, cat_of_patch, BAKE_LEVEL_FLOORS)
    levels = np.minimum(levels, BAKE_LEVEL_MAX)
    C_all = patch_control_points(V, st)
    t0 = time.time()
    res = bakemod.bake_asset(units, C_all, patch_unit, model, levels=levels,
                             budget=budget, verbose=False,
                             shared_edges=(disp_mode == "shared"),
                             # 共享边模式与正式资产同一条上限规则（`compile.py` 也是
                             # `cap_mode="patch"`）：否则实验台的 shared 档不是资产里的
                             # 那个模式，数字不能用来选档。zero 保持 None（不变）。
                             cap_mode=(("patch" if disp_mode == "shared" else None)
                                       if cap_mode is None else cap_mode),
                             color_mode=COLOR_MODE_G,
                             color_sample=COLOR_SAMPLE_G)
    bake_s = time.time() - t0
    asset.bake_level_log2 = np.log2(res.levels).astype(np.uint8)
    asset.bake_disp_step_q16 = np.asarray(res.step_q16, dtype=np.int32)
    asset.bake_disp = list(res.disp)
    asset.bake_color = list(res.color)
    asset.bake_alpha = list(res.alpha)
    flags = (np.asarray(res.disp_const, dtype=np.uint8)
             | (np.asarray(res.color_const, dtype=np.uint8) << 1)
             | (np.asarray(res.alpha_const, dtype=np.uint8) << 2))
    asset.bake_flags = flags.astype(np.uint8)
    asset.bake_color_mode = 1
    if disp_mode == "shared":
        asset._disp_edge = bakemod.disp_edge_payload(res)
    asset.patch_max_displacement = np.rint(
        np.asarray(res.max_disp_mm, dtype=np.float64) * 1e-3 * 4096).astype(np.int32)
    meta = {"bake_seconds": bake_s, "bake_bytes": int(res.total_bytes()),
            "levels": {int(k): int((res.levels == int(k)).sum())
                       for k in sorted(set(int(x) for x in res.levels))},
            "nohit_frac_mean": float(res.stats.get("nohit_frac_mean", 0.0)),
            "report": {k: report[k] for k in ("area_ratio_min", "area_ratio_median",
                                               "area_ratio_max", "corner_err_max_mm",
                                               "inflated_count")},
            "disp_mode": disp_mode,
            "bake_result": res}
    return asset, meta


# ===================================================================== #
# 位移统计
# ===================================================================== #

def displacement_stats(res, units, patch_unit, caps):
    """位移幅度分布与「触到位移上限」的纹素比例。

    位移量 = (码值-128) × step（米）。上限取生产资产该单元的射线搜索上限
    （bake._fit_caps，按当前资产的拟合误差算，冻结不随比例放大）。
    """
    per = []
    at_cap = 0
    total = 0
    edges_zero = 0
    for p in range(res.num_patches):
        L = int(res.levels[p])
        step_mm = float(res.step_q16[p]) / 65536.0 * 1000.0
        q = np.asarray(res.disp[p], dtype=np.int64)
        d = (q - 128).astype(np.float64) * step_mm
        interior = d[1:-1, 1:-1].ravel()
        u = units[int(patch_unit[p])]
        cap = float(caps.get(u.safe_name, bakemod.DISP_CAP_MM))
        if interior.size:
            per.append(np.abs(interior))
            at_cap += int((np.abs(interior) >= 0.95 * cap).sum())
            total += int(interior.size)
            edges_zero += int((d == 0).sum())
    if not per:
        return {"n_texels": 0, "at_cap_frac": 0.0, "abs_p50_mm": 0.0,
                "abs_p95_mm": 0.0, "abs_max_mm": 0.0, "caps_mm": caps}
    allabs = np.concatenate(per)
    names = {u.safe_name for u in units}
    return {"n_texels": int(total),
            "at_cap_frac": float(at_cap / max(total, 1)),
            "abs_p50_mm": float(np.median(allabs)),
            "abs_p95_mm": float(np.percentile(allabs, 95)),
            "abs_max_mm": float(allabs.max()),
            "caps_mm": {k: float(v) for k, v in caps.items() if k in names}}


# ===================================================================== #
# 几何：双向距离
# ===================================================================== #

def bidirectional_distance(units, n_samples=8):
    """拟合后笼导出的面片曲面与原网格的双向距离（mm）。

    正向：每片 n×n 采样点到原三角形（最近点，k=16）；
    反向：原网格顶点到采样点云（KD 树最近点）。
    与 M2.39 的口径一致（正向按模板曲面采样，反向按原顶点）。
    """
    fwd_all, rev_all = [], []
    for u in units:
        if u.orig_tris.shape[0] == 0 or u.quads.shape[0] == 0:
            continue
        st = build_stencils(u.vertices, u.quads, crease=getattr(u, "crease_edges", None))
        M, S = build_M(st, n_samples=n_samples)
        pts = np.asarray(M @ np.asarray(u.vertices, np.float64))
        _cp, dist, _n, _keep = nearest_targets(pts, u.orig_vertices, u.orig_tris,
                                               normals=None)
        d = dist[np.isfinite(dist)] * 1000.0
        fwd_all.append(d)
        from scipy.spatial import cKDTree
        tree = cKDTree(pts)
        dr, _ = tree.query(np.asarray(u.orig_vertices, np.float64), k=1)
        rev_all.append(np.asarray(dr, np.float64) * 1000.0)
    fwd = np.concatenate(fwd_all) if fwd_all else np.zeros(1)
    rev = np.concatenate(rev_all) if rev_all else np.zeros(1)
    both = np.concatenate([fwd, rev])
    return {
        "fwd_median_mm": float(np.median(fwd)), "fwd_p95_mm": float(np.percentile(fwd, 95)),
        "fwd_max_mm": float(fwd.max()), "fwd_n": int(fwd.size),
        "rev_median_mm": float(np.median(rev)), "rev_p95_mm": float(np.percentile(rev, 95)),
        "rev_max_mm": float(rev.max()), "rev_n": int(rev.size),
        "both_median_mm": float(np.median(both)), "both_p95_mm": float(np.percentile(both, 95)),
        "both_max_mm": float(both.max()),
        "samples_per_patch": int(n_samples * n_samples),
    }


# ===================================================================== #
# 渲染与指标
# ===================================================================== #

def render_subset(asset, cam, disp=True, maps=None):
    dm, cm, am = maps if maps is not None else E.dense_maps(asset)
    de = getattr(asset, "_disp_edge", None) if disp else None
    fr = golden.render_stencil(
        np.asarray(asset.control_points, dtype=np.int64),
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights, quantize.quantize_camera(cam, rate=1.0),
        stencil_frac_bits=int(asset.stencil_frac_bits),
        double_sided=np.asarray(asset.patch_double_sided),
        flip=np.asarray(asset.patch_flip), visibility="microquad",
        disp_map=(dm if disp else None),
        disp_step_q16=(np.asarray(asset.bake_disp_step_q16, np.int64) if disp else None),
        alpha_map=am, alpha_threshold=128, normal_after_disp="keep",
        disp_edge=de)
    return fr



def ref_for_view(part_dir, view, units, model, cats, uvtex, cam, force=False):
    """参考图（原网格、只含这个零件的三角形），缓存到 tmp/rd/_cache/ref/<零件>/。"""
    path = part_dir / "_cache" / "ref" / f"{view['name']}.npz"
    if path.exists() and not force:
        d = np.load(path)
        return (np.asarray(d["mask"], bool), np.asarray(d["depth"], np.float64),
                np.asarray(d["rgb"], np.uint8))
    mask, _cat, depth, rgb = E.rasterize_ref(units, cam, cats, uvtex)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, mask=mask, depth=depth, rgb=rgb)
    return mask, depth, rgb


def measure_view(asset, maps, cam, ref_mask, ref_depth, ref_rgb, want_images=False):
    """一档在一个视角下的 IoU / 深度 / 颜色（带位移与不带位移各一遍）。"""
    dm, cm, am = maps
    out = {}
    imgs = {}
    for tag, use_disp in (("", True), ("_nodisp", False)):
        fr = render_subset(asset, cam, disp=use_disp, maps=maps)

        gmask = np.asarray(fr.depth) != -1
        gdepth = np.asarray(fr.depth, dtype=np.float64) / 65536.0
        both = gmask & ref_mask
        out["iou" + tag] = float(both.sum() / max((gmask | ref_mask).sum(), 1))
        d = np.abs(gdepth[both] - ref_depth[both]) * 1000.0
        out["depth_p50" + tag] = float(np.median(d)) if d.size else 0.0
        out["depth_p95" + tag] = float(np.percentile(d, 95)) if d.size else 0.0
        out["pixels" + tag] = int(both.sum())
        if use_disp:
            rgb, keep = golden.deferred_color(fr, color_map=cm, ambient=255, diffuse=0)
            rgb = np.asarray(rgb, np.uint8)
            bothc = np.asarray(keep, bool) & ref_mask
            out["color_mae"] = (float(np.abs(rgb[bothc].astype(np.float64)
                                             - ref_rgb[bothc].astype(np.float64)).mean())
                                if bothc.any() else 0.0)
            out["color_mae_1px"] = E.color_mae_shift(rgb, ref_rgb, bothc, ref_mask,
                                                     radius=COLOR_PX_RADIUS)
            out["color_pixels"] = int(bothc.sum())
            # M2.49：孤立色点（单零件口径，类别只有一个）
            import m2_48_eval as E48
            dots, _bycat = E48.isolated_color_dots(
                rgb, ref_rgb, bothc, ref_mask, np.zeros(bothc.shape, np.int32),
                ["part"])
            out["color_dots"] = int(dots)
            if want_images:
                img = np.full(gmask.shape + (3,), 235, np.uint8)
                img[bothc] = rgb[bothc]
                imgs["dispcolor"] = img
                imgs["pid"] = np.asarray(fr.patch_id, np.int64)
        else:
            # 颜色贴图与几何无关，但覆盖集合会变；同口径再算一次供曲线对照
            rgb, keep = golden.deferred_color(fr, color_map=cm, ambient=255, diffuse=0)
            rgb = np.asarray(rgb, np.uint8)
            bothc = np.asarray(keep, bool) & ref_mask
            out["color_mae_nodisp"] = (float(np.abs(rgb[bothc].astype(np.float64)
                                                    - ref_rgb[bothc].astype(np.float64)).mean())
                                       if bothc.any() else 0.0)
            out["color_mae_1px_nodisp"] = E.color_mae_shift(
                rgb, ref_rgb, bothc, ref_mask, radius=COLOR_PX_RADIUS)
    return out, imgs


# ===================================================================== #
# 一档
# ===================================================================== #

def _cage_signature(path):
    try:
        z = np.load(path)
        return hashlib.md5(np.asarray(z["vertices"], np.float64).tobytes()
                           + np.asarray(z["quads"], np.int32).tobytes()).hexdigest()
    except Exception:
        return None


def run_ratio(units, spec, ratio, target, model, views, part_dir, current_patches,
              route="quadsimp", label=None, force=False, seen=None, disp_mode="zero"):
    """建笼 -> 拟合 -> 小资产 -> 7 视角度量。返回 (row, imgs)。

    route="existing" 时直接读 tmp/cage_grid/5000 的现有笼（1.0 基准）。
    seen 是 {笼签名: 已算好的 row}：某个比例已经在更低的档上抽不动、笼逐位相同时，
    直接复用那一档的结果（不重烘/重渲），只在 row 里注明 reused_from。
    """
    t_all = time.time()
    tim = {}
    label = label or ratio_label(ratio)
    row = {"ratio": float(ratio), "label": label, "target_points": int(target),
           "disp_mode": disp_mode, "color_mode": COLOR_MODE_G,
           "color_sample": COLOR_SAMPLE_G}
    tag_dir = part_dir / label
    tag_dir.mkdir(parents=True, exist_ok=True)

    # 断点续跑：同一档（目标点数、路线、标签都相同）已经算过就直接读回来。
    # 这样往一个零件的比例集合里加新档时，不必重算已有的档。
    mp = tag_dir / "metrics.json"
    if mp.exists() and not force:
        try:
            cached = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            cached = None
        if (cached and not cached.get("error")
                and cached.get("label") == label
                and int(cached.get("target_points", -1)) == int(target)
                and cached.get("route") == route
                and cached.get("disp_mode", "zero") == disp_mode
                and cached.get("color_mode", "nearest") == COLOR_MODE_G
                and cached.get("color_sample", "base") == COLOR_SAMPLE_G):
            sig = _cage_signature(tag_dir / "cage.npz")
            if sig:
                cached["_sig"] = sig
            print(f"     （已有该档结果，直接复用）")
            return cached, {}

    # 1) 控制笼
    t0 = time.time()
    cage_by_name = {}
    if route == "existing":
        v, q, cc, ce, flags = load_existing_cage(units)
        off = 0
        for u in units:
            d = np.load(CAGE_DIR / f"{u.safe_name}.npz")
            n = int(np.asarray(d["vertices"]).shape[0])
            qq = np.asarray(d["quads"], np.int64)
            cce = (np.asarray(d["cage_comp"], np.int64) if "cage_comp" in d.files
                   else np.zeros(n, np.int64))
            cee = (np.asarray(d["crease_edges"], np.int64).reshape(-1, 2)
                   if "crease_edges" in d.files else np.zeros((0, 2), np.int64))
            cage_by_name[u.safe_name] = (v[off:off + n].copy(), qq, cce, cee)
            off += n
        cage_rows = []
    else:
        built = build_quadsimp_cage(units, target, model=model, ratio=ratio)
        if built is None:
            row["error"] = "no quadsimp cage"
            return row, {}
        v, q, cc, cage_rows, ce, uid, floor_reached = built
        row["_floor"] = bool(floor_reached)
        flags = {u.safe_name: {"double_sided": True, "pin_boundary": False,
                               "no_fit": True} for u in units}
        # 按单元精确切回（每个弦收缩网格只属于一个单元）
        for i, u in enumerate(units):
            sel = uid == i
            if not sel.any():
                continue
            idx = -np.ones(len(v), np.int64)
            idx[sel] = np.arange(int(sel.sum()))
            qq = q[np.all(sel[q], axis=1)]
            qq = idx[qq]
            if len(ce):
                cee = ce[np.all(sel[ce], axis=1)]
                cee = idx[cee] if len(cee) else np.zeros((0, 2), np.int64)
            else:
                cee = np.zeros((0, 2), np.int64)
            cage_by_name[u.safe_name] = (v[sel], qq, cc[sel], cee)
    tim["cage_s"] = time.time() - t0
    row["route"] = route
    row["control_points"] = int(v.shape[0])
    row["patches"] = int(q.shape[0])
    row["target_reached"] = bool(int(v.shape[0]) <= int(target))
    row["cage_rows"] = cage_rows

    sig = hashlib.md5(np.asarray(v, np.float64).tobytes()
                      + np.asarray(q, np.int32).tobytes()).hexdigest()
    row["_sig"] = sig
    if seen is not None and sig in seen:
        prev = copy.deepcopy(seen[sig])
        prev["ratio"] = float(ratio)
        prev["label"] = label
        prev["target_points"] = int(target)
        prev["reused_from"] = row.get("reused_from") or (
            seen[sig].get("label") or ratio_label(seen[sig].get("ratio", ratio)))
        prev["timing_s"] = {**prev.get("timing_s", {}),
                            "total": time.time() - t_all,
                            "reused": True}
        prev["_sig"] = sig
        return prev, {}

    # 2) 逐单元组装 + 拟合
    t0 = time.time()
    cu = make_cage_units(units, cage_by_name, flags)
    cu, fit_stats = fit_units(cu)
    tim["fit_s"] = time.time() - t0
    np.savez(tag_dir / "cage.npz",
             vertices=np.concatenate([u.vertices for u in cu]),
             quads=np.concatenate([u.quads + sum(len(x.vertices) for x in cu[:i])
                                   for i, u in enumerate(cu)]),
             fit_forward_median_mm=np.array(
                 [float(fit_stats.get(u.safe_name, {}).get("forward_median_mm", 0.0))
                  for u in cu]))

    # 3) 小资产 + 烘焙
    t0 = time.time()
    try:
        asset, meta = build_subset_asset(cu, model, disp_mode=disp_mode)
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
        row["timing_s"] = {**tim, "total": time.time() - t_all}
        return row, {}
    tim["bake_s"] = float(meta["bake_seconds"])
    tim["compile_s"] = time.time() - t0 - tim["bake_s"]
    row["bake_bytes"] = int(meta["bake_bytes"])
    row["levels"] = meta["levels"]
    row["patch_check"] = meta["report"]
    row["nohit_frac_mean"] = meta["nohit_frac_mean"]
    row["fit"] = {k: v for k, v in fit_stats.items()}
    write_sru(tag_dir / "asset.sru", asset)
    if disp_mode == "shared" and getattr(asset, "_disp_edge", None) is not None:
        np.savez(tag_dir / "edge_disp.npz", **asset._disp_edge)

    # 4) 位移统计（上限冻结为生产资产的每单元上限）
    caps = bakemod._fit_caps(budget=5000)
    patch_unit = np.concatenate([np.full(len(u.quads), i, np.int64)
                                 for i, u in enumerate(cu)])
    row["disp"] = displacement_stats(meta["bake_result"], cu, patch_unit, caps)

    # 5) 几何双向距离
    t0 = time.time()
    row["geom"] = bidirectional_distance(cu, n_samples=8)
    tim["geom_s"] = time.time() - t0

    # 6) 7 视角渲染与指标
    t0 = time.time()
    dm, cm, am = E.dense_maps(asset)
    rows = []
    imgs = {}
    for view in views:
        cam = view_camera(view)
        ref_mask, ref_depth, ref_rgb = ref_for_view(
            part_dir, view, units, model, CATS, UVTEX_G[spec], cam, force=force)
        m, im = measure_view(asset, (dm, cm, am), cam, ref_mask, ref_depth, ref_rgb,
                             want_images=True)
        m["view"] = view["name"]
        m["azimuth"] = view["azimuth"]
        m["elevation"] = view["elevation"]
        rows.append(m)
        imgs[view["name"]] = im
    row["views"] = rows
    row["agg"] = aggregate_views(rows)
    tim["render_s"] = time.time() - t0
    tim["total"] = time.time() - t_all
    row["timing_s"] = tim
    (tag_dir / "metrics.json").write_text(
        json.dumps(jsonable({k: v for k, v in row.items() if k != "cage_rows"}),
                   indent=1, ensure_ascii=False), encoding="utf-8")
    return row, imgs



# ===================================================================== #
# 图
# ===================================================================== #

def plot_curves(rows, out_path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    ok = [r for r in rows if not r.get("error") and r.get("agg")]
    if not ok:
        return
    x = np.array([r["patches"] for r in ok], dtype=np.float64)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    specs = [("iou_mean", "iou_nodisp_mean", "IoU（平均 7 视角）", None),
             ("depth_p95_mean", "depth_p95_nodisp_mean", "深度误差 95 分位（mm，平均）", None),
             ("color_mae_1px_mean", "color_mae_1px_nodisp_mean", "颜色误差（1 像素口径，平均）", None)]
    for ax, (kd, kn, label, _) in zip(axes, specs):
        ax.plot(x, [r["agg"][kd] for r in ok], "o-", color="#1f4e9c", label="带位移")
        if all(kn in r["agg"] for r in ok):
            ax.plot(x, [r["agg"][kn] for r in ok], "s--", color="#a34a1f", label="不带位移")
        ax.set_xlabel("面片数")
        ax.set_title(label)
        ax.grid(alpha=0.25)
        ax.legend()
        for r in ok:
            ax.annotate(f"{r['ratio']:g}", (r["patches"], r["agg"][kd]),
                        textcoords="offset points", xytext=(0, 6),
                        fontsize=7, ha="center", color="#555555")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def make_wire(rows, assets, views, out_path, title):
    """各档面片线框并排（正面视角）。"""
    panels = []
    view = views[0]
    cam = view_camera(view)
    for row, asset in zip(rows, assets):
        if asset is None:
            continue
        maps = E.dense_maps(asset)
        fr = render_subset(asset, cam, disp=True, maps=maps)
        pid = np.asarray(fr.patch_id, np.int64)
        keep = np.asarray(fr.depth) != -1
        pid = np.where(keep, pid, -1)
        img = np.full((int(cam.height), int(cam.width), 3), 235, np.uint8)
        img[pid >= 0] = np.array([176, 196, 220], np.uint8)
        W.draw_wire(img, pid)
        panels.append((img, f"{row.get('label', row['ratio'])}×",
                       f"{row['patches']} 片 / {row['control_points']} 点"))
    W.compose_strip(panels, out_path, title, W.load_font(16)[1])


def make_shots(rows, assets, views, part_dir, out_path, title):
    """原模型参考 + 各档带贴图渲染并排（正面视角）。"""
    view = views[0]
    cam = view_camera(view)
    ref_mask, _rd, ref_rgb = ref_for_view(part_dir, view, SEL_UNITS_G, MODEL_G,
                                          CATS, UVTEX_G[PART_G], cam)
    ref_img = np.full((int(cam.height), int(cam.width), 3), 235, np.uint8)
    ref_img[ref_mask] = ref_rgb[ref_mask]
    panels = [(ref_img, "原模型", "参考（原网格 + 贴图）")]
    for row, asset in zip(rows, assets):
        if asset is None:
            continue
        maps = E.dense_maps(asset)
        dm, cm, am = maps
        fr = render_subset(asset, cam, disp=True, maps=maps)
        rgb, keep = golden.deferred_color(fr, color_map=cm, ambient=255, diffuse=0)
        img = np.full((int(cam.height), int(cam.width), 3), 235, np.uint8)
        k = np.asarray(keep, bool)
        img[k] = np.asarray(rgb, np.uint8)[k]
        panels.append((img, f"{row.get('label', row['ratio'])}×",
                       f"{row['patches']} 片 · IoU {row['agg']['iou_mean']:.3f}"))
    W.compose_strip(panels, out_path, title, W.load_font(16)[1])



# ===================================================================== #
# 命令行
# ===================================================================== #

# 全局缓存（命令行入口里赋值；纯函数测试不依赖）
CATS = None
UVTEX_G = {}
MODEL_G = None
SEL_UNITS_G = None
PART_G = None


def main(argv=None):
    global CATS, MODEL_G, SEL_UNITS_G, PART_G
    ap = argparse.ArgumentParser(description="M2.42 单零件减点实验台")
    ap.add_argument("--parts", nargs="+", required=True,
                    help="单元 safe_name 或类别名（类别名 = 该类别全部单元）")
    ap.add_argument("--ratios", nargs="+", type=float, default=list(RATIOS),
                    help="相对当前控制点数的目标比例（从大到小）")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    ap.add_argument("--backend", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--no-quadsimp-1", action="store_true",
                    help="不额外做「1.0 目标点数的 quadsimp 路线」对照")
    ap.add_argument("--force", action="store_true", help="重算参考渲染缓存")
    ap.add_argument("--skip-images", action="store_true")
    ap.add_argument("--disp-mode", choices=["zero", "shared"], default="zero",
                    help="位移边界规则：zero = 0.4.0（边界恒 0）；shared = M2.44 原型")
    ap.add_argument("--color-mode", choices=["nearest", "region"], default="nearest",
                    help="M2.49 取色模式（透传给 bake_asset）")
    ap.add_argument("--color-sample", choices=["base", "displaced"], default="base",
                    help="M2.50 取色位置（base = 未位移曲面；displaced = 位移后的点）")
    a = ap.parse_args(argv)
    global COLOR_MODE_G, COLOR_SAMPLE_G
    COLOR_MODE_G = a.color_mode
    COLOR_SAMPLE_G = a.color_sample

    if a.backend == "cuda":
        try:
            got = xp.set_backend("cuda")
            print("后端", got)
        except Exception as exc:
            print("CUDA 不可用，改用 CPU：", exc)
            xp.set_backend("cpu")
    else:
        xp.set_backend("cpu")

    model = load_model(a.model)
    MODEL_G = model
    all_units = list(build_unit_set(model).units)
    CATS, _cols = E.category_table()
    ratios = sorted({float(r) for r in a.ratios}, reverse=True)

    for spec in a.parts:
        t_part = time.time()
        units, kind = select_units(all_units, spec)
        SEL_UNITS_G = units
        PART_G = spec
        UVTEX_G[spec] = E._unit_uv_and_tex(units, model)
        cur_pts, cur_patches, cur_routes = unit_current_stats(spec, units)
        key = part_key(spec)
        part_dir = Path(a.out_root) / key
        part_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== {spec}（{kind}，{len(units)} 个单元）"
              f"当前 {cur_pts} 点 / {cur_patches} 片，路线 {cur_routes} ===")

        # 零件包围盒与视角（缓存）
        bmin = np.min([np.asarray(u.positions, np.float64).min(0) for u in units], axis=0)
        bmax = np.max([np.asarray(u.positions, np.float64).max(0) for u in units], axis=0)
        center = 0.5 * (bmin + bmax)
        views_path = part_dir / "views.json"
        if views_path.exists():
            views = json.loads(views_path.read_text(encoding="utf-8"))
        else:
            views = make_views(center, bmin, bmax)
            views_path.write_text(json.dumps(views, indent=1), encoding="utf-8")
        (part_dir / "_cache").mkdir(exist_ok=True)
        # 原网格缓存 + KD 树（颜色/最近点用；拟合与烘焙仍从 model 取）
        if not (part_dir / "_cache" / "orig.npz").exists():
            ov, ot, _vc, _tc = concat_unit_orig(units)
            np.savez(part_dir / "_cache" / "orig.npz", vertices=ov, triangles=ot,
                     bbox_min=bmin, bbox_max=bmax)
        _pickle_tree(np.concatenate([np.asarray(u.positions) for u in units], axis=0),
                     part_dir / "_cache" / "orig_kdtree.pkl")

        targets = [(r, max(4, int(round(r * cur_pts))),
                    ("existing" if abs(r - 1.0) < 1e-9 else "quadsimp"),
                    ratio_label(r))
                   for r in ratios]
        extras = []
        if not a.no_quadsimp_1:
            extras.append((1.0, cur_pts, "quadsimp", "1.0q"))
        rows, assets = [], []
        seen = {}
        for ratio, target, route, label in targets:
            # 上一次 quadsimp 已经把每个分量都抽到地板（实际 > 目标）时，更低的比例
            # 只会得到逐位相同的笼：直接复用，不再建笼/烘焙/渲染。
            floor_row = next((r for r in reversed(rows)
                              if r.get("_floor") and not r.get("error")), None)
            if floor_row is not None and float(floor_row["ratio"]) > float(ratio):
                row = copy.deepcopy(floor_row)
                row["ratio"] = float(ratio)
                row["label"] = label
                row["target_points"] = int(target)
                row["reused_from"] = floor_row.get("label")
                rows.append(row)
                assets.append(read_back(part_dir, floor_row.get("label")))
                print(f"  -- {label}：笼已在上档抽到地板，复用 {floor_row.get('label')} 的笼")
                continue
            print(f"  -- {label}（{'现有笼' if route == 'existing' else 'quadsimp'}，"
                  f"目标 {target} 点）")
            row, imgs = run_ratio(units, spec, ratio, target, model, views,
                                  part_dir, cur_patches, route=route,
                                  label=label, force=a.force, seen=seen,
                                  disp_mode=a.disp_mode)
            if row.get("error"):
                print(f"     !! {row['error']}")
                rows.append(row)
                assets.append(None)
                continue
            sig = row.pop("_sig", None)
            reused = row.get("reused_from")
            if reused:
                print(f"     笼与 {reused} 档逐位相同（抽不动），复用该档指标")
                assets.append(read_back(part_dir, reused))
            else:
                assets.append(read_back(part_dir, label))
                if sig:
                    seen[sig] = copy.deepcopy(row)
            rows.append(row)
            print(f"     {row['control_points']} 点 / {row['patches']} 片，"
                  f"IoU {row['agg']['iou_mean']:.4f}（最差 {row['agg']['iou_worst']:.4f}），"
                  f"深度 p95 {row['agg']['depth_p95_mean']:.2f} mm，"
                  f"色差 {row['agg']['color_mae_1px_mean']:.2f}，"
                  f"耗 {row['timing_s']['total']:.1f}s")

        # 1.0 档的另一条路线（用于回答「现有路线是不是有道理」）
        extra_row = None
        if extras:
            er, _ = run_ratio(units, spec, 1.0, cur_pts, model, views, part_dir,
                              cur_patches, route="quadsimp", label="1.0q",
                              force=a.force, seen=None, disp_mode=a.disp_mode)
            extra_row = er
            if er.get("error"):
                print(f"     1.0q !! {er['error']}")
            else:
                print(f"     1.0q（quadsimp 同点数）：{er['control_points']} 点 / "
                      f"{er['patches']} 片，IoU {er['agg']['iou_mean']:.4f}")

        # 汇总 + 图
        base = next((r for r in rows if abs(r["ratio"] - 1.0) < 1e-9
                     and r.get("route") == "existing" and not r.get("error")), None)
        if base is None:
            base = next((r for r in rows if not r.get("error")), None)
        idx, det = lowest_acceptable(rows, base_index=rows.index(base) if base else 0)
        chosen = rows[idx] if idx is not None else None
        base_patches = int(base["patches"]) if base is not None else int(cur_patches)
        raw_saved = (base_patches - int(chosen["patches"])) if chosen else 0
        saved = max(0, int(raw_saved))
        summary = {
            "part": spec, "kind": kind, "units": [u.safe_name for u in units],
            "category": units[0].category,
            "current_points": cur_pts, "current_patches": cur_patches,
            "current_routes": cur_routes,
            "orbit": {"fov_deg": VIEW_FOV_DEG, "size": VIEW_SIZE,
                      "azimuths": list(AZIMUTHS), "top_elev_deg": TOP_ELEV_DEG,
                      "height_fraction": HEIGHT_FRACTION},
            "rows": [{k: v for k, v in r.items()
                      if k != "cage_rows" and not str(k).startswith("_")} for r in rows],
            "extra_rows": ([{k: v for k, v in extra_row.items()
                             if k != "cage_rows" and not str(k).startswith("_")}]
                           if extra_row else []),
            "accept": {"index": idx, "ratio": (chosen or {}).get("ratio"),
                       "label": (chosen or {}).get("label"),
                       "patches": (chosen or {}).get("patches"),
                       "raw_saved_patches": int(raw_saved),
                       "saved_patches": int(saved), "details": det},
            "base_ratio": (base or {}).get("ratio"),
            "seconds": round(time.time() - t_part, 1),
        }
        (part_dir / "rd.json").write_text(
            json.dumps(jsonable(summary), indent=1, ensure_ascii=False), encoding="utf-8")
        if not a.skip_images:
            plot_curves(rows, part_dir / "rd.png",
                        f"{spec}：{cur_patches} 片 → 面片数-画面误差")
            good_assets = [x for x in assets if x is not None]
            good_rows = [r for r in rows if not r.get("error")]
            if good_assets:
                make_wire(good_rows, good_assets, views, part_dir / "wire.png",
                          f"{spec} 线框（正面 0°，自动取景）")
                make_shots(good_rows, good_assets, views, part_dir, part_dir / "shots.png",
                           f"{spec} 带贴图（左：原模型；右：各档）")
        print(f"  完成 {spec}：接受档 {summary['accept']['ratio']}，"
              f"省 {summary['accept']['saved_patches']} 片，"
              f"总耗时 {summary['seconds']}s")


def read_back(part_dir, label):
    from sru.asset.format import read_sru
    p = Path(part_dir) / str(label) / "asset.sru"
    if not p.exists():
        return None
    a = read_sru(p)
    q = p.parent / "edge_disp.npz"
    if q.exists():
        z = np.load(q)
        a._disp_edge = {k: np.asarray(z[k]) for k in z.files}
    return a



if __name__ == "__main__":
    main()
