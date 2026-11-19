#!/usr/bin/env python
"""建笼用到的几何内核：弦收缩笼、视点取景、质量体检所需的渲染/参考图。

本文件是 `tools/cage/build.py`（probe / rebuild）与 `tools/cage/audit.py`
（逐分量质量体检）的公共实现，不再提供原来的「面片数—画面误差」实验台
（`main` / `run_ratio` / 曲线与三联图已删）。保留的函数：

  - `build_quadsimp_cage`：对一个或多个单元做拆片、折痕、三角配对、共用预算
    的弦收缩，并把极限位置贴回原曲面（正式笼的下身替换与 probe 用）；
  - `make_views` / `view_camera` / `project_points`：按包围盒自动取景
    （4 个水平 + 俯视；audit 用 5 个方向）；
  - `render_subset` / `ref_for_view`：只渲染一个分量的资产子集与参考图；
  - `aggregate_views` / `lowest_acceptable` / `jsonable`：体检与测试用的汇总。

"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from sru.core import golden, quantize  # noqa: E402
from sru.asset import gridcage as gc  # noqa: E402
from sru.asset import meshpatch, quadsimp, ribbon  # noqa: E402
from sru.asset.fit import build_M, nearest_targets  # noqa: E402
from sru.asset.stencil import build_stencils  # noqa: E402
from sru.scene.raster import Camera, look_at  # noqa: E402

from tools import evaluate_bake as E  # noqa: E402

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

# 与 tools/cage/build.py 相同的几何门槛（不是例外表，只是几何常数）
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
    """与 tools/evaluate_bake.py 的 project 相同的投影（纯 numpy，供取景求解用）。"""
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
    与 tools/cage/build.py 的 quadsimp 路线同机制：沿非流形边拆片、折痕检测、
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


if __name__ == "__main__":
    main()
