#!/usr/bin/env python
"""M2.4b 控制笼重做：规则网格（圆盘/圆筒/球面/扫掠）+ 保边界的模板路线。

  python scripts/m2_4b_cage.py --budget 5000
  python scripts/m2_4b_cage.py --budget 4000
  python scripts/m2_4b_cage.py --budget 3000

输出目录 tmp/cage_grid/<budget>/<unit>.npz（格式与 M2.3 相同，另加
cage_comp / orig_comp 供分层拟合使用），以及 _summary.json（含全部 84 个
单元每个分量的拓扑分类表）与 _manifest.json。

路线选择（见 docs/results/m2_4b_gridcage.md）：
  - 圆盘/圆筒/球面拓扑：调和标量场 + 等值线扫掠的规则网格；
  - 薄片状（“其它”拓扑的发束、丝带、蝴蝶结、鲸尾）：测地轴扫掠网格；
  - 环状/管状（剪开的裙子、躯干、袖子）：按轴分层 + 极角分扇区的环网格；
  - 脸皮、眼、口内等带多个孔的分量：纯四边减面 + 投影，边界按弧长钉住；
  - 脸部小件保留 M2.4 已验证的笼（5000/4000 档），只重新分配牙齿/睫毛的点数。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sru.asset import gridcage as gc  # noqa: E402
from sru.asset.cage import CageUnit  # noqa: E402
from sru.asset.parts import build_unit_set, load_model  # noqa: E402
from sru.asset.fit import surface_error  # noqa: E402
from sru.asset.purequad import (  # noqa: E402
    _minimal_triangle, cc_linear_subdivide, closest_points_and_normals,
    cluster_decimate_components, orient_faces, project_and_relax,
)

DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"
OLD_CAGE = REPO / "tmp" / "cage_quad" / "5000"


# --------------------------------------------------------------------------- #
# 预算表（单位：控制笼顶点）。依据见结果文档第 3 节。
# --------------------------------------------------------------------------- #

FACE_KEEP = {
    "face_skin_Head_p0": 1393,
    "face_nose_Head_p0": 7,
    "head_back_Head_p0": 51,
    "face_unknown_Head_p0": 14,
    # 头饰、配饰、身体、丝带、鲸尾、下裙：M2.4 的笼形状与误差都还可以，
    # 只是被头发/上衣挡住或跨层吸附。这里保留原笼，只钉边界。
    "face_forehead_Head_p0": 117,
    "face_ear_Head_p0_xpos": 32,
    "accessory_Body_p2": 24,
    "body_skin_Body_p3": 250,
    "tail_Spring_60_whale_tail_p0": 125,
    "ribbon_Spring_61_ribbon_left_loop_p0": 27,
    "ribbon_Spring_62_ribbon_right_loop_p0": 25,
    "ribbon_Spring_63_ribbon_left_tail_p0": 68,
    "ribbon_Spring_64_ribbon_right_tail_p0": 45,
    "lower_body_Body_p1": 107,
}

# 5000 档：脸部 + 头饰 + 头发 + 上身 + 裙子 + 其余
TIER = {
    5000: {
        "keep": dict(FACE_KEEP),
        "laces": {"lash_Head_p0_xneg": 30, "lash_Head_p0_xpos": 30},
        "eyes": {"eyewhite_Head_p0_xneg": 55, "eyewhite_Head_p0_xpos": 55,
                 "iris_Head_p0_xneg": 34, "iris_Head_p0_xpos": 34,
                 "eyehi_Head_p0_xneg": 4, "eyehi_Head_p0_xneg_2": 4,
                 "eyehi_Head_p0_xpos": 4, "eyehi_Head_p0_xpos_2": 4},
        "brows": {"brow_Head_p0_xneg": 45, "brow_Head_p0_xpos": 45},
        "mouth_parts": {"mouth_inner_Head_p1": 110, "mouth_teeth_Head_p2": 92,
                        "mouth_tongue_Head_p3": 35, "mouth_lip_Head_p4": 44},
        "hair_main": 330,
        "hair_springs": 1010,
        "upper": 480,
        "skirt": 235,
    },
    4000: {
        "keep": dict(FACE_KEEP),
        "laces": {"lash_Head_p0_xneg": 30, "lash_Head_p0_xpos": 30},
        "eyes": {"eyewhite_Head_p0_xneg": 50, "eyewhite_Head_p0_xpos": 50,
                 "iris_Head_p0_xneg": 30, "iris_Head_p0_xpos": 30,
                 "eyehi_Head_p0_xneg": 4, "eyehi_Head_p0_xneg_2": 4,
                 "eyehi_Head_p0_xpos": 4, "eyehi_Head_p0_xpos_2": 4},
        "brows": {"brow_Head_p0_xneg": 45, "brow_Head_p0_xpos": 45},
        "mouth_parts": {"mouth_inner_Head_p1": 100, "mouth_teeth_Head_p2": 80,
                        "mouth_tongue_Head_p3": 30, "mouth_lip_Head_p4": 26},
        "hair_main": 220,
        "hair_springs": 560,
        "upper": 350,
        "skirt": 195,
    },
    3000: {
        "keep": dict(FACE_KEEP),
        "laces": {"lash_Head_p0_xneg": 24, "lash_Head_p0_xpos": 24},
        "eyes": {"eyewhite_Head_p0_xneg": 40, "eyewhite_Head_p0_xpos": 40,
                 "iris_Head_p0_xneg": 24, "iris_Head_p0_xpos": 24,
                 "eyehi_Head_p0_xneg": 4, "eyehi_Head_p0_xneg_2": 4,
                 "eyehi_Head_p0_xpos": 4, "eyehi_Head_p0_xpos_2": 4},
        "brows": {"brow_Head_p0_xneg": 36, "brow_Head_p0_xpos": 36},
        "mouth_parts": {"mouth_inner_Head_p1": 66, "mouth_teeth_Head_p2": 56,
                        "mouth_tongue_Head_p3": 22, "mouth_lip_Head_p4": 18},
        "hair_main": 140,
        "hair_springs": 300,
        "upper": 260,
        "skirt": 150,
    },
}
# 3000 档把脸皮压到 1000 点（M2.6 的 3000 档是 755 点 / 0.408 mm）
TIER[3000]["keep"]["face_skin_Head_p0"] = 700
TIER[3000]["keep"]["body_skin_Body_p3"] = 200
TIER[3000]["keep"]["tail_Spring_60_whale_tail_p0"] = 80

KEEP_UNITS = set(FACE_KEEP)


def _hair_spring_targets(units, budget):
    """摇摆发束按面积分配组预算；每束至少 12 点（2×5 格的量级）。"""
    hs = [u for u in units if u.category == "头发-摇摆束"]
    areas = np.array([max(u.stats.surface_area, 1e-9) for u in hs], dtype=np.float64)
    # 面积开方再乘长度，避免超大束吃掉全部预算
    score = np.sqrt(areas) * (1.0 + 0.35 * np.array(
        [min(u.stats.bbox_diag / 0.5, 1.6) for u in hs]))
    base = np.full(len(hs), 12, dtype=np.int64)
    remain = max(0, int(budget) - int(base.sum()))
    cont = score / score.sum() * remain
    add = np.floor(cont).astype(np.int64)
    left = remain - int(add.sum())
    for k in np.argsort(-(cont - add))[:max(0, left)]:
        add[k] += 1
    return {u.safe_name: int(base[i] + add[i]) for i, u in enumerate(hs)}


def _comp_min_points(c):
    """小于 2500 mm² 的碎片用一个四边面（4 点）就够，避免 84 个单元凑出假预算。"""
    return 4 if c.stats.surface_area * 1e6 < 2500.0 else 7


def _split_by_area(comps, total, min_points=7):
    """按面积把组预算分到分量。"""
    areas = np.array([max(c.stats.surface_area, 1e-12) for c in comps], dtype=np.float64)
    mins = np.array([_comp_min_points(c) for c in comps], dtype=np.int64)
    total = max(int(total), int(mins.sum()))
    remain = total - int(mins.sum())
    cont = areas / areas.sum() * remain
    add = np.floor(cont).astype(np.int64)
    left = remain - int(add.sum())
    for k in np.argsort(-(cont - add))[:max(0, left)]:
        add[k] += 1
    return {c.index: int(mins[i] + add[i]) for i, c in enumerate(comps)}


def allocate(units, budget: int):
    """返回 {unit_name: {comp_index: target}} 与路线表。"""
    t = TIER[budget]
    targets: dict[str, dict[int, int]] = {}
    routes: dict[str, str] = {}

    def one(name, total, route):
        u = next(x for x in units if x.safe_name == name)
        targets[name] = _split_by_area(u.components, total)
        routes[name] = route

    # 1) 保留旧笼的脸部单元
    for name, total in t["keep"].items():
        one(name, total, "keep")
    # 2) 睫毛 / 牙齿 / 唇（重新做，点数提上去）
    for name, total in t["laces"].items():
        one(name, total, "sheet")
    for name, total in t["eyes"].items():
        one(name, total, "auto")
    for name, total in t["brows"].items():
        one(name, total, "auto")
    for name, total in t["mouth_parts"].items():
        one(name, total, "ring" if "lip" in name else "auto")
    # 3) 头发
    one("hair_main_Hair_p0", t["hair_main"], "hair")
    springs = _hair_spring_targets(units, t["hair_springs"])
    for name, total in springs.items():
        u = next(x for x in units if x.safe_name == name)
        targets[name] = {c.index: int(max(12, total)) for c in u.components}
        routes[name] = "hair"
    # 4) 衣服
    one("upper_body_Body_p0", t["upper"], "sheet!")
    one("skirt_Spring_59_skirt_p0", t["skirt"], "tube!")
    return targets, routes


# --------------------------------------------------------------------------- #
# 单分量建笼
# --------------------------------------------------------------------------- #


@dataclass
class CompCage:
    vertices: np.ndarray
    quads: np.ndarray
    route: str
    meta: dict


def quad_minimal(v, t):
    """碎片用一个四边面：取 PCA 平面里最外的 4 个点，按角度排成凸四边形。"""
    v = np.asarray(v, dtype=np.float64)
    c = v.mean(axis=0)
    x = v - c
    w, vec = np.linalg.eigh(x.T @ x / max(len(x), 1))
    e0, e1 = vec[:, -1], vec[:, -2]
    a = x @ e0
    b = x @ e1
    cand = [int(np.argmax(a + b)), int(np.argmax(a - b)),
            int(np.argmin(a + b)), int(np.argmin(a - b))]
    cand = list(dict.fromkeys(cand))
    if len(cand) < 4:
        # 退化：取距离最远的 4 个点
        order = np.argsort(-np.linalg.norm(x, axis=1))
        cand = list(dict.fromkeys([int(i) for i in order[:4]]))
    if len(cand) < 4:
        cand = (cand + cand)[:4]
    pts = v[cand]
    ctr = pts.mean(axis=0)
    rel = pts - ctr
    ang = np.arctan2(rel @ e1, rel @ e0)
    order = np.argsort(ang)
    quad = np.asarray(cand, dtype=np.int64)[order]
    vv = v[quad]
    q = np.array([[0, 1, 2, 3]], dtype=np.int64)
    q = orient_faces(vv, q, v, t)
    vv, _ = closest_points_and_normals(vv, v, t)
    return vv, q


def template_cage(v, t, target, pin=True):
    """纯四边减面 + 投影 + 边界钉住。"""
    v = np.asarray(v, dtype=np.float64)
    t = np.asarray(t, dtype=np.int64)
    if t.shape[0] == 0 or v.shape[0] == 0:
        return np.zeros((0, 3)), np.zeros((0, 4), dtype=np.int64)
    target = max(7, int(target))
    cv, cq = cluster_decimate_components(v, np.zeros((0, 4), dtype=np.int64), t,
                                         target, v, t)
    for _ in range(3):
        if cq.shape[0] == 0 or cv.shape[0] <= 1.25 * target:
            break
        cv, cq = cluster_decimate_components(
            v, np.zeros((0, 4), dtype=np.int64), t,
            max(7, int(cv.shape[0] * target / max(cv.shape[0], 1) * 0.72)), v, t)
    if cq.shape[0] == 0:
        rp, rf = _minimal_triangle(v, t)
        cv, cq = cc_linear_subdivide(rp, np.zeros((0, 4), dtype=np.int64), rf)
    # 投影 + 切向松弛（边界固定由 pin 负责）
    cv, _, _ = project_and_relax(cv, cq, v, t, iterations=4)
    cq = orient_faces(cv, cq, v, t)
    if pin:
        cv, _ = gc.pin_boundary_to_original(cv, cq, v, t)
    return cv, cq


def build_component_cage(comp, target, route_hint, unit_category, stats):
    """对单个分量选路线并建笼。返回 CompCage 或 None。"""
    v0, t0 = comp.positions, comp.triangles
    v, t = gc.weld(v0, t0)
    if t.shape[0] == 0:
        return None
    diag = float(np.linalg.norm(v.max(0) - v.min(0)))
    meta = {"diag_mm": diag * 1000.0, "tris": int(t.shape[0]),
            "area_mm2": float(stats.surface_area * 1e6)}
    if diag * 1000.0 < 8.0 or target < 12 or (target < 7 and v.shape[0] >= 8):
        cv, cq = quad_minimal(v, t)
        return CompCage(cv, cq, "quad", {**meta, "kind": "tiny"})

    v2, t2, topo, info = gc.classify_component(v0, t0, hole_frac=0.02)
    meta.update({"kind": topo.kind, "loops": topo.loops, "chi": topo.chi,
                 "nonmanifold": topo.nonmanifold_edges,
                 "holes_filled": info["holes_filled"]})
    # 路线决策
    route = None
    if route_hint in ("grid",):
        route = "grid" if topo.kind in ("disc", "cylinder", "sphere") else "template"
    elif route_hint == "hair":
        route = "sheet_cmp"
    elif route_hint == "sheet":
        route = "sheet"
    elif route_hint == "sheet!":
        route = "sheet!"
    elif route_hint == "tube!":
        route = "tube!"
    elif route_hint == "ring":
        route = "ring"
    elif route_hint == "tube":
        route = "tube" if gc.tube_like(v2, t2) else "sheet"
    elif route_hint == "auto":
        if topo.kind in ("disc", "cylinder", "sphere"):
            route = "grid"
        elif gc.sheet_like(v2, t2):
            route = "sheet"
        elif gc.tube_like(v2, t2):
            route = "tube"
        else:
            route = "template"
    else:
        route = "template"

    # 候选 1：规则网格路线
    cand = []
    if route in ("sheet", "sheet!", "sheet_cmp"):
        g = gc.sheet_grid(v2, t2, target, max_width=4, u_scale=1.06)
        if g is not None and g.vertices.shape[0]:
            g.quads = gc.orient_quads(g.vertices, g.quads, v2, t2)
            cand.append(CompCage(g.vertices, g.quads, "sheet",
                                 {**meta, "grid": f"{g.n}x{g.m}", "periodic": False}))
    elif route == "ring" and target >= 14:
        g = gc.ring_grid(v2, t2, target, n_rows=2)
        if g is not None and g.vertices.shape[0]:
            g.quads = gc.orient_quads(g.vertices, g.quads, v2, t2)
            cand.append(CompCage(g.vertices, g.quads, "ring",
                                 {**meta, "grid": f"{g.n}x1", "periodic": True}))
    elif route in ("tube", "tube!") and target >= 16:
        g = gc.tube_grid(v2, t2, target)
        if g is not None and g.vertices.shape[0]:
            g.quads = gc.orient_quads(g.vertices, g.quads, v2, t2)
            cand.append(CompCage(g.vertices, g.quads, "tube",
                                 {**meta, "grid": f"{g.n}x{g.m}", "periodic": True}))
    elif route == "grid":
        g = gc.grid_component(v2, t2, target, topo, max_width=6)
        if g is not None and g.vertices.shape[0]:
            cand.append(CompCage(g.vertices, g.quads, "grid",
                                 {**meta, "grid": f"{g.n}x{g.m}", "periodic": g.periodic,
                                  "kind": g.kind, "note": g.note}))
    # 网格结果要至少拿到目标点数的 55%，太少说明参数化退化（小嘴唇等），
    # 这时直接走模板路线，避免 6 个点撑出失控面片。
    cand = [c for c in cand if c.vertices.shape[0] >= max(8, 0.55 * target)]
    for c in cand:
        c.meta["surface_error_mm"] = surface_error(c.vertices, c.quads, v2, t2)["median_mm"]
    diag_orig = max(diag, 1e-9)
    if route in ("sheet!", "tube!") or (
            route != "sheet_cmp" and cand and cand[0].meta.get("surface_error_mm", 1e9) < 1.2):
        if cand:
            return cand[0]
    cv, cq = template_cage(v2, t2, target, pin=True)
    err_t = surface_error(cv, cq, v2, t2)["median_mm"]
    diag_t = float(np.linalg.norm(cv.max(0) - cv.min(0))) if cv.size else 0.0

    def score(err, vt):
        d = float(np.linalg.norm(vt.max(0) - vt.min(0))) if vt.size else 0.0
        shrink = max(0.0, 0.9 - d / diag_orig) * 40.0   # 笼缩得比原分量小很多 -> 重罚
        return err + shrink

    best = (score(err_t, cv), "template", cv, cq, err_t, diag_t)
    for c in cand:
        sc = score(c.meta.get("surface_error_mm", 1e9), c.vertices)
        if sc < best[0]:
            best = (sc, c.route, c.vertices, c.quads, c.meta.get("surface_error_mm", 1e9),
                    float(np.linalg.norm(c.vertices.max(0) - c.vertices.min(0))))
    if best[1] == "template":
        return CompCage(cv, cq, "template", {**meta, "surface_error_mm": err_t,
                                             "cage_diag_mm": diag_t * 1000.0})
    # 找到对应候选
    for c in cand:
        if c.route == best[1] and np.allclose(c.vertices, best[2], atol=0):
            c.meta["template_error_mm"] = err_t
            c.meta["cage_diag_mm"] = best[5] * 1000.0
            return c
    return CompCage(best[2], best[3], best[1], {**meta, "surface_error_mm": best[4],
                                                "cage_diag_mm": best[5] * 1000.0})


def pin_unit_boundary(v, q, ov, ot):
    """边界吸附到原边界曲线（按顶点，不用环对应，避免错配）。"""
    try:
        v2, info = gc.snap_boundary_to_original(v, q, ov, ot, max_move_frac=0.04)
        return v2, info
    except Exception as exc:  # pragma: no cover
        print(f"  pin failed for unit: {type(exc).__name__}: {exc}")
        return v, {}


def build_unit_cage(u, comp_targets, route_hint):
    """返回 (vertices, quads, cage_comp, rows)。"""
    # 原网格拼好 + 每个原顶点所属分量
    ovs, ots, ocomp = [], [], []
    off = 0
    for ci, c in enumerate(u.components):
        ovs.append(np.asarray(c.positions, dtype=np.float64))
        ots.append(np.asarray(c.triangles, dtype=np.int64) + off)
        ocomp.append(np.full(c.positions.shape[0], c.index, dtype=np.int32))
        off += c.positions.shape[0]
    ov = np.concatenate(ovs, axis=0)
    ot = np.concatenate(ots, axis=0)
    oc = np.concatenate(ocomp)

    vs, qs, comp_ids, rows = [], [], [], []
    next_id = 0
    for c in u.components:
        target = int(comp_targets.get(c.index, 7))
        cc = build_component_cage(c, target, route_hint, u.category, c.stats)
        if cc is None or cc.quads.shape[0] == 0:
            continue
        vs.append(cc.vertices)
        qs.append(cc.quads + next_id)
        comp_ids.append(np.full(cc.vertices.shape[0], c.index, dtype=np.int32))
        next_id += cc.vertices.shape[0]
        rows.append({"unit": u.safe_name, "comp": int(c.index), "target": target,
                     "actual": int(cc.vertices.shape[0]), "quads": int(cc.quads.shape[0]),
                     "route": cc.route, **cc.meta})
    if not vs:
        return None
    v = np.concatenate(vs, axis=0)
    q = np.concatenate(qs, axis=0).astype(np.int32)
    cid = np.concatenate(comp_ids)
    return v, q, cid, ov, ot, oc, rows


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=5000)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--out-root", type=Path, default=REPO / "tmp" / "cage_grid")
    ap.add_argument("--topo-only", action="store_true")
    a = ap.parse_args()
    budget = int(a.budget)
    out_dir = a.out_root / str(budget)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = load_model(a.model)
    uset = build_unit_set(model)
    units = list(uset.units)

    # 全部 84 个单元每个分量的拓扑分类表
    topo_rows = []
    for u in units:
        for c in u.components:
            v2, t2, topo, info = gc.classify_component(c.positions, c.triangles, hole_frac=0.02)
            topo_rows.append({"unit": u.safe_name, "category": u.category, "group": u.group,
                              "comp": int(c.index), "tris": int(c.triangles.shape[0]),
                              "area_mm2": float(c.stats.surface_area * 1e6),
                              "diag_mm": float(c.stats.bbox_diag * 1000.0),
                              "kind": topo.kind, "loops": topo.loops, "chi": topo.chi,
                              "genus": topo.genus, "nonmanifold": topo.nonmanifold_edges,
                              "holes_filled": info["holes_filled"]})
    if a.topo_only:
        (out_dir / "_topology.json").write_text(json.dumps(topo_rows, indent=1, ensure_ascii=False),
                                                encoding="utf-8")
        print("topology rows", len(topo_rows), Counter(r["kind"] for r in topo_rows))
        return

    targets, routes = allocate(units, budget)
    manifest = {"budget": budget, "units": []}
    rows_all = []
    total_pts = 0
    total_q = 0
    for ui, u in enumerate(units):
        tgt = targets.get(u.safe_name)
        if tgt is None:
            # 未列出的单元：给最低限度的笼，保住轮廓
            ncomp = max(1, u.n_components)
            tgt = {c.index: max(12, int(round(18 / ncomp)) + 12) for c in u.components}
            route_hint = "auto"
        else:
            route_hint = routes.get(u.safe_name, "auto")
        old_ok = (u.safe_name in KEEP_UNITS and (OLD_CAGE / f"{u.safe_name}.npz").exists()
                  and (budget >= 4000 or u.safe_name != "face_skin_Head_p0"))
        if old_ok:
            d = np.load(OLD_CAGE / f"{u.safe_name}.npz")
            v = np.asarray(d["vertices"], dtype=np.float64)
            q = np.asarray(d["quads"], dtype=np.int64)
            # 每个笼顶点属于哪个分量：最近原顶点
            from scipy.spatial import cKDTree
            ovs = np.concatenate([np.asarray(c.positions) for c in u.components])
            comp = np.concatenate([np.full(c.positions.shape[0], c.index, dtype=np.int32)
                                   for c in u.components])
            _, j = cKDTree(ovs).query(v, k=1)
            cid = comp[j]
            v, matches = (pin_unit_boundary(v, q, ovs,
                                           np.concatenate([np.asarray(c.triangles) + sum(
                                               x.positions.shape[0] for x in u.components[:k])
                                               for k, c in enumerate(u.components)]))
                           if u.group in ("face", "eyes", "brow_lash", "mouth")
                           else (v, {}))
            rows_all.append({"unit": u.safe_name, "comp": -1, "target": int(v.shape[0]),
                             "actual": int(v.shape[0]), "quads": int(q.shape[0]),
                             "route": "keep+pin",
                             "boundary_pinned": (matches or {}).get("snapped", 0),
                             "boundary_move_mean_mm": (matches or {}).get("mean_mm", 0.0),
                             "boundary_move_max_mm": (matches or {}).get("max_mm", 0.0)})
            np.savez(out_dir / f"{u.safe_name}.npz", vertices=v.astype(np.float64),
                     quads=q.astype(np.int32), cage_comp=cid.astype(np.int32),
                     orig_comp=comp.astype(np.int32),
                     pin_boundary=np.int8(1),
                     source_units=np.array([u.safe_name]))
            odir = out_dir / "orig"
            odir.mkdir(exist_ok=True)
            np.savez(odir / f"{u.safe_name}.npz", vertices=ovs.astype(np.float64),
                     triangles=np.concatenate([np.asarray(c.triangles) + sum(
                         x.positions.shape[0] for x in u.components[:k])
                         for k, c in enumerate(u.components)]).astype(np.int32),
                     orig_comp=comp.astype(np.int32))
            total_pts += v.shape[0]
            total_q += q.shape[0]
            manifest["units"].append({"safe_name": u.safe_name, "category": u.category,
                                      "group": u.group, "target": int(v.shape[0]),
                                      "actual": int(v.shape[0]), "method": "keep+pin"})
            print(f"  [{ui+1}/{len(units)}] {u.safe_name:42s} keep+pin V={v.shape[0]:4d} Q={q.shape[0]:4d}")
            continue

        built = build_unit_cage(u, tgt, route_hint)
        if built is None:
            continue
        v, q, cid, ov, ot, oc, rows = built
        # 重建的单元不做边界吸附：网格顶点本来就在原表面上（钉住反而把
        # 共享边拉歪）。只有保留旧笼的脸部小件需要消除锯齿。
        pin_flag = int(u.group in ("face", "eyes", "brow_lash", "mouth") and
                       any(r["route"] in ("keep+pin", "template", "quad") for r in rows))
        np.savez(out_dir / f"{u.safe_name}.npz", vertices=v.astype(np.float64),
                 quads=q.astype(np.int32), cage_comp=cid.astype(np.int32),
                 orig_comp=oc.astype(np.int32), pin_boundary=np.int8(pin_flag),
                 source_units=np.array([u.safe_name]))
        odir = out_dir / "orig"
        odir.mkdir(exist_ok=True)
        np.savez(odir / f"{u.safe_name}.npz", vertices=ov.astype(np.float64),
                 triangles=ot.astype(np.int32), orig_comp=oc.astype(np.int32))
        rows_all.extend(rows)
        total_pts += v.shape[0]
        total_q += q.shape[0]
        manifest["units"].append({"safe_name": u.safe_name, "category": u.category,
                                  "group": u.group,
                                  "target": int(sum(tgt.values())),
                                  "actual": int(v.shape[0]),
                                  "method": "+".join(sorted({r["route"] for r in rows}))})
        print(f"  [{ui+1}/{len(units)}] {u.safe_name:42s} V={v.shape[0]:4d} Q={q.shape[0]:4d} "
              f"{'+'.join(sorted({r['route'] for r in rows}))}")

    # 测试用的占位：把 cage 目录改成编译/拟合读的位置
    summary = {
        "budget": budget,
        "num_units": len(manifest["units"]),
        "control_points": int(total_pts),
        "quads": int(total_q),
        "topology": topo_rows,
        "topology_counts": dict(Counter(r["kind"] for r in topo_rows)),
        "components": rows_all,
        "route_counts": dict(Counter(r["route"] for r in rows_all)),
    }
    (out_dir / "_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False),
                                           encoding="utf-8")
    (out_dir / "_manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False),
                                            encoding="utf-8")
    print(f"\n=== budget {budget}: units={len(manifest['units'])} "
          f"control_points={total_pts} quads={total_q} routes={summary['route_counts']} ===")
    print("topology", summary["topology_counts"])


if __name__ == "__main__":
    main()
