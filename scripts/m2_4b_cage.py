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
from sru.asset import meshpatch  # noqa: E402
from sru.asset import ribbon  # noqa: E402
from sru.asset import quadsimp  # noqa: E402
from sru.asset.cage import CageUnit  # noqa: E402
from sru.asset import blobcage  # noqa: E402
from sru.asset.parts import build_unit_set, hard_edges_for_mesh, load_model  # noqa: E402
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

# 8000 档（M2.4e 推荐配置）：头发 + 衣服/裙子/配饰走弦收缩共用一份预算，
# 上衣仍走 sheet，脸部保留件不动。数值依据见结果文档第 3 节。
_QA = {
    "laces": {"lash_Head_p0_xneg": 30, "lash_Head_p0_xpos": 30},
    "eyes": {"eyewhite_Head_p0_xneg": 55, "eyewhite_Head_p0_xpos": 55,
             "iris_Head_p0_xneg": 34, "iris_Head_p0_xpos": 34,
             "eyehi_Head_p0_xneg": 4, "eyehi_Head_p0_xneg_2": 4,
             "eyehi_Head_p0_xpos": 4, "eyehi_Head_p0_xpos_2": 4},
    "brows": {"brow_Head_p0_xneg": 45, "brow_Head_p0_xpos": 45},
    "mouth_parts": {"mouth_inner_Head_p1": 110, "mouth_teeth_Head_p2": 92,
                    "mouth_tongue_Head_p3": 35, "mouth_lip_Head_p4": 44},
}
_QA_KEEP = {k: v for k, v in FACE_KEEP.items()
            if k not in ("accessory_Body_p2", "tail_Spring_60_whale_tail_p0",
                         "ribbon_Spring_61_ribbon_left_loop_p0",
                         "ribbon_Spring_62_ribbon_right_loop_p0",
                         "ribbon_Spring_63_ribbon_left_tail_p0",
                         "ribbon_Spring_64_ribbon_right_tail_p0",
                         "lower_body_Body_p1", "head_back_Head_p0")}
# 档位名沿用 5000（tmp/cage_grid/5000 -> tmp/mingyue_5000.sru 被 fit/compile/eval
# 和 tests/test_asset_rig.py 引用）；它现在对应约 8000 个控制点。7000/6000 是同一套
# 配置的降档，用来报告点数与指标的关系。
_HAIR = ("头发-主发块", "头发-摇摆束")
# 「头部-后脑皮肤」这个单元实际是头饰的褶边发带（部件分类按材质归到了头部）
_REST = ("配饰-鲸尾", "配饰-丝带", "衣服-下身", "配饰", "头部-后脑皮肤")
_SKIRT = ("衣服-裙摆",)
_TOP = ("衣服-上身",)
# 走弦收缩、但按「脸部小件」对待的类别：不做荷叶边/球/鼓判定，也不做小零件降级
# （降级会把它们压成 12–24 点的平片）。口内四件都是几毫米到几厘米的开口薄壳，
# 内壁、牙、舌原来的 template/grid/tube 路线会把开口封死或把细条压扁（M2.36）。
# 睫毛、眉毛（M2.38）：45×11 mm / 50×10 mm 的薄片，sheet 路线在 30 / 45 点上只能
# 还原包络，外眼角的尖刺（原→我们最大 3.9 mm）和睫毛线厚度都被抹掉；它们同样小于
# 小零件阈值，必须靠这一组跳过降级才能留在弦收缩里。
# 脸皮（M2.38）：下眼睑向眼窝内卷的那道折被保留旧笼（1387 点）的光滑面片抹平，
# 原→我们在下眼睑一带 95 分位 3.5 mm、最大 4.8 mm，折里面偏红的贴图露出来。
_FACE_QS = ("口内-唇", "口内-内壁", "口内-牙", "口内-舌", "眼睛-眼白", "脸部-耳朵",
            "身体皮肤", "睫毛", "眉毛", "脸皮")
_QA_KEEP["face_skin_Head_p0"] = 1393
_QA_KEEP["body_skin_Body_p3"] = 250
TIER[5000] = {"keep": dict(_QA_KEEP), **_QA, "upper": 700,
              "qs_groups": [(_HAIR, 6000), (_REST, 1200), (_SKIRT, 1500), (_TOP, 1800),
                            (("口内-唇",), 160), (("口内-内壁",), 170),
                            (("口内-牙",), 110), (("口内-舌",), 60),
                            (("眼睛-眼白",), 110),
                            (("脸部-耳朵",), 250), (("身体皮肤",), 900),
                            # M2.38：睫毛 / 眉毛 / 脸皮改走弦收缩，各给单独预算
                            # （睫毛 30→75 点/侧、眉毛 45→57 点/侧、脸皮 1387→1796 点；
                            # 并在 1800 点就抽不动了，给再多也不会多花点数）。
                            (("睫毛",), 160), (("眉毛",), 120), (("脸皮",), 1800)]}
# 睫毛、眉毛不再走 sheet/template 的 laces / brows 目标表（那两条预算只在 4000/3000 档还有用）。
TIER[5000].pop("laces")
TIER[5000].pop("brows")
TIER[7000] = {"keep": dict(_QA_KEEP), **_QA, "qs_total": 3650, "upper": 700}
TIER[6000] = {"keep": dict(_QA_KEEP), **_QA, "qs_total": 2650, "upper": 600}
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
    for name, total in t.get("laces", {}).items():
        one(name, total, "sheet")
    for name, total in t["eyes"].items():
        one(name, total, "auto")
    for name, total in t.get("brows", {}).items():
        one(name, total, "auto")
    for name, total in t["mouth_parts"].items():
        one(name, total, "ring" if "lip" in name else "auto")
    # 3) 头发
    if "hair_main" in t:
        one("hair_main_Hair_p0", t["hair_main"], "hair")
        springs = _hair_spring_targets(units, t["hair_springs"])
        for name, total in springs.items():
            u = next(x for x in units if x.safe_name == name)
            targets[name] = {c.index: int(max(12, total)) for c in u.components}
            routes[name] = "hair"
    # 4) 衣服
    if t.get("upper"):
        one("upper_body_Body_p0", t["upper"], "sheet!")
    if t.get("skirt"):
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
    """对单个分量建出所有可行候选路线，实测打分后选最优。

    候选：grid（圆盘/圆筒/球面的调和等值线网格）、sheet（测地轴扫掠）、
    tube（轴向环）、ring（两条边界环）、template（减面 + 纯四边 + 投影 + 边界钉住）。
    打分 = 双向曲面距离（中位/p95）归一化 + 两个正交方向（front / side）的剪影 IoU。
    没有候选的极碎片走 quad（一个四边面）。
    """
    v0, t0 = comp.positions, comp.triangles
    v, t = gc.weld(v0, t0)
    if t.shape[0] == 0:
        return None
    diag = float(np.linalg.norm(v.max(0) - v.min(0)))
    meta = {"diag_mm": diag * 1000.0, "tris": int(t.shape[0]),
            "area_mm2": float(stats.surface_area * 1e6)}
    if diag * 1000.0 < 8.0 or target < 12 or (target < 7 and v.shape[0] >= 8):
        cv, cq = quad_minimal(v, t)
        return CompCage(cv, cq, "quad", {**meta, "kind": "tiny", "candidates": []})

    v2, t2, topo, info = gc.classify_component(v0, t0, hole_frac=0.02)
    meta.update({"kind": topo.kind, "loops": topo.loops, "chi": topo.chi,
                 "nonmanifold": topo.nonmanifold_edges,
                 "holes_filled": info["holes_filled"]})
    if v2.shape[0] < 8 or t2.shape[0] < 4:
        cv, cq = quad_minimal(v, t)
        return CompCage(cv, cq, "quad", {**meta, "kind": "tiny", "candidates": []})

    # ---- 建候选 ----
    cands: list[CompCage] = []
    min_pts = max(6, int(0.5 * target))

    def add_grid(kind):
        if target < 8:
            return
        g = gc.grid_component(v2, t2, target, topo, max_width=6)
        if g is not None and g.vertices.shape[0] >= min_pts:
            cands.append(CompCage(g.vertices, g.quads, kind,
                                  {**meta, "grid": f"{g.n}x{g.m}",
                                   "periodic": bool(g.periodic), "note": g.note}))

    def add_sheet():
        if target < 8 or t2.shape[0] < 6:
            return
        try:
            g = gc.sheet_grid(v2, t2, target, max_width=4, u_scale=1.06)
        except Exception:
            g = None
        if g is not None and g.vertices.shape[0] >= min_pts:
            g.quads = gc.orient_quads(g.vertices, g.quads, v2, t2)
            cands.append(CompCage(g.vertices, g.quads, "sheet",
                                  {**meta, "grid": f"{g.n}x{g.m}", "periodic": False}))

    def add_tube():
        if target < 16:
            return
        try:
            g = gc.tube_grid(v2, t2, target)
        except Exception:
            g = None
        if g is not None and g.vertices.shape[0] >= min_pts:
            g.quads = gc.orient_quads(g.vertices, g.quads, v2, t2)
            cands.append(CompCage(g.vertices, g.quads, "tube",
                                  {**meta, "grid": f"{g.n}x{g.m}", "periodic": True}))

    def add_ring():
        if target < 14:
            return
        try:
            g = gc.ring_grid(v2, t2, target, n_rows=2)
        except Exception:
            g = None
        if g is not None and g.vertices.shape[0] >= max(8, min_pts):
            g.quads = gc.orient_quads(g.vertices, g.quads, v2, t2)
            cands.append(CompCage(g.vertices, g.quads, "ring",
                                  {**meta, "grid": f"{g.n}x1", "periodic": True}))

    if topo.kind == "disc":
        add_grid("grid")
        add_sheet()
        add_tube()
    elif topo.kind == "cylinder":
        add_grid("grid")
        add_tube()
        add_sheet()
    elif topo.kind == "sphere":
        add_grid("grid")
        add_sheet()
    else:
        add_sheet()
        add_tube()
        if topo.loops == 2:
            add_ring()
    # 显式路线约束（按实测教训）：上衣是一整件 T 形壳，绕竖轴的 tube 会把
    # 两只袖子扫成一片大翅膀（front 剪影 IoU 0.795 -> 0.713），所以只比
    # sheet/template；摇摆发束是细长片，tube 会把相邻束连成厚板，也只比
    # sheet/template（候选距离已经足够分开两者）。
    if route_hint == "sheet!" or unit_category == "头发-摇摆束":
        cands = [c for c in cands if c.route in ("sheet", "template")]
    # 眼白、眉、牙是薄贴片：tube 沿长轴扫一圈会把它压成窄条
    # （眼白参考 27520 px 只剩 9918 px、眉 4235→1812），只看平面类候选。
    if unit_category in ("眼睛-眼白", "眉毛", "口内-牙"):
        cands = [c for c in cands if c.route != "tube"]
    # 模板类永远参与：边界不规则时它才可能赢
    cv, cq = template_cage(v2, t2, target, pin=True)
    if cq.shape[0] and cv.shape[0] >= 4:
        cands.append(CompCage(cv, cq, "template", {**meta}))

    if not cands:
        cv, cq = quad_minimal(v, t)
        return CompCage(cv, cq, "quad", {**meta, "candidates": []})

    # ---- 打分：双向曲面距离 + front/side 剪影 IoU ----
    diag_mm = max(diag * 1000.0, 1.0)
    for c in cands:
        d = gc.distance_both_ways(c.vertices, c.quads, v2, t2, n=4)
        s = gc.silhouette_iou(v2, t2, c.vertices, c.quads, n=4, res=128)
        dist_mm = 0.5 * (d["fwd_median_mm"] + d["fwd_p95_mm"]) \
            + 0.5 * (d["rev_median_mm"] + d["rev_p95_mm"])
        c.meta.update({**d, "iou_front": s["front"], "iou_side": s["side"],
                       "iou_mean": s["mean"],
                       "score": 8.0 * (dist_mm / diag_mm) + 4.0 * (1.0 - s["mean"])})
    cands.sort(key=lambda c: c.meta["score"])
    best = cands[0]
    best.meta["candidates"] = [
        {"route": c.route,
         "verts": int(c.vertices.shape[0]),
         "fwd_median_mm": round(float(c.meta["fwd_median_mm"]), 3),
         "fwd_p95_mm": round(float(c.meta["fwd_p95_mm"]), 3),
         "rev_median_mm": round(float(c.meta["rev_median_mm"]), 3),
         "rev_p95_mm": round(float(c.meta["rev_p95_mm"]), 3),
         "iou_front": round(float(c.meta["iou_front"]), 3),
         "iou_side": round(float(c.meta["iou_side"]), 3),
         "iou_mean": round(float(c.meta["iou_mean"]), 3),
         "score": round(float(c.meta["score"]), 4)}
        for c in cands]
    best.meta["chosen"] = best.route
    # 候选得分留在 meta 里；每片的 grid/note 等也保留
    return best


def pin_unit_boundary(v, q, ov, ot):
    """边界吸附到原边界曲线（按顶点，不用环对应，避免错配）。"""
    try:
        v2, info = gc.snap_boundary_to_original(v, q, ov, ot, max_move_frac=0.04)
        return v2, info
    except Exception as exc:  # pragma: no cover
        print(f"  pin failed for unit: {type(exc).__name__}: {exc}")
        return v, {}


def unit_boundary_points(u):
    """一个单元原网格的全部开放边界顶点坐标 (K,3)（多个分量拼在一起）。"""
    pts = []
    for c in u.components:
        t = np.asarray(c.triangles, dtype=np.int64)
        if t.shape[0]:
            bedges, ends, _ = gc.boundary_edges(t)
            ids = sorted({int(x) for k in bedges for x in ends[k]})
            if ids:
                pts.append(np.asarray(c.positions, dtype=np.float64)[np.asarray(ids, np.int64)])
    return np.concatenate(pts, axis=0) if pts else np.zeros((0, 3))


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
    no_fit = False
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
    return v, q, cid, ov, ot, oc, rows, no_fit


# --------------------------------------------------------------------------- #
# 保结构减面路线（四边网格弦收缩）
# --------------------------------------------------------------------------- #

QUADSIMP_CATEGORIES = ("头发-主发块", "头发-摇摆束")

# 折痕检测角度，与 quadsimp.detect_creases 的默认一致；头发不做（发带侧棱不是硬边）
CREASE_ANGLE = 50.0
CREASE_MIN_RATIO = 0.30
CREASE_MAX_VERTS = 150
BLOB_DIAG = 0.045          # 米：小壳走方球网格的尺寸上限
BLOB_TINY_DIAG = 0.015
BLOB_MIN_VERTS = 20
BLOB_MAX_OPEN = 16         # 开放边不超过这么多才算接近封闭
DRUM_DIAG = 0.20           # 米：封闭凸零件走加密方球网格的尺寸上限
DRUM_MAX_VERTS = 300
DRUM_CONVEXITY = 0.75      # 体积不小于凸包体积的这个比例才算接近凸
FACET_ANGLE = 10.0
FACET_MAX_VERTS = 60
FACET_RATIO = 0.70
_NO_CREASE_CATEGORIES = ("头发-主发块", "头发-摇摆束")
import os as _os
RUFFLE_DIV = int(_os.environ.get('SRU_RUFFLE_DIV', 4))    # 荷叶边带状网格：原顶点数 / 这个数 = 目标点数
RUFFLE_MAX = int(_os.environ.get('SRU_RUFFLE_MAX', 700))
RUFFLE_MIN_VERTS = 400     # 只对大片做荷叶边判定
RUFFLE_TRIAL_FRAC = 0.12   # 试收缩的目标比例
RUFFLE_STALL = 1.8         # 试收缩结果超过目标这么多倍就当荷叶边处理
SMALL_PART_DIAG = 0.06     # 米
SMALL_PART_MAX = 24
SMALL_PART_TARGET = 12
RIM_DIV = 6                # 环形褶带（袖口花边、肩带花边）：原顶点数 / RIM_DIV 个控制点
QS_MAX_TAU = 5e-3          # 共用代价门槛的上限（米）：抽不动的分量不许拖着别的分量陪压

# 不走荷叶边路线的褶皱片。
#
# 上衣分量 6（领口那一圈立起来的百褶领，1723 顶点 / 168 mm）：它是「两层折回」的立褶，
# 斜率为 0 的褶峰与褶谷在同一个角度上叠在一起。实测这条分量走荷叶边路线时，带状网格把
# 褶子平均掉（原→我们中位 4.5 mm、p95 16.8 mm），环形网格只剩一条细边（7.8 mm），
# 管状网格（84 列 × 8 行）虽然中位 0.95 mm，但顶部空扇区被邻居顶点补齐，在领口上撑出
# 一块盖子。交给弦收缩后它在 832 点卡住（tau 顶到 1.0），反距离中位 0.31 mm、p95 1.83 mm，
# 褶子和领口开口都在（见 m2_37_collar.md）。
#
# 头饰分量 1（`head_back_Head_p0`，类别名是「头部-后脑皮肤」，几何上是头顶那一圈白色手风琴褶
# 花边）：1821 顶点 / 外接 299 mm 的折回褶片，二面角 > 90° 的内部边 273 条、总长 1040 mm、
# 15 条折线，最大 178.6°（外缘折回）。带状网格按 (弧长, 横向) 分箱平均，同样把折子抹成
# 一条鼓包带子（455 点 / 360 片，原→我们中位 2.49、p95 8.86、最大 14.90 mm）；
# 探针里弦收缩 734 点降到 0.25 / 1.52 / 3.38 mm（见 m2_39_headdress.md）。
#
# 这两片都跳过荷叶边判定、直接留在弦收缩组里，并单独收缩（不参与组预算，免得它们多吃掉
# 别处的点；其余分量的点数与修改前一致）。
QS_KEEP_RUFFLE = {("upper_body_Body_p0", 6), ("head_back_Head_p0", 1)}

# 单独收缩的片自己的一份点数上限（不设时为 0 = 抽到抽不动为止）。只有该分量的
# 「抽到抽不动」点数会撞上面片总预算时才需要，数值取自同一份探针的路线对比。
# 头饰褶边不设上限是 737 点 / 719 片；900 点档实测 864 点 / 833 片，原→我们 95 分位
# 1.63 → 1.28 mm、我们→原最大 8.24 → 3.78 mm。面片总预算（硬上限 16384，本轮余量 954）
# 允许它多花这 114 片，就用上限档。
QS_SOLO_TARGET = {("head_back_Head_p0", 1): 900}

# 不做折痕的片（原模型顶点法线标的硬边也不用）。头发是双面薄带，标折痕会把一条发带
# 拆成正反两层（见上面的拆片说明）；头饰褶边的手风琴折用光滑双三次面片自己就能跟住，
# 把 18 条折痕边钉住反而让四边配对不规整：实测同样抽到抽不动时，带折痕 757 点 / 746 片
# （我们→原最大 7.46 mm、原→我们最大 6.40 mm），不带折痕 737 点 / 719 片
# （8.24 / 3.48 mm）；抽到 900 点档是 885 点（6.63 / 3.35）对 864 点（3.78 / 3.35）。
QS_NO_CREASE = {("head_back_Head_p0", 1)}


RUFFLE_DIHEDRAL = 25.0     # 原网格内部边的平均二面角（度，按边长加权）高于它就是荷叶边
# 实测：袖口 32.5、领口褶边 31.4、围裙花边 29.5、胸前褶边 28.4、胸前蝴蝶结 27.0；
# 头发 10.6 ~ 19.3、裙摆 17 ~ 19、上衣主体 15.5、鲸尾 7.9。头饰褶边是平缓的大波浪（20.1），
# 靠试收缩判定。


def _mean_dihedral(v, t):
    t = np.asarray(t, np.int64)
    nrm = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-20)
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
    f = np.tile(np.arange(len(t)), 3)
    key = e[:, 0] * len(v) + e[:, 1]
    o = np.argsort(key, kind="stable")
    key, f, e = key[o], f[o], e[o]
    same = key[1:] == key[:-1]
    if not same.any():
        return 0.0
    a, b = f[:-1][same], f[1:][same]
    ee = e[:-1][same]
    L = np.linalg.norm(v[ee[:, 0]] - v[ee[:, 1]], axis=1)
    ang = np.degrees(np.arccos(np.clip((nrm[a] * nrm[b]).sum(1), -1.0, 1.0)))
    return float((L * ang).sum() / max(float(L.sum()), 1e-20))


def _two_rims(v, t):
    """有两条长度相近的大边界环（袖口这种一圈的褶边）→ 走管状网格；否则走带状。"""
    loops, _ = gc.boundary_loops(np.asarray(t, np.int64))
    per = sorted((float(np.linalg.norm(np.diff(np.vstack([v[l], v[l][:1]]), axis=0), axis=1).sum())
                  for l in loops), reverse=True)
    return len(per) >= 2 and per[1] > 0.6 * per[0]


def _is_ruffle(mesh):
    """试收缩判定：把一份拷贝收缩到原顶点数的 12%，卡在目标的 2.5 倍以上就是荷叶边。

    荷叶边（头饰褶边、围裙花边）的褶子又深又密，三角配对出来的四边网格很不规整，
    弦又长又自交，收缩到三四成就再也抽不动；光滑的衣片和发带不会这样。
    """
    import copy
    n = len(mesh.v)
    if n < RUFFLE_MIN_VERTS:
        return False
    if _mean_dihedral(mesh.orig_v, mesh.orig_t) > RUFFLE_DIHEDRAL:
        return True
    trial = copy.deepcopy(mesh)
    target = max(4, int(n * RUFFLE_TRIAL_FRAC))
    quadsimp.simplify(trial, target)
    return quadsimp.mesh_stats(trial)["vertices"] > RUFFLE_STALL * target

# 走弦收缩的类别（推荐配置）：摸底表（见结果文档「弦收缩推广到其余部件」第 1 节）
# 里 25% 档残差中位 < 1.5 mm 且不提前卡死的类别。脸部保留件与上衣不走这条路线。
QUADSIMP_DEFAULT = ("头发-主发块", "头发-摇摆束", "衣服-裙摆", "配饰-鲸尾",
                    "配饰-丝带", "衣服-下身", "配饰")

# 每个类别的控制点重要性权重（乘在收缩代价上，越小越先被抽掉）。
# 数值来自原网格在三个验收镜头里的可见像素数（tmp/m2_4e_visibility.json）：
# 胸像 166,166 px，其中上衣 37.8%、摇摆束 32.8%、主发块 9.2%、脸皮 4.8%、裙摆 3.2%、
# 丝带 3.1%、鲸尾 2.5%、后脑 3.2%、身体皮肤 1.7%。腿脚与头饰在胸像里 0 像素，
# 口内三件在中性表情下被唇盖住 —— 这些取 0.35。
VIS_WEIGHT = {
    "头发-主发块": 3.2, "头发-摇摆束": 1.0,
    "衣服-上身": 1.0, "衣服-裙摆": 0.5, "衣服-下身": 0.35,
    "配饰": 1.0, "配饰-丝带": 1.0, "配饰-鲸尾": 0.6,
    "身体皮肤": 1.0, "头部-后脑皮肤": 1.0,
    "口内-内壁": 0.35, "口内-牙": 0.35, "口内-舌": 0.35, "口内-唇": 1.0,
}


BOUNDARY_FIT_OTHER = True
BOUNDARY_FIT_KEEP = True
BOUNDARY_FIT_UNITS = ("",)   # 这些单元的开放边界做极限曲线贴回原边界

# 嘴唇外圈压到脸皮下面，盖住两个单元各自拟合后露出的细缝（单位：毫米）。
# 外圈沿曲面内、垂直于边界的方向往外扩 LIP_UNDERLAP_MM，再沿曲面法线朝里压
# LIP_UNDERLAP_DEPTH_MM；只处理离脸皮原网格边界 LIP_UNDERLAP_TOL_MM 以内的嘴唇
# 边界顶点（上下唇之间的嘴缝离得远，不动）。设 0 表示不做。
# tol 取 2.0 而不是 0.5：实测嘴唇笼外圈的控制顶点离脸皮原边界 0.14–1.91 mm
# （控制笼在极限曲线内侧，极限曲线本身才贴合），0.5 mm 只选中 40 个外圈顶点里的
# 13 个，剩下的缝盖不住；2.0 mm 选中整圈。嘴缝那一圈最近也有 7.5 mm，不受影响。
LIP_UNDERLAP_MM = float(_os.environ.get("SRU_LIP_UNDERLAP_MM", "1.0"))
LIP_UNDERLAP_DEPTH_MM = float(_os.environ.get("SRU_LIP_UNDERLAP_DEPTH_MM", "0.3"))
LIP_UNDERLAP_TOL_MM = float(_os.environ.get("SRU_LIP_UNDERLAP_TOL_MM", "2.0"))


def _category_weight(category):
    return float(VIS_WEIGHT.get(category, 1.0))


def ruffle_route_allowed(unit_name, comp_index, category):
    """这一片能否走荷叶边路线（带状/环形网格）。

    类别限制：头发、脸部小件（_FACE_QS）不做；另外 QS_KEEP_RUFFLE 里显式列出的片
    不走（立褶领那种「两层折回、褶子幅度大」的片，带状/环形网格会抹平褶子，
    只能交给弦收缩）。``_is_ruffle`` 另外还会看面片本身的褶皱程度。
    """
    if category.startswith("头发") or category in _FACE_QS:
        return False
    return (unit_name, int(comp_index)) not in QS_KEEP_RUFFLE


def build_quadsimp_cages(units, total_target, categories=QUADSIMP_CATEGORIES, min_tris=4,
                         verbose=True, split_patches=True, use_weight=True, model=None):
    """对指定类别的全部分量做三角配对 + 弦收缩，所有分量共用一份控制点预算。

    返回 {safe_name: (vertices, quads, cage_comp, rows)} 与汇总信息。笼顶点位置已经
    按「极限位置落在原曲面上」修正过，不再走 fit.py 的最近点拟合。

    `split_patches`：先沿原网格的非流形边把分量拆成流形片（sru/asset/meshpatch.py），
    切口成为普通边界，收缩不会被长接缝钉死。
    `use_weight`：把 `VIS_WEIGHT`（胸像镜头的可见度）乘在收缩代价上。
    """
    sel = [u for u in units if u.category in categories]
    meshes, owner, floor_list = [], [], []
    solos = []           # 单独收缩的片（立褶领）：(mesh, unit, comp)
    ruffles = []
    facets = []          # 低面数切面零件：不减面，直接用原网格做笼
    split_info = {"components": 0, "patches": 0, "verts_before": 0, "verts_after": 0,
                  "nonmanifold_before": 0, "nonmanifold_after": 0}
    for u in sel:
        for c in u.components:
            if c.triangles.shape[0] < min_tris:
                continue
            v0 = np.asarray(c.positions, np.float64)
            t0 = np.asarray(c.triangles, np.int64)
            # 头发是双面薄带，沿非流形边拆开会把一条发带拆成正反两层，每层只有
            # 一格宽，反而更难收缩（M2.4e 实测：拆后同样点数残差 1.78 mm vs 0.61 mm）。
            do_split = split_patches
            split_info["components"] += 1
            split_info["verts_before"] += int(v0.shape[0])
            if do_split:
                st = meshpatch.split_stats(v0, t0)
                split_info["nonmanifold_before"] += st["nonmanifold_before"]
                split_info["nonmanifold_after"] += st["nonmanifold_after"]
                patches = meshpatch.split_all(v0, t0)
            else:
                patches = [(v0, t0)]
            for pv, pt in patches:
                if pt.shape[0] < min_tris:
                    continue
                ne = len(np.unique(np.sort(np.concatenate(
                    [pt[:, [0, 1]], pt[:, [1, 2]], pt[:, [2, 0]]]), 1), axis=0))
                # 低面数切面零件（宝石）：顶点少、10° 以上的棱占三成以上 → 不减面，
                # 直接用原网格当笼（这些棱全是折痕），剩余三角形走退化面片。
                fac = (quadsimp.detect_creases(pv, pt, angle_deg=FACET_ANGLE, min_chain=1)
                       if pv.shape[0] <= FACET_MAX_VERTS else np.zeros((0, 2), np.int64))
                if pv.shape[0] <= FACET_MAX_VERTS and len(fac) / max(ne, 1) >= FACET_RATIO:
                    q, t, _ = ribbon.pair_quads(pv, pt, forbid=fac)
                    m = quadsimp.build_mesh(pv, pt, q, t, crease=fac)
                    facets.append((u.safe_name, int(c.index), m, pv, pt))
                    split_info["patches"] += 1
                    split_info["verts_after"] += int(pv.shape[0])
                    continue
                # 封闭或接近封闭的小壳（纽扣、小蝴蝶结的花瓣与结，不到 4.5 厘米）：弦收缩抽不动、
                # 带状网格会压成平片，改用贴到表面的方球网格（26 点；不到 1.5 厘米的 8 点）。
                diag_p = float(np.linalg.norm(pv.max(0) - pv.min(0)))
                if (not u.category.startswith("头发") and u.category not in _FACE_QS
                        and diag_p < BLOB_DIAG and pv.shape[0] >= BLOB_MIN_VERTS):
                    ee = np.sort(np.concatenate([pt[:, [0, 1]], pt[:, [1, 2]], pt[:, [2, 0]]]), 1)
                    n_open = int((np.unique(ee, axis=0, return_counts=True)[1] == 1).sum())
                    if n_open <= BLOB_MAX_OPEN:
                        bv, bq = blobcage.blob_cage(pv, pt, 1 if diag_p < BLOB_TINY_DIAG else 2)
                        ruffles.append((u.safe_name, int(c.index), bv, bq, pv, pt, "blob"))
                        split_info["patches"] += 1
                        split_info["verts_after"] += int(pv.shape[0])
                        continue
                # 封闭、接近凸的中等零件（袖口外面那一圈短圆鼓：137 顶点、13 厘米）：弦收缩卡在
                # 107 点后被「小零件降级」压成 24 点的平片，半径缩得和袖管一样。它是凸的实心扁圆柱，
                # 用加密的方球网格（98 点 96 面）贴到表面；两圈棱留给位移贴图。
                if (not u.category.startswith("头发") and u.category not in _FACE_QS
                        and BLOB_DIAG <= diag_p < DRUM_DIAG and pv.shape[0] <= DRUM_MAX_VERTS
                        and pv.shape[0] >= BLOB_MIN_VERTS):
                    ee = np.sort(np.concatenate([pt[:, [0, 1]], pt[:, [1, 2]], pt[:, [2, 0]]]), 1)
                    if int((np.unique(ee, axis=0, return_counts=True)[1] == 1).sum()) == 0:
                        from scipy.spatial import ConvexHull
                        tv = pv[pt]
                        vol = abs(float(np.einsum("ij,ij->i", tv[:, 0], np.cross(tv[:, 1], tv[:, 2])).sum())) / 6.0
                        if vol >= DRUM_CONVEXITY * float(ConvexHull(pv).volume):
                            bv, bq = blobcage.blob_cage(pv, pt, 4)
                            ruffles.append((u.safe_name, int(c.index), bv, bq, pv, pt, "blob"))
                            split_info["patches"] += 1
                            split_info["verts_after"] += int(pv.shape[0])
                            print(f"    drum blob: {u.safe_name} comp {c.index} verts {pv.shape[0]} "
                                  f"diag {diag_p * 1000:.0f} mm")
                            continue
                # 其余片：原模型顶点法线判定的硬边（美术标的硬边）作为折痕；
                # 没有法线硬边时退回「二面角 50° + 占比 ≥30% + ≤150 顶点」的小件规则。
                cr = np.zeros((0, 2), np.int64)
                no_crease = (u.safe_name, int(c.index)) in QS_NO_CREASE
                if model is not None and not no_crease and not u.category.startswith("头发"):
                    he = hard_edges_for_mesh(model, c.source_mesh, c.prim_index, pv, pt)
                    if he is not None and len(he):
                        cr = he
                if len(cr) == 0 and not no_crease and u.category not in _NO_CREASE_CATEGORIES:
                    d = quadsimp.detect_creases(pv, pt, angle_deg=CREASE_ANGLE)
                    if len(d) / max(ne, 1) >= CREASE_MIN_RATIO and pv.shape[0] <= CREASE_MAX_VERTS:
                        cr = d
                q, t, _ = ribbon.pair_quads(pv, pt, forbid=cr if len(cr) else None)
                w = np.full(pv.shape[0], _category_weight(u.category)) if use_weight else None
                mesh = quadsimp.build_mesh(pv, pt, q, t, weight=w,
                                           crease=cr if len(cr) else None)
                # 荷叶边（头饰、围裙花边）：褶子之间互相连通，亏格几十，弦收缩抽不动
                # （实测头饰 1822 点卡在 740、围裙花边 2214 点卡在 664）。这种片改走带状
                # 扫掠网格，只保外形包络，褶子留给位移贴图。
                if ruffle_route_allowed(u.safe_name, c.index, u.category) and _is_ruffle(mesh):
                    tgt = int(np.clip(pv.shape[0] // RUFFLE_DIV, 60, RUFFLE_MAX))
                    # 环形褶带是三行（两层根部 + 外缘），按原顶点数的 1/RIM_DIV 给点
                    g = (gc.rim_grid(pv, pt, int(np.clip(pv.shape[0] // RIM_DIV, 60, RUFFLE_MAX)))
                         if _two_rims(pv, pt) else None) or gc.sheet_grid(pv, pt, tgt)
                    if g is not None and g.quads.shape[0] > 0:
                        gv = np.asarray(g.vertices, np.float64)
                        gq = np.asarray(g.quads, np.int64)
                        if g.note == "rim":
                            # 边界样条会把褶子的峰谷削平，按原边界折线补回去
                            gv = gc.fit_open_boundary(gv, gq, pv, pt)
                        ruffles.append((u.safe_name, int(c.index), gv, gq, pv, pt,
                                        "rim(ruffle)" if g.note == "rim" else "sheet(ruffle)",
                                        getattr(g, "crease", None)))
                        split_info["patches"] += 1
                        split_info["verts_after"] += int(pv.shape[0])
                        continue
                if (u.safe_name, int(c.index)) in QS_KEEP_RUFFLE:
                    solos.append((mesh, u.safe_name, int(c.index)))
                else:
                    meshes.append(mesh)
                    owner.append((u.safe_name, int(c.index)))
                split_info["patches"] += 1
                split_info["verts_after"] += int(pv.shape[0])
                if (u.safe_name, int(c.index)) not in QS_KEEP_RUFFLE:
                    floor_list.append(4)
    before = sum(len(m.v) for m in meshes) + sum(len(s[0].v) for s in solos)
    hist = []
    tau = quadsimp.simplify_group(meshes, int(total_target), history=hist,
                                 floors=floor_list, max_tau=QS_MAX_TAU)
    # 立褶领这类片单独收缩：拖进组预算会把别处的点挤掉（实测上衣主体 1402 -> 1346），
    # 而它自己在 832 点卡住、再抽不动，所以给一份独立预算（target 0 = 抽到抽不动为止）。
    solo_pts = 0
    for m, name, ci in solos:
        tgt_solo = int(QS_SOLO_TARGET.get((name, ci), 0))
        tau_solo = quadsimp.simplify_group([m], tgt_solo, max_tau=QS_MAX_TAU)
        solo_pts += int(len(m.v))
        if verbose:
            print(f"  quadsimp solo: {name} comp {ci} -> {len(m.v)} points "
                  f"(target {tgt_solo}，tau {tau_solo:.2e}，不占组预算)")
        meshes.append(m)
        owner.append((name, ci))
    out, rows = {}, []
    dropped_tris = 0
    for m, (name, ci) in zip(meshes, owner):
        quadsimp._compact(m)
        dropped_tris += 0
        if len(m.quads) == 0:
            continue
        # 小零件（纽扣、搭扣、袖口箍带，外接尺寸不到 6 厘米）是封闭的小壳，弦都是闭合的，
        # 收缩抽不动，会各自占上百个点。超过 SMALL_PART_MAX 点的改用一张小网格。
        diag = float(np.linalg.norm(m.orig_v.max(0) - m.orig_v.min(0)))
        if u.category in _FACE_QS:
            diag = 1.0        # 脸部小件不做小零件降级：它们本来就只有几十点
        has_crease = bool(m.crease is not None and len(m.crease))
        small = 0 if has_crease else (
                SMALL_PART_TARGET if diag < SMALL_PART_DIAG and len(m.v) > SMALL_PART_MAX else
                2 * SMALL_PART_TARGET if diag < 2.5 * SMALL_PART_DIAG and len(m.v) > 3 * SMALL_PART_MAX
                else 0)
        if small:
            g = (gc.tube_grid(m.orig_v, m.orig_t, small) if _two_rims(m.orig_v, m.orig_t) else None)                 or gc.sheet_grid(m.orig_v, m.orig_t, small)
            if g is not None and g.quads.shape[0] > 0:
                ruffles.append((name, ci, np.asarray(g.vertices, np.float64),
                                np.asarray(g.quads, np.int64), m.orig_v, m.orig_t, "sheet(small)"))
                continue
        quadsimp.fit_limit_to_surface(m)
        r = quadsimp.residual_to_original(m)
        # 剩余三角形不再丢掉，写成退化四边面 [a,b,c,c]（三角形切面）。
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
        if name.startswith(BOUNDARY_FIT_UNITS):
            v = gc.fit_open_boundary(v, q, m.orig_v, m.orig_t)
        # 弦收缩的四边面只保证环绕顺序（ribbon.pair_quads 的 [p,u,q,w]），绕向可能反过来。
        # 用原网格的最近点法线统一：与参考法线反向的片翻成 [a,d,c,b]。
        q = gc.orient_quads_each(v, q, m.orig_v, m.orig_t)
        ce = np.zeros((0, 2), np.int64)
        if m.crease is not None and len(m.crease):
            ce2 = remap[np.asarray(m.crease, np.int64)]
            ce = ce2[(ce2 >= 0).all(1)]
        rows.append({"unit": name, "comp": ci, "target": int(len(v)), "actual": int(len(v)),
                     "quads": int(len(q)), "route": "quadsimp",
                     "residual_median_mm": r["median_mm"], "residual_p95_mm": r["p95_mm"],
                     "residual_max_mm": r["max_mm"], "tris_dropped": 0,
                     "tris_as_quads": int(len(tri)),
                     "crease_edges": int(len(ce))})
        ent = out.setdefault(name, [[], [], [], [], 0, []])
        ent[0].append(v)
        ent[1].append(q + ent[4])
        ent[2].append(np.full(len(v), ci, np.int32))
        ent[3].append(rows[-1])
        if len(ce):
            ent[5].append(ce + ent[4])
        ent[4] += len(v)
    for name, ci, m, pv, pt in facets:
        quadsimp._compact(m)
        tri = np.asarray(m.tris, np.int64).reshape(-1, 3)
        degq = (np.stack([tri[:, 0], tri[:, 1], tri[:, 2], tri[:, 2]], 1)
                if len(tri) else np.zeros((0, 4), np.int64))
        qq = np.concatenate([np.asarray(m.quads, np.int64), degq], axis=0)
        used = np.zeros(len(m.v), bool); used[qq.ravel()] = True
        remap = -np.ones(len(m.v), np.int64); remap[used] = np.arange(int(used.sum()))
        v = m.v[used]; q = remap[qq]
        q = gc.orient_quads_each(v, q, m.orig_v, m.orig_t)
        ce = (remap[np.asarray(m.crease, np.int64)] if m.crease is not None and len(m.crease)
              else np.zeros((0, 2), np.int64))
        ce = ce[(ce >= 0).all(1)]
        r = quadsimp.residual_to_original(m)
        rows.append({"unit": name, "comp": ci, "target": int(len(v)), "actual": int(len(v)),
                     "quads": int(len(q)), "route": "faceted",
                     "residual_median_mm": r["median_mm"], "residual_p95_mm": r["p95_mm"],
                     "residual_max_mm": r["max_mm"], "tris_dropped": 0, "tris_as_quads": int(len(tri)),
                     "crease_edges": int(len(ce))})
        ent = out.setdefault(name, [[], [], [], [], 0, []])
        ent[0].append(v); ent[1].append(q + ent[4])
        ent[2].append(np.full(len(v), ci, np.int32)); ent[3].append(rows[-1])
        if len(ce):
            ent[5].append(ce + ent[4])
        ent[4] += len(v)
    for name, ci, v, q, pv, pt, rlabel, *extra in ruffles:
        q = gc.orient_quads_each(v, q, pv, pt)
        rce = extra[0] if extra and extra[0] is not None else None
        d = np.sqrt(((quadsimp.limit_positions(v, q)[:, None, :] - pv[None, :, :]) ** 2).sum(2)).min(1) * 1000.0
        rows.append({"unit": name, "comp": ci, "target": int(len(v)), "actual": int(len(v)),
                     "quads": int(len(q)), "route": rlabel,
                     "residual_median_mm": float(np.median(d)), "residual_p95_mm": float(np.percentile(d, 95)),
                     "residual_max_mm": float(d.max()), "tris_dropped": 0})
        ent = out.setdefault(name, [[], [], [], [], 0, []])
        ent[0].append(v)
        ent[1].append(q + ent[4])
        ent[2].append(np.full(len(v), ci, np.int32))
        ent[3].append(rows[-1])
        if rce is not None and len(rce):
            ent[5].append(np.asarray(rce, np.int64) + ent[4])
        ent[4] += len(v)
    built = {k: (np.concatenate(e[0]), np.concatenate(e[1]).astype(np.int32),
                 np.concatenate(e[2]), e[3],
                 (np.concatenate(e[5], axis=0) if e[5] else np.zeros((0, 2), np.int64)))
             for k, e in out.items()}
    info = {"categories": list(categories), "original_vertices": int(before),
            "control_points": int(sum(len(b[0]) for b in built.values())),
            "solo_points": int(solo_pts),
            "tau": float(tau), "tris_dropped": int(dropped_tris),
            "split_patches": bool(split_patches), "use_weight": bool(use_weight),
            "split": split_info,
            "history": [(float(a), int(b)) for a, b, _ in hist]}
    info["crease_edges"] = int(sum(len(b[4]) for b in built.values()))
    if verbose:
        print(f"quadsimp: {len(meshes)} patches {before} -> {info['control_points']} points, "
              f"tris dropped {dropped_tris}, tau {tau:.2e}, split {split_info['patches']} patches")
    return built, info


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #




def _stamp_orientation_and_double_sided(out_dir: Path, units, model, manifest):
    """后处理：把每个单元的四边面逐面按原网格法线对齐，并把 double_sided 写进 npz 与 manifest。

    依据：单元所属 VRM 图元的材质的 `doubleSided`。一个单元由多个图元拼成时任一为双面就标双面。
    朝向一致率（法线同向的四边面占比）修正前后都记进 manifest，供文档用。
    """
    ds_by_mesh = {}
    for mesh in model.meshes:
        for pi, prim in enumerate(mesh.primitives):
            mat = prim.material
            flag = False
            if mat is not None and 0 <= int(mat) < len(model.materials):
                flag = bool(getattr(model.materials[int(mat)], "double_sided", False))
            ds_by_mesh[(mesh.name, int(pi))] = flag
    flags = {}
    for u in units:
        vals = [ds_by_mesh.get((c.source_mesh, int(c.prim_index)), False) for c in u.components]
        flags[u.safe_name] = bool(any(vals))
    rows = {r["safe_name"]: r for r in manifest["units"]}
    for name, flag in flags.items():
        f = out_dir / f"{name}.npz"
        op = out_dir / "orig" / f"{name}.npz"
        if not f.exists():
            continue
        d = np.load(f)
        data = {k: d[k] for k in d.files}
        if op.exists():
            o = np.load(op)
            ov = np.asarray(o["vertices"], np.float64)
            ot = np.asarray(o["triangles"], np.int64)
            v = np.asarray(d["vertices"], np.float64)
            q = np.asarray(d["quads"], np.int64)
            if len(q) and len(ot):
                p = v[q]
                fn = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
                ln = np.linalg.norm(fn, axis=1)
                ln[ln < 1e-30] = 1.0
                fn = fn / ln[:, None]
                _, rn = gc.closest_points_and_normals(p.mean(axis=1), ov, ot, k=8)
                dot = np.einsum("ij,ij->i", fn, np.asarray(rn, np.float64))
                before = float((dot > 0).mean())
                q2 = gc.orient_quads_each(v, q, ov, ot)
                p2 = v[q2]
                fn2 = np.cross(p2[:, 2] - p2[:, 0], p2[:, 3] - p2[:, 1])
                ln2 = np.linalg.norm(fn2, axis=1)
                ln2[ln2 < 1e-30] = 1.0
                fn2 = fn2 / ln2[:, None]
                after = float((np.einsum("ij,ij->i", fn2, np.asarray(rn, np.float64)) > 0).mean())
                data["quads"] = q2.astype(np.int32)
                if name in rows:
                    rows[name]["orientation_before"] = round(before, 4)
                    rows[name]["orientation_after"] = round(after, 4)
        np.savez(f, **data, double_sided=np.int8(flag))
    return flags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=5000)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--out-root", type=Path, default=REPO / "tmp" / "cage_grid")
    ap.add_argument("--topo-only", action="store_true")
    ap.add_argument("--hair-quadsimp", type=int, default=0,
                    help="头发改用保结构减面（弦收缩），数值是头发的控制点总数；0 表示不用")
    ap.add_argument("--quadsimp-cats", type=str, default="",
                    help="走弦收缩的类别（逗号分隔）；留空用 QUADSIMP_DEFAULT")
    ap.add_argument("--quadsimp-points", type=int, default=0,
                    help="走弦收缩的类别共用多少控制点；0 表示按档位/旧选项")
    ap.add_argument("--no-split-patches", action="store_true",
                    help="不做非流形边预拆分（对照用）")
    ap.add_argument("--no-weight", action="store_true",
                    help="不用胸像可见度权重（对照用）")
    a = ap.parse_args()
    budget = int(a.budget)
    out_dir = a.out_root / str(budget)
    out_dir.mkdir(parents=True, exist_ok=True)

    qs_total, qs_cats = 0, QUADSIMP_CATEGORIES
    if a.hair_quadsimp > 0:
        qs_total, qs_cats = int(a.hair_quadsimp), QUADSIMP_CATEGORIES
    elif a.quadsimp_points > 0:
        qs_total = int(a.quadsimp_points)
        qs_cats = (tuple(x.strip() for x in a.quadsimp_cats.split(",") if x.strip())
                   if a.quadsimp_cats else QUADSIMP_DEFAULT)
    elif "qs_total" in TIER.get(budget, {}):
        qs_total, qs_cats = int(TIER[budget]["qs_total"]), QUADSIMP_DEFAULT
    # 头发与其余部件各有一份预算（各自内部按代价自动分配）。头发的「点数—偏差」曲线是
    # 实测过的，单独给预算才不会被裙子这类大片光滑曲面按边际代价挤掉。
    qs_groups = [(qs_cats, qs_total)] if qs_total > 0 else []
    if a.hair_quadsimp <= 0 and a.quadsimp_points <= 0 and "qs_groups" in TIER.get(budget, {}):
        qs_groups = [(tuple(c), int(n)) for c, n in TIER[budget]["qs_groups"]]
        qs_total = sum(n for _, n in qs_groups)

    model = load_model(a.model)
    uset = build_unit_set(model)
    units = list(uset.units)

    # 嘴唇外圈压在脸皮下面用到的参考边界点：脸皮原网格的嘴部开口等边界顶点。
    lip_underlap = (float(LIP_UNDERLAP_MM) != 0.0 or float(LIP_UNDERLAP_DEPTH_MM) != 0.0)
    lip_other_pts = np.zeros((0, 3))
    if lip_underlap:
        fu = next((x for x in units if x.safe_name == "face_skin_Head_p0"), None)
        if fu is not None:
            lip_other_pts = unit_boundary_points(fu)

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
    qs_built, qs_info = ({}, None)
    for cats, n in qs_groups:
        built_g, info_g = build_quadsimp_cages(
            units, n, cats, split_patches=not a.no_split_patches,
            use_weight=not a.no_weight, model=model)
        qs_built.update(built_g)
        if qs_info is None:
            qs_info = {"groups": []}
        qs_info["groups"].append(info_g)
    rows_all = []
    clean_rows = []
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
                  and u.safe_name not in qs_built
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
            # 拓扑清理：拆非流形捏点、删退化四边面
            v, q, cstats = gc.clean_cage_topology(v, q)
            if BOUNDARY_FIT_KEEP:
                # 保留旧笼的单元（脸皮）同样有开放边界内缩：嘴部开口处脸皮缩回去，露出口腔内壁
                v = gc.fit_open_boundary(v, q, ovs, np.concatenate(
                    [np.asarray(c.triangles) + sum(x.positions.shape[0] for x in u.components[:k])
                     for k, c in enumerate(u.components)]))
            _, j = cKDTree(ovs).query(v, k=1)
            cid = comp[j]
            rows_all.append({"unit": u.safe_name, "comp": -1, "target": int(v.shape[0]),
                             "actual": int(v.shape[0]), "quads": int(q.shape[0]),
                             "route": "keep+pin",
                             "boundary_pinned": (matches or {}).get("snapped", 0),
                             "boundary_move_mean_mm": (matches or {}).get("mean_mm", 0.0),
                             "boundary_move_max_mm": (matches or {}).get("max_mm", 0.0),
                             "topology_clean": cstats})
            clean_rows.append({"unit": u.safe_name, **cstats})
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

        crease_edges = np.zeros((0, 2), np.int64)
        if u.safe_name in qs_built:
            v, q, cid0, rows, crease_edges = qs_built[u.safe_name]
            ov = np.concatenate([np.asarray(c.positions, np.float64) for c in u.components])
            ot = np.concatenate([np.asarray(c.triangles, np.int64) + sum(
                x.positions.shape[0] for x in u.components[:k])
                for k, c in enumerate(u.components)])
            oc = np.concatenate([np.full(c.positions.shape[0], c.index, np.int32)
                                 for c in u.components])
            no_fit = True
            v_before = v.copy()
            v, q, cstats = gc.clean_cage_topology(v, q)
            # 清理会追加拆出来的顶点，也会去掉没人用的顶点（序号整体前移），所以分量和
            # 折痕都按位置对回清理前的顶点，不能按序号对。
            from scipy.spatial import cKDTree
            tree_b = cKDTree(v_before)
            _, j = tree_b.query(v, k=1)
            cid = cid0[j]
            if len(crease_edges):
                # 同一位置可能有多个顶点（清理拆出来的）：一条折痕边的两端各取所有同位置的新顶点
                tree_a = cKDTree(v)
                qe = np.sort(np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]],
                                             q[:, [3, 0]]]), axis=1)
                eset = set(map(tuple, qe.tolist()))
                new_ce = set()
                for a, b in np.asarray(crease_edges, np.int64):
                    for x in tree_a.query_ball_point(v_before[a], 1e-9):
                        for y in tree_a.query_ball_point(v_before[b], 1e-9):
                            key = (x, y) if x < y else (y, x)
                            if key in eset:
                                new_ce.add(key)
                crease_edges = (np.array(sorted(new_ce), np.int64).reshape(-1, 2)
                                if new_ce else np.zeros((0, 2), np.int64))
            if lip_underlap and u.category == "口内-唇" and lip_other_pts.shape[0]:
                # 嘴唇走 quadsimp 路线（上面 build_quadsimp_cages 里已做 fit_open_boundary）。
                # 清理拓扑后，把外圈边界往外扩、朝里压，压到脸皮嘴部开口下面盖住细缝。
                v, n_underlap = gc.underlap_boundary(
                    v, q, lip_other_pts,
                    LIP_UNDERLAP_MM * 1e-3, LIP_UNDERLAP_DEPTH_MM * 1e-3,
                    LIP_UNDERLAP_TOL_MM * 1e-3)
                for r in rows:
                    r["underlap_moved"] = int(n_underlap)
                    r["underlap_width_mm"] = float(LIP_UNDERLAP_MM)
                    r["underlap_depth_mm"] = float(LIP_UNDERLAP_DEPTH_MM)
                print(f"  lip underlap: moved {n_underlap} boundary vertices "
                      f"(+{LIP_UNDERLAP_MM:g} mm out, -{LIP_UNDERLAP_DEPTH_MM:g} mm in)")
        else:
            built = build_unit_cage(u, tgt, route_hint)
            if built is None:
                continue
            v, q, cid, ov, ot, oc, rows, no_fit = built
            # 拓扑清理：拆非流形捏点、删退化四边面（在建笼之后、拟合之前）
            v, q, cstats = gc.clean_cage_topology(v, q)
            # 模板、规则网格这些路线同样有开放边界内缩的问题（睫毛、高光、眉毛）
            if BOUNDARY_FIT_OTHER:
                v = gc.fit_open_boundary(v, q, ov, ot)
            from scipy.spatial import cKDTree
            _, j = cKDTree(ov).query(v, k=1)
            cid = oc[j]
        clean_rows.append({"unit": u.safe_name, **cstats})
        # 重建的单元不做边界吸附：网格顶点本来就在原表面上（钉住反而把
        # 共享边拉歪）。只有保留旧笼的脸部小件需要消除锯齿。
        pin_flag = int(u.group in ("face", "eyes", "brow_lash", "mouth") and
                       any(r["route"] in ("keep+pin", "template", "quad") for r in rows))
        np.savez(out_dir / f"{u.safe_name}.npz", vertices=v.astype(np.float64),
                 quads=q.astype(np.int32), cage_comp=cid.astype(np.int32),
                 orig_comp=oc.astype(np.int32), pin_boundary=np.int8(pin_flag),
                 no_fit=np.int8(1 if no_fit else 0),
                 source_units=np.array([u.safe_name]),
                 crease_edges=crease_edges.astype(np.int32))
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

    for u in units:
        if u.safe_name in targets:
            continue
        if u.category in qs_cats and u.safe_name not in qs_built:
            print(f"  !! {u.safe_name} 在 {u.category}，但没有可收缩的面（全部碎片）")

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
        "topology_clean": clean_rows,
        "quadsimp": qs_info,
        "topology_clean_totals": {
            k: int(sum(int(r.get(k, 0)) for r in clean_rows))
            for k in ("pinch_vertices_split", "verts_added", "pinch_sectors",
                      "degenerate_quads_removed", "duplicate_quads_removed")},
    }
    _stamp_orientation_and_double_sided(out_dir, units, model, manifest)
    (out_dir / "_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False),
                                           encoding="utf-8")
    (out_dir / "_manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False),
                                            encoding="utf-8")
    print(f"\n=== budget {budget}: units={len(manifest['units'])} "
          f"control_points={total_pts} quads={total_q} routes={summary['route_counts']} ===")
    print("topology", summary["topology_counts"])


if __name__ == "__main__":
    main()
