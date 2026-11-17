#!/usr/bin/env python
"""M2.52 B：按「连通分量」选档的实验台（existing / 减面到比例 r）。

一个单元（`Unit`，一个 VRM primitive）里有若干连通分量（`Component`）。现有笼
（`tmp/cage_grid/5000`）是逐分量、逐流形片建的：每个分量可能被拆成多段，各段按
几何性质走不同路线（quadsimp / rim / sheet / faceted / blob）。本工具把现有笼按
**分量**切开，允许每个分量各自选择：

  - `existing`：原样取出该分量在现有笼里的全部段（顶点 / 四边面 / cage_comp / 折痕边）；
  - `r`（0.8 / 0.6 / 0.5 / 0.4 / 0.3）：用与 M2.42/M2.48 完全相同的建笼代码
    （`m2_42_rd.build_quadsimp_cage`）把这个分量减面到「r × 该分量现有点数」。

不同连通分量之间本来就没有公共边，所以拼回一个单元只是合并数组并重排下标。
**全部分量选 existing 时，拼出来的单元与 `tmp/cage_grid/5000` 里的原单元逐位相同**
（`assemble_unit` 保留原笼的段顺序与顶点顺序；tests/test_m2_52_comp.py 里逐位核对）。

子命令：

    # 1) 只建笼，出「每个分量 × 每个比例」的点数 / 片数 / 残差表（快，不烘焙）
    python scripts/m2_52_comp.py cages --units 衣服-上身 衣服-裙摆 ... \
        --ratios 0.8 0.6 0.5 0.4 0.3 --out tmp/m252_comp/cages.json

    # 2) 单个（分量, 比例）的画面指标（一个作业一个进程，便于并行）
    python scripts/m2_52_comp.py metric --unit upper_body_Body_p0 --comp 0 \
        --ratio 0.5 --out tmp/m252_comp/metrics/upper_body_Body_p0_0_0.5.json

    # 3) 每个分量在整套 24 个环绕视角里占多少像素（加权用）
    python scripts/m2_52_comp.py weights --asset tmp/m247_shared.sru \
        --out tmp/m252_comp/weights.json
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from sru import golden, quantize  # noqa: E402
from sru.asset.cage import load_units  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.parts import build_unit_set, load_model  # noqa: E402

import m2_5_eval as E  # noqa: E402
import m2_42_rd as RD  # noqa: E402
import m2_48_eval as E48  # noqa: E402

BUDGET = 5000
CAGE_DIR = REPO / "tmp" / "cage_grid" / str(BUDGET)
SUMMARY = CAGE_DIR / "_summary.json"
DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"


# --------------------------------------------------------------------------- #
# 分量键
# --------------------------------------------------------------------------- #

def parse_key(key: str):
    """`"upper_body_Body_p0#0"` -> ("upper_body_Body_p0", 0)；没有 `#` 返回 (key, None)。"""
    s = str(key).strip()
    if "#" not in s:
        return s, None
    unit, _, comp = s.rpartition("#")
    if not unit:
        raise ValueError(f"分量键缺少单元名：{key!r}")
    try:
        return unit, int(comp)
    except ValueError as exc:
        raise ValueError(f"分量键的编号不是整数：{key!r}") from exc


def make_key(unit: str, comp: int) -> str:
    return f"{unit}#{int(comp)}"


# --------------------------------------------------------------------------- #
# 现有笼按分量切开 / 拼回
# --------------------------------------------------------------------------- #

def unit_layout(npz_path: Path):
    """把现有笼按分量的**四边形段**切开。

    现有笼的四边形是按建笼时的每一段顺序拼起来的，段内 cage_comp 恒定；但顶点
    数组末尾会有几枚「单元边界钉住点」之类的顶点（它们的 cage_comp 与它们参与的
    四边形一致，只是不在同一段顶点区间里），所以按顶点连续段切会误判。这里按
    四边形段切，顶点按「是否被该分量的四边形用到」归属。

    返回 (fields, quads, comp_of_quad, runs)；run = {"comp", "quads": 下标数组}，
    按四边形原顺序。
    """
    d = np.load(npz_path)
    fields = {k: np.asarray(d[k]) for k in d.files}
    v = np.asarray(fields["vertices"], np.float64)
    q = np.asarray(fields["quads"], np.int64).reshape(-1, 4)
    cc = (np.asarray(fields["cage_comp"], np.int64) if "cage_comp" in fields
          else np.zeros(len(v), np.int64))
    cq = cc[q[:, 0]] if len(q) else np.zeros(0, np.int64)
    if len(q) and not np.all(cc[q] == cq[:, None]):
        raise SystemExit(f"{npz_path.name}: 有四边形的四角 cage_comp 不一致")
    cuts = np.nonzero(np.diff(cq) != 0)[0] + 1 if len(q) else np.zeros(0, np.int64)
    bounds = np.concatenate([[0], cuts, [len(q)]])
    runs = [{"comp": int(cq[bounds[k]]), "quads": np.arange(bounds[k], bounds[k + 1])}
            for k in range(len(bounds) - 1)]
    return fields, q, cq, runs


def vertex_comps(npz_path: Path):
    """逐顶点的分量编号：被四边形用到的按四边形，其余按 cage_comp。"""
    fields, q, cq, _runs = unit_layout(npz_path)
    v = np.asarray(fields["vertices"], np.float64)
    cc = (np.asarray(fields["cage_comp"], np.int64) if "cage_comp" in fields
          else np.zeros(len(v), np.int64))
    vc = cc.copy()
    if len(q):
        for k in range(4):
            vc[q[:, k]] = cq
    return fields, q, vc


def assemble_unit(npz_path: Path, built: dict | None = None, repack: bool = False):
    """按分量拼回一个单元。

    `built` = {comp: (vertices, quads, cage_comp, crease_edges)}：该分量用新笼替换
    它在现有笼里的全部段（新笼放在该分量**第一段**的位置）。顶点按原顺序保留
    （`np.nonzero`），所以全部分量都选 existing 时（或 `repack=True` 走通用路径）
    拼出来的 vertices / quads / cage_comp / crease_edges 与原 npz 逐位相同。
    """
    fields, q_all, cq, runs = unit_layout(npz_path)
    v_all = np.asarray(fields["vertices"], np.float64)
    cc_all = (np.asarray(fields["cage_comp"], np.int64) if "cage_comp" in fields
              else np.zeros(len(v_all), np.int64))
    ce_all = (np.asarray(fields["crease_edges"], np.int64).reshape(-1, 2)
              if "crease_edges" in fields else np.zeros((0, 2), np.int64))
    built = dict(built or {})
    if not built and not repack:
        return (v_all.copy(), q_all.copy().astype(np.int32), cc_all.copy(),
                ce_all.copy().astype(np.int32),
                {"segments": len(runs), "replaced": [], "vertices": int(len(v_all)),
                 "quads": int(len(q_all)), "crease_edges": int(len(ce_all)),
                 "bitwise": True})
    # 分量 -> 是否保留
    comps_all = [r["comp"] for r in runs] + [int(x) for x in np.unique(cc_all)]
    keep_comps = set(int(c) for c in comps_all) - set(int(c) for c in built)
    # 顶点保留掩码：从四边形反推，未用到的按 cage_comp
    vc = cc_all.copy()
    if len(q_all):
        for k in range(4):
            vc[q_all[:, k]] = cq
    keep_v = np.isin(vc, sorted(keep_comps))
    order = np.nonzero(keep_v)[0]
    remap = -np.ones(len(v_all), np.int64)
    remap[order] = np.arange(len(order))
    keep_q = np.nonzero(np.isin(cq, sorted(keep_comps)))[0]
    # 折痕边：两端都在保留顶点里的才留（与顶点数组同顺序）
    keep_ce = np.nonzero(np.all(keep_v[ce_all], axis=1))[0] if len(ce_all) else np.zeros(0, np.int64)
    placed = set(int(c) for c in built)
    missing = placed - set(int(r["comp"]) for r in runs)
    if missing:
        raise SystemExit(f"{npz_path.name}: 分量 {sorted(missing)} 在现有笼里没有段")
    first_run = {}
    for i, r in enumerate(runs):
        first_run.setdefault(int(r["comp"]), i)
    new_blocks = []
    for c, i in sorted(first_run.items(), key=lambda kv: kv[1]):
        if c not in built:
            continue
        bv, bq, bc, be = built[c]
        new_blocks.append((i, np.asarray(bv, np.float64),
                           np.asarray(bq, np.int64).reshape(-1, 4),
                           np.asarray(bc, np.int64),
                           np.asarray(be, np.int64).reshape(-1, 2)))
    # 保留块在前（顶点按原顺序），新块按「该分量第一段」的位置排在其后。
    # 全 existing 时新块为空，结果就是原数组（顶点顺序 = np.nonzero，四边形顺序 = 原顺序）。
    parts_v, parts_q, parts_c, parts_e = [v_all[order]], [remap[q_all[keep_q]]], \
        [cc_all[order]], ([remap[ce_all[keep_ce]]] if len(keep_ce) else [])
    off = len(order)
    for _i, bv, bq, bc, be in new_blocks:
        parts_v.append(bv)
        parts_q.append(bq + off)
        parts_c.append(bc)
        if len(be):
            parts_e.append(be + off)
        off += len(bv)
    v = np.concatenate(parts_v, axis=0)
    q = np.concatenate(parts_q, axis=0).astype(np.int32)
    c = np.concatenate(parts_c)
    ce = (np.concatenate(parts_e, axis=0).astype(np.int32) if parts_e
          else np.zeros((0, 2), np.int32))
    info = {"segments": len(runs), "replaced": sorted(int(x) for x in built),
            "vertices": int(len(v)), "quads": int(len(q)),
            "crease_edges": int(len(ce)), "bitwise": False}
    return v, q, c, ce, info


def comp_current(npz_path: Path):
    """每个分量现有点数 / 面片数 / 折痕数 / 段数（从现有笼读）。"""
    fields, q, cq, runs = unit_layout(npz_path)
    _f, _q, vc = vertex_comps(npz_path)
    ce = (np.asarray(fields["crease_edges"], np.int64).reshape(-1, 2)
          if "crease_edges" in fields else np.zeros((0, 2), np.int64))
    out = {}
    for r in runs:
        comp = r["comp"]
        rec = out.setdefault(comp, {"points": 0, "quads": 0, "segments": 0, "creases": 0})
        rec["segments"] += 1
        rec["quads"] += int(len(r["quads"]))
    for comp, rec in out.items():
        rec["points"] = int((vc == comp).sum())
    if len(ce):
        cce = vc[ce[:, 0]]
        for comp, n in zip(*np.unique(cce, return_counts=True)):
            out.setdefault(int(comp), {"points": 0, "quads": 0, "segments": 0,
                                       "creases": 0})["creases"] = int(n)
    return out


def comp_routes():
    """(单元, 分量) -> 现有路线列表（从 _summary.json 的逐段行读）。"""
    sm = json.loads(SUMMARY.read_text(encoding="utf-8"))
    out = {}
    for r in sm["components"]:
        out.setdefault((r["unit"], int(r["comp"])), []).append(r.get("route", "?"))
    return {k: sorted(set(v)) for k, v in out.items()}


# --------------------------------------------------------------------------- #
# 按分量建笼（复用 M2.42 的建笼代码）
# --------------------------------------------------------------------------- #

class UnitView:
    """只含一个分量的「单元视图」，让 m2_42_rd.build_quadsimp_cage / 烘焙只看这一片。

    `safe_name` 保持原单元名（`_current_component_points` 要用它读现有笼的 cage_comp
    计数，作为比例的分母；分量号也保持原编号）。
    """

    def __init__(self, unit, comp):
        self.safe_name = unit.safe_name
        self.category = unit.category
        self.group = unit.group
        self.mesh_name = unit.mesh_name
        self.node_name = unit.node_name
        self.prim_index = unit.prim_index
        self.components = [comp]
        self.positions = np.asarray(comp.positions, np.float64)
        self.triangles = np.asarray(comp.triangles, np.int64)
        self.stats = comp.stats
        self.double_sided = True
        self.comp_index = int(comp.index)


def build_component_cage(unit, comp, ratio, model, cur_points=None):
    """把单个分量减面到 ratio × 现有点数（与 M2.48 重建整份笼时是同一段代码）。"""
    view = UnitView(unit, comp)
    target = max(4, int(round(float(ratio) * (cur_points or 0))))
    built = RD.build_quadsimp_cage([view], target, model=model, ratio=float(ratio),
                                   verbose=False)
    if built is None:
        return None
    v, q, cc, rows, ce, uid, floor = built
    return {"vertices": np.asarray(v, np.float64), "quads": np.asarray(q, np.int64),
            "cage_comp": np.asarray(cc, np.int64), "crease_edges": np.asarray(ce, np.int64),
            "rows": rows, "floor": bool(floor), "target": int(target)}


def layer_clearance(unit):
    """每个分量「离别的分量有多近」：顶点到其它分量原三角形最近距离的中位 / 95 分位（mm）。

    这是**几何**判据（不看零件名、不看分量号）：距离小的分量是薄壳的一层，减面后
    容易跨层取色；距离大的分量是孤立的，减面更安全。用于 B3 的排序先验。
    """
    from scipy.spatial import cKDTree
    out = {}
    comps = unit.components
    if len(comps) < 2:
        return {int(c.index): {"p50_mm": float("inf"), "p95_mm": float("inf")}
                for c in comps}
    for c in comps:
        pos = np.asarray(c.positions, np.float64)
        others = []
        for o in comps:
            if o.index == c.index:
                continue
            ov = np.asarray(o.positions, np.float64)
            ot = np.asarray(o.triangles, np.int64)
            if ot.size == 0:
                continue
            others.append(ov[ot])
    # 所有「别的分量」的三角形拼在一起（每个单元分量数不多，直接暴力）
        tri = np.concatenate(others, axis=0) if others else None
        if tri is None or pos.shape[0] == 0:
            out[int(c.index)] = {"p50_mm": float("inf"), "p95_mm": float("inf")}
            continue
        cen = tri.mean(axis=1)
        tree = cKDTree(cen)
        k = int(min(8, len(cen)))
        d, idx = tree.query(pos, k=k)
        if k == 1:
            d, idx = d[:, None], idx[:, None]
        best = np.full(pos.shape[0], np.inf)
        for j in range(idx.shape[1]):
            t = tri[idx[:, j]]
            # 点到三角形最近距离（顶点/边/面三种情形都算）
            dd = _point_tri_dist(pos, t[:, 0], t[:, 1], t[:, 2])
            best = np.minimum(best, dd)
        out[int(c.index)] = {"p50_mm": float(np.median(best) * 1000.0),
                             "p95_mm": float(np.percentile(best, 95) * 1000.0)}
    return out


def _point_tri_dist(p, a, b, c):
    from sru.asset.bake import _closest_bary
    bary = _closest_bary(p[:, None, :], a[:, None, :], b[:, None, :], c[:, None, :])
    bary = bary[:, 0, :]
    q = bary[:, 0:1] * a + bary[:, 1:2] * b + bary[:, 2:3] * c
    return np.linalg.norm(p - q, axis=1)


# --------------------------------------------------------------------------- #
# 单个（分量, 比例）的画面指标
# --------------------------------------------------------------------------- #

def _views_for(unit):
    key = RD.part_key(unit.safe_name)
    d = REPO / "tmp" / "rd47" / "shared" / key / "views.json"
    if d.exists():
        return json.loads(d.read_text(encoding="utf-8"))
    bmin = np.asarray(unit.positions, np.float64).min(0)
    bmax = np.asarray(unit.positions, np.float64).max(0)
    return RD.make_views(0.5 * (bmin + bmax), bmin, bmax)


def _residual_px(asset, unit, comp, views):
    """M2.45 口径的分量残差：七个视角的位移后像素反投影，到本分量原三角形的距离。"""
    ov = np.asarray(comp.positions, np.float64)
    ot = np.asarray(comp.triangles, np.int64)
    tri = ov[ot]
    from scipy.spatial import cKDTree
    from sru.asset.bake import _closest_bary
    tree = cKDTree(tri.mean(axis=1))
    all_d = []
    dm, cm, am = E.dense_maps(asset)
    for view in views:
        cam = RD.view_camera(view)
        fr = RD.render_subset(asset, cam, disp=True, maps=(dm, cm, am))
        depth = np.asarray(fr.depth, np.int64)
        cov = depth != -1
        ys, xs = np.nonzero(cov)
        if ys.size == 0:
            continue
        d = depth[ys, xs].astype(np.float64) / 65536.0
        xv = (xs + 0.5 - cam.width / 2.0) * d / float(cam.focal)
        yv = -(ys + 0.5 - cam.height / 2.0) * d / float(cam.focal)
        vv = np.stack([xv, yv, -d], 1)
        R = np.asarray(cam.view, np.float64)[:3, :3]
        t = np.asarray(cam.view, np.float64)[:3, 3]
        world = (vv - t) @ R
        kk = int(min(8, len(tri)))
        _dd, idx = tree.query(world, k=kk)
        if kk == 1:
            idx = idx[:, None]
        tp = tri[np.asarray(idx, np.int64)]          # (N,K,3,3)
        bary = _closest_bary(world[:, None, :], tp[:, :, 0, :], tp[:, :, 1, :],
                             tp[:, :, 2, :])         # (N,K,3)
        q = (bary[..., 0:1] * tp[:, :, 0, :] + bary[..., 1:2] * tp[:, :, 1, :]
             + bary[..., 2:3] * tp[:, :, 2, :])
        best = np.linalg.norm(world[:, None, :] - q, axis=2).min(axis=1)
        all_d.append(best * 1000.0)
    if not all_d:
        return {"p50_mm": 0.0, "p95_mm": 0.0, "n": 0}
    a = np.concatenate(all_d)
    return {"p50_mm": float(np.median(a)), "p95_mm": float(np.percentile(a, 95)),
            "n": int(a.size)}


def comp_existing_geometry(npz_path: Path, comp: int):
    """取出一个分量在现有笼里的那一部分（顶点 / 四边形 / cage_comp / 折痕边）。"""
    fields, q_all, cq, runs = unit_layout(npz_path)
    v = np.asarray(fields["vertices"], np.float64)
    cc = (np.asarray(fields["cage_comp"], np.int64) if "cage_comp" in fields
          else np.zeros(len(v), np.int64))
    ce = (np.asarray(fields["crease_edges"], np.int64).reshape(-1, 2)
          if "crease_edges" in fields else np.zeros((0, 2), np.int64))
    vc = cc.copy()
    for k in range(4):
        vc[q_all[:, k]] = cq
    order = np.nonzero(vc == int(comp))[0]
    remap = -np.ones(len(v), np.int64)
    remap[order] = np.arange(len(order))
    sel = np.concatenate([r["quads"] for r in runs if r["comp"] == int(comp)]) \
        if any(r["comp"] == int(comp) for r in runs) else np.zeros(0, np.int64)
    q = remap[q_all[sel]] if len(sel) else np.zeros((0, 4), np.int64)
    keep_ce = np.nonzero(np.all(vc[ce] == int(comp), axis=1))[0] if len(ce) else np.zeros(0, np.int64)
    cee = remap[ce[keep_ce]] if len(keep_ce) else np.zeros((0, 2), np.int64)
    return (v[order], q, cc[order], cee)


def metric_job(unit_name, comp_index, ratio, out_path, model_path=DEFAULT_MODEL,
               disp_mode="shared", existing=False):
    """一个（分量, 比例）的完整度量：建笼 -> 拟合 -> 小资产 -> 7 视角 -> 残差。

    `existing=True` 时不做减面，直接用该分量在现有笼里的那一部分（单分量口径的
    基准）。
    """
    model = load_model(model_path)
    units = list(build_unit_set(model).units)
    unit = next(u for u in units if u.safe_name == unit_name)
    comp = next(c for c in unit.components if int(c.index) == int(comp_index))
    npz = CAGE_DIR / f"{unit_name}.npz"
    cur = comp_current(npz).get(int(comp_index), {})
    cur_pts = int(cur.get("points", 0))
    if existing:
        v, q, cc, ce = comp_existing_geometry(npz, int(comp_index))
        built = {"target": int(len(v)), "floor": False}
        ratio = 1.0
    else:
        built = build_component_cage(unit, comp, ratio, model, cur_points=cur_pts)
        if built is None:
            raise SystemExit("建笼失败")
        v, q, cc, ce = built["vertices"], built["quads"], built["cage_comp"], built["crease_edges"]
    views = _views_for(unit)
    cats, _ = E.category_table()
    uvtex = E._unit_uv_and_tex([UnitView(unit, comp)], model)
    RD.CATS = cats
    RD.UVTEX_G["comp"] = uvtex
    RD.MODEL_G = model
    RD.SEL_UNITS_G = [UnitView(unit, comp)]
    RD.PART_G = "comp"
    RD.COLOR_MODE_G = "nearest"
    RD.COLOR_SAMPLE_G = "base"
    cage_by_name = {unit.safe_name: (v, q, cc, ce)}
    flags = {unit.safe_name: {"double_sided": True, "pin_boundary": False, "no_fit": True}}
    cu = RD.make_cage_units([UnitView(unit, comp)], cage_by_name, flags)
    cu, _fit = RD.fit_units(cu)
    asset, meta = RD.build_subset_asset(cu, model, disp_mode=disp_mode)
    tag = f"{unit_name}#{int(comp_index)}@" + ("existing" if existing else f"{ratio:g}")
    part_dir = Path(out_path).parent / "_ref" / RD.part_key(f"{unit_name}#{int(comp_index)}")
    part_dir.mkdir(parents=True, exist_ok=True)
    dm, cm, am = E.dense_maps(asset)
    rows = []
    for view in views:
        cam = RD.view_camera(view)
        ref_mask, ref_depth, ref_rgb = RD.ref_for_view(
            part_dir, view, [UnitView(unit, comp)], model, cats, uvtex, cam)
        m, _im = RD.measure_view(asset, (dm, cm, am), cam, ref_mask, ref_depth, ref_rgb)
        m["view"] = view["name"]
        rows.append(m)
    agg = RD.aggregate_views(rows)
    resid = _residual_px(asset, unit, comp, views)
    rec = {"unit": unit_name, "comp": int(comp_index), "ratio": float(ratio),
           "display": tag, "existing": bool(existing),
           "current_points": cur_pts, "current_quads": int(cur.get("quads", 0)),
           "points": int(len(v)), "quads": int(len(q)),
           "saved_patches": int(cur.get("quads", 0)) - int(len(q)),
           "target": int(built["target"]), "floor_reached": bool(built["floor"]),
           "residual_p50_mm": resid["p50_mm"], "residual_p95_mm": resid["p95_mm"],
           "residual_pixels": resid["n"],
           "agg": agg, "views": rows,
           "disp": RD.displacement_stats(
               meta["bake_result"], cu,
               np.concatenate([np.full(len(x.quads), i, np.int64)
                               for i, x in enumerate(cu)]),
               RD.bakemod._fit_caps(budget=BUDGET)),
           "bake_bytes": int(meta["bake_bytes"]),
           "geom": RD.bidirectional_distance(cu, n_samples=8),
           "bake_levels": meta["levels"]}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(RD.jsonable(rec), indent=1, ensure_ascii=False),
                              encoding="utf-8")
    return rec


# --------------------------------------------------------------------------- #
# 整套 24 个环绕视角里的分量可见像素（加权用）
# --------------------------------------------------------------------------- #

def comp_pixel_weights(asset_path, out_path, model_path=DEFAULT_MODEL):
    """每个 (单元, 分量) 在整套口径的 3 个镜头 + 24 个环绕视角里各占多少像素。"""
    asset = read_sru(asset_path)
    model = load_model(model_path)
    units = list(build_unit_set(model).units)
    cats, _ = E.category_table()
    cage_dir = Path((asset.metadata or {}).get("cage_dir") or CAGE_DIR)
    cu = load_units(BUDGET, root=cage_dir)
    patch_unit = []
    patch_comp = []
    for u in cu:
        q = np.asarray(u.quads, np.int64)
        cc = (np.asarray(u.cage_comp, np.int64) if u.cage_comp is not None
              else np.zeros(len(u.vertices), np.int64))
        patch_unit.append(np.full(len(q), u.safe_name, dtype=object))
        patch_comp.append(cc[q[:, 0]] if len(q) else np.zeros(0, np.int64))
    patch_unit = np.concatenate(patch_unit)
    patch_comp = np.concatenate(patch_comp)
    assert len(patch_unit) == int(asset.num_patches), (len(patch_unit), asset.num_patches)
    dm, cm, am = E.dense_maps(asset)
    views = E48.view_list(shots=("upper", "face", "full"), orbit=True)
    counts = {}
    for name, kind, cam, frame in views:
        fr = golden.render_stencil(
            np.asarray(asset.control_points, np.int64), asset.patch_neighbors,
            asset.patch_row_template, asset.patch_row_local, asset.stencil_weights,
            quantize.quantize_camera(cam, rate=1.0),
            stencil_frac_bits=int(asset.stencil_frac_bits),
            double_sided=np.asarray(asset.patch_double_sided),
            flip=np.asarray(asset.patch_flip), visibility="microquad",
            disp_map=dm, disp_step_q16=np.asarray(asset.bake_disp_step_q16, np.int64),
            alpha_map=am, alpha_threshold=128, normal_after_disp="keep",
            disp_edge=asset.disp_edge)
        pid = np.asarray(fr.patch_id, np.int64)
        cov = pid >= 0
        vc = np.bincount(pid[cov].ravel(), minlength=int(asset.num_patches))
        for i, n in enumerate(vc):
            if n:
                key = make_key(patch_unit[i], int(patch_comp[i]))
                counts[key] = counts.get(key, 0) + int(n)
        print(f"[weights] {name:16s} {int(cov.sum()):7d} px", flush=True)
    total = int(sum(counts.values()))
    out = {"asset": str(asset_path), "views": len(views), "total_pixels": total,
           "components": {k: {"pixels": int(v), "share": float(v) / max(total, 1)}
                          for k, v in sorted(counts.items(), key=lambda kv: -kv[1])}}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


# --------------------------------------------------------------------------- #
# 建笼表
# --------------------------------------------------------------------------- #

def cages_table(units_spec, ratios, out_path, model_path=DEFAULT_MODEL):
    model = load_model(model_path)
    units = list(build_unit_set(model).units)
    by_name = {u.safe_name: u for u in units}
    by_cat = {}
    for u in units:
        by_cat.setdefault(u.category, []).append(u)
    routes = comp_routes()
    sel = []
    for spec in units_spec:
        if spec in by_cat:
            sel.extend(by_cat[spec])
        elif spec in by_name:
            sel.append(by_name[spec])
        else:
            raise SystemExit(f"找不到单元或类别 {spec!r}")
    out = {"ratios": [float(r) for r in ratios], "units": {}}
    for u in sel:
        npz = CAGE_DIR / f"{u.safe_name}.npz"
        if not npz.exists():
            continue
        cur = comp_current(npz)
        clear = layer_clearance(u)
        rec = {"category": u.category,
               "components": {}}
        for c in u.components:
            ci = int(c.index)
            if ci not in cur:
                continue        # 现有笼里没有这个分量（片数太少被跳过；现有资产也没有它）
            entry = {"routes": routes.get((u.safe_name, ci), []),
                     "current_points": int(cur[ci]["points"]),
                     "current_quads": int(cur[ci]["quads"]),
                     "segments": int(cur[ci]["segments"]),
                     "current_creases": int(cur[ci]["creases"]),
                     "orig_verts": int(len(c.positions)),
                     "orig_tris": int(len(c.triangles)),
                     "clearance": clear.get(ci),
                     "ratios": {}}
            for r in ratios:
                t0 = time.time()
                built = build_component_cage(u, c, r, model, cur_points=cur[ci]["points"])
                if built is None:
                    entry["ratios"][f"{r:g}"] = {"error": "no cage"}
                    continue
                rows = built["rows"]
                entry["ratios"][f"{r:g}"] = {
                    "points": int(len(built["vertices"])),
                    "quads": int(len(built["quads"])),
                    "saved_patches": int(cur[ci]["quads"]) - int(len(built["quads"])),
                    "target": int(built["target"]),
                    "floor": bool(built["floor"]),
                    "crease_edges": int(len(built["crease_edges"])),
                    "residual_median_mm": float(np.median(
                        [x["residual_median_mm"] for x in rows])) if rows else 0.0,
                    "residual_p95_mm": float(max(
                        [x["residual_p95_mm"] for x in rows])) if rows else 0.0,
                    "seconds": round(time.time() - t0, 2),
                }
                print(f"  {u.safe_name}#{ci} @{r:g}: "
                      f"{cur[ci]['points']} -> {len(built['vertices'])} 点, "
                      f"{cur[ci]['quads']} -> {len(built['quads'])} 片 "
                      f"({entry['ratios'][f'{r:g}']['saved_patches']:+d})", flush=True)
            rec["components"][str(ci)] = entry
        out["units"][u.safe_name] = rec
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="M2.52 按分量选档实验台")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("cages")
    c.add_argument("--units", nargs="+", required=True)
    c.add_argument("--ratios", nargs="+", type=float, default=[0.8, 0.6, 0.5, 0.4, 0.3])
    c.add_argument("--out", type=Path, default=REPO / "tmp" / "m252_comp" / "cages.json")
    c.add_argument("--model", type=Path, default=DEFAULT_MODEL)

    m = sub.add_parser("metric")
    m.add_argument("--unit", required=True)
    m.add_argument("--comp", type=int, required=True)
    m.add_argument("--ratio", type=float, default=None)
    m.add_argument("--existing", action="store_true",
                   help="用该分量在现有笼里的那一部分（单分量基准）")
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    m.add_argument("--disp-mode", default="shared", choices=["zero", "shared"])

    w = sub.add_parser("weights")
    w.add_argument("--asset", type=Path, default=REPO / "tmp" / "m247_shared.sru")
    w.add_argument("--out", type=Path, default=REPO / "tmp" / "m252_comp" / "weights.json")
    w.add_argument("--model", type=Path, default=DEFAULT_MODEL)

    a = ap.parse_args(argv)
    if a.cmd == "cages":
        res = cages_table(a.units, a.ratios, a.out, a.model)
        print(f"wrote {a.out}（{len(res['units'])} 个单元）")
    elif a.cmd == "metric":
        if a.ratio is None and not a.existing:
            raise SystemExit("metric 需要 --ratio 或 --existing")
        rec = metric_job(a.unit, a.comp, a.ratio, a.out, a.model, a.disp_mode,
                         existing=a.existing)
        print(json.dumps({k: rec[k] for k in ("display", "points", "quads", "saved_patches",
                                              "residual_p50_mm", "residual_p95_mm")},
                         ensure_ascii=False))
    elif a.cmd == "weights":
        res = comp_pixel_weights(a.asset, a.out, a.model)
        print(f"wrote {a.out}（{len(res['components'])} 个分量，{res['total_pixels']} 像素）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
