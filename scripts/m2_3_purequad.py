#!/usr/bin/env python
"""M2.3 补充：纯四边控制笼流水线。

  python scripts/m2_3_purequad.py --budget 5000
  python scripts/m2_3_purequad.py --budget 3000
  python scripts/m2_3_purequad.py --budget 1500

输入是上一轮 M2.3 的控制笼（tmp/cage/5000/<unit>.npz）。这一步只在
已经流形化、已经去碎片的笼上继续减面，避免原网格的 139 个小分量把
减面下限顶死。

两条路线：
  A. Blender 减面（上一轮笼）-> 三角配对 -> 一次线性 Catmull-Clark
     拓扑细分（纯四边）-> 投影回原网格 -> 切向松弛。
  B. 顶点聚类（按连通分量，每分量至少 3 个顶点）-> 同上。用于目标
     低于 Blender 减面下限的单元（上身、裙子、细发丝等）。

细发丝：视觉宽度 < 2 px 的摇摆束在 1500 档丢弃；3000/5000 档每个
连通分量压成一个三角形（CC 后 3 个四边面 / 7 个控制点）。
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sru.asset.cageviz import (  # noqa: E402
    VIEW_FRONT, VIEW_SIDE, DrawMesh, add_legend, bbox_of, draw_mesh,
    draw_singular_points, setup_axes,
)
from sru.asset.parts import (  # noqa: E402
    GROUP_TARGET_SHARE, PX_PER_M, Unit, build_unit_set, load_model,
)
from sru.asset.purequad import (  # noqa: E402
    _minimal_triangle, cage_stats, cc_linear_subdivide, closest_points_and_normals,
    cluster_decimate_components, merge_cages, project_and_relax, ribbon_cage_unit,
    split_components,
)
from sru.asset.quadcheck import check_cage  # noqa: E402

DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"
BLENDER = Path("D:/Tools/blender-4.5.16-windows-x64/blender.exe")
PREV_CAGE = Path("tmp/cage/5000")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=5000)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--out-root", type=Path, default=REPO / "tmp" / "cage_quad")
    ap.add_argument("--work", type=Path, default=REPO / "tmp" / "m2_3_purequad_work")
    ap.add_argument("--blender", type=Path, default=BLENDER)
    ap.add_argument("--skip-blender", action="store_true")
    ap.add_argument("--no-images", action="store_true")
    return ap.parse_args()


# --------------------------------------------------------------------------- #
# 细发丝
# --------------------------------------------------------------------------- #


def hair_visual_width_px(u: Unit) -> float:
    """面积 / (2×包围盒对角线) 作为带状发丝的视觉宽度（像素）。

    发丝是薄开放带，面积 ≈ 2 × 长度 × 宽度；用包围盒对角线作长度近似。
    """
    length = max(float(u.stats.bbox_diag), 1e-9)
    return float(u.stats.surface_area / (2.0 * length) * PX_PER_M)


def is_fine_hair(u: Unit) -> bool:
    return (u.group == "hair" and u.category == "头发-摇摆束"
            and hair_visual_width_px(u) < 2.0)


# --------------------------------------------------------------------------- #
# 分配
# --------------------------------------------------------------------------- #


def _alloc_group(mins: np.ndarray, scores: np.ndarray, budget: int) -> np.ndarray:
    budget = max(int(budget), int(mins.sum()))
    vals = mins.astype(np.int64).copy()
    remain = budget - int(vals.sum())
    if remain > 0:
        sc = scores.astype(np.float64)
        if sc.sum() <= 0:
            sc[:] = 1.0
        cont = sc / sc.sum() * float(remain)
        add = np.floor(cont).astype(np.int64)
        left = remain - int(add.sum())
        for k in np.argsort(-(cont - add))[:max(0, left)]:
            add[k] += 1
        vals += add
    d = budget - int(vals.sum())
    if d > 0:
        vals[int(np.argmax(scores))] += d
    elif d < 0:
        for ii in np.argsort(scores):
            cut = min(-d, int(vals[ii] - mins[ii]))
            if cut > 0:
                vals[ii] -= cut
                d += cut
                if d == 0:
                    break
    return vals


def allocate(units: list[Unit], budget: int, dropped: set[str], fine: set[str], min_counts: dict):
    """头部组先保底（脸优先），其余预算给非头部组；总和 = budget - safety。"""
    safety = max(10, int(round(budget * 0.02)))
    total = budget - safety
    active = [u for u in units if u.safe_name not in dropped]
    mins = {u.safe_name: int(min_counts.get(u.safe_name, 7 * max(1, u.n_components)))
            for u in active}
    scores = {u.safe_name: (max(float(u.stats.surface_area), 1e-12)
                            * max(float(u.importance_weight), 1e-6))
              for u in active}
    groups = sorted({u.group for u in active if u.group != "other"})
    gmin = {g: sum(mins[u.safe_name] for u in active if u.group == g) for g in groups}
    # 纯四边笼的份额微调：把头发让出的 2% 给上身，避免上衣被压到顶点聚类。
    base_share = dict(GROUP_TARGET_SHARE)
    base_share["hair"] = 0.20
    base_share["upper"] = 0.19
    share = {g: base_share.get(g, 0.0) for g in groups}
    head_groups = {"face", "eyes", "brow_lash", "mouth"}
    head = [g for g in groups if g in head_groups]
    nonhead = [g for g in groups if g not in head_groups]

    # 头部预算：按份额，但不超过「总预算 - 非头部最低」。
    head_min = sum(gmin[g] for g in head)
    nonhead_min = sum(gmin[g] for g in nonhead)
    head_share = sum(share[g] for g in head)
    head_budget = min(max(head_min, int(round(head_share * total))), total - nonhead_min)
    head_budget = max(head_budget, head_min)
    gt = {}
    hs = sum(share[g] for g in head)
    for g in head:
        gt[g] = int(round(head_budget * share[g] / max(hs, 1e-12))) if hs > 0 else 0
    gt["face"] = gt.get("face", 0) + (head_budget - sum(gt.get(g, 0) for g in head))

    # 非头部：剩余预算按份额分，至少组下限。
    rest = total - head_budget
    ns = sum(share[g] for g in nonhead)
    for g in nonhead:
        gt[g] = int(round(rest * share[g] / max(ns, 1e-12))) if ns > 0 else 0
    # 先抬到组下限
    deficit = sum(max(0, gmin[g] - gt.get(g, 0)) for g in nonhead)
    if deficit > 0:
        donors = [g for g in nonhead if gt.get(g, 0) > gmin[g]]
        pool = sum(gt[g] - gmin[g] for g in donors)
        for g in donors:
            gt[g] -= int(round(deficit * (gt[g] - gmin[g]) / max(pool, 1)))
    for g in nonhead:
        gt[g] = max(gt[g], gmin[g])
    # 整数修正到 rest
    d = rest - sum(gt[g] for g in nonhead)
    order = sorted(nonhead, key=lambda g: -gmin[g])
    k = 0
    while d != 0 and order:
        g = order[k % len(order)]
        if d > 0:
            gt[g] += 1
            d -= 1
        elif gt[g] > gmin[g]:
            gt[g] -= 1
            d += 1
        else:
            order = [x for x in order if x != g]
        k += 1

    alloc = {}
    for g in groups:
        idx = [u for u in active if u.group == g]
        if not idx:
            continue
        m = np.array([mins[u.safe_name] for u in idx], dtype=np.int64)
        sc = np.array([scores[u.safe_name] for u in idx], dtype=np.float64)
        vals = _alloc_group(m, sc, int(gt.get(g, int(m.sum()))))
        for u, v in zip(idx, vals):
            alloc[u.safe_name] = int(v)
    return alloc


# --------------------------------------------------------------------------- #
# 输入：上一轮笼 -> 三角形
# --------------------------------------------------------------------------- #


def make_inputs(units: list[Unit], work: Path) -> Path:
    in_dir = work / "inputs"
    in_dir.mkdir(parents=True, exist_ok=True)
    for u in units:
        p = REPO / PREV_CAGE / f"{u.safe_name}.npz"
        if not p.exists():
            continue
        d = np.load(p)
        v = np.asarray(d["vertices"], dtype=np.float64)
        q = np.asarray(d["quads"], dtype=np.int64)
        t = np.asarray(d["triangles"], dtype=np.int64)
        tris = list(map(list, t))
        for f in q:
            tris.append([int(f[0]), int(f[1]), int(f[2])])
            tris.append([int(f[0]), int(f[2]), int(f[3])])
        np.savez(in_dir / f"{u.safe_name}.npz", vertices=v,
                 triangles=np.asarray(tris, dtype=np.int32),
                 vertex_component=np.zeros(len(v), dtype=np.int32))
    return in_dir


def load_prev(u: Unit):
    d = np.load(REPO / PREV_CAGE / f"{u.safe_name}.npz")
    return (np.asarray(d["vertices"], dtype=np.float64),
            np.asarray(d["quads"], dtype=np.int64),
            np.asarray(d["triangles"], dtype=np.int64))


def unit_orig(u: Unit):
    comp = np.zeros(u.positions.shape[0], dtype=np.int32)
    for ci, c in enumerate(u.components):
        start = sum(cc.positions.shape[0] for cc in u.components[:ci])
        comp[start:start + c.positions.shape[0]] = ci
    return (np.asarray(u.positions, dtype=np.float64),
            np.asarray(u.triangles, dtype=np.int64), comp)


def minimal_cage(pv, pq, pt, ov, ot):
    """每个连通分量只留一个三角形（CC 后 3 个四边面 / 7 个控制点）。"""
    tris = list(map(list, pt))
    for f in pq:
        tris.append([int(f[0]), int(f[1]), int(f[2])])
        tris.append([int(f[0]), int(f[2]), int(f[3])])
    comps = split_components(pv, np.asarray(tris, dtype=np.int64))
    vs, fs = [], []
    off = 0
    for cv, cf in comps:
        if cf.shape[0] == 0:
            continue
        rp, rf = _minimal_triangle(cv, cf)
        rp, _ = closest_points_and_normals(rp, ov, ot)
        vs.append(rp)
        fs.append(rf + off)
        off += rp.shape[0]
    if not vs:
        return cc_linear_subdivide(pv, pq, pt)
    cv = np.concatenate(vs, axis=0)
    cf = np.concatenate(fs, axis=0)
    return cc_linear_subdivide(cv, np.zeros((0, 4), dtype=np.int64), cf)


# --------------------------------------------------------------------------- #
# Blender
# --------------------------------------------------------------------------- #


def run_blender(args, work: Path, units: list[Unit], targets: dict, tag: str) -> Path:
    src_dir = work / "inputs"
    in_dir = work / f"in_{tag}"
    if in_dir.exists():
        shutil.rmtree(in_dir)
    in_dir.mkdir(parents=True, exist_ok=True)
    for u in units:
        shutil.copyfile(src_dir / f"{u.safe_name}.npz", in_dir / f"{u.safe_name}.npz")
    out_dir = work / f"out_{tag}"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows = [{"safe_name": u.safe_name, "target_points": int(targets[u.safe_name])}
                     for u in units]
    manifest = work / f"manifest_{tag}.json"
    manifest.write_text(json.dumps({"units": manifest_rows}, indent=1, ensure_ascii=False),
                        encoding="utf-8")
    cmd = [
        str(args.blender), "--background", "--factory-startup",
        "--python", str(REPO / "scripts" / "blender_quad_remesh.py"), "--",
        "--input", str(in_dir), "--output", str(out_dir),
        "--manifest", str(manifest), "--pin-loops", "0",
        "--quadriflow", "0", "--min-vertices", "3",
        "--split-components", "0", "--split-after", "1",
    ]
    log = work / f"blender_{tag}.log"
    print(f"  blender {tag}: {len(units)} units -> {log.name}", flush=True)
    with open(log, "wb") as fh:
        subprocess.run(cmd, check=False, stdout=fh, stderr=subprocess.STDOUT)
    return out_dir


def blender_cage(out_dir: Path, u: Unit):
    p = out_dir / f"{u.safe_name}.npz"
    if not p.exists():
        return None
    d = np.load(p)
    bv = np.asarray(d["vertices"], dtype=np.float64).reshape(-1, 3)
    bq = np.asarray(d["quads"], dtype=np.int64).reshape(-1, 4)
    bt = np.asarray(d["triangles"], dtype=np.int64).reshape(-1, 3)
    cv, cq = cc_linear_subdivide(bv, bq, bt)
    ov, ot, _ = unit_orig(u)
    pv, _, _ = project_and_relax(cv, cq, ov, ot, iterations=5)
    return pv, cq


# --------------------------------------------------------------------------- #
# 质量检查
# --------------------------------------------------------------------------- #


def load_refs() -> dict:
    p = REPO / PREV_CAGE / "_status.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def ref_for(u: Unit, refs: dict) -> dict:
    st = refs.get(u.safe_name, {})
    ref = st.get("reference") or {}
    return {
        "connected_components": int(ref.get("connected_components", u.stats.connected_components)),
        "boundary_loops": int(ref.get("boundary_loops", u.stats.boundary_loops)),
        "euler_chi": int(ref.get("chi", u.stats.euler_chi)),
        "boundary_loops_significant": int(ref.get("boundary_loops", u.stats.boundary_loops)),
        "orientable": bool(ref.get("orientable", u.stats.orientable)),
    }


def check_unit(v, q, ov, ot, ref: dict | None, bbox_diag_mm: float):
    n_faces = int(q.shape[0])
    n_samples = int(np.clip(12 * max(n_faces, 1), 1200, 8000))
    if ref is None:
        ref = {"connected_components": 1, "boundary_loops": 0, "euler_chi": 0,
               "orientable": False}
    return check_cage(v, q, np.zeros((0, 3), dtype=np.int64), ov, ot, ref,
                      bbox_diag_mm=bbox_diag_mm, threshold_pct=3.0, n_samples=n_samples)


def row_from(name, category, group, target, v, q, chk, source_units, method):
    st = cage_stats(v, q)
    return {
        "unit": name,
        "category": category,
        "group": group,
        "method": method,
        "target_points": int(target),
        "actual_points": int(v.shape[0]),
        "quad_faces": int(q.shape[0]),
        "pure_quad": True,
        "source_units": list(source_units),
        "boundary_vertices": int(st["boundary_vertices"]),
        "valence": st["valence"],
        "manifold": bool(chk.manifold) if chk else False,
        "orientable": bool(chk.orientable) if chk else False,
        "source_orientable": bool(chk.source_orientable) if chk else False,
        "topology_consistent": bool(chk.topology_consistent) if chk else False,
        "normal_agreement": float(chk.normal_agreement) if chk else 0.0,
        "cage_to_orig_median_mm": float(chk.cage_to_orig_median_mm) if chk else 0.0,
        "cage_to_orig_p95_mm": float(chk.cage_to_orig_p95_mm) if chk else 0.0,
        "cage_to_orig_max_mm": float(chk.cage_to_orig_max_mm) if chk else 0.0,
        "orig_to_cage_median_mm": float(chk.orig_to_cage_median_mm) if chk else 0.0,
        "orig_to_cage_p95_mm": float(chk.orig_to_cage_p95_mm) if chk else 0.0,
        "orig_to_cage_max_mm": float(chk.orig_to_cage_max_mm) if chk else 0.0,
        "orig_to_cage_p95_pct": float(chk.orig_to_cage_p95_pct) if chk else 0.0,
        "min_angle_deg": float(chk.min_angle_deg) if chk else 0.0,
        "median_angle_deg": float(chk.median_angle_deg) if chk else 0.0,
        "max_aspect_ratio": float(chk.max_aspect_ratio) if chk else 0.0,
        "median_aspect_ratio": float(chk.median_aspect_ratio) if chk else 0.0,
        "flipped_faces": int(chk.flipped_faces) if chk else 0,
        "adjacent_angle_gt150": int(chk.adjacent_angle_gt150) if chk else 0,
        "singular_vertex_count": int(chk.singular_vertex_count) if chk else 0,
        "singular_ratio": float(chk.singular_ratio) if chk else 0.0,
        "regular_face_count": int(chk.regular_face_count) if chk else 0,
        "regular_face_ratio": float(chk.regular_face_ratio) if chk else 0.0,
        "passed": bool(chk.passed) if chk else False,
        "fail_reasons": list(chk.fail_reasons) if chk else ["没有检查"],
    }


# --------------------------------------------------------------------------- #
# 图
# --------------------------------------------------------------------------- #


def make_images(units: list[Unit], cage_dir: Path, budget: int, suffix: str = ""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_img = REPO / "docs" / "images"
    out_img.mkdir(parents=True, exist_ok=True)
    orig = [DrawMesh(u.positions, np.zeros((0, 4), dtype=np.int64),
                     np.asarray(u.triangles, dtype=np.int64), u.category) for u in units]
    cages = []
    for u in units:
        p = cage_dir / f"{u.safe_name}.npz"
        if p.exists():
            d = np.load(p)
            cages.append(DrawMesh(np.asarray(d["vertices"], np.float64),
                                  np.asarray(d["quads"], np.int64),
                                  np.zeros((0, 3), dtype=np.int64), u.category))
    all_cats = sorted({u.category for u in units})
    cat_order = [c for c in [
        "衣服-上身", "衣服-下身", "衣服-裙摆", "身体皮肤", "头发-主发块", "头发-摇摆束",
        "脸皮", "脸部-额头", "脸部-鼻子", "脸部-耳朵", "眼睛", "眉毛", "睫毛",
        "口内-内壁", "口内-牙", "口内-舌", "口内-唇", "配饰", "配饰-鲸尾", "配饰-丝带",
        "头部-后脑皮肤", "脸部-未识别", "其它",
    ] if c in all_cats]

    def full_view(view, filename, title):
        fig, axes = plt.subplots(1, 2, figsize=(15, 8.2))
        bmin, bmax = bbox_of(orig + cages)
        for ax, dm_list, ttl in ((axes[0], orig, "Original mesh"),
                                 (axes[1], cages, "Pure-quad control cage")):
            for dm in dm_list:
                draw_mesh(ax, dm, view, linewidth=0.12 if ax is axes[0] else 0.35,
                          alpha_edge=0.28 if ax is axes[0] else 0.65,
                          fill_alpha=0.10 if ax is axes[0] else 0.06)
            setup_axes(ax, bmin, bmax, view)
            ax.set_title(f"{ttl} — {title}", fontsize=11)
        add_legend(axes[1], cat_order, ncol=2)
        fig.tight_layout()
        p = out_img / filename
        fig.savefig(p, dpi=150)
        plt.close(fig)
        print("wrote", p)

    full_view(VIEW_FRONT, f"m2_3b_front{suffix}.png",
              f"target {budget}, actual {sum(len(c.vertices) for c in cages)} control points")
    if budget == 5000:
        full_view(VIEW_SIDE, "m2_3b_side.png",
                  f"target {budget}, actual {sum(len(c.vertices) for c in cages)} control points")

    def subset(groups):
        return [(u, c) for u, c in zip(units, cages) if u.group in groups]

    def closeup(sel, filename, title, view=VIEW_FRONT):
        if not sel:
            return
        o = [DrawMesh(u.positions, np.zeros((0, 4), dtype=np.int64),
                      np.asarray(u.triangles, dtype=np.int64), u.category) for u, _ in sel]
        bmin, bmax = bbox_of(o)
        fig, axes = plt.subplots(1, 2, figsize=(13, 8.5))
        for dm in o:
            draw_mesh(axes[0], dm, view, linewidth=0.25, alpha_edge=0.45, fill_alpha=0.12)
        setup_axes(axes[0], bmin, bmax, view, pad=0.06)
        axes[0].set_title(f"Original — {title}", fontsize=11)
        for _, dm in sel:
            draw_mesh(axes[1], dm, view, linewidth=0.55, alpha_edge=0.85, fill_alpha=0.05)
            draw_singular_points(axes[1], dm.vertices, dm.quads, dm.tris, view, size=9)
        setup_axes(axes[1], bmin, bmax, view, pad=0.06)
        axes[1].set_title(f"Pure-quad cage — {title} (red=singular)", fontsize=11)
        fig.tight_layout()
        p = out_img / filename
        fig.savefig(p, dpi=150)
        plt.close(fig)
        print("wrote", p)

    closeup(subset({"face", "eyes", "brow_lash", "mouth"}), f"m2_3b_face{suffix}.png", "face / head")
    if budget == 5000:
        closeup(subset({"hair"}), "m2_3b_hair.png", "hair")
        closeup(subset({"skirt"}), "m2_3b_skirt.png", "skirt / lower body")


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #


def main():
    args = parse_args()
    budget = int(args.budget)
    out_dir = args.out_root / str(budget)
    out_dir.mkdir(parents=True, exist_ok=True)
    work = args.work / str(budget)
    work.mkdir(parents=True, exist_ok=True)

    model = load_model(args.model)
    us = build_unit_set(model)
    units = list(us.units)
    fine_all = sorted([u for u in units if is_fine_hair(u)], key=lambda u: u.stats.surface_area)
    drop_reason = {}
    # 800×600 全身镜头下视觉宽度 < 2 px 的发丝：全预算丢弃（清单见结果文档）。
    for u in fine_all:
        drop_reason[u.safe_name] = "视觉宽度 < 2 px（800×600 全身镜头下不足 2 像素）"
    active = [u for u in units if u.safe_name not in drop_reason]

    # 每个单元真实的最小纯四边笼（每分量一个三角形）；用它做分配下限。
    min_cache = {}
    min_counts = {}
    for u in units:
        pv, pq, pt = load_prev(u)
        ov, ot, _ = unit_orig(u)
        mv, mq = minimal_cage(pv, pq, pt, ov, ot)
        min_cache[u.safe_name] = (mv, mq)
        min_counts[u.safe_name] = int(mv.shape[0])
    # 5000 档发丝用 2×k 面带，而不是每个分量一个三角形；下限相应提高。
    ribbon_mode = budget >= 5000
    if ribbon_mode:
        for u in units:
            if u.group == "hair" and u.category == "头发-摇摆束":
                min_counts[u.safe_name] = max(10 * max(1, u.n_components),
                                              min_counts[u.safe_name])

    # 低预算时给头发设硬上限（占总控制点约 21%），从最小发丝开始丢弃。
    # 否则细发丝的最小笼会把脸部挤到只剩一个三角形。
    if budget <= 1500:
        hair_cap = int(round(0.21 * (budget - max(10, int(round(budget * 0.02))))))
        hair = sorted([u for u in active if u.group == "hair"
                       and u.category == "头发-摇摆束"],
                      key=lambda u: u.stats.surface_area)
        hair_min = sum(min_counts[u.safe_name] for u in hair)
        for u in hair:
            if hair_min <= hair_cap:
                break
            active.remove(u)
            drop_reason[u.safe_name] = (f"1500 档头发最小笼上限 {hair_cap} 点，"
                                        "按面积从小到大丢弃")
            hair_min -= min_counts[u.safe_name]

    dropped = set(drop_reason)
    fine = {u.safe_name for u in fine_all} - dropped
    alloc = allocate(units, budget, dropped, fine, min_counts)
    print(f"budget={budget} active={len(active)} fine={len(fine)} dropped={len(dropped)}")
    print(f"target total={sum(alloc.values())}")

    make_inputs(active, work)
    refs = load_refs()

    # 已经在下限的单元直接用最小笼；其余尝试 Blender。
    base = {}
    for u in active:
        base[u.safe_name] = max(3, int(round(alloc[u.safe_name] / 4.0)))
    results = {}
    for u in active:
        is_ribbon = (ribbon_mode and u.group == "hair"
                     and u.category == "头发-摇摆束")
        if is_ribbon:
            cv, cq = ribbon_cage_unit(u.positions, u.triangles, alloc[u.safe_name])
            results[u.safe_name] = ("ribbon", cv, cq)
            continue
        if alloc[u.safe_name] <= min_counts[u.safe_name] + 2:
            mv, mq = min_cache[u.safe_name]
            results[u.safe_name] = ("minimal", mv, mq)
    blender_units = [u for u in active if u.safe_name not in results]
    if blender_units and not args.skip_blender:
        out = run_blender(args, work, blender_units, base, "pass0")
        for u in blender_units:
            r = blender_cage(out, u)
            if r is not None:
                results[u.safe_name] = ("blender", r[0], r[1])
        # 修正一次：最终点数偏离目标 >12% 的重跑
        todo = []
        for u in blender_units:
            if u.safe_name not in results:
                continue
            got = results[u.safe_name][1].shape[0]
            tgt = alloc[u.safe_name]
            if abs(got - tgt) > max(4, 0.12 * tgt):
                base[u.safe_name] = max(3 * max(1, u.n_components),
                                        int(round(base[u.safe_name] * tgt / max(got, 1))))
                todo.append(u)
        if todo:
            out = run_blender(args, work, todo, base, "pass1")
            for u in todo:
                r = blender_cage(out, u)
                if r is not None:
                    results[u.safe_name] = ("blender", r[0], r[1])

    # 线 B：顶点聚类；凡 Blender 结果缺失或明显超出目标就用它。
    # 5000 档给 Blender 更多余量：它的形状明显好于顶点聚类，超出的点数
    # 由总量和低优先级单元吸收。
    over_ratio = 1.10
    method_count = defaultdict(int)
    for u in active:
        tgt = alloc[u.safe_name]
        use_cluster = u.safe_name not in results
        if not use_cluster:
            got = results[u.safe_name][1].shape[0]
            if got > tgt * over_ratio:
                use_cluster = True
            # 这两个大而碎的单元：Blender 减面后投影明显差于顶点聚类
            if u.safe_name.startswith(("upper_body", "skirt_")) and got > tgt * 1.02:
                use_cluster = True
        if use_cluster:
            pv, pq, pt = load_prev(u)
            ov, ot, _ = unit_orig(u)
            if tgt <= min_counts[u.safe_name] + 2:
                cv, cq = min_cache[u.safe_name]
            else:
                cv, cq = cluster_decimate_components(pv, pq, pt, tgt, ov, ot)
            results[u.safe_name] = ("cluster", cv, cq)
        method_count[results[u.safe_name][0]] += 1

    # 最终把总点数压进预算：只压缩非头部单元，优先 cluster 结果。
    head_groups = {"face", "eyes", "brow_lash", "mouth"}
    total = sum(v.shape[0] for _, v, _ in results.values())
    print(f"before final fit: total={total} budget={budget}")
    guard = 0
    while total > budget and guard < 200:
        guard += 1
        excess = total - budget
        def _cut_key(u):
            m = results[u.safe_name][0]
            # 先压头发里已经是最小/聚类的单元，再压其它聚类，最后才动 Blender。
            tier = 0 if (u.group == "hair" and m != "blender") else (1 if m != "blender" else 2)
            return (tier, -results[u.safe_name][1].shape[0])
        cand = sorted([u for u in active
                       if u.group not in head_groups and u.safe_name in results],
                      key=_cut_key)
        progress = False
        for u in cand:
            if excess <= 0:
                break
            cur = results[u.safe_name][1].shape[0]
            lo = min_counts[u.safe_name]
            cut = min(excess, max(1, cur // 8), max(0, cur - lo))
            if cut <= 0:
                continue
            new_tgt = max(lo, alloc[u.safe_name] - cut)
            alloc[u.safe_name] = new_tgt
            pv, pq, pt = load_prev(u)
            ov, ot, _ = unit_orig(u)
            if new_tgt <= lo + 2:
                cv, cq = min_cache[u.safe_name]
            else:
                cv, cq = cluster_decimate_components(pv, pq, pt, new_tgt, ov, ot)
            results[u.safe_name] = ("cluster", cv, cq)
            new_total = total - cur + cv.shape[0]
            excess -= (total - new_total)
            total = new_total
            progress = True
        if not progress:
            break
    print(f"after final fit: total={total}")

    # 写最终 npz（细发丝合并成一个单元）
    rows = []
    manifest = {"budget": budget, "units": [],
                "dropped_fine_hair": [
                    {"safe_name": u.safe_name,
                     "width_px": hair_visual_width_px(u),
                     "screen_length_px": float(u.stats.bbox_diag * PX_PER_M),
                     "area_mm2": float(u.stats.surface_area * 1e6),
                     "category": u.category,
                     "reason": drop_reason[u.safe_name]}
                    for u in units if u.safe_name in drop_reason]}
    fine_cages = []
    for u in active:
        method, v, q = results[u.safe_name]
        ov, ot, comp = unit_orig(u)
        results[u.safe_name] = (method, v, q)
        if u.safe_name in fine:
            fine_cages.append((u, v, q))
            continue
        # 最近原顶点 / 分量
        idx = np.zeros(v.shape[0], dtype=np.int32)
        cid = np.zeros(v.shape[0], dtype=np.int32)
        for s in range(0, v.shape[0], 512):
            e = min(s + 512, v.shape[0])
            d2 = ((v[s:e, None, :] - ov[None, :, :]) ** 2).sum(axis=2)
            j = np.argmin(d2, axis=1)
            idx[s:e] = j
            cid[s:e] = comp[j]
        np.savez(out_dir / f"{u.safe_name}.npz", vertices=v.astype(np.float64),
                 quads=q.astype(np.int32), orig_vertex_index=idx, component_id=cid,
                 target_points=np.int32(alloc[u.safe_name]),
                 source_units=np.array([u.safe_name]))
        chk = check_unit(v, q, ov, ot, ref_for(u, refs), u.stats.bbox_diag * 1000.0)
        rows.append(row_from(u.safe_name, u.category, u.group, alloc[u.safe_name],
                             v, q, chk, [u.safe_name], method))
        manifest["units"].append({"safe_name": u.safe_name, "category": u.category,
                                  "group": u.group, "source_units": [u.safe_name],
                                  "target": int(alloc[u.safe_name]), "method": method})

    if fine_cages:
        mv, mq = merge_cages([(v, q) for _, v, q in fine_cages])
        ovs, ots, comps = [], [], []
        off = 0
        for ci, (u, _, _) in enumerate(fine_cages):
            ov, ot, comp = unit_orig(u)
            ovs.append(ov)
            ots.append(ot + off)
            comps.append(comp + ci)
            off += ov.shape[0]
        ov = np.concatenate(ovs, axis=0)
        ot = np.concatenate(ots, axis=0)
        comp = np.concatenate(comps, axis=0)
        idx = np.zeros(mv.shape[0], dtype=np.int32)
        cid = np.zeros(mv.shape[0], dtype=np.int32)
        for s in range(0, mv.shape[0], 512):
            e = min(s + 512, mv.shape[0])
            d2 = ((mv[s:e, None, :] - ov[None, :, :]) ** 2).sum(axis=2)
            j = np.argmin(d2, axis=1)
            idx[s:e] = j
            cid[s:e] = comp[j]
        np.savez(out_dir / "hair_fine.npz", vertices=mv.astype(np.float64),
                 quads=mq.astype(np.int32), orig_vertex_index=idx, component_id=cid,
                 target_points=np.int32(sum(alloc[u.safe_name] for u, _, _ in fine_cages)),
                 source_units=np.array([u.safe_name for u, _, _ in fine_cages]))
        chk = check_unit(mv, mq, ov, ot, None, 0.0)
        rows.append(row_from("hair_fine", "头发-摇摆束", "hair",
                             sum(alloc[u.safe_name] for u, _, _ in fine_cages),
                             mv, mq, chk, [u.safe_name for u, _, _ in fine_cages], "cluster"))
        manifest["units"].append({"safe_name": "hair_fine", "category": "头发-摇摆束",
                                  "group": "hair",
                                  "source_units": [u.safe_name for u, _, _ in fine_cages],
                                  "target": sum(alloc[u.safe_name] for u, _, _ in fine_cages),
                                  "method": "cluster"})

    summary = {
        "budget": budget,
        "num_units": len(rows),
        "actual_points_total": int(sum(r["actual_points"] for r in rows)),
        "quad_faces_total": int(sum(r["quad_faces"] for r in rows)),
        "estimated_patches_total": int(sum(r["quad_faces"] for r in rows)),
        "num_passed": int(sum(1 for r in rows if r["passed"])),
        "num_failed": int(sum(1 for r in rows if not r["passed"])),
        "methods": dict(method_count),
        "dropped_fine_hair": manifest["dropped_fine_hair"],
        "units": rows,
    }
    (out_dir / "_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                           encoding="utf-8")
    (out_dir / "_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                                            encoding="utf-8")

    print("\n=== M2.3b pure quad budget", budget, "===")
    print(f"units={len(rows)} actual_points={summary['actual_points_total']} "
          f"quads={summary['quad_faces_total']} passed={summary['num_passed']} "
          f"methods={dict(method_count)}")
    by = defaultdict(lambda: {"units": 0, "pts": 0, "quads": 0, "med": 0.0,
                              "p95": 0.0, "pass": 0, "flip": 0})
    for r in rows:
        g = by[r["group"]]
        g["units"] += 1
        g["pts"] += r["actual_points"]
        g["quads"] += r["quad_faces"]
        g["med"] += r["orig_to_cage_median_mm"]
        g["p95"] += r["orig_to_cage_p95_mm"]
        g["pass"] += 1 if r["passed"] else 0
        g["flip"] += r["flipped_faces"]
    for k, g in sorted(by.items()):
        n = max(g["units"], 1)
        print(f"{k:12s} units={g['units']:3d} pts={g['pts']:5d} quads={g['quads']:5d} "
              f"med={g['med']/n:7.2f} p95={g['p95']/n:7.2f} "
              f"pass={g['pass']} flipped={g['flip']}")

    if not args.no_images:
        suffix = "" if budget == 5000 else f"_{budget}"
        make_images(active, out_dir, budget, suffix=suffix)


if __name__ == "__main__":
    main()
