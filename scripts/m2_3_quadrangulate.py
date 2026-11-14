#!/usr/bin/env python
"""M2.3 控制笼一键流水线：VRM → 部件单元 → 控制点预算 → Blender 减面配对 → 质量检查 → 出图。

用法：
  python scripts/m2_3_quadrangulate.py --budget 5000
  python scripts/m2_3_quadrangulate.py --budget 1500
  python scripts/m2_3_quadrangulate.py --budget 3000

产出：
  tmp/cage/<budget>/<safe_name>.npz   控制笼（vertices/quads/triangles/...）
  tmp/cage/<budget>/_status.json      Blender 逐单元状态
  tmp/cage/<budget>/_summary.json     质量检查、预算、单元表
  docs/images/m2_3_*.png              5000 档全部图；1500 档正面与脸部对比图
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sru.asset.parts import (
    Unit,
    UnitSet,
    allocate_control_points,
    build_unit_set,
    load_model,
)
from sru.asset.quadcheck import CageCheck, check_cage

DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"
BLENDER = Path("D:/Tools/blender-4.5.16-windows-x64/blender.exe")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=5000)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--out-root", type=Path, default=REPO / "tmp" / "cage")
    ap.add_argument("--work", type=Path, default=REPO / "tmp" / "m2_3_work")
    ap.add_argument("--blender", type=Path, default=BLENDER)
    ap.add_argument("--skip-blender", action="store_true")
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--quadriflow", action="store_true", help="仅对封闭干净单元尝试 QuadriFlow 对比")
    ap.add_argument("--pin-loops", type=int, default=1)
    return ap.parse_args()


def save_inputs(units: list[Unit], input_dir: Path) -> None:
    input_dir.mkdir(parents=True, exist_ok=True)
    for p in input_dir.glob("*.npz"):
        p.unlink()
    for u in units:
        # 每个原顶点属于哪个分量（用于把控制点映射回部件）
        comp = np.zeros(u.positions.shape[0], dtype=np.int32)
        # 单元内分量顶点范围：按 component 顺序拼接过，所以可以用三角形反推
        for ci, c in enumerate(u.components):
            # positions 是各分量按顺序拼接；分量顶点数已知
            start = sum(cc.positions.shape[0] for cc in u.components[:ci])
            comp[start:start + c.positions.shape[0]] = ci
        np.savez(
            input_dir / f"{u.safe_name}.npz",
            vertices=np.asarray(u.positions, dtype=np.float64),
            triangles=np.asarray(u.triangles, dtype=np.int32),
            vertex_component=comp,
        )


def write_manifest(units: list[Unit], path: Path, budget: int, quadriflow: bool) -> None:
    rows = []
    for u in units:
        rows.append({
            "safe_name": u.safe_name,
            "name": u.name,
            "category": u.category,
            "group": u.group,
            "target_points": int(u.target_points),
            "allow_quadriflow": bool(quadriflow and u.stats.boundary_edges == 0),
        })
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"budget": budget, "units": rows}, indent=2, ensure_ascii=False),
                    encoding="utf-8")


def run_blender(args, input_dir: Path, out_dir: Path, manifest: Path) -> None:
    cmd = [
        str(args.blender), "--background", "--factory-startup",
        "--python", str(REPO / "scripts" / "blender_quad_remesh.py"), "--",
        "--input", str(input_dir),
        "--output", str(out_dir),
        "--manifest", str(manifest),
        "--pin-loops", str(args.pin_loops),
        "--quadriflow", "1" if args.quadriflow else "0",
    ]
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=False)


def load_cage(path: Path):
    d = np.load(path)
    return (np.asarray(d["vertices"], dtype=np.float64),
            np.asarray(d["quads"], dtype=np.int32),
            np.asarray(d["triangles"], dtype=np.int32))


def ref_from_status(status: dict, u: Unit) -> dict:
    ref = (status.get("reference") or {}) if status else {}
    return {
        "connected_components": int(ref.get("connected_components", u.stats.connected_components)),
        "boundary_loops": int(ref.get("boundary_loops", u.stats.boundary_loops)),
        "euler_chi": int(ref.get("chi", u.stats.euler_chi)),
        "boundary_loops_significant": int(ref.get("boundary_loops", u.stats.boundary_loops)),
        "orientable": bool(ref.get("orientable", u.stats.orientable)),
    }


def check_all(units: list[Unit], out_dir: Path, status: dict) -> list[CageCheck]:
    checks = []
    for u in units:
        p = out_dir / f"{u.safe_name}.npz"
        if not p.exists():
            checks.append(None)
            continue
        cv, q, t = load_cage(p)
        ref = ref_from_status(status.get(u.safe_name, {}), u)
        n_faces = int(q.shape[0] + t.shape[0])
        n_samples = int(np.clip(12 * max(n_faces, 1), 1500, 9000))
        chk = check_cage(
            cv, q, t, u.positions, u.triangles, ref,
            bbox_diag_mm=u.stats.bbox_diag * 1000.0,
            threshold_pct=3.0,
            n_samples=n_samples,
        )
        checks.append(chk)
    return checks


def result_row(u: Unit, chk: CageCheck, st: dict) -> dict:
    cage = st.get("cage", {}) if st else {}
    q = int(st.get("quads", 0)) if st else 0
    t = int(st.get("triangles", 0)) if st else 0
    if q + t > 0:
        pure_quad = (t == 0)
    else:
        pure_quad = False
    # 估计面片数：纯四边且无奇异点时按四边面数；否则细分一次
    if pure_quad and chk is not None and chk.singular_vertex_count == 0:
        est_patches = q
    else:
        est_patches = 4 * q + 3 * t
    return {
        "name": u.name,
        "safe_name": u.safe_name,
        "category": u.category,
        "group": u.group,
        "node_name": u.node_name,
        "mesh_name": u.mesh_name,
        "prim_index": int(u.prim_index),
        "n_components": int(u.n_components),
        "tri_count_orig": int(u.stats.tri_count),
        "surface_area_mm2": float(u.stats.surface_area * 1e6),
        "bbox_diag_mm": float(u.stats.bbox_diag * 1000.0),
        "importance_weight": float(u.importance_weight),
        "target_points": int(u.target_points),
        "actual_points": int(st.get("vertices", 0)) if st else 0,
        "quad_faces": q,
        "triangle_faces": t,
        "pure_quad": bool(pure_quad),
        "estimated_patches": int(est_patches),
        "method": st.get("method", "missing") if st else "missing",
        "normal_consistency_blender": float(st.get("normal_consistency", 0.0)) if st else 0.0,
        "bbox_delta_mm": float(st.get("bbox_delta_mm", 0.0)) if st else 0.0,
        "manifold": bool(chk.manifold) if chk else False,
        "orientable": bool(chk.orientable) if chk else False,
        "source_orientable": bool(chk.source_orientable) if chk else True,
        "topology_consistent": bool(chk.topology_consistent) if chk else False,
        "cage_components": int(chk.topology.connected_components) if chk else 0,
        "ref_components": int(chk.ref_components) if chk else int(u.stats.connected_components),
        "cage_boundary_loops": int(chk.topology.boundary_loops) if chk else 0,
        "ref_boundary_loops": int(chk.ref_boundary_loops) if chk else int(u.stats.boundary_loops),
        "cage_euler_chi": int(chk.topology.euler_chi) if chk else 0,
        "ref_euler_chi": int(chk.ref_euler_chi) if chk else int(u.stats.euler_chi),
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
        "median_aspect_ratio": float(chk.median_aspect_ratio) if chk else 0.0,
        "max_aspect_ratio": float(chk.max_aspect_ratio) if chk else 0.0,
        "flipped_faces": int(chk.flipped_faces) if chk else 0,
        "interior_vertex_count": int(chk.interior_vertex_count) if chk else 0,
        "singular_vertex_count": int(chk.singular_vertex_count) if chk else 0,
        "singular_ratio": float(chk.singular_ratio) if chk else 0.0,
        "regular_face_count": int(chk.regular_face_count) if chk else 0,
        "regular_face_ratio": float(chk.regular_face_ratio) if chk else 0.0,
        "triangle_ratio": float(chk.triangle_ratio) if chk else 0.0,
        "valence_histogram": dict(chk.valence_histogram) if chk else {},
        "passed": bool(chk.passed) if chk else False,
        "fail_reasons": list(chk.fail_reasons) if chk else ["没有输出"],
    }


def aggregate(rows: list[dict]) -> dict:
    groups = defaultdict(lambda: {
        "units": 0, "target_points": 0, "actual_points": 0,
        "orig_tris": 0, "area_mm2": 0.0, "quads": 0, "tris": 0,
        "pure_quad_units": 0, "passed": 0,
        "sing_sum": 0.0, "reg_sum": 0.0, "med_sum": 0.0, "p95_sum": 0.0,
    })
    for r in rows:
        g = groups[r["group"]]
        g["units"] += 1
        g["target_points"] += r["target_points"]
        g["actual_points"] += r["actual_points"]
        g["orig_tris"] += r["tri_count_orig"]
        g["area_mm2"] += r["surface_area_mm2"]
        g["quads"] += r["quad_faces"]
        g["tris"] += r["triangle_faces"]
        g["pure_quad_units"] += 1 if r["pure_quad"] else 0
        g["passed"] += 1 if r["passed"] else 0
        g["sing_sum"] += r["singular_ratio"]
        g["reg_sum"] += r["regular_face_ratio"]
        g["med_sum"] += r["orig_to_cage_median_mm"]
        g["p95_sum"] += r["orig_to_cage_p95_mm"]
    out = {}
    for k, g in sorted(groups.items()):
        n = max(g["units"], 1)
        out[k] = {
            **g,
            "sing_ratio_mean": g["sing_sum"] / n,
            "regular_ratio_mean": g["reg_sum"] / n,
            "orig_to_cage_median_mean_mm": g["med_sum"] / n,
            "orig_to_cage_p95_mean_mm": g["p95_sum"] / n,
        }
    return out


def print_table(rows: list[dict], agg: dict, budget: int) -> None:
    total_target = sum(r["target_points"] for r in rows)
    total_actual = sum(r["actual_points"] for r in rows)
    total_q = sum(r["quad_faces"] for r in rows)
    total_t = sum(r["triangle_faces"] for r in rows)
    total_patches = sum(r["estimated_patches"] for r in rows)
    npass = sum(1 for r in rows if r["passed"])
    face_related = sum(r["target_points"] for r in rows if r["group"] in ("face", "eyes", "brow_lash", "mouth"))
    hair = sum(r["target_points"] for r in rows if r["group"] == "hair")
    upper = sum(r["target_points"] for r in rows if r["group"] == "upper")
    print("\n=== M2.3 budget", budget, "===")
    print(f"units={len(rows)} passed={npass} failed={len(rows)-npass}")
    print(f"control points: target={total_target} actual={total_actual} "
          f"(face-related {face_related/total_target*100:.1f}%, hair {hair/total_target*100:.1f}%, "
          f"upper {upper/total_target*100:.1f}%)")
    print(f"faces: quads={total_q} tris={total_t} quad_ratio={total_q/max(total_q+total_t,1)*100:.1f}% "
          f"estimated_patches={total_patches}")
    print(f"{'group':12s} {'units':>5s} {'tris':>7s} {'target':>6s} {'actual':>6s} {'quad':>5s} "
          f"{'tri':>5s} {'pure':>4s} {'sing%':>6s} {'reg%':>5s} {'medmm':>7s} {'p95mm':>7s} {'pass':>4s}")
    for g, a in agg.items():
        print(f"{g:12s} {a['units']:5d} {a['orig_tris']:7d} {a['target_points']:6d} "
              f"{a['actual_points']:6d} {a['quads']:5d} {a['tris']:5d} {a['pure_quad_units']:4d} "
              f"{a['sing_ratio_mean']*100:6.1f} {a['regular_ratio_mean']*100:5.1f} "
              f"{a['orig_to_cage_median_mean_mm']:7.2f} {a['orig_to_cage_p95_mean_mm']:7.2f} "
              f"{a['passed']:4d}")
    fails = [r for r in rows if not r["passed"]]
    if fails:
        print("\nFAILED UNITS:")
        for r in fails:
            print(f"  {r['safe_name']:45s} {r['category']:14s} " + "; ".join(r["fail_reasons"]))


def _load_draw_data(units: list[Unit], out_dir: Path):
    from sru.asset.cageviz import DrawMesh
    orig = []
    cages = []
    for u in units:
        orig.append(DrawMesh(u.positions, np.zeros((0, 4), dtype=np.int64),
                            np.asarray(u.triangles, dtype=np.int64), u.category))
        p = out_dir / f"{u.safe_name}.npz"
        if p.exists():
            cv, q, t = load_cage(p)
            cages.append((u, DrawMesh(cv, q, t, u.category)))
        else:
            cages.append((u, None))
    return orig, cages


def make_images(units: list[Unit], out_dir: Path, budget: int, suffix: str = "",
                actual_total: int = 0) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sru.asset.cageviz import (
        VIEW_FRONT, VIEW_SIDE, DrawMesh, add_legend, bbox_of, draw_mesh,
        draw_singular_points, draw_triangles_fill, setup_axes,
    )

    out_img = REPO / "docs" / "images"
    out_img.mkdir(parents=True, exist_ok=True)
    orig, cages = _load_draw_data(units, out_dir)
    all_cats = sorted({u.category for u in units})
    cat_order = [c for c in [
        "衣服-上身", "衣服-下身", "衣服-裙摆", "身体皮肤", "头发-主发块", "头发-摇摆束",
        "脸皮", "脸部-额头", "脸部-鼻子", "脸部-耳朵", "眼睛", "眉毛", "睫毛",
        "口内-内壁", "口内-牙", "口内-舌", "口内-唇", "配饰", "配饰-鲸尾", "配饰-丝带",
        "头部-后脑皮肤", "脸部-未识别", "其它",
    ] if c in all_cats]

    def full_view(view, filename, title):
        fig, axes = plt.subplots(1, 2, figsize=(15, 8.2))
        cage_meshes = [c for _, c in cages if c is not None]
        bmin, bmax = bbox_of(orig + cage_meshes)
        for ax, dm_list, ttl in ((axes[0], orig, "Original mesh"),
                                 (axes[1], cage_meshes, "Control cage")):
            for dm in dm_list:
                draw_mesh(ax, dm, view, linewidth=0.12 if ax is axes[0] else 0.45,
                          alpha_edge=0.28 if ax is axes[0] else 0.75,
                          fill_alpha=0.10 if ax is axes[0] else 0.06)
            setup_axes(ax, bmin, bmax, view)
            ax.set_title(f"{ttl} — {title}", fontsize=11)
        add_legend(axes[1], cat_order, ncol=2)
        fig.tight_layout()
        p = out_img / filename
        fig.savefig(p, dpi=150)
        plt.close(fig)
        print("wrote", p)

    full_view(VIEW_FRONT, f"m2_3_front{suffix}.png",
              f"target {budget}, actual {actual_total} control points")
    if budget == 5000:
        full_view(VIEW_SIDE, f"m2_3_side{suffix}.png",
                  f"target {budget}, actual {actual_total} control points")

    def subset(groups_or_cats, mode="group"):
        out = []
        for u in units:
            if mode == "group" and u.group in groups_or_cats:
                out.append(u)
            elif mode == "cat" and u.category in groups_or_cats:
                out.append(u)
        return out

    def closeup(sel_units, filename, title, view=VIEW_FRONT, show_singular=True):
        o = [DrawMesh(u.positions, np.zeros((0, 4), dtype=np.int64),
                      np.asarray(u.triangles, dtype=np.int64), u.category) for u in sel_units]
        c = []
        for u in sel_units:
            p = out_dir / f"{u.safe_name}.npz"
            if p.exists():
                cv, q, t = load_cage(p)
                c.append((u, DrawMesh(cv, q, t, u.category)))
        if not o:
            return
        bmin, bmax = bbox_of(o)
        fig, axes = plt.subplots(1, 2, figsize=(13, 8.5))
        for dm in o:
            draw_mesh(axes[0], dm, view, linewidth=0.25, alpha_edge=0.45, fill_alpha=0.12)
        setup_axes(axes[0], bmin, bmax, view, pad=0.06)
        axes[0].set_title(f"Original — {title}", fontsize=11)
        for _, dm in c:
            draw_mesh(axes[1], dm, view, linewidth=0.55, alpha_edge=0.85, fill_alpha=0.05)
            if show_singular:
                ns = draw_singular_points(axes[1], dm.vertices, dm.quads, dm.tris, view, size=9)
        if c:
            # 三角形面用另一种颜色填充
            for u, dm in c:
                draw_triangles_fill(axes[1], dm.vertices, dm.tris, view, color="#ff9a3a", alpha=0.55)
        setup_axes(axes[1], bmin, bmax, view, pad=0.06)
        axes[1].set_title(f"Control cage — {title} (red=singular, orange=triangles)", fontsize=11)
        fig.tight_layout()
        p = out_img / filename
        fig.savefig(p, dpi=150)
        plt.close(fig)
        print("wrote", p)

    head_groups = {"face", "eyes", "brow_lash", "mouth"}
    closeup(subset(head_groups), f"m2_3_face{suffix}.png", "face / head", VIEW_FRONT)
    if budget == 5000:
        closeup(subset({"hair"}), f"m2_3_hair{suffix}.png", "hair", VIEW_FRONT, show_singular=True)
        closeup(subset({"upper"}), f"m2_3_upper{suffix}.png", "upper body", VIEW_FRONT, show_singular=True)
        closeup(subset({"skirt"}), f"m2_3_skirt{suffix}.png", "skirt / lower body", VIEW_FRONT, show_singular=True)


def main() -> None:
    args = parse_args()
    out_dir = args.out_root / str(args.budget)
    out_dir.mkdir(parents=True, exist_ok=True)
    work = args.work
    input_dir = work / "input"
    manifest = work / f"manifest_{args.budget}.json"

    print(f"Loading model {args.model}")
    model = load_model(args.model)
    us: UnitSet = build_unit_set(model)
    units = us.units
    print(f"units={len(units)} discarded={len(us.discarded)}")
    print("categories:", dict(Counter(u.category for u in units)))

    allocate_control_points(units, args.budget)
    save_inputs(units, input_dir)
    write_manifest(units, manifest, args.budget, args.quadriflow)

    if not args.skip_blender:
        run_blender(args, input_dir, out_dir, manifest)

    status_path = out_dir / "_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}

    checks = check_all(units, out_dir, status)
    rows = [result_row(u, chk, status.get(u.safe_name, {})) for u, chk in zip(units, checks)]
    agg = aggregate(rows)

    summary = {
        "budget": args.budget,
        "model": str(args.model),
        "num_units": len(units),
        "num_passed": sum(1 for r in rows if r["passed"]),
        "num_failed": sum(1 for r in rows if not r["passed"]),
        "target_points_total": sum(r["target_points"] for r in rows),
        "actual_points_total": sum(r["actual_points"] for r in rows),
        "quad_faces_total": sum(r["quad_faces"] for r in rows),
        "triangle_faces_total": sum(r["triangle_faces"] for r in rows),
        "estimated_patches_total": sum(r["estimated_patches"] for r in rows),
        "groups": agg,
        "discarded": [d.__dict__ for d in us.discarded],
        "face_components": us.face_components,
        "units": rows,
    }
    out_dir.joinpath("_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print_table(rows, agg, args.budget)

    if not args.no_images:
        suffix = "" if args.budget == 5000 else f"_{args.budget}"
        actual_total = sum(r["actual_points"] for r in rows)
        make_images(units, out_dir, args.budget, suffix=suffix, actual_total=actual_total)


if __name__ == "__main__":
    main()
