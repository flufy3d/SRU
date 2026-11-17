#!/usr/bin/env python
"""M2.45：用与 M2.42 实验台**逐位相同的控制笼**重烘一个零件/比例（只改烘焙）。

输出与 `scripts/m2_42_rd.py` 同构的目录：`<out-root>/<variant>/<零件>/<比例>/`
（asset.sru / edge_disp.npz / diag.npz / bake.json），不覆盖 tmp/rd、tmp/rd44。

  python scripts/m2_45_rebake.py --parts 脸皮 --ratios 1.0 0.5 \
      --variant fix --shared --cap-mode patch --diag --out-root tmp/rd45probe
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from sru.asset import bake as bakemod  # noqa: E402
from sru.asset.compile import (  # noqa: E402
    BAKE_LEVEL_FLOORS, BAKE_LEVEL_MAX, CATEGORY_COLOR, apply_level_floors,
)
from sru.asset.format import SruAsset, write_sru  # noqa: E402
from sru.asset.stencil import (  # noqa: E402
    build_stencils, check_patch_geometry, describe_patch_problem, patch_control_points,
)

import m2_42_rd as RD  # noqa: E402
import m2_5_eval as E  # noqa: E402


def build_asset(units, model, cap_mode, shared, diag, budget=5000):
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
    for key, label in (("collapsed", "collapsed"), ("corner_bad", "corner"),
                       ("nonmanifold", "nonmanifold")):
        if report[f"{key}_count"]:
            raise RuntimeError(f"{label}: " + describe_patch_problem(report[key], label))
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
        ctrl_frac_bits=12, control_points=ctrl_q,
        patch_indices=np.zeros((0, 4, 4), dtype=np.int64),
        patch_basis=np.zeros(P, dtype=np.int8), patch_material=mat_ids,
        patch_double_sided=np.array([1 if units[int(patch_unit[i])].double_sided else 0
                                     for i in range(P)], dtype=np.uint8),
        patch_flip=np.zeros(P, dtype=np.uint8),
        patch_texture_slot=np.full(P, -1, dtype=np.int32),
        patch_max_displacement=np.zeros(P, dtype=np.int32),
        materials=materials,
        metadata={"source": "DeepSeek-chan.vrm", "license": "CC BY-NC-SA 4.0",
                  "generator": "scripts/m2_45_rebake.py", "budget": int(budget),
                  "num_units": len(units), "control_points": int(ctrl_q.shape[0]),
                  "patches": int(P)},
        stencil_mode=True, patch_neighbors=st.patch_neighbors,
        patch_row_template=st.patch_row_template.astype(np.int64),
        patch_row_local=st.patch_row_local,
        stencil_weights=[np.asarray(w, dtype=np.int64) for w in st.row_template_weights],
        stencil_slots=[np.asarray(x, dtype=np.int64) for x in (st.row_template_slots or [])],
        stencil_frac_bits=14,
    )
    levels = RD.visible_levels_part(asset)
    vis = np.asarray(getattr(asset, "_vis_edge", np.zeros(P)), dtype=np.int64)
    cat_of_patch = [units[int(i)].category for i in patch_unit]
    levels = apply_level_floors(levels, vis, cat_of_patch, BAKE_LEVEL_FLOORS)
    levels = np.minimum(levels, BAKE_LEVEL_MAX)
    C_all = patch_control_points(V, st)
    t0 = time.time()
    res = bakemod.bake_asset(units, C_all, patch_unit, model, levels=levels,
                             budget=budget, verbose=False, shared_edges=shared,
                             cap_mode=cap_mode, diag_rays=diag)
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
    if shared:
        asset._disp_edge = bakemod.disp_edge_payload(res)
    asset.patch_max_displacement = np.rint(
        np.asarray(res.max_disp_mm, dtype=np.float64) * 1e-3 * 4096).astype(np.int32)
    return asset, res, bake_s, report


def main(argv=None):
    ap = argparse.ArgumentParser(description="M2.45 重烘（笼与 M2.42 逐位相同）")
    ap.add_argument("--parts", nargs="+", required=True)
    ap.add_argument("--ratios", nargs="+", default=["1.0", "0.5"])
    ap.add_argument("--variant", required=True)
    ap.add_argument("--shared", action="store_true")
    ap.add_argument("--cap-mode", choices=["unit", "patch"], default="patch")
    ap.add_argument("--diag", action="store_true")
    ap.add_argument("--out-root", type=Path, default=REPO / "tmp" / "rd45probe")
    ap.add_argument("--model", type=Path, default=RD.DEFAULT_MODEL)
    a = ap.parse_args(argv)

    model = RD.load_model(a.model)
    RD.MODEL_G = model
    all_units = list(RD.build_unit_set(model).units)
    RD.CATS, _cols = E.category_table()

    for spec in a.parts:
        units, kind = RD.select_units(all_units, spec)
        RD.SEL_UNITS_G = units
        RD.PART_G = spec
        RD.UVTEX_G[spec] = E._unit_uv_and_tex(units, model)
        cur_pts, cur_patches, _routes = RD.unit_current_stats(spec, units)
        for ratio in a.ratios:
            r = float(ratio)
            target = max(4, int(round(r * cur_pts)))
            t0 = time.time()
            cage_by_name = {}
            if abs(r - 1.0) < 1e-9:
                v, q, cc, ce, flags = RD.load_existing_cage(units)
                off = 0
                for u in units:
                    d = np.load(RD.CAGE_DIR / f"{u.safe_name}.npz")
                    n = int(np.asarray(d["vertices"]).shape[0])
                    qq = np.asarray(d["quads"], np.int64)
                    cce = (np.asarray(d["cage_comp"], np.int64) if "cage_comp" in d.files
                           else np.zeros(n, np.int64))
                    cee = (np.asarray(d["crease_edges"], np.int64).reshape(-1, 2)
                           if "crease_edges" in d.files else np.zeros((0, 2), np.int64))
                    cage_by_name[u.safe_name] = (v[off:off + n].copy(), qq, cce, cee)
                    off += n
            else:
                built = RD.build_quadsimp_cage(units, target, model=model, ratio=r)
                if built is None:
                    print(f"  !! {spec} {ratio}: 建笼失败")
                    continue
                v, q, cc, cage_rows, ce, uid, floor_reached = built
                flags = {u.safe_name: {"double_sided": True, "pin_boundary": False,
                                       "no_fit": True} for u in units}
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
            cu = RD.make_cage_units(units, cage_by_name, flags)
            cu, fit_stats = RD.fit_units(cu)
            asset, res, bake_s, report = build_asset(cu, model, a.cap_mode, a.shared, a.diag)
            out = a.out_root / a.variant / RD.part_key(spec) / RD.ratio_label(r)
            out.mkdir(parents=True, exist_ok=True)
            write_sru(out / "asset.sru", asset)
            if a.shared and getattr(asset, "_disp_edge", None) is not None:
                np.savez(out / "edge_disp.npz", **asset._disp_edge)
            meta = {"variant": a.variant, "part": spec, "ratio": r,
                    "patches": int(asset.num_patches),
                    "control_points": int(np.asarray(asset.control_points).shape[0]),
                    "cap_mode": a.cap_mode, "shared": bool(a.shared),
                    "bake_seconds": bake_s,
                    "bake_bytes": int(res.total_bytes()),
                    "levels": {int(k): int((res.levels == int(k)).sum())
                               for k in sorted(set(int(x) for x in res.levels))},
                    "stats": RD.jsonable(res.stats),
                    "disp_cap_mm": {"p50": float(np.median(res.probe_cap_mm)),
                                    "p95": float(np.percentile(res.probe_cap_mm, 95)),
                                    "max": float(res.probe_cap_mm.max())},
                    "max_disp_mm": {"p50": float(np.median(res.max_disp_mm)),
                                    "p95": float(np.percentile(res.max_disp_mm, 95)),
                                    "max": float(res.max_disp_mm.max())},
                    "seconds": time.time() - t0}
            if a.diag and res.ray_cls is not None:
                np.savez(out / "diag.npz", ray_cls=res.ray_cls,
                         ray_d16=res.ray_d16.astype(np.float32),
                         patch_cap_mm=res.probe_cap_mm)
                meta["ray_class_frac"] = {
                    str(c): float(np.mean(res.ray_cls == c)) for c in (0, 1, 2, 3)}
            (out / "bake.json").write_text(
                json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
            print(f"  {spec} {ratio} → {out}  片 {asset.num_patches}  "
                  f"烘焙 {bake_s:.1f}s  总 {time.time() - t0:.1f}s  "
                  f"|d| p95 {meta['max_disp_mm']['p95']:.2f} mm", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
