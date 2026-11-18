#!/usr/bin/env python
"""M2.59 C：溟月零件上试 QuadriFlow 建笼（开放边界、多分量的难点）。

一个「分量」= 一个单元里的一个连通分量（由命令行 `--unit <safe_name> --comp <k>` 给，
工具里没有零件名/类别名/分量号）。对每个分量：

  - `existing`：现有笼（`tmp/cage_grid/5000`）里该分量的那一部分（单分量基准）；
  - `quadsimp`：`scripts/m2_52_comp.build_component_cage` 在「与 QuadriFlow 相同
    面片数」附近重建的笼（同片数对照）；
  - `qf`：QuadriFlow 在「现有片数 × 比例」各建一份，`cage_from_quads` 把极限曲面
    贴回原表面、开放边界贴回原边界。

每个笼都走 `m2_52_comp.metric_job` 的同一套单分量度量：7 个取景（`tmp/rd47` 的
零件视角）、轮廓 IoU、深度 p50/p95、颜色、像素反投影残差、位移、烘焙字节。

    python scripts/m2_59_mingyue.py run --unit upper_body_Body_p0 --comp 0 \
        --ratios 1.0 0.7 0.5 0.35 --out tmp/m259_comp/upper_body_Body_p0_0.json

    # 多个分量一次跑（每个 --comp 配一个 --unit）
    python scripts/m2_59_mingyue.py run \
        --pair upper_body_Body_p0:0 lower_body_Body_p1:1 ... --out tmp/m259_comp/all.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sru.asset.parts import build_unit_set, load_model  # noqa: E402

import m2_5_eval as E  # noqa: E402
import m2_42_rd as RD  # noqa: E402
import m2_52_comp as C  # noqa: E402
import m2_59_quadriflow as QF  # noqa: E402


def parse_pair(s):
    unit, _, comp = str(s).rpartition(":")
    if not unit:
        raise SystemExit(f"分量写法应为 <单元>:<分量号>，收到 {s!r}")
    return unit, int(comp)


# --------------------------------------------------------------------------- #
# 单分量度量（与 m2_52_comp.metric_job 同一套，只是笼由调用方给）
# --------------------------------------------------------------------------- #

def metric_from_cage(unit, comp, cage, tag, model, disp_mode="shared",
                     part_dir=None, size=320):
    """单分量度量：`m2_54_audit.audit_component` 的口径（5 视角 320²）。"""
    import m2_54_audit as A

    view = C.UnitView(unit, comp)
    views = A.comp_views(comp.positions, size=size)
    cats, _ = E.category_table()
    uvtex = E._unit_uv_and_tex([view], model)
    RD.CATS = cats
    RD.UVTEX_G["comp"] = uvtex
    RD.MODEL_G = model
    RD.SEL_UNITS_G = [view]
    RD.PART_G = "comp"
    RD.COLOR_MODE_G = "nearest"
    RD.COLOR_SAMPLE_G = "base"
    v = np.asarray(cage["vertices"], np.float64)
    q = np.asarray(cage["quads"], np.int64).reshape(-1, 4)
    cc = np.asarray(cage.get("cage_comp", np.full(len(v), int(comp.index))), np.int64)
    ce = np.asarray(cage.get("crease_edges", np.zeros((0, 2), np.int64)), np.int64)
    cu = RD.make_cage_units([view], {unit.safe_name: (v, q, cc, ce)},
                            {unit.safe_name: {"double_sided": True,
                                              "pin_boundary": False, "no_fit": True}})
    cu, _fit = RD.fit_units(cu)
    asset, meta = RD.build_subset_asset(cu, model, disp_mode=disp_mode)
    ref_dir = Path(part_dir or (REPO / "tmp" / "m259_comp" / "_ref_audit"))
    rec, _panels = A.audit_component(
        asset, unit, comp, np.arange(len(q), dtype=np.int64), q, views, cats,
        model, ref_dir / f"s{int(size)}" / RD.part_key(f"{unit.safe_name}#{int(comp.index)}"),
        want_images=False)
    st = QF.quad_mesh_stats(v, q, comp.positions, comp.triangles)
    rec.update({
        "tag": tag, "points": int(len(v)), "quads": int(len(q)),
        "orig_verts": int(len(comp.positions)),
        "orig_tris": int(len(comp.triangles)),
        "cage_mesh": {k: vv2 for k, vv2 in st.items() if k != "irregular_ids"},
        "bake_bytes": int(meta["bake_bytes"]),
        "bake_levels": meta["levels"],
        "geom": RD.bidirectional_distance(cu, n_samples=8),
        "disp": RD.displacement_stats(
            meta["bake_result"], cu,
            np.concatenate([np.full(len(x.quads), i, np.int64)
                            for i, x in enumerate(cu)]),
            RD.bakemod._fit_caps(budget=5000))})
    return RD.jsonable(rec)


# --------------------------------------------------------------------------- #
# 建笼
# --------------------------------------------------------------------------- #

def run_pairs(pairs, ratios, out_path, model_path=C.DEFAULT_MODEL, blender=None,
              disp_mode="shared", verbose=True, save_cages=True,
              cage_dir=None):
    model = load_model(model_path)
    units = {u.safe_name: u for u in build_unit_set(model).units}
    cage_dir = Path(cage_dir or (REPO / "tmp" / "m259_comp" / "cages"))
    jobs, meta = [], []
    for unit_name, ci in pairs:
        u = units.get(unit_name)
        if u is None:
            raise SystemExit(f"模型里没有单元 {unit_name!r}")
        comp = next((c for c in u.components if int(c.index) == int(ci)), None)
        if comp is None:
            raise SystemExit(f"{unit_name} 里没有分量 {ci}")
        npz = C.CAGE_DIR / f"{unit_name}.npz"
        cur = C.comp_current(npz).get(int(ci), {})
        cur_q = int(cur.get("quads", 0))
        cur_p = int(cur.get("points", 0))
        if cur_q <= 0:
            raise SystemExit(f"{unit_name}#{ci} 在现有笼里没有四边形")
        for r in ratios:
            target = max(4, int(round(float(r) * cur_q)))
            jobs.append({"name": f"{unit_name}#{ci}@{r:g}",
                         "vertices": np.asarray(comp.positions, np.float64),
                         "triangles": np.asarray(comp.triangles, np.int64),
                         "target_faces": target, "preserve_boundary": True})
            meta.append({"unit": unit_name, "comp": int(ci), "ratio": float(r),
                         "target_faces": target, "current_quads": cur_q,
                         "current_points": cur_p})
    t0 = time.time()
    recs = QF.quadriflow_batch(jobs, blender=blender, verbose=verbose)
    if verbose:
        print(f"[qf] {len(recs)} 个作业，{time.time() - t0:.1f}s", flush=True)

    out = {"model": str(model_path), "ratios": [float(r) for r in ratios],
           "pairs": [list(p) for p in pairs], "components": {}}
    for m, rec in zip(meta, recs):
        key = f"{m['unit']}#{m['comp']}"
        crec = out["components"].setdefault(key, {
            "unit": m["unit"], "comp": m["comp"],
            "current_points": m["current_points"],
            "current_quads": m["current_quads"], "runs": []})
        u = units[m["unit"]]
        comp = next(c for c in u.components if int(c.index) == m["comp"])
        crec.setdefault("input_topology",
                        QF.mesh_topology_stats(comp.positions, comp.triangles))
        item = {"ratio": m["ratio"], "target_faces": m["target_faces"],
                "status": rec.get("status"), "reason": rec.get("reason", ""),
                "quadriflow": {k: v for k, v in rec.items()
                               if k not in ("vertices", "faces")}}
        u = units[m["unit"]]
        comp = next(c for c in u.components if int(c.index) == m["comp"])
        if rec.get("status") == "ok" or rec.get("is_all_quads"):
            usable = True
            item["usable"] = True
            item["face_deviation"] = rec.get("face_deviation")
            bnd_raw = QF.boundary_deviation(rec["vertices"], rec["faces"],
                                            comp.positions, comp.triangles)
            V, Qm, st = QF.cage_from_quads(rec["vertices"], rec["faces"],
                                           comp.positions, comp.triangles)
            item["boundary_raw"] = bnd_raw
            item["boundary_fitted"] = st["boundary"]
            item["cage"] = {k: vv for k, vv in st.items() if not isinstance(vv, np.ndarray)}
            item["cage"]["points"] = int(len(V))
            item["cage"]["quads"] = int(len(Qm))
            item["patch_check"] = QF.patch_check(V, Qm)
            cage_dir.mkdir(parents=True, exist_ok=True)
            cpath = cage_dir / f"{key}@{m['ratio']:g}.npz"
            np.savez(cpath, vertices=V, quads=Qm,
                     cage_comp=np.full(len(V), m["comp"], np.int64))
            item["cage_npz"] = str(cpath)
            if verbose:
                print(f"  {key} @{m['ratio']:g}: {rec['face_count']} 面 -> "
                      f"{len(V)} 点 / {len(Qm)} 片，边界点 "
                      f"{bnd_raw.get('boundary_vertices', 0)}"
                      f"/{bnd_raw.get('boundary_vertices_orig', 0)}，"
                      f"偏 {bnd_raw.get('boundary_dev_max_mm', 0):.2f} mm", flush=True)
        crec["runs"].append(item)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(RD.jsonable(out), indent=1, ensure_ascii=False),
                              encoding="utf-8")
    return out


def add_metrics(cages_path, out_path, model_path=C.DEFAULT_MODEL, blender=None,
                disp_mode="shared", only=None, verbose=True, size=320):
    """对 `run` 的结果逐笼做单分量度量，并补 existing / quadsimp 同片数对照。"""
    d = json.loads(Path(cages_path).read_text(encoding="utf-8"))
    model = load_model(model_path)
    units = {u.safe_name: u for u in build_unit_set(model).units}
    t0 = time.time()
    for key, crec in d["components"].items():
        if only and key not in only:
            continue
        unit_name, ci = crec["unit"], int(crec["comp"])
        u = units[unit_name]
        comp = next(c for c in u.components if int(c.index) == ci)
        npz = C.CAGE_DIR / f"{unit_name}.npz"
        # existing 基准
        ev, eq, ecc, ece = C.comp_existing_geometry(npz, ci)
        try:
            rec = metric_from_cage(u, comp, {"vertices": ev, "quads": eq,
                                             "cage_comp": ecc, "crease_edges": ece},
                                   "existing", model, disp_mode=disp_mode,
                                   size=size)
        except Exception as exc:
            crec["existing_error"] = f"{type(exc).__name__}: {exc}"
            rec = None
        crec["metrics"] = crec.get("metrics", [])
        if rec is not None:
            crec["metrics"] = [x for x in crec["metrics"]
                               if x["tag"] != "existing"] + [rec]
            if verbose:
                print(f"  {key} existing: {rec['points']}/{rec['quads']} IoU "
                      f"{rec['iou_mean']:.3f} r95 {rec['resid_p95_mm']:.2f} "
                      f"{time.time() - t0:.0f}s", flush=True)
        for item in crec["runs"]:
            if "cage_npz" not in item:
                continue
            u2, r = u, item["ratio"]
            cache = Path(item["cage_npz"])
            if not cache.exists():
                item["metric_error"] = f"缺缓存的四边形笼 {cache}"
                continue
            z = np.load(cache)
            V, Qm = np.asarray(z["vertices"]), np.asarray(z["quads"], np.int64)
            try:
                rec = metric_from_cage(u, comp, {"vertices": V, "quads": Qm,
                                                 "cage_comp": np.full(len(V), ci),
                                                 "crease_edges": np.zeros((0, 2), np.int64)},
                                       f"qf@{r:g}", model, disp_mode=disp_mode,
                                       size=size)
            except Exception as exc:
                item["metric_error"] = f"{type(exc).__name__}: {exc}"
                if verbose:
                    print(f"  {key} qf@{r:g}: 度量失败 {item['metric_error']}", flush=True)
                rec = None
            item["metrics"] = [rec] if rec is not None else []
            # quadsimp 在相同面片数附近
            ratio_eq = float(len(Qm)) / max(crec["current_quads"], 1)
            b = C.build_component_cage(u, comp, ratio_eq, model,
                                       cur_points=crec["current_points"])
            if b is not None:
                try:
                    rec2 = metric_from_cage(u, comp, b, f"quadsimp@{r:g}", model,
                                            disp_mode=disp_mode, size=size)
                    item["quadsimp_ratio"] = ratio_eq
                    item["metrics"].append(rec2)
                except Exception as exc:
                    item["quadsimp_error"] = f"{type(exc).__name__}: {exc}"
            if verbose:
                print(f"  {key} qf@{r:g}: {len(V)}/{len(Qm)} "
                      f"{('IoU %.3f r95 %.2f' % (rec['iou_mean'], rec['resid_p95_mm'])) if rec else '失败'}"
                      f"  ({time.time() - t0:.0f}s)", flush=True)
    Path(out_path).write_text(json.dumps(RD.jsonable(d), indent=1, ensure_ascii=False),
                              encoding="utf-8")
    return d


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv=None):
    ap = argparse.ArgumentParser(description="M2.59 溟月分量 QuadriFlow 对照")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run")
    r.add_argument("--pair", nargs="+", required=True,
                   help="<单元 safe_name>:<分量号>，可给多个")
    r.add_argument("--ratios", nargs="+", type=float, default=[1.0, 0.7, 0.5, 0.35])
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--model", type=Path, default=C.DEFAULT_MODEL)
    r.add_argument("--blender", default=None)

    m = sub.add_parser("metric")
    m.add_argument("--cages", type=Path, required=True)
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--only", nargs="*", default=None)
    m.add_argument("--model", type=Path, default=C.DEFAULT_MODEL)
    m.add_argument("--disp-mode", default="shared", choices=["zero", "shared"])
    m.add_argument("--backend", default="cpu", choices=["cpu", "cuda"])
    m.add_argument("--size", type=int, default=320)

    a = ap.parse_args(argv)
    if a.cmd == "run":
        pairs = [parse_pair(x) for x in a.pair]
        run_pairs(pairs, a.ratios, a.out, a.model, a.blender)
        return 0
    if a.cmd == "metric":
        if a.backend == "cuda":
            from sru import xp
            print("backend", xp.set_backend("cuda"), flush=True)
        add_metrics(a.cages, a.out, a.model, disp_mode=a.disp_mode, only=a.only,
                    size=a.size)
        return 0
    raise SystemExit("未知子命令")


if __name__ == "__main__":
    raise SystemExit(main())
