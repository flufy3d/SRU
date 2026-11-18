#!/usr/bin/env python
"""M2.61 Spot：粗 QuadriFlow 网格 + 误差驱动的局部细分（3-refinement 全四边形模板）。

流水线与 M2.57 / M2.59 / M2.60 完全同一套评估口径（`scripts/m2_57_eval.py`，
16 视角 + 两个特写、512²、同一份参考缓存）；建笼 / 编译 / 部位分布 / 对照图复用
`scripts/m2_60_spot.py` 的函数（import，不改它）。

    python scripts/m2_61_spot.py --build --targets 180 244 300 400 --starts 80 120 160
    python scripts/m2_61_spot.py --compile --eval
    python scripts/m2_61_spot.py --images --best r120_244
    python scripts/m2_61_spot.py --table

产物在 `tmp/spot/`（已忽略）：`r_<起点>_raw.npz`（QuadriFlow 粗网格）、
`h_r<起点>_<片数>_cage.npz` / `h_r<起点>_<片数>.sru`、`r_rows.json`、`r_trace.json`。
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

import m2_61_refine as RF       # noqa: E402
import m2_59_quadriflow as QF   # noqa: E402
import m2_57_eval as E57        # noqa: E402
import m2_60_spot as S60        # noqa: E402
from sru.asset import generic   # noqa: E402

SPOT = S60.SPOT
TRI_OBJ, TEX = S60.TRI_OBJ, S60.TEX
ROWS = SPOT / "r_rows.json"
TRACE = SPOT / "r_trace.json"
TARGETS = [180, 244, 300, 400]


def jable(o):
    return QF._jsonable(o)


# --------------------------------------------------------------------------- #
# 起点：QuadriFlow 粗网格
# --------------------------------------------------------------------------- #

def quadriflow_start(obj, n0, verbose=True):
    """一份粗的均匀四边形网格（缓存在 tmp/spot/r_<n0>_raw.npz）。"""
    p = SPOT / f"r_{n0}_raw.npz"
    if p.exists():
        z = np.load(p)
        return np.asarray(z["vertices"], np.float64), np.asarray(z["quads"], np.int64), \
            {"cached": True, "faces": int(len(z["quads"]))}
    rec = QF.quadriflow_batch(
        [{"name": f"spot_r{n0}", "vertices": obj.positions, "triangles": obj.triangles,
          "target_faces": int(n0), "preserve_boundary": True}], verbose=verbose)[0]
    if rec.get("status") != "ok":
        raise SystemExit(f"QuadriFlow {n0} 失败：{rec.get('reason')}")
    v = np.asarray(rec["vertices"], np.float64)
    q = np.asarray(rec["faces"], np.int64).reshape(-1, 4)
    np.savez(p, vertices=v, quads=q)
    return v, q, {"cached": False, "faces": int(len(q)),
                  "target": int(n0), "deviation": float(rec.get("face_deviation", 0.0))}


# --------------------------------------------------------------------------- #
# 误差驱动的细分循环
# --------------------------------------------------------------------------- #

def pick_marks(v, q, err, target, round_frac=(0.01, 1.0)):
    """反解标记比例：预测片数 ≤ target，且在可行解里取标记最多的那个。"""
    nf = len(q)
    if target <= nf:
        return None, nf
    lo, hi = round_frac
    best = None
    for frac in np.linspace(hi, lo, 60):
        thr = float(np.quantile(err, 1.0 - frac))
        sel = err >= thr
        if not sel.any():
            continue
        marked = np.zeros(len(v), bool)
        marked[q[sel].ravel()] = True
        pred = RF.predict_faces(q, marked)
        if pred > target:
            continue
        if best is None or pred > best[0]:
            best = (pred, marked)
    if best is None:
        return None, nf
    return best[1], best[0]


def region_err_table(v, q, err, obj):
    cen = v[q].mean(1)
    lab = S60.region_labels(cen, obj.bbox_min, obj.bbox_max)
    out = {}
    for k in ("horn", "ear", "head", "body", "leg", "hoof"):
        m = lab == k
        out[k] = {"faces": int(m.sum()),
                  "err_p50": float(np.median(err[m])) if m.any() else 0.0,
                  "err_p95": float(np.percentile(err[m], 95)) if m.any() else 0.0,
                  "share_of_total_err": float(err[m].sum() / max(err.sum(), 1e-9))}
    # 误差最大的 20% 面片落在哪些部位
    thr = float(np.quantile(err, 0.8))
    sel = err >= thr
    out["top20_share"] = {k: float((lab[sel] == k).mean()) for k in
                          ("horn", "ear", "head", "body", "leg", "hoof")}
    return out


def run_start(n0, targets, obj, relax_iters=0, fit_iters=8, err_n=8, verbose=True):
    """一个起点跑完所有目标片数，返回 (rows, trace)。

    每一轮的「当前笼」都是 `cage_from_quads` 拟合过的控制笼（极限曲面贴回原曲面），
    误差也在这个笼上量——与最后编译的资产是同一个对象，不是未拟合的中间产物。
    """
    v, q, info = quadriflow_start(obj, n0, verbose=verbose)
    V, Qc, fitst = QF.cage_from_quads(v, q, obj.positions, obj.triangles)
    trace = [{"faces": int(len(Qc)), "points": int(len(V)), "stage": "start", "round": 0,
              "err_max_mm": None, "err_p95_mm": None}]
    rows, traces = [], []
    for tgt in sorted(int(t) for t in targets):
        rnd = 0
        while len(Qc) < tgt:
            fb = RF.face_errors(V, Qc, obj.positions, obj.triangles, n=err_n)
            err = fb["err"]
            marked, pred = pick_marks(V, Qc, err, tgt)
            if marked is None or pred <= len(Qc):
                break
            rnd += 1
            v2, q2, _hn, st = RF.refine(V, Qc, marked)
            V2, Qc2, fitst = QF.cage_from_quads(v2, q2, obj.positions, obj.triangles)
            V, Qc = V2, Qc2
            fb2 = RF.face_errors(V, Qc, obj.positions, obj.triangles, n=err_n)
            dq = RF.quad_quality(V, Qc)
            traces.append({"start": int(n0), "round": rnd, "faces": int(len(Qc)),
                           "points": int(len(V)), "patterns": st["pattern_hist"],
                           "split_edges": st["split_edges"],
                           "err_max_mm": float(fb2["err"].max()),
                           "err_p95_mm": float(np.percentile(fb2["err"], 95)),
                           "quality": dq,
                           "regions": region_err_table(V, Qc, fb2["err"], obj),
                           "limit_residual_p95_mm": fitst.get("limit_residual_p95_mm")})
            trace.append({"faces": traces[-1]["faces"], "points": traces[-1]["points"],
                          "round": rnd, "stage": "refine",
                          "err_max_mm": traces[-1]["err_max_mm"],
                          "err_p95_mm": traces[-1]["err_p95_mm"]})
            if verbose:
                print(f"  [{n0}->{tgt}] round {rnd}: {len(Qc)} 片 {len(V)} 点  "
                      f"err p95 {traces[-1]['err_p95_mm']:.1f} mm  "
                      f"max {traces[-1]['err_max_mm']:.1f}  aspect95 {dq['aspect_p95']:.2f}  "
                      f"val {dq['valence_hist']}  {fitst.get('limit_residual_p95_mm', 0):.1f} mm",
                      flush=True)
            if rnd > 40:
                break
        tag = f"r{n0}_{len(Qc)}"
        cs = QF.quad_mesh_stats(V, Qc, obj.positions, obj.triangles)
        cs.pop("irregular_ids", None)
        st = dict(cs)
        st["regions"] = S60.region_counts(V, Qc, obj.bbox_min, obj.bbox_max)
        st["points"] = int(len(V))
        st["quads"] = int(len(Qc))
        np.savez(SPOT / f"h_{tag}_cage.npz", vertices=V, quads=Qc,
                 stats=np.array([json.dumps(jable(st), ensure_ascii=False)]))
        QO_WRITE(SPOT / f"h_{tag}_prefit.obj", V, Qc, tag)
        rows.append({"route": "local_refine", "start": int(n0), "target": int(tgt),
                     "prefit_faces": int(len(Qc)), "faces": int(len(Qc)),
                     "points": int(len(V)), "refine_rounds": rnd,
                     "prefit_stats": {k: cs.get(k) for k in
                                      ("irregular", "valence_hist", "aspect_p50",
                                       "aspect_p95", "aspect_gt2", "dihedral_p50_deg",
                                       "dihedral_gt90", "regions")},
                     "fit": {k: cs.get(k) for k in
                             ("irregular", "aspect_p50", "aspect_p95", "aspect_gt2",
                              "dihedral_p50_deg", "dihedral_gt90", "regions",
                              "limit_residual_p50_mm", "limit_residual_p95_mm")},
                     "tag": tag})
        if verbose:
            print(f"[{n0}->{tgt}] {len(Qc)} 片 / {len(V)} 点  "
                  f"I 价 {rows[-1]['fit']['irregular']}  "
                  f"aspect {rows[-1]['fit']['aspect_p95']:.2f}  "
                  f">90° {100 * (rows[-1]['fit']['dihedral_gt90'] or 0):.1f}%", flush=True)
    return rows, {"start": int(n0), "faces0": int(info.get("faces", 0)),
                  "q0": info, "trace": trace, "rounds": traces}


def QO_WRITE(path, V, Q, tag):
    import m2_60_quadops as QO
    QO.write_quad_obj(path, V, Q, header=f"M2.61 {tag} (fitted cage)")


# --------------------------------------------------------------------------- #
# 表
# --------------------------------------------------------------------------- #

def table(rows, ev, extra=()):
    lines = ["| 起点 | 目标 | 片 | 点 | 轮 | 非规则点 | 价数 | 长宽比 p95 | 二面角>90° | "
             "IoU 均/最差 | 深度 p95 | 曲面 p95 | 颜色 1px | 色点 | 过线 |",
             "|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---:|---:|---|"]
    for r in sorted(rows, key=lambda x: (x["start"], x["faces"])):
        e = ev.get(f"h_{r['tag']}")
        if not e:
            continue
        fs = r.get("fit") or {}
        val = fs.get("valence_hist") or r.get("prefit_stats", {}).get("valence_hist") or {}
        lines.append(
            f"| {r['start']} | {r['target']} | **{e['patches']}** | {e['control_points']} | "
            f"{r.get('refine_rounds')} | {fs.get('irregular')} | "
            f"{', '.join(f'{k}:{v}' for k, v in sorted(val.items()))} | "
            f"{fs.get('aspect_p95', 0):.2f} | {100 * (fs.get('dihedral_gt90') or 0):.1f}% | "
            f"{e['iou_mean']:.4f}/{e['iou_worst']:.4f} | "
            f"{e['depth_p95']:.1f} mm | {e['surface_p95']:.1f} | "
            f"{e['color_1px']:.2f} | {e['color_dots']:.0f} | "
            f"**{'是' if e['pass'] else '否'}** |")
    for name, e in extra:
        lines.append(f"| {name} | | {e['patches']} | {e['control_points']} | | | | | | "
                     f"{e['iou_mean']:.4f}/{e['iou_worst']:.4f} | {e['depth_p95']:.1f} mm | "
                     f"{e['surface_p95']:.1f} | {e['color_1px']:.2f} | "
                     f"{e['color_dots']:.0f} | **{'是' if e['pass'] else '否'}** |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="M2.61 Spot 局部细分建笼")
    ap.add_argument("--starts", nargs="+", type=int, default=[80, 120, 160])
    ap.add_argument("--targets", nargs="+", type=int, default=TARGETS)
    ap.add_argument("--relax", type=int, default=0, help="切向松弛迭代次数")
    ap.add_argument("--fit-iters", type=int, default=8)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--nodisp", action="store_true", help="关位移再评估一遍（只对最好的资产）")
    ap.add_argument("--images", action="store_true")
    ap.add_argument("--best", default="r120_244")
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args(argv)

    t0 = time.time()
    obj = generic.load_obj(TRI_OBJ, TEX)
    rows, traces = [], []
    if ROWS.exists():
        rows = json.loads(ROWS.read_text(encoding="utf-8"))
    if TRACE.exists():
        traces = json.loads(TRACE.read_text(encoding="utf-8"))

    if a.build:
        for n0 in a.starts:
            rs, tr = run_start(n0, a.targets, obj, relax_iters=a.relax,
                               fit_iters=a.fit_iters)
            tags = {r["tag"] for r in rs}
            rows = [r for r in rows if r.get("tag") not in tags] + rs
            starts = {t["start"] for t in traces}
            traces = [t for t in traces if t.get("start") not in starts] + [tr]
            ROWS.write_text(json.dumps(jable(rows), indent=1, ensure_ascii=False),
                            encoding="utf-8")
            TRACE.write_text(json.dumps(jable(traces), indent=1, ensure_ascii=False),
                             encoding="utf-8")
            print(f"[rows] {len(rows)} 行 -> {ROWS}  ({time.time() - t0:.0f}s)", flush=True)

    if a.compile:
        rows = S60.compile_all(rows)
        ROWS.write_text(json.dumps(jable(rows), indent=1, ensure_ascii=False),
                        encoding="utf-8")

    ev = {}
    if a.eval:
        ev = S60.eval_new(rows, do_eval=True)
        (SPOT / "r_eval_rows.json").write_text(
            json.dumps(jable(ev), indent=1, ensure_ascii=False), encoding="utf-8")
    elif (SPOT / "r_eval_rows.json").exists():
        ev = json.loads((SPOT / "r_eval_rows.json").read_text(encoding="utf-8"))

    if a.nodisp:
        # 位移贴图贡献：同一份资产关掉位移再评估（m2_57_eval 的 measure 自带 _nodisp）
        S60.own_ref_cache()
        p = SPOT / f"h_{a.best}.sru"
        out = SPOT / "r_nodisp.json"
        E57.run([str(p)], out_json=out, do_images=False)
        d = json.loads(out.read_text(encoding="utf-8"))
        rec = d["assets"][0]
        agg = rec["agg"]
        print(json.dumps({"asset": a.best,
                          "iou_mean": agg.get("iou_mean"),
                          "iou_nodisp_mean": agg.get("iou_nodisp_mean"),
                          "iou_worst": agg.get("iou_worst"),
                          "iou_nodisp_worst": agg.get("iou_nodisp_worst"),
                          "depth_p95": agg.get("depth_p95_mean"),
                          "depth_p95_nodisp": agg.get("depth_p95_nodisp_mean")},
                         indent=1, ensure_ascii=False))

    if a.table:
        extra = [("QuadriFlow 244（M2.59）", e) for e in
                 S60.load_existing_curves() if e.get("target") == 244]
        ideal = [e for e in S60.load_existing_curves() if e.get("label") == "ideal"]
        if ideal:
            extra.append(("理想笼 244（M2.59）", ideal[0]))
        txt = table(rows, ev, extra)
        (SPOT / "r_table.md").write_text(txt + "\n", encoding="utf-8")
        print(txt)

    if a.images:
        panels = [("QuadriFlow 244", str(SPOT / "q_244.sru")),
                  (f"M2.61 {a.best}", str(SPOT / f"h_{a.best}.sru")),
                  ("理想笼 244", str(SPOT / "spot_ideal180.sru"))]
        S60.make_images([("M2.61 局部细分", panels)], doc_prefix="m2_61")
    print(f"done {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
