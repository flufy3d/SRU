#!/usr/bin/env python
"""M2.60 Spot：规则布局 + 非均匀密度的建笼（A / B / C 三条路线）。

背景（M2.57 / M2.59 的结论）：
- 理想控制笼 244 片就过 M2.57 的四条判据，它的布局规则但密度不均匀（头/角/耳/蹄密）；
- 三角配对 + 弦收缩（quadsimp）要 583 片才过，弦收缩在 393 点停住；
- QuadriFlow 均匀密度的规则布局几何/深度/颜色都更好，但轮廓差，1210 片才过。

本脚本在同一套评估口径（`scripts/m2_57_eval.py`）下测三条路线：

A. **干净四边形网格上的弦收缩**：输入 `spot_quadrangulated.obj`（2928 个规则四边形，
   顶点与原三角网格逐位相同）。整条弦收缩到 120/180/244/300/400 面。
   - `--priority qem`：与 `quadsimp` 相同的代价（合并组的均方根曲面偏差 / 省下的面数）；
   - `--priority adaptive`：再乘一个轮廓敏感项 `1 + (横档长度 / 局部特征尺寸)²`
     （特征尺寸 = 到「图距离 > 5 的最近顶点」的距离的一半；薄处/突出物小）。
B. **通用版本**：QuadriFlow 先出 1200/2000/3000 面的密规则四边形网格，再用 A 的弦收缩。
C. **局部收缩**：在规则网格上只收缩一条弦上代价低的一截，两端各留一个退化四边面
   `[a,b,c,c]`（规范 13.6），让密度可以在区域之间变化（身体疏、角/耳/蹄密）。
   代价门槛 τ 逐轮放大（与 `quadsimp.simplify_group` 同一套节奏）。

不修改 `sru/` 与已有脚本；新代码只在 `scripts/m2_60_*.py` 与 `tests/test_m2_60_*.py`。

    python scripts/m2_60_spot.py --route a --targets 120 180 244 300 400
    python scripts/m2_60_spot.py --route b --targets 244
    python scripts/m2_60_spot.py --route c --targets 244
    python scripts/m2_60_spot.py --eval-all --images
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import m2_60_quadops as QO                     # noqa: E402
import m2_59_quadriflow as QF                  # noqa: E402
import m2_57_eval as E57                       # noqa: E402
from sru.asset import generic                  # noqa: E402

SPOT = REPO / "tmp" / "spot"
TRI_OBJ = Path("D:/Projects/models-public/spot/spot/spot_triangulated.obj")
QUAD_OBJ = Path("D:/Projects/models-public/spot/spot/spot_quadrangulated.obj")
TEX = Path("D:/Projects/models-public/spot/spot/spot_texture.png")
DOC_IMG = REPO / "docs" / "images"
CRIT = {"iou_mean": 0.98, "iou_worst": 0.97, "depth_p95_rel": 0.007,
        "color_mae_1px": 2.5, "color_dots": 200.0}


def jable(o):
    return QF._jsonable(o)


# --------------------------------------------------------------------------- #
# 输入：规则四边形网格映射到与三角网格相同的归一化 / 焊接编号
# --------------------------------------------------------------------------- #

def load_inputs():
    """返回 (obj, v_quad, q_quad)；v_quad 与 obj.positions 同一套编号。"""
    from scipy.spatial import cKDTree
    obj = generic.load_obj(TRI_OBJ, TEX)
    vr, q = QO.read_quad_obj(QUAD_OBJ)
    vn = (vr - np.asarray(obj.center)[None, :]) * float(obj.scale)
    tree = cKDTree(obj.positions)
    d, idx = tree.query(vn, k=1)
    if float(d.max()) > 1e-5:
        raise SystemExit(f"四边形顶点无法对齐到三角网格（最大偏差 {d.max():.2e} m）")
    idx = np.asarray(idx, np.int64)
    if len(np.unique(idx)) != len(idx):
        raise SystemExit("四边形顶点映射有重复（顶点数不一致）")
    return obj, np.asarray(obj.positions, np.float64), idx[q]


# --------------------------------------------------------------------------- #
# 部位划分（只用于报告，不进入工具逻辑）
# --------------------------------------------------------------------------- #

def region_labels(centroids, bbox_min, bbox_max):
    """按包围盒粗分：horn / ear / head / hoof / leg / body。"""
    c = np.asarray(centroids, np.float64)
    d = np.asarray(bbox_max) - np.asarray(bbox_min)
    tz = (c[:, 2] - bbox_min[2]) / max(d[2], 1e-9)       # 0 = 头端（-z）
    ty = (c[:, 1] - bbox_min[1]) / max(d[1], 1e-9)       # 0 = 脚底
    tx = np.abs(c[:, 0]) / max(0.5 * d[0], 1e-9)
    lab = np.full(len(c), "body", dtype=object)
    hoof = ty < 0.10
    leg = (ty < 0.42) & ~hoof
    lab[leg] = "leg"
    lab[hoof] = "hoof"
    head = tz < 0.30
    lab[head] = "head"
    quoted = head & (ty > 0.62) & (tx > 0.55)
    lab[quoted] = "ear"
    horn = head & (ty > 0.84)
    lab[horn] = "horn"
    return lab


def region_counts(v, q, bbox_min, bbox_max):
    q = np.asarray(q, np.int64)
    cen = np.asarray(v)[q].mean(1)
    lab = region_labels(cen, bbox_min, bbox_max)
    out = {}
    for k in ("horn", "ear", "head", "body", "leg", "hoof"):
        out[k] = int((lab == k).sum())
    out["_frac"] = {k: round(out[k] / max(len(q), 1), 4) for k in out}
    return out


# --------------------------------------------------------------------------- #
# 笼：拟合 + 编译
# --------------------------------------------------------------------------- #

def cage_stats(v, q, obj):
    st = QF.quad_mesh_stats(v, q, obj.positions, obj.triangles)
    st.pop("irregular_ids", None)
    st["regions"] = region_counts(v, q, obj.bbox_min, obj.bbox_max)
    return st


def fit_cage(v, q, obj, tag):
    """纯四边形 -> 控制笼（极限曲面贴回原曲面），存 tmp/spot/h_<tag>_cage.npz。"""
    V, Qc, st = QF.cage_from_quads(v, q, obj.positions, obj.triangles)
    st.pop("irregular_ids", None)
    st["regions"] = region_counts(V, Qc, obj.bbox_min, obj.bbox_max)
    st["points"] = int(len(V))
    st["quads"] = int(len(Qc))
    np.savez(SPOT / f"h_{tag}_cage.npz", vertices=V, quads=Qc,
             stats=np.array([json.dumps(jable(st), ensure_ascii=False)]))
    QO.write_quad_obj(SPOT / f"h_{tag}_prefit.obj", v, q, header=f"M2.60 {tag} (pre-fit)")
    return V, Qc, st


def compile_cage(V, Qc, obj, tag, verbose=False):
    t0 = time.time()
    out = SPOT / f"h_{tag}.sru"
    asset, _o, meta = QF.compile_quad_cage(
        TRI_OBJ, V, Qc, TEX, out=out, disp_edge="shared", level=32,
        cap_max_mm=48.0, same_face_hits=False, verbose=verbose,
        source_note="Keenan Crane model repository, public domain",
        generator="scripts/m2_60_spot")
    meta["compile_s"] = round(time.time() - t0, 1)
    meta["tag"] = tag
    (SPOT / f"h_{tag}_compile.json").write_text(
        json.dumps(jable(meta), indent=1, ensure_ascii=False), encoding="utf-8")
    return out, meta


# --------------------------------------------------------------------------- #
# 路线 A / B / C
# --------------------------------------------------------------------------- #

def route_a(targets, priority="adaptive", alpha=1.0, tag_prefix="a", verbose=True):
    """规则四边形网格上的整条弦收缩。"""
    obj, v, q = load_inputs()
    qv = QO.quadrics_for(v, obj.positions, obj.triangles)
    ff = None
    if priority == "adaptive":
        fs = QO.feature_size(obj.positions, obj.triangles)
        ff = QO.FeatureField(obj.positions, fs)
    rows = []
    fcount = len(q)
    for tgt in sorted(targets, reverse=True):
        t0 = time.time()
        vv, qq, st = QO.simplify_chords(v, q, qv, int(tgt), ff=ff,
                                        alpha=alpha, verbose=verbose,
                                        mode=("rel" if priority == "adaptive" else "qem"))
        st = dict(st)
        st.pop("applied", None)
        tag = f"{tag_prefix}{len(qq)}"
        cs = cage_stats(vv, qq, obj)
        V, Qc, fitst = fit_cage(vv, qq, obj, tag)
        row = {"route": tag_prefix, "priority": priority, "target": int(tgt),
               "prefit_faces": int(len(qq)), "faces": int(len(Qc)),
               "points": int(len(V)),
               "collapse": {k: st[k] for k in ("rounds", "chords", "self_cross", "open",
                                               "reasons", "start_faces", "end_faces")},
               "prefit_stats": {k: cs.get(k) for k in
                                ("irregular", "valence_hist", "aspect_p50", "aspect_p95",
                                 "aspect_gt2", "dihedral_p50_deg", "dihedral_gt90",
                                 "regions", "boundary_edges", "nonmanifold_edges")},
               "fit": {k: fitst.get(k) for k in
                       ("irregular", "aspect_p50", "aspect_p95", "aspect_gt2",
                        "dihedral_p50_deg", "dihedral_gt90", "regions",
                        "limit_residual_p50_mm", "limit_residual_p95_mm")},
               "collapse_s": round(time.time() - t0, 1), "tag": tag}
        rows.append(row)
        if verbose:
            print(f"[A:{priority}] target {tgt} -> {len(Qc)} 片 / {len(V)} 点  "
                  f"{row['collapse_s']}s  aspect {row['prefit_stats']['aspect_p95']:.2f}  "
                  f">90° {100 * (row['prefit_stats']['dihedral_gt90'] or 0):.1f}%", flush=True)
    return rows


def route_b(targets, dense=(1200, 2000, 3000), alpha=1.0, tag_prefix="b",
            jobs_chunk=3, verbose=True):
    """QuadriFlow 密网格 + 整条弦收缩。"""
    obj = generic.load_obj(TRI_OBJ, TEX)
    recs = QF.quadriflow_batch(
        [{"name": f"spot_d{n}", "vertices": obj.positions, "triangles": obj.triangles,
          "target_faces": int(n), "preserve_boundary": True} for n in dense],
        verbose=verbose)
    fs = QO.feature_size(obj.positions, obj.triangles, min_graph=8, k=300)
    ff = QO.FeatureField(obj.positions, fs) if alpha is not None else None
    rows = []
    for n, rec in zip(dense, recs):
        if rec.get("status") != "ok":
            rows.append({"route": tag_prefix, "dense": int(n), "status": rec.get("status"),
                         "reason": rec.get("reason")})
            continue
        v = np.asarray(rec["vertices"], np.float64)
        q = np.asarray(rec["faces"], np.int64).reshape(-1, 4)
        qv = QO.quadrics_for(v, obj.positions, obj.triangles)
        for tgt in sorted(targets, reverse=True):
            t0 = time.time()
            vv, qq, st = QO.simplify_chords(v, q, qv, int(tgt), ff=ff,
                                            fs_power=alpha, mode="fs", verbose=verbose)
            st = dict(st)
            st.pop("applied", None)
            tag = f"{tag_prefix}{n}_{len(qq)}"
            cs = cage_stats(vv, qq, obj)
            V, Qc, fitst = fit_cage(vv, qq, obj, tag)
            rows.append({"route": tag_prefix, "dense": int(n), "target": int(tgt),
                         "prefit_faces": int(len(qq)), "faces": int(len(Qc)),
                         "points": int(len(V)),
                         "collapse": {k: st[k] for k in ("rounds", "chords", "self_cross",
                                                         "open", "reasons", "start_faces",
                                                         "end_faces")},
                         "prefit_stats": {k: cs.get(k) for k in
                                          ("irregular", "aspect_p50", "aspect_p95",
                                           "aspect_gt2", "dihedral_p50_deg",
                                           "dihedral_gt90", "regions")},
                         "fit": {k: fitst.get(k) for k in
                                 ("irregular", "aspect_p50", "aspect_p95", "aspect_gt2",
                                  "dihedral_p50_deg", "dihedral_gt90", "regions",
                                  "limit_residual_p50_mm", "limit_residual_p95_mm")},
                         "collapse_s": round(time.time() - t0, 1), "tag": tag})
            if verbose:
                print(f"[B] QF {n} -> target {tgt} -> {len(Qc)} 片 / {len(V)} 点  "
                      f"aspect {rows[-1]['prefit_stats']['aspect_p95']:.2f}", flush=True)
    return rows


def simplify_local(v, q, qv, target, ff=None, alpha=1.0, tau0=2e-4, growth=1.3,
                   min_rungs=4, max_rounds=120, verbose=False, log=None):
    """局部弦段收缩（C）：逐轮放大代价门槛 τ，只收缩代价 ≤ τ 的连续弦段。

    一段 t 个横档会删掉 t-1 个面、并在两端各留一个退化四边面（三角形切面）。
    净省的面数 = t-1，代价 = max(段内横档代价)。τ 小的时候只有平坦区域（身体）
    的弦段合格；角/耳/蹄附近的横档代价高，保住密度。
    """
    v = np.asarray(v, np.float64).copy()
    q = np.asarray(q, np.int64).reshape(-1, 4).copy()
    qv = np.asarray(qv, np.float64).copy()
    stats = {"start_faces": int(len(q)), "rounds": 0, "taus": [], "runs": 0,
             "caps": 0, "reasons": {}, "applied": []}
    tau = float(tau0)
    while len(q) > target and stats["rounds"] < max_rounds:
        stats["rounds"] += 1
        chords = QO.trace_chords(q)
        rung_cost = {}
        per_chord = []
        for ci, c in enumerate(chords):
            if c["self_cross"] or not c["closed"]:
                stats["reasons"]["self_cross" if c["self_cross"] else "open"] = \
                    stats["reasons"].get("self_cross" if c["self_cross"] else "open", 0) + 1
                continue
            costs = []
            for a, b in c["rungs"]:
                p, rms, A = QO.merge_point(v, qv, a, b)
                if ff is not None:
                    h = float(np.linalg.norm(v[a] - v[b]))
                    fs = float(ff.at(p[None])[0])
                    rms *= 1.0 + alpha * (h / max(fs, 1e-9)) ** 2
                costs.append(rms)
            per_chord.append((ci, c, np.asarray(costs, np.float64)))
        cand = []
        for ci, c, costs in per_chord:
            k = len(costs)
            if k < min_rungs:
                continue
            ok = costs <= tau
            if not ok.any():
                continue
            # 找连续段（闭弦允许回绕）：先找一个 False 作为起点
            if ok.all():
                cand.append((float(costs.max()), ci, 0, k - 1, k))
                continue
            start = int(np.argmin(ok))                     # 第一个 False
            order = np.concatenate([np.arange(start + 1, k), np.arange(0, start + 1)])
            oks = ok[order]
            t = 0
            while t < len(order):
                if not oks[t]:
                    t += 1
                    continue
                s = t
                while t < len(order) and oks[t]:
                    t += 1
                seg = order[s:t]
                if len(seg) + 1 < min_rungs:               # 横档数 = 段长 + 1
                    continue
                i = int(seg[0]) - 1 if seg[0] != 0 else k - 1
                j = int(seg[-1]) - 1 if seg[-1] != 0 else k - 1
                # 段覆盖面 s..s+len-1 → 面索引
                faces_i = int(seg[0])
                faces_j = int(seg[-1])
                if faces_i <= faces_j:
                    i, j = faces_i, faces_j
                else:                                       # 回绕
                    continue
                cand.append((float(costs[seg].max()), ci, i, j, len(seg) + 1))
        if not cand:
            if verbose:
                print(f"  [C] tau {tau:.2e}: no candidate", flush=True)
            stats["taus"].append([float(tau), int(len(q)), 0])
            if tau > 1.0:
                break
            tau *= growth
            continue
        cand.sort(key=lambda x: (x[0] / max(x[4] - 1, 1), x[0]))
        chords_by_ci = {ci: c for ci, c, _c in per_chord}
        touched = np.zeros(len(v), bool)
        done = 0
        for cost, ci, i, j, n_rung in cand:
            c = chords_by_ci[ci]
            pl, why = QO.plan_run(v, qv, c, i, j, ff=ff, alpha=alpha)
            if pl is None:
                stats["reasons"][why] = stats["reasons"].get(why, 0) + 1
                continue
            _cost, plans, caps = pl
            if len(set(caps)) != 2:
                stats["reasons"]["caps overlap"] = stats["reasons"].get("caps overlap", 0) + 1
                continue
            ring = np.zeros(len(v), bool)
            for a, b, _p, _A in plans:
                ring[a] = True
                ring[b] = True
            if touched[ring].any():
                continue
            seg = [c["faces"][(i + t) % len(c["faces"])] for t in range(j - i + 1)]
            out = QO._collapse(v, q, qv, seg, plans, caps)
            if out[0] is None:
                stats["reasons"][out[1]] = stats["reasons"].get(out[1], 0) + 1
                continue
            v, q, qv, vmap = out
            touched = QO._merge_touched(vmap, touched)
            nring = np.zeros(len(v), bool)
            for a, b, _p, _A in plans:
                nring[int(vmap[a])] = True
            QO._mark_ring(q, nring, np.nonzero(nring)[0])
            touched |= nring
            stats["runs"] += 1
            stats["caps"] += 2
            stats["applied"].append({"tau": float(cost), "rungs": int(len(plans)),
                                     "saved": int(len(plans) - 1)})
            done += 1
            if len(q) <= target:
                break
        stats["taus"].append([float(tau), int(len(q)), int(done)])
        if verbose:
            print(f"  [C] tau {tau:.2e}: runs {done}, faces {len(q)}", flush=True)
        if done == 0:
            if tau > 1.0:
                break
            tau *= growth
        else:
            tau = max(tau, float(cand[0][0]))       # 下一轮至少从本轮最贵的开始
            tau *= 1.15
    stats["end_faces"] = int(len(q))
    if log is not None:
        log.append(jable(stats))
    return v, q, stats


def route_c(targets, alpha=1.0, tag_prefix="c", verbose=True, pre_target=400, **kw):
    """规则四边形网格上的局部弦段收缩。"""
    obj, v, q = load_inputs()
    qv = QO.quadrics_for(v, obj.positions, obj.triangles)
    ff = QO.FeatureField(obj.positions,
                         QO.feature_size(obj.positions, obj.triangles, min_graph=8, k=300))
    rows = []
    for tgt in sorted(targets, reverse=True):
        t0 = time.time()
        vv, qq, st = QO.simplify_local(v, q, qv, int(tgt), ff, fs_power=alpha,
                                       pre_target=pre_target, verbose=verbose, **kw)
        st = dict(st)
        st.pop("applied", None)
        tag = f"{tag_prefix}{len(qq)}"
        cs = cage_stats(vv, qq, obj)
        V, Qc, fitst = fit_cage(vv, qq, obj, tag)
        rows.append({"route": tag_prefix, "target": int(tgt),
                     "prefit_faces": int(len(qq)), "faces": int(len(Qc)),
                     "points": int(len(V)),
                     "collapse": {k: st[k] for k in ("rounds", "runs", "caps", "reasons",
                                                     "start_faces", "end_faces")},
                     "prefit_stats": {k: cs.get(k) for k in
                                      ("irregular", "valence_hist", "aspect_p50",
                                       "aspect_p95", "aspect_gt2", "dihedral_p50_deg",
                                       "dihedral_gt90", "regions")},
                     "fit": {k: fitst.get(k) for k in
                             ("irregular", "aspect_p50", "aspect_p95", "aspect_gt2",
                              "dihedral_p50_deg", "dihedral_gt90", "regions",
                              "limit_residual_p50_mm", "limit_residual_p95_mm")},
                     "collapse_s": round(time.time() - t0, 1), "tag": tag})
        if verbose:
            print(f"[C] target {tgt} -> {len(Qc)} 片 / {len(V)} 点  "
                  f"runs {rows[-1]['collapse']['runs']}  caps {rows[-1]['collapse']['caps']}  "
                  f"{rows[-1]['collapse_s']}s", flush=True)
    return rows


# --------------------------------------------------------------------------- #
# 编译 + 评估
# --------------------------------------------------------------------------- #

def compile_all(rows, verbose=True):
    obj = generic.load_obj(TRI_OBJ, TEX)
    out = []
    for r in rows:
        tag = r.get("tag")
        if not tag:
            continue
        p = SPOT / f"h_{tag}.sru"
        if p.exists():
            r["sru"] = str(p)
            out.append(r)
            continue
        cin = SPOT / f"h_{tag}_cage.npz"
        if not cin.exists():
            continue
        z = np.load(cin)
        V, Qc = np.asarray(z["vertices"], np.float64), np.asarray(z["quads"], np.int64)
        t0 = time.time()
        try:
            p2, meta = compile_cage(V, Qc, obj, tag, verbose=verbose)
        except SystemExit as exc:
            r["compile_error"] = str(exc)
            print(f"[compile] {tag} 失败: {exc}", flush=True)
            continue
        r["sru"] = str(p2)
        r["compile"] = {k: meta.get(k) for k in ("patches", "control_points", "size_bytes",
                                                 "compile_s")}
        r["compile_s"] = meta["compile_s"]
        out.append(r)
        print(f"[compile] {tag}: {meta['patches']} 片 / {meta['control_points']} 点  "
              f"{meta['compile_s']}s", flush=True)
    return out


def own_ref_cache(cache_dir=SPOT / "q_ref"):
    """与 M2.59 同一份参考图缓存（旧的 `_ref/s512/closeup_head.npz` 取景过期）。"""
    import m2_5_eval as E

    def ref_view(units, uvtex, cam, _cache_dir, tag, force=False):
        d = Path(cache_dir) / "s512"
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{tag}.npz"
        if p.exists() and not force:
            z = np.load(p)
            return (np.asarray(z["mask"], bool), np.asarray(z["depth"], np.float64),
                    np.asarray(z["rgb"], np.uint8))
        mask, _cat, depth, rgb = E.rasterize_ref(units, cam, E57.CATS, uvtex)
        np.savez(p, mask=mask, depth=depth.astype(np.float32), rgb=rgb)
        return mask, depth, rgb

    E57.ref_view = ref_view
    return ref_view


def row_of_eval(label, rec):
    agg = rec["agg"]
    geo = rec["geom"]
    checks = {
        "iou_mean": agg.get("iou_mean", 0.0) >= CRIT["iou_mean"],
        "iou_worst": agg.get("iou_worst", 0.0) >= CRIT["iou_worst"],
        "depth_p95_rel": agg.get("depth_p95_mean", 1e9) / max(geo["bbox_diag_mm"], 1e-9)
        <= CRIT["depth_p95_rel"],
        "color_mae_1px": agg.get("color_mae_1px_mean", 1e9) <= CRIT["color_mae_1px"],
        "color_dots": agg.get("color_dots_mean", 1e9) <= CRIT["color_dots"],
    }
    return {"label": label, "patches": int(rec["patches"]),
            "control_points": int(rec["control_points"]),
            "file_bytes": int(rec["file_bytes"]),
            "iou_mean": agg.get("iou_mean"), "iou_worst": agg.get("iou_worst"),
            "depth_p50": agg.get("depth_p50_mean"),
            "depth_p95": agg.get("depth_p95_mean"),
            "depth_p95_rel": agg.get("depth_p95_mean") / geo["bbox_diag_mm"],
            "color_1px": agg.get("color_mae_1px_mean"),
            "color_dots": agg.get("color_dots_mean"),
            "surface_p50": geo.get("disp_median_mm"),
            "surface_p95": geo.get("disp_p95_mm"),
            "pass": bool(all(checks.values())), "checks": checks}


def eval_new(rows, do_eval=True):
    own_ref_cache()
    paths = []
    tags = {}
    for r in rows:
        p = r.get("sru") or (str(SPOT / f"h_{r['tag']}.sru") if r.get("tag") else None)
        if p and Path(p).exists():
            paths.append(str(p))
            tags[Path(p).stem] = r
    if not do_eval or not paths:
        return {}
    out_json = SPOT / "h_eval.json"
    E57.run(paths, out_json=out_json, do_images=False)
    d = json.loads(Path(out_json).read_text(encoding="utf-8"))
    res = {}
    for rec in d["assets"]:
        stem = Path(rec["asset"]).stem
        res[stem] = row_of_eval(stem, rec)
    return res


def load_existing_curves():
    """M2.59 已经测过的三条曲线（quadsimp / QuadriFlow / 理想笼），同一套参考缓存。"""
    p = SPOT / "q_eval_all.json"
    if not p.exists():
        return []
    d = json.loads(p.read_text(encoding="utf-8"))
    out = []
    for rec in d["assets"]:
        stem = Path(rec["asset"]).stem
        if stem.startswith("spot_") and stem != "spot_ideal180":
            r = row_of_eval("quadsimp", rec)
            r["target"] = int(stem.split("_")[1])
            out.append(r)
        elif stem == "spot_ideal180":
            r = row_of_eval("ideal", rec)
            r["target"] = 244
            out.append(r)
        elif stem.startswith("q_"):
            r = row_of_eval("quadriflow", rec)
            try:
                r["target"] = int(stem.split("_")[1])
            except ValueError:
                r["target"] = int(rec["patches"])
            out.append(r)
    return out


# --------------------------------------------------------------------------- #
# 图
# --------------------------------------------------------------------------- #

def make_images(sets, out_dir=SPOT, doc_prefix="m2_60", doc_dir=DOC_IMG,
                directions=("front", "side", "back", "top")):
    import m2_5_eval as E
    import m2_41_wireframe as W
    obj, units, uvtex = E57.scene()
    made = []
    for name, sru_paths in sets:
        assets = [(lab, *E57.asset_of(p)) for lab, p in sru_paths if Path(p).exists()]
        if not assets:
            continue
        for direction in directions:
            cam = E57.named_view(obj, direction)["cam"]
            rmask, _rc, _rd, rrgb = E.rasterize_ref(units, cam, E57.CATS, uvtex)
            ref_img = np.full((cam.height, cam.width, 3), 235, np.uint8)
            ref_img[rmask] = rrgb[rmask]
            pan = [(ref_img, "原三角网格 + 贴图", f"{obj.triangles.shape[0]} 三角形")]
            for label, a, _q in assets:
                pan.append((E57.image_asset(a, cam, E57.maps_of(a), textured=True),
                            label, f"{a.num_patches} 片 / {a.num_control_points} 点"))
            out = Path(out_dir) / f"{doc_prefix}_cmp_{direction}.png"
            W.compose_strip(pan, out, f"Spot M2.60  {direction}  ({name})", True)
            made.append(str(out))
            wpan = [(E57.image_wire_panel(obj, units, uvtex, cam), "原三角网格",
                     f"{obj.triangles.shape[0]} 三角形")]
            for label, a, _q in assets:
                wpan.append((E57.image_asset(a, cam, E57.maps_of(a), textured=False),
                             label, f"{a.num_patches} 片"))
            wout = Path(out_dir) / f"{doc_prefix}_wire_{direction}.png"
            W.compose_strip(wpan, wout, f"Spot M2.60 线框 {direction}  ({name})", True)
            made.append(str(wout))
            shutil.copy2(out, Path(doc_dir) / f"{doc_prefix}_cmp_{direction}.png")
            shutil.copy2(wout, Path(doc_dir) / f"{doc_prefix}_wire_{direction}.png")
        # 头部特写
        for v in E57.closeup_views(obj):
            if v["name"] != "closeup_head":
                continue
            cam = v["cam"]
            rmask, _rc, _d, rrgb = E.rasterize_ref(units, cam, E57.CATS, uvtex)
            ref_img = np.full((cam.height, cam.width, 3), 235, np.uint8)
            ref_img[rmask] = rrgb[rmask]
            pan = [(ref_img, "原三角网格 + 贴图", v["name"])]
            for label, a, _q in assets:
                pan.append((E57.image_asset(a, cam, E57.maps_of(a), textured=True),
                            label, f"{a.num_patches} 片"))
            out = Path(out_dir) / f"{doc_prefix}_closeup_head.png"
            W.compose_strip(pan, out, f"Spot M2.60 {v['name']}  ({name})", True)
            made.append(str(out))
            shutil.copy2(out, Path(doc_dir) / f"{doc_prefix}_closeup_head.png")
    return made


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv=None):
    ap = argparse.ArgumentParser(description="M2.60 Spot 自适应密度建笼")
    ap.add_argument("--route", nargs="+", default=[],
                    choices=["a", "a_qem", "b", "c"])
    ap.add_argument("--targets", nargs="+", type=int, default=[120, 180, 244, 300, 400])
    ap.add_argument("--dense", nargs="+", type=int, default=[1200, 2000, 3000])
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--jout", type=Path, default=SPOT / "h_rows.json")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--eval-all", action="store_true",
                    help="把已有行（h_rows.json）全部编译+评估")
    ap.add_argument("--images", action="store_true")
    ap.add_argument("--best", default=None,
                    help="做图用的最好一组标签，逗号分隔（按 sru 文件名）")
    a = ap.parse_args(argv)

    t0 = time.time()
    rows = []
    if a.jout.exists():
        try:
            rows = json.loads(a.jout.read_text(encoding="utf-8"))
        except Exception:
            rows = []
    new = []
    if "a_qem" in a.route:
        new += route_a(a.targets, priority="qem", tag_prefix="aq")
    if "a" in a.route:
        new += route_a(a.targets, priority="adaptive", alpha=a.alpha, tag_prefix="a")
    if "b" in a.route:
        new += route_b(a.targets, dense=a.dense, alpha=a.alpha, tag_prefix="b")
    if "c" in a.route:
        new += route_c(a.targets, alpha=a.alpha, tag_prefix="c")
    if new:
        keep = [r for r in rows if r.get("tag") not in {x.get("tag") for x in new}]
        rows = keep + new
        a.jout.write_text(json.dumps(jable(rows), indent=1, ensure_ascii=False),
                          encoding="utf-8")
        print(f"[rows] {len(rows)} 行 -> {a.jout}  ({time.time() - t0:.0f}s)", flush=True)

    if a.compile or a.eval_all:
        rows = compile_all(rows)
        a.jout.write_text(json.dumps(jable(rows), indent=1, ensure_ascii=False),
                          encoding="utf-8")

    ev = {}
    if a.eval or a.eval_all:
        ev = eval_new(rows, do_eval=True)
        (SPOT / "h_eval_rows.json").write_text(
            json.dumps(jable(ev), indent=1, ensure_ascii=False), encoding="utf-8")
    elif (SPOT / "h_eval_rows.json").exists():
        ev = json.loads((SPOT / "h_eval_rows.json").read_text(encoding="utf-8"))

    if a.images:
        best = a.best.split(",") if a.best else ["a244"]
        panels = [("现有方法 300", str(SPOT / "spot_300.sru")),
                  ("QuadriFlow 244", str(SPOT / "q_244.sru")),
                  (f"M2.60 {best[0]}", str(SPOT / f"h_{best[0]}.sru")),
                  ("理想笼 244", str(SPOT / "spot_ideal180.sru"))]
        make_images([("244 片五方对照", panels)])
    print(f"done {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
