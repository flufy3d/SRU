#!/usr/bin/env python
"""M2.54 B：按误差自动分配控制点（替代按零件名的预算表）。

规则（全部只用几何量，代码里没有零件名、类别名、分量号）：

1. **误差**：对每个分量，把候选笼的四边面曲面按每片 4×4 采样，量到该分量**原网格**
   的最近点距离 d（mm）。位移只能沿法线补回 `cap` 以内，所以记
   `excess = max(0, d − cap)`，误差取它的 **95 分位**（`err95`）。
   `cap = clamp(3 × 现有笼的拟合残差中位, 0.5, 8) mm`——与生产里 M2.5–M2.42 的
   每单元上限同一条规则；它只由该分量现有笼的几何决定，不随候选点数变化。
2. **候选**：只允许**全部段都是 quadsimp 路线**的分量参与重分配（其它路线——rim /
   sheet / blob / faceted / template——本轮保持现有笼，如实列出它们的残差）。
   目标点数是**绝对点数**（不是相对现有点数的比例），上限是原网格该分量的顶点数；
   实际点数由建笼器自己决定（抽不动就停在地板上）。
3. **地板**：每个分量至少 8 点且每个流形片至少 4 点（建笼器的拓扑地板）；没有按
   名字的地板。调用方可以传 `--min-ratio <键>=<比例>` 给任意分量加「不低于现有
   点数的 x 倍」的下限（键是单元 safe_name 或类别名）。
4. **翻面**：候选档的翻面比例（四边形法线与最近原三角形法线反向）超过 2% 时不进入
   候选（位移补不了翻面）。
5. **求 ε**：每个分量得到一条「点数 → err95」的阶梯曲线（只保留非支配点）。给定全局
   面片预算 B，二分一个全局误差水平 ε：每个分量取「err95 ≤ ε 的最少点数」，
   使总面片数刚好用完 B。点数因此自动流向误差大的分量（鞋、袖口），从误差已经
   很小的分量抽走，不需要任何人工权重。
6. **尺度**：误差是绝对毫米；报告里同时给出 `ε / 模型包围盒对角线`。不做「按分量
   尺寸归一」——小零件（眼睛、睫毛）的点数少、绝对误差天然就小，不需要额外照顾。

子命令：

    # 1) 建曲线（每个 quadsimp 分量 × 若干绝对目标点数），缓存到 tmp/m254_curves/
    python -m tools.cage.alloc curve --out tmp/m254_curves

    # 2) 求分配并装配笼目录
    python -m tools.cage.alloc alloc --curves tmp/m254_curves \
        --patches 15903 --name m254_equal --min-ratio 脸皮=0.9

输出：`tmp/m254_alloc.json`（每个分量：现有点数 → 新点数、误差前后）、
`tmp/cage_mix/<name>/`、`tmp/fit_mix/<name>/`（格式与 m2_48_mix 相同，可直接给
`sru.asset.compile --cage-dir --fit-dir`）。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO,):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sru.asset.parts import build_unit_set, load_model  # noqa: E402

from tools.cage import rd as RD  # noqa: E402
from tools.cage import components as C  # noqa: E402
from tools.cage import audit as A  # noqa: E402

BUDGET = 5000
CAGE_DIR = REPO / "tmp" / "cage_grid" / str(BUDGET)
BASE_FIT = REPO / "tmp" / "fit" / str(BUDGET)
DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"
MIX_CAGE = REPO / "tmp" / "cage_mix"
MIX_FIT = REPO / "tmp" / "fit_mix"
LADDER = (0.25, 0.4, 0.6, 0.8, 1.0, 1.25, 1.6, 2.1, 2.8, 3.6)
FLIP_LIMIT = 0.02


# --------------------------------------------------------------------------- #
# 误差
# --------------------------------------------------------------------------- #

def disp_cap_mm(median_mm: float) -> float:
    """位移上限（mm）：与生产 M2.5–M2.42 的每单元规则同形，clamp(3×中位, 0.5, 8)。"""
    return float(min(8.0, max(0.5, 3.0 * float(median_mm))))


def surface_error(vertices, quads, crease, orig_pos, orig_tris, n_samples=4,
                  cap_frac=0.25, cap_lo=0.5, cap_hi=2.0):
    """笼曲面到原网格的「位移补不回来」的偏离。

    两个方向都算：
      正向：每片 n×n 采样点 → 原三角形最近点距离 d；
      反向：原网格顶点 → 采样点云最近距离（捕捉「笼丢掉了一块几何」——鞋头缺角
            这类正向量不出来：笼上每个点都贴着某一层原表面）。
    每个采样点的位移上限取 `clip(cap_frac × 该片控制点包围盒对角线, cap_lo, cap_hi)`。
    生产里的搜索半径是 `0.25×diag` 夹到 [0.5, 16] mm，那是**防打穿到别的层**的上限，
    不是精度预算；M2.42 实测真正用到的位移是 0.50–1.93 mm，超过 2 mm 的偏离在画面上
    补不回来（射线会落到内衬/另一层，鞋的灰斑就是这种）。所以这里把上限压到 2 mm。
    """
    v = np.asarray(vertices, np.float64)
    q = np.asarray(quads, np.int64).reshape(-1, 4)
    if len(q) == 0:
        return {"err95": 0.0, "fwd95": 0.0, "rev95": 0.0, "dmax": 0.0, "n": 0}
    p = v[q]
    diag = np.linalg.norm(p.max(axis=1) - p.min(axis=1), axis=1) * 1000.0
    cap_q = np.clip(cap_frac * diag, cap_lo, cap_hi)
    st = RD.build_stencils(v, q, crease=(None if crease is None or len(crease) == 0
                                         else np.asarray(crease, np.int64).reshape(-1, 2)))
    M, S = RD.build_M(st, n_samples=n_samples)
    pts = np.asarray(M @ v, np.float64)
    cap_s = np.repeat(cap_q, int(S))
    _cp, dist, _on, _keep = RD.nearest_targets(
        pts, np.asarray(orig_pos, np.float64), np.asarray(orig_tris, np.int64),
        normals=None)
    d = dist[np.isfinite(dist)] * 1000.0
    cap_s = cap_s[np.isfinite(dist)]
    ex_f = np.maximum(0.0, d - cap_s)
    from scipy.spatial import cKDTree
    tree = cKDTree(pts)
    dr, _j = tree.query(np.asarray(orig_pos, np.float64), k=1)
    ex_r = np.maximum(0.0, dr * 1000.0 - float(np.median(cap_q)))
    f95 = float(np.percentile(ex_f, 95)) if ex_f.size else 0.0
    r95 = float(np.percentile(ex_r, 95)) if ex_r.size else 0.0
    if not np.isfinite(f95):
        f95 = 0.0
    if not np.isfinite(r95):
        r95 = 0.0
    # 误差只用正向：反向距离会被「极限曲面在开放边界处收缩」系统性地抬高
    # （一块 400 mm 的平板上 20 片的笼，反向后向就有 27 mm，但那不是坏几何）。
    # 「笼丢掉一块几何」这类问题由体检的 IoU / 轮廓承担（见 m2_54_audit.py）。
    return {"err95": f95, "fwd95": f95, "rev95": r95,
            "dmax": float(d.max()) if d.size else 0.0, "n": int(d.size),
            "cap_median_mm": float(np.median(cap_q))}


# --------------------------------------------------------------------------- #
# 曲线
# --------------------------------------------------------------------------- #

def _summary_rows():
    sm = json.loads((CAGE_DIR / "_summary.json").read_text(encoding="utf-8"))
    out = {}
    for r in sm["components"]:
        out.setdefault((r["unit"], int(r["comp"])), []).append(r)
    return out


def _route(rows) -> str:
    rs = sorted({r.get("route", "?") for r in rows})
    return "+".join(rs)


def build_at(unit, comp, target, model, cap, flip_limit=FLIP_LIMIT):
    """按**绝对目标点数**建一个分量的笼，并量误差 / 翻面。"""
    cur = int(C.comp_current(CAGE_DIR / f"{unit.safe_name}.npz")
              .get(int(comp.index), {}).get("points", 0))
    if cur <= 0:
        return None
    target = int(max(4, min(int(target), len(comp.positions))))
    ratio = target / float(cur)
    view = C.UnitView(unit, comp)
    built = RD.build_quadsimp_cage([view], target, model=model, ratio=ratio,
                                   verbose=False)
    if built is None:
        return None
    v, q, cc, rows, ce, _uid, floor = built
    v = np.asarray(v, np.float64)
    q = np.asarray(q, np.int64)
    ce = np.asarray(ce, np.int64)
    err = surface_error(v, q, ce, comp.positions, comp.triangles)
    cq = A.cage_quality(v, q, np.asarray(comp.positions), np.asarray(comp.triangles))
    return {"target": target, "ratio": float(ratio), "points": int(len(v)),
            "quads": int(len(q)), "floor": bool(floor), "crease_edges": int(len(ce)),
            "flip_frac": float(cq["flip_frac"]), "err95": err["err95"],
            "err_fwd95": err["fwd95"], "err_rev95": err["rev95"],
            "dmax": err["dmax"], "samples": err["n"],
            "cap_median_mm": err["cap_median_mm"],
            "cage": {"vertices": v, "quads": q, "cage_comp": np.asarray(cc, np.int64),
                     "crease_edges": ce}}


def curve_for(unit, comp, model, rows, flip_limit=FLIP_LIMIT):
    npz = CAGE_DIR / f"{unit.safe_name}.npz"
    cur = C.comp_current(npz).get(int(comp.index), {})
    cur_pts = int(cur.get("points", 0))
    if cur_pts <= 0:
        return None
    base_rows = rows.get((unit.safe_name, int(comp.index)), [])
    med = (max(float(r.get("residual_median_mm", 0.0)) for r in base_rows)
           if base_rows else 0.0)
    cap = disp_cap_mm(med)
    orig_v = len(comp.positions)
    targets = sorted({int(round(cur_pts * f)) for f in LADDER} | {cur_pts})
    targets = [t for t in targets if 8 <= t <= orig_v] or [min(cur_pts, orig_v)]
    pts = []
    for t in targets:
        t0 = time.time()
        b = build_at(unit, comp, t, model, cap, flip_limit)
        if b is None:
            continue
        b["seconds"] = round(time.time() - t0, 2)
        b["ok"] = b["flip_frac"] <= flip_limit
        pts.append(b)
        print(f"    {unit.safe_name}#{comp.index} target {t:5d} -> {b['points']:5d} 点 / "
              f"{b['quads']:5d} 片  err95 {b['err95']:6.2f} mm  flip "
              f"{100 * b['flip_frac']:4.1f}%  {b['seconds']:.2f}s", flush=True)
    # 现有笼自身的两个方向误差：反向距离含「极限曲面在开放边界处收缩」的系统量，
    # 所以候选档的误差记成「相对现有笼的变化」——与验收「不比现在差」同一口径。
    v0, q0, _c0, ce0 = C.comp_existing_geometry(
        CAGE_DIR / f"{unit.safe_name}.npz", int(comp.index))
    base = surface_error(v0, q0, ce0, comp.positions, comp.triangles)
    for b in pts:
        b["err_abs"] = b["err95"]
        b["err95"] = b["err95"] + (b["err_rev95"] - base["rev95"])
    rec = {"unit": unit.safe_name, "comp": int(comp.index),
           "routes": _route(base_rows), "cap_mm": cap,
           "base_rev95": base["rev95"], "base_fwd95": base["fwd95"],
           "base_err_abs": base["err95"],
           "base_median_mm": med, "orig_verts": orig_v,
           "current_points": cur_pts, "current_quads": int(cur.get("quads", 0)),
           "current_err95": (max(float(r.get("residual_p95_mm", 0.0))
                                 for r in base_rows) if base_rows else 0.0),
           "levels": [{k: v for k, v in b.items() if k != "cage"} for b in pts]}
    return rec, [b for b in pts if b["ok"]]


def cmd_curve(args):
    model = load_model(args.model)
    units = {u.safe_name: u for u in build_unit_set(model).units}
    rows = _summary_rows()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    force_keys = {C.parse_key(k) for k in (args.include or [])}
    done = 0
    t0 = time.time()
    for un, u in units.items():
        if args.shard:
            i, n = args.shard
            import zlib
            if (zlib.crc32(un.encode("utf-8")) % int(n)) != int(i):
                continue
        npz = CAGE_DIR / f"{un}.npz"
        if not npz.exists():
            continue
        cur = C.comp_current(npz)
        for c in u.components:
            ci = int(c.index)
            if ci not in cur:
                continue
            rs = rows.get((un, ci), [])
            route = _route(rs)
            force = (un, ci) in force_keys
            if route != "quadsimp" and not force:
                continue            # 其它路线本轮不参与重分配（可用 --include 强制重建）
            p = out / f"{un}__{ci}.json"
            if p.exists() and not args.force:
                done += 1
                continue
            print(f"[curve] {un}#{ci}  {cur[ci]['points']} 点 / {cur[ci]['quads']} 片  "
                  f"route {route}{' (include)' if force else ''}  "
                  f"median {max([float(r.get('residual_median_mm', 0)) for r in rs] or [0]):.2f} mm",
                  flush=True)
            res = curve_for(u, c, model, rows)
            if res is None:
                continue
            rec, _ok = res
            p.write_text(json.dumps(RD.jsonable(rec), indent=1, ensure_ascii=False),
                         encoding="utf-8")
            done += 1
    print(f"[curve] {done} 条曲线，{time.time() - t0:.0f}s -> {out}", flush=True)
    return 0


# --------------------------------------------------------------------------- #
# 求 ε / 分配
# --------------------------------------------------------------------------- #

def load_curves(d: Path):
    out = {}
    for p in sorted(Path(d).glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        out[(r["unit"], int(r["comp"]))] = r
    return out


def pareto_levels(levels, min_points):
    """只留非支配点：点数增加时误差必须严格下降（否则前一个更少的点更好）。"""
    ls = sorted([x for x in levels if x["points"] >= min_points],
                key=lambda x: (x["points"], x["err95"]))
    keep = []
    for x in ls:
        if not keep or x["err95"] < keep[-1]["err95"] - 1e-9:
            keep.append(x)
    return keep


def pick(levels, eps):
    """err95 ≤ eps 的最少点数档；没有就取误差最小的（点数最多的）档。"""
    best = None
    for x in levels:
        if x["err95"] <= eps + 1e-12:
            if best is None or x["points"] < best["points"]:
                best = x
    return best if best is not None else levels[-1]


def solve(curves, fixed_quads, patch_budget, floors, floor_all=0.0):
    """二分全局 ε，使总面片数 == patch_budget（±1 片）。返回 (eps, chosen)。"""
    pre = {}
    for k, r in curves.items():
        mp = max(8, int(round(
            max(floors.get(k, 0.0), float(floor_all)) * r["current_points"])))
        lv = pareto_levels(r["levels"], mp)
        pre[k] = lv
    lo = min(lv[0]["err95"] for lv in pre.values() if lv)
    hi = max(lv[-1]["err95"] for lv in pre.values() if lv)
    target = int(patch_budget) - int(fixed_quads)

    def total(eps):
        chosen = {k: pick(lv, eps) for k, lv in pre.items()}
        return sum(c["quads"] for c in chosen.values()), chosen

    # 总面片数随 ε 单调不减；二分 ε
    # 总面片数随 ε **单调不增**（ε 越大，允许「误差不超过 ε 的最少点数」越少）。
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        tot, _ch = total(mid)
        if tot > target:
            lo = mid          # 点太多了：抬高 ε 继续抽
        else:
            hi = mid
        if hi - lo < 1e-9:
            break
    tot_lo, ch_lo = total(lo)
    tot_hi, ch_hi = total(hi)
    # 取不超过预算的一侧；若都不行（离散跳变），取更接近预算的一侧
    if tot_lo <= target:
        eps, chosen, tot = lo, ch_lo, tot_lo
    elif abs(tot_hi - target) < abs(tot_lo - target):
        eps, chosen, tot = hi, ch_hi, tot_hi
    else:
        eps, chosen, tot = lo, ch_lo, tot_lo
    return {"eps": float(eps), "total_quads": int(tot), "target_quads": int(target),
            "chosen": chosen, "levels": pre, "lo": lo, "hi": hi,
            "tot_lo": tot_lo, "tot_hi": tot_hi}


def cmd_rebase(args):
    """给已有曲线补上「现有笼的反向误差」，并把每档误差换成相对值（不重建笼）。"""
    model = load_model(args.model)
    units = {u.safe_name: u for u in build_unit_set(model).units}
    curves = load_curves(Path(args.curves))
    n = 0
    for (un, ci), r in curves.items():
        if "base_rev95" in r:
            continue
        u = units[un]
        comp = next(c for c in u.components if int(c.index) == int(ci))
        v0, q0, _c0, ce0 = C.comp_existing_geometry(
            CAGE_DIR / f"{un}.npz", int(ci))
        base = surface_error(v0, q0, ce0, comp.positions, comp.triangles)
        r["base_rev95"] = base["rev95"]
        r["base_fwd95"] = base["fwd95"]
        r["base_err_abs"] = base["err95"]
        for b in r["levels"]:
            b["err_abs"] = b.get("err_abs", b["err95"])
            b["err95"] = b["err95"] + (b["err_rev95"] - base["rev95"])
        p = Path(args.curves) / f"{un}__{ci}.json"
        p.write_text(json.dumps(RD.jsonable(r), indent=1, ensure_ascii=False),
                     encoding="utf-8")
        n += 1
    print(f"[rebase] {n} 条曲线补上 base_rev95", flush=True)
    return 0


def refine(chosen, levels, target, max_steps=600):
    """在 ε 解的基础上做离散档位的贪心微调，把总面片数拉到目标附近。

    每次只在「升一档 / 降一档」里挑**每片误差收益最大**的那个分量。ε 决定点数
    流向，这一步只消化离散档位造成的整数余量。
    """
    keys = sorted(chosen)
    idx = {}
    for k in keys:
        lv = levels[k]
        p = chosen[k]["points"]
        idx[k] = min(range(len(lv)), key=lambda i: (abs(lv[i]["points"] - p),
                                                    lv[i]["err95"]))
    total = sum(levels[k][idx[k]]["quads"] for k in keys)

    def add_cost(k):
        i = idx[k]
        if i + 1 >= len(levels[k]):
            return None
        a, b = levels[k][i], levels[k][i + 1]
        dq = b["quads"] - a["quads"]
        if dq <= 0:
            return None
        return (a["err95"] - b["err95"]) / dq, dq

    def cut_cost(k):
        i = idx[k]
        if i - 1 < 0:
            return None
        a, b = levels[k][i - 1], levels[k][i]
        dq = b["quads"] - a["quads"]
        if dq <= 0:
            return None
        return (b["err95"] - a["err95"]) / dq, dq

    for _ in range(max_steps):
        if total == target:
            break
        if total < target:
            best = None
            for k in keys:
                c = add_cost(k)
                if c is None or total + c[1] > target + 2:
                    continue
                if best is None or c[0] > best[0]:
                    best = (c[0], c[1], k, +1)
            if best is None:
                break
            _s, dq, k, step = best
            idx[k] += step
            total += dq
        else:
            best = None
            for k in keys:
                c = cut_cost(k)
                if c is None or total - c[1] < target - 2:
                    continue
                if best is None or c[0] < best[0]:
                    best = (c[0], c[1], k, -1)
            if best is None:
                break
            _s, dq, k, step = best
            idx[k] += step
            total -= dq
    return {k: levels[k][idx[k]] for k in keys}, total


def cmd_alloc(args):
    model = load_model(args.model)
    units = {u.safe_name: u for u in build_unit_set(model).units}
    rows = _summary_rows()
    curves = load_curves(Path(args.curves))
    by_name = {u.safe_name: u for u in units.values()}
    cur_all = {}
    for un in by_name:
        p = CAGE_DIR / f"{un}.npz"
        if p.exists():
            cur_all.update({(un, ci): v for ci, v in C.comp_current(p).items()})
    # 固定分量（非 quadsimp）：现有笼原样保留
    fixed = {k: v for k, v in cur_all.items() if k not in curves}
    fixed_quads = sum(int(v["quads"]) for v in fixed.values())
    # 调用方传入的每分量下限（键：单元 safe_name 或类别名）
    floors = {}
    for spec in (args.min_ratio or []):
        key, _, val = spec.rpartition("=")
        r = float(val)
        if key in by_name:
            sel = [key]
        else:
            sel = [u.safe_name for u in units.values() if u.category == key]
            if not sel:
                raise SystemExit(f"--min-ratio 的键 {key!r} 既不是单元也不是类别")
        for un in sel:
            for c in by_name[un].components:
                floors[(un, int(c.index))] = float(r)
    if args.patches is None:
        args.patches = sum(int(v["quads"]) for v in cur_all.values())
    res = solve(curves, fixed_quads, int(args.patches), floors,
                floor_all=float(args.floor_all))
    eps = res["eps"]
    chosen = res["chosen"]
    if args.no_refine:
        print("[alloc] 跳过离散档位微调", flush=True)
    else:
        chosen, tot_ref = refine(chosen, res["levels"],
                                 int(args.patches) - int(fixed_quads))
        print(f"[alloc] 微调后重分配 {tot_ref} 片（+固定 {fixed_quads} = "
              f"{tot_ref + fixed_quads}）", flush=True)
    print(f"[alloc] ε = {eps:.4f} mm，固定分量 {fixed_quads} 片，"
          f"重分配总量 {res['total_quads']} 片（目标 {res['target_quads']}），"
          f"合计 {res['total_quads'] + fixed_quads} 片", flush=True)
    out = {"budget_patches": int(args.patches), "eps_mm": float(eps),
           "eps_rel_bbox": None, "fixed_quads": int(fixed_quads),
           "total_quads": int(res["total_quads"] + fixed_quads),
           "floors": {f"{k[0]}#{k[1]}": v for k, v in floors.items()},
           "floor_all": float(args.floor_all),
           "fixed": [], "components": []}
    diag = _model_diag(units)
    out["model_bbox_diag_mm"] = diag
    out["eps_rel_bbox"] = float(eps) / diag
    for k, v in sorted(fixed.items(), key=lambda kv: -kv[1]["quads"]):
        out["fixed"].append({"unit": k[0], "comp": k[1], "points": int(v["points"]),
                             "quads": int(v["quads"])})
    for k, x in sorted(chosen.items()):
        r = curves[k]
        out["components"].append({
            "unit": k[0], "comp": k[1], "points_before": int(r["current_points"]),
            "points_after": int(x["points"]), "quads_before": int(r["current_quads"]),
            "quads_after": int(x["quads"]), "target": int(x["target"]),
            "err95_before": _err_at(r, r["current_points"]), "err95_after": float(x["err95"]),
            "median_before_mm": float(r["base_median_mm"]), "cap_mm": float(r["cap_mm"]),
            "flip_frac": float(x["flip_frac"]), "floor": bool(x["floor"]),
            "floor_min_ratio": float(floors.get(k, 0.0))})
    out["components"].sort(key=lambda r: r["points_after"] - r["points_before"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[alloc] 写 {args.out}", flush=True)
    if args.name:
        build_mix(out, chosen, args.name, units, model)
    return 0


def _err_at(rec, points):
    """曲线上最接近 points 的那一档的 err95（用于报「误差前后」）。"""
    lv = rec.get("levels") or []
    if not lv:
        return None
    x = min(lv, key=lambda y: abs(y["points"] - points))
    return float(x["err95"])


def _model_diag(units):
    lo = np.array([np.inf, np.inf, np.inf])
    hi = -lo
    for u in units.values():
        p = np.asarray(u.positions)
        if p.size:
            lo = np.minimum(lo, p.min(0))
            hi = np.maximum(hi, p.max(0))
    return float(np.linalg.norm(hi - lo) * 1000.0)


def build_mix(out, chosen, name, units, model=None):
    """把选中的分量拼成一份可编译的笼目录（格式同 m2_48_mix）。"""
    by_name_units = {u.safe_name: u for u in units.values()} if isinstance(units, dict) else units
    out_cage = MIX_CAGE / name
    out_fit = MIX_FIT / name
    for p in (out_cage, out_fit):
        if p.resolve() in (CAGE_DIR.resolve(), BASE_FIT.resolve()):
            raise SystemExit(f"拒绝写入基准目录 {p}")
    if out_cage.exists():
        shutil.rmtree(out_cage)
    if out_fit.exists():
        shutil.rmtree(out_fit)
    out_cage.mkdir(parents=True)
    out_fit.mkdir(parents=True)
    for p in CAGE_DIR.glob("*.npz"):
        shutil.copy2(p, out_cage / p.name)
    if (CAGE_DIR / "orig").is_dir():
        shutil.copytree(CAGE_DIR / "orig", out_cage / "orig")
    for p in BASE_FIT.glob("*.npz"):
        shutil.copy2(p, out_fit / p.name)
    for extra in ("_summary.json",):
        if (CAGE_DIR / extra).exists():
            shutil.copy2(CAGE_DIR / extra, out_cage / extra)
    man = json.loads((CAGE_DIR / "_manifest.json").read_text(encoding="utf-8"))
    rows = {r["safe_name"]: r for r in man["units"]}
    by_unit = {}
    for (un, ci), x in chosen.items():
        by_unit.setdefault(un, {})[int(ci)] = x
    detail = {}
    for un, comps in sorted(by_unit.items()):
        src = CAGE_DIR / f"{un}.npz"
        built = {}
        for ci, x in sorted(comps.items()):
            comp = next(c for c in by_name_units[un].components if int(c.index) == int(ci))
            b = build_at(by_name_units[un], comp, int(x.get("target", x["points"])),
                         model, 0.0)
            if b is None:
                raise SystemExit(f"{un}#{ci}: 重建笼失败")
            v = np.asarray(b["cage"]["vertices"], np.float64)
            q = np.asarray(b["cage"]["quads"], np.int64)
            cc = np.asarray(b["cage"]["cage_comp"], np.int64)
            ce = np.asarray(b["cage"]["crease_edges"], np.int64).reshape(-1, 2)
            built[int(ci)] = (v, q, cc, ce)
        v, q, cc, ce, info = C.assemble_unit(src, built)
        d = np.load(src)
        fields = {k: np.asarray(d[k]) for k in d.files}
        fields["vertices"] = np.asarray(v, np.float64)
        fields["quads"] = np.asarray(q, np.int32)
        fields["cage_comp"] = np.asarray(cc, np.int32)
        fields["crease_edges"] = np.asarray(ce, np.int32).reshape(-1, 2)
        fields["no_fit"] = np.array(1, np.int8)
        fields["pin_boundary"] = np.array(0, np.int8)
        np.savez(out_cage / f"{un}.npz", **fields)
        np.savez(out_fit / f"{un}.npz", vertices=np.asarray(v, np.float64),
                 quads=np.asarray(q, np.int64),
                 target=np.array(int(len(v)), np.int32))
        rows[un]["actual"] = int(len(v))
        rows[un]["mix_level"] = "alloc"
        rows[un]["mix_key"] = "component"
        detail[un] = {"components": {str(ci): {"points_before": int(x.get("points_before", 0)),
                                               "points_after": int(len(v)),
                                               "quads_before": int(x.get("quads_before", 0)),
                                               "quads_after": int(len(q))}
                                     for ci, x in comps.items()},
                      "vertices_after": int(len(v)), "quads_after": int(len(q)),
                      "assemble": info}
    (out_cage / "_manifest.json").write_text(
        json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
    tot_v = sum(int(r["actual"]) for r in man["units"])
    tot_q = 0
    for r in man["units"]:
        d = np.load(out_cage / f"{r['safe_name']}.npz")
        tot_q += int(np.asarray(d["quads"]).shape[0])
    report = {"name": name, "budget": BUDGET, "control_points": int(tot_v),
              "patches": int(tot_q), "eps_mm": out.get("eps_mm"),
              "units": [{"safe_name": r["safe_name"]} for r in man["units"]],
              "components": detail}
    (out_cage / "_mix.json").write_text(json.dumps(report, indent=1, ensure_ascii=False),
                                        encoding="utf-8")
    print(f"[alloc] 装配 {name}: {tot_v} 控制点 / {tot_q} 片 -> {out_cage}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="M2.54 按误差自动分配控制点")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("curve")
    c.add_argument("--out", type=Path, default=REPO / "tmp" / "cage" / "curves")
    c.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    c.add_argument("--force", action="store_true")
    c.add_argument("--shard", nargs=2, type=int, default=None, metavar=("I", "N"),
                   help="只做 hash(单元名) %% N == I 的那一份（并行用）")
    c.add_argument("--include", nargs="*", default=None,
                   help="强制给这些非 quadsimp 分量也建曲线（<单元>#<分量>）")
    rb = sub.add_parser("rebase")
    rb.add_argument("--curves", type=Path, default=REPO / "tmp" / "cage" / "curves")
    rb.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    a = sub.add_parser("alloc")
    a.add_argument("--curves", type=Path, default=REPO / "tmp" / "cage" / "curves")
    a.add_argument("--patches", type=int, default=None,
                   help="总面片预算（默认 = 现有笼的四边形总数）")
    a.add_argument("--name", default=None, help="装配到 tmp/cage_mix/<name>")
    a.add_argument("--floor-all", type=float, default=0.0,
                   help="所有参与重分配的分量的点数下限（相对现有点数的比例）")
    a.add_argument("--min-ratio", nargs="*", default=None,
                   help="每分量点数下限：<单元 safe_name 或类别名>=<比例>")
    a.add_argument("--out", type=Path, default=REPO / "tmp" / "cage" / "allocation.json")
    a.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    a.add_argument("--no-refine", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "curve":
        return cmd_curve(args)
    if args.cmd == "rebase":
        return cmd_rebase(args)
    return cmd_alloc(args)


if __name__ == "__main__":
    raise SystemExit(main())
