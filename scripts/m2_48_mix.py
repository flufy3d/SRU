#!/usr/bin/env python
"""M2.48 混合装配：每个零件（类别）用哪一档的笼，装出一整套可编译的笼目录。

输入是一份「零件 -> 档位」的配置（写在 tmp 下的 JSON 里，不写进代码），例如

    {"name": "a", "levels": {"脸皮": 0.8, "衣服-裙摆": 0.8}}

每个档位的笼来自 M2.47 的单零件实验台 `tmp/rd47/shared/<零件>/<档>/cage.npz`
（只有 vertices / quads / fit_forward_median_mm 三个字段）；档位 1.0 直接沿用
`tmp/cage_grid/5000` 的现有笼（逐位相同是自检要求）。

做法：
  1. 把 `tmp/cage_grid/5000` 整份复制到 `tmp/cage_mix/<name>/`；
  2. 对选中的零件，把 `<档>/cage.npz` 按单元拆开，替换对应单元的 npz ——
     vertices / quads 用新档的，`cage_comp`（每个笼顶点所属原分量）按「该单元
     原网格最近顶点」重建，`crease_edges` 按新笼的几何折痕重建（只在该单元原笼
     本来就有折痕时才做，避免给本来没有折痕的零件加折痕），其余编译需要的字段
     （orig_comp / pin_boundary / no_fit / double_sided / source_units）沿用原笼；
  3. 同时写一份 `tmp/fit_mix/<name>/`：没换的单元逐位复制 `tmp/fit/5000`，换过的
     单元写成「已经拟合好的新笼顶点」（这些笼在建笼时已经做过极限位置贴回原曲面，
     与生产里 `no_fit=1` 的 quadsimp 单元同一套语义），这样 `compile` 的拟合步骤
     不会拿旧顶点把它们覆盖回去。

不写 `tmp/cage_grid/5000` 与 `tmp/fit/5000`（启动时断言）。

    python scripts/m2_48_mix.py --spec "脸皮=1.0,衣服-裙摆=1.0" --name selfcheck
    python scripts/m2_48_mix.py --config tmp/m248_cfg/a.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sru.asset import quadsimp  # noqa: E402
from sru.asset.cage import load_units  # noqa: E402

BUDGET = 5000
BASE_CAGE = REPO / "tmp" / "cage_grid" / str(BUDGET)
BASE_FIT = REPO / "tmp" / "fit" / str(BUDGET)
RD_ROOT = REPO / "tmp" / "rd47" / "shared"
MIX_CAGE_ROOT = REPO / "tmp" / "cage_mix"
MIX_FIT_ROOT = REPO / "tmp" / "fit_mix"
CFG_DIR = REPO / "tmp" / "m248_cfg"
DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"


# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #

def parse_spec(spec: str) -> dict:
    """`"脸皮=0.8,衣服-裙摆=0.8"` -> {零件: 档位}。"""
    out = {}
    for item in str(spec).split(","):
        item = item.strip()
        if not item:
            continue
        k, v = item.split("=")
        out[k.strip()] = float(v)
    return out


def load_config(path: Path | None, spec: str | None, name: str | None) -> dict:
    if path is not None:
        cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    elif spec is not None:
        cfg = {"levels": parse_spec(spec)}
    else:
        raise SystemExit("需要 --config 或 --spec")
    cfg.setdefault("levels", {})
    cfg["name"] = name or cfg.get("name") or "mix"
    cfg["budget"] = int(cfg.get("budget", BUDGET))
    return cfg


def write_config(cfg: dict) -> Path:
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    p = CFG_DIR / f"{cfg['name']}.json"
    p.write_text(json.dumps(cfg, indent=1, ensure_ascii=False), encoding="utf-8")
    return p


def resolve_parts(units, levels: dict):
    """把配置里的键（类别名或单元 safe_name）解析成 [(键, [单元...], 档位)]。"""
    out = []
    for key, ratio in levels.items():
        sel = [u for u in units if u.category == key]
        if not sel:
            sel = [u for u in units if u.safe_name == key]
        if not sel:
            raise SystemExit(f"配置里的 {key!r} 既不是类别名也不是单元名")
        out.append((key, sel, float(ratio)))
    return out


# --------------------------------------------------------------------------- #
# 把一个零件的整份笼拆回逐单元
# --------------------------------------------------------------------------- #

def _quad_majority(owner_of_vertex, quads, n_owners):
    """（保留给调试）每个四边形的所属单元：四个角点的多数票。"""
    votes = owner_of_vertex[quads]                     # (Q,4)
    # 逐行众数（单元数很小，直接数票）
    counts = np.zeros((len(quads), n_owners), np.int32)
    for k in range(4):
        np.add.at(counts, (np.arange(len(quads)), votes[:, k]), 1)
    q_owner = counts.argmax(axis=1)
    agree = counts[np.arange(len(quads)), q_owner]
    return q_owner, agree


def split_part_cage(units, verts, quads, verbose=True):
    """把 `tmp/rd47/.../cage.npz` 的整份笼按单元拆开。

    单元归属：先把笼按四边形连通性分成若干连通块（一个单元的笼可能本身就有多块，
    例如一缕缕头发），每块按「顶点到各单元原网格的最近距离中位数」归给最近的单元。
    原笼里每个 (单元, 分量) 的弦收缩网格独立存在、单元之间不共享顶点，所以这条
    几何判据是精确的。
    返回 {safe_name: (vertices, quads, cage_comp)}。
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    verts = np.asarray(verts, np.float64)
    quads = np.asarray(quads, np.int64).reshape(-1, 4)
    n = len(verts)
    if n == 0 or len(quads) == 0:
        return {u.safe_name: (np.zeros((0, 3), np.float64), np.zeros((0, 4), np.int64),
                              np.zeros(0, np.int64)) for u in units}
    rows = np.concatenate([quads[:, 0], quads[:, 1], quads[:, 2], quads[:, 3]])
    cols = np.concatenate([quads[:, 1], quads[:, 2], quads[:, 3], quads[:, 0]])
    g = coo_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(n, n))
    ncomp, label = connected_components(g, directed=False)

    trees = [cKDTree(np.asarray(u.orig_vertices, np.float64)) for u in units]
    # 每个连通块到各单元的距离（中位数），取最近的单元
    comp_unit = np.zeros(ncomp, np.int64)
    for c in range(ncomp):
        idx = np.nonzero(label == c)[0]
        best = None
        for i, t in enumerate(trees):
            d, _j = t.query(verts[idx], k=1)
            med = float(np.median(d)) if d.size else np.inf
            if best is None or med < best[0]:
                best = (med, i)
        comp_unit[c] = best[1]
    v_owner = comp_unit[label]

    out = {}
    for i, u in enumerate(units):
        sel_q = np.nonzero(v_owner[quads[:, 0]] == i)[0]
        qq = quads[sel_q]
        if qq.size:
            bad = np.any(v_owner[qq] != i, axis=1)
            if bad.any():                      # 理论上不会发生（按连通块归属）
                qq = qq[~bad]
        if qq.shape[0] == 0:
            out[u.safe_name] = (np.zeros((0, 3), np.float64),
                                np.zeros((0, 4), np.int64), np.zeros(0, np.int64))
            continue
        used = np.unique(qq)
        remap = -np.ones(n, np.int64)
        remap[used] = np.arange(used.size)
        qq = remap[qq]
        vv = verts[used]
        # cage_comp：该单元原网格最近顶点的分量编号
        _d, j = trees[i].query(vv, k=1)
        oc = np.asarray(u.orig_comp, np.int64) if u.orig_comp is not None \
            else np.zeros(len(u.orig_vertices), np.int64)
        cc = oc[j] if len(oc) else np.zeros(len(vv), np.int64)
        out[u.safe_name] = (vv, qq, cc)
    if verbose:
        print(f"  拆分 {len(units)} 个单元：{ncomp} 个连通块，"
              f"{int(sum(v.shape[0] for v, _q, _c in out.values()))}/{n} 个顶点留下")
    return out


def cage_creases(v, q, base_v=None, base_ce=None, tol_frac=0.6,
                 angle_deg=50.0):
    """把原笼的折痕边映射到新笼上（不按零件名）。

    原笼的 `crease_edges` 是「原曲面上的硬边」在笼上的对应链路；新笼更粗，
    不能按新笼自己的二面角重新检测（粗笼的每个折角都会被判成折痕：实测上衣
    从 506 条涨到 6 902 条，表面会被切成一片片硬边）。这里的做法是把每条原
    折痕边的**中点**投到最近的新笼边上（只接受「中点距离 ≤ tol_frac × 新笼
    平均边长」的），再去重。原笼本来没有折痕的单元不调用它。

    返回 (k,2) 新笼顶点编号。
    """
    q = np.asarray(q, np.int64).reshape(-1, 4)
    if q.size == 0 or base_ce is None or len(base_ce) == 0 or base_v is None:
        return np.zeros((0, 2), np.int64)
    v = np.asarray(v, np.float64)
    base_v = np.asarray(base_v, np.float64)
    base_ce = np.asarray(base_ce, np.int64).reshape(-1, 2)
    e = np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]], axis=0)
    e = np.unique(np.sort(e, axis=1), axis=0)
    if len(e) == 0:
        return np.zeros((0, 2), np.int64)
    emid = 0.5 * (v[e[:, 0]] + v[e[:, 1]])
    elen = float(np.mean(np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)))
    bmid = 0.5 * (base_v[base_ce[:, 0]] + base_v[base_ce[:, 1]])
    from scipy.spatial import cKDTree
    tree = cKDTree(emid)
    d, j = tree.query(bmid, k=1)
    keep = d <= float(tol_frac) * elen
    if not bool(keep.any()):
        return np.zeros((0, 2), np.int64)
    sel = np.unique(j[keep])
    return np.asarray(e[sel], np.int64)


# --------------------------------------------------------------------------- #
# 装配
# --------------------------------------------------------------------------- #

def build_mix(cfg: dict, cage_root: Path = MIX_CAGE_ROOT,
              fit_root: Path = MIX_FIT_ROOT, verbose: bool = True) -> dict:
    name = cfg["name"]
    out_cage = cage_root / name
    out_fit = fit_root / name
    for p in (out_cage, out_fit):
        rp = p.resolve()
        if rp in (BASE_CAGE.resolve(), BASE_FIT.resolve()):
            raise SystemExit(f"拒绝写入基准目录 {p}")

    units = load_units(int(cfg.get("budget", BUDGET)))
    by_name = {u.safe_name: u for u in units}
    parts = resolve_parts(units, cfg["levels"])
    chosen = {}
    for key, sel, ratio in parts:
        for u in sel:
            chosen[u.safe_name] = ratio

    if out_cage.exists():
        shutil.rmtree(out_cage)
    if out_fit.exists():
        shutil.rmtree(out_fit)
    out_cage.mkdir(parents=True)
    out_fit.mkdir(parents=True)

    man = json.loads((BASE_CAGE / "_manifest.json").read_text(encoding="utf-8"))
    rows = {r["safe_name"]: r for r in man["units"]}

    # 先把基准笼与拟合结果整份复制（没换的单元逐位不变）；`orig/` 是原网格的
    # 分量标记（眼睛这类单元的 orig 只在这个子目录里），编译要读。
    for p in BASE_CAGE.glob("*.npz"):
        shutil.copy2(p, out_cage / p.name)
    if (BASE_CAGE / "orig").is_dir():
        shutil.copytree(BASE_CAGE / "orig", out_cage / "orig")
    for p in BASE_FIT.glob("*.npz"):
        shutil.copy2(p, out_fit / p.name)
    for extra in ("_summary.json",):
        src = BASE_CAGE / extra
        if src.exists():
            shutil.copy2(src, out_cage / extra)

    report = {"name": name, "budget": int(cfg.get("budget", BUDGET)),
              "levels": {}, "units": []}
    model = None
    uset = {}
    if any(abs(r - 1.0) > 1e-9 for _k, _s, r in parts):
        from sru.asset.parts import build_unit_set, load_model
        model = load_model(DEFAULT_MODEL)
        uset = {u.safe_name: u for u in build_unit_set(model).units}
    for key, sel, ratio in parts:
        label = f"{ratio:.1f}"
        src = RD_ROOT / key / label / "cage.npz"
        if not src.exists():
            raise SystemExit(f"缺这一档的笼：{src}")
        z = np.load(src)
        verts = np.asarray(z["vertices"], np.float64)
        quads = np.asarray(z["quads"], np.int64).reshape(-1, 4)
        split = None
        rebuild = None
        if abs(ratio - 1.0) > 1e-9:
            # 用建笼时的同一段代码（`scripts/m2_42_rd.build_quadsimp_cage`）重建，
            # 拿到逐顶点的 `cage_comp` 与折痕边；再与 rd47 的 npz 逐位核对。
            from m2_42_rd import build_quadsimp_cage  # noqa: F401
            cur_pts = sum(int(rows[u.safe_name]["actual"]) for u in sel)
            rebuild = build_quadsimp_cage([uset[u.safe_name] for u in sel],
                                          max(4, int(round(ratio * cur_pts))),
                                          model=model, ratio=ratio, verbose=False)
        if rebuild is not None:
            v_all, q_all, cc_all, _crows, ce_all, uid, _floor = rebuild
            same = (np.array_equal(np.asarray(v_all, np.float64), verts)
                    and np.array_equal(np.asarray(q_all, np.int64), quads))
            report["levels"].setdefault(key, {})["cage_rebuild_identical"] = bool(same)
            if same:
                split = {}
                for i, u in enumerate(sel):
                    m = uid == i
                    idx = -np.ones(len(v_all), np.int64)
                    idx[m] = np.arange(int(m.sum()))
                    qq = np.asarray(q_all, np.int64)
                    qq = idx[qq[np.all(m[qq], axis=1)]]
                    ce = np.asarray(ce_all, np.int64).reshape(-1, 2)
                    ce = (idx[ce[np.all(m[ce], axis=1)]] if len(ce)
                          else np.zeros((0, 2), np.int64))
                    split[u.safe_name] = (np.asarray(v_all, np.float64)[m],
                                          np.asarray(qq, np.int64).reshape(-1, 4),
                                          np.asarray(cc_all, np.int64)[m],
                                          np.asarray(ce, np.int64).reshape(-1, 2))
            if not same:
                print(f"  !! {key} {label}：重建的笼与 rd47 的 npz 不一致，"
                      f"退回几何拆分（cage_comp 用最近原顶点）")
        if split is None:
            sp = split_part_cage(sel, verts, quads, verbose=verbose)
            split = {k: (v, q, c, np.zeros((0, 2), np.int64)) for k, (v, q, c) in sp.items()}
        got_v = sum(v.shape[0] for v, _q, _c, _e in split.values())
        got_q = sum(q.shape[0] for _v, q, _c, _e in split.values())
        if got_q != len(quads) or got_v > len(verts):
            raise SystemExit(f"{key} {label}：拆分丢了四边形 ({got_q}/{len(quads)}) "
                             f"或顶点去重出错 ({got_v}/{len(verts)})")
        report["levels"][key] = {**report["levels"].get(key, {}),
                                 "ratio": ratio, "units": [u.safe_name for u in sel],
                                 "vertices": int(len(verts)), "quads": int(len(quads)),
                                 "points_before": int(sum(rows[u.safe_name]["actual"]
                                                          for u in sel))}
        for u in sel:
            v, q, cc, ce_built = split[u.safe_name]
            src_npz = BASE_CAGE / f"{u.safe_name}.npz"
            d = np.load(src_npz)
            fields = {k: np.asarray(d[k]) for k in d.files}
            base_ce = np.asarray(fields.get("crease_edges", np.zeros((0, 2)))).reshape(-1, 2)
            ce = (ce_built if rebuild is not None and
                  report["levels"][key].get("cage_rebuild_identical")
                  else (cage_creases(v, q, base_v=np.asarray(d["vertices"], np.float64),
                                     base_ce=base_ce)
                        if len(base_ce) else np.zeros((0, 2), np.int64)))
            fields["vertices"] = np.asarray(v, np.float64)
            fields["quads"] = np.asarray(q, np.int32)
            fields["cage_comp"] = np.asarray(cc, np.int32)
            fields["crease_edges"] = np.asarray(ce, np.int32).reshape(-1, 2)
            fields["no_fit"] = np.array(1, np.int8)
            fields["pin_boundary"] = np.array(0, np.int8)
            np.savez(out_cage / f"{u.safe_name}.npz", **fields)
            np.savez(out_fit / f"{u.safe_name}.npz",
                     vertices=np.asarray(v, np.float64),
                     quads=np.asarray(q, np.int64),
                     target=np.array(int(len(v)), np.int32))
            rows[u.safe_name]["actual"] = int(len(v))
            rows[u.safe_name]["mix_level"] = float(ratio)
            rows[u.safe_name]["mix_key"] = key
            report["units"].append({
                "safe_name": u.safe_name, "category": u.category, "part": key,
                "ratio": ratio, "vertices_before": int(np.asarray(d["vertices"]).shape[0]),
                "vertices_after": int(len(v)), "quads_after": int(len(q)),
                "cage_comp": ("rebuilt" if report["levels"][key].get(
                    "cage_rebuild_identical") else "nearest"),
                "crease_edges": int(len(ce)),
                "crease_edges_before": int(len(base_ce))})
    (out_cage / "_manifest.json").write_text(
        json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
    tot_v = sum(int(r["actual"]) for r in man["units"])
    tot_q = 0
    for r in man["units"]:
        d = np.load(out_cage / f"{r['safe_name']}.npz")
        tot_q += int(np.asarray(d["quads"]).shape[0])
    report["control_points"] = int(tot_v)
    report["patches"] = int(tot_q)
    (out_cage / "_mix.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    if verbose:
        print(f"[mix] {name}: {len(chosen)} 个单元换档，"
              f"{tot_v} 控制点 / {tot_q} 面片 -> {out_cage}")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description="M2.48 混合装配（逐零件选档）")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--spec", default=None, help="例如 \"脸皮=0.8,衣服-裙摆=0.8\"")
    ap.add_argument("--name", default=None)
    ap.add_argument("--budget", type=int, default=BUDGET)
    ap.add_argument("--cage-root", type=Path, default=MIX_CAGE_ROOT)
    ap.add_argument("--fit-root", type=Path, default=MIX_FIT_ROOT)
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.spec, a.name)
    cfg["budget"] = int(a.budget)
    p = write_config(cfg)
    rep = build_mix(cfg, cage_root=a.cage_root, fit_root=a.fit_root)
    print(f"[mix] 配置写在 {p}")
    print(json.dumps({k: rep[k] for k in ("name", "control_points", "patches", "levels")},
                     ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
