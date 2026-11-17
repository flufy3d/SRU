#!/usr/bin/env python
"""M2.52 D：最终配置里「哪些分量减了 / 减不动 / 能减但没减」，以及剩余片数按路线分类。

读：
  - 最终配置 `tmp/m248_cfg/<name>.json`（键可以是类别 / 单元 / `"<单元>#<分量>"`）；
  - 基准笼 `tmp/cage_grid/5000`（现有路线、现有点/片）；
  - 装配后笼 `tmp/cage_mix/<name>`（最终点/片）。

输出：按「状态 × 路线」的片数表 + 每个分量的明细（JSON / markdown）。

    python scripts/m2_52_routes.py --config tmp/m248_cfg/m252_final.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from m2_52_comp import comp_current, parse_key  # noqa: E402

BASE = REPO / "tmp" / "cage_grid" / "5000"
ROOT = REPO / "tmp" / "m252_comp"


def load_routes():
    sm = json.loads((BASE / "_summary.json").read_text(encoding="utf-8"))
    out = {}
    for r in sm["components"]:
        out.setdefault((r["unit"], int(r["comp"])), []).append(r.get("route", "?"))
    return {k: "+".join(sorted(set(v))) for k, v in out.items()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--cage-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "routes.json")
    ap.add_argument("--md", type=Path, default=ROOT / "routes.md")
    a = ap.parse_args(argv)
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    name = cfg["name"]
    mix = a.cage_dir or (REPO / "tmp" / "cage_mix" / name)
    cages = json.loads((ROOT / "cages.json").read_text(encoding="utf-8"))
    routes = load_routes()

    unit_levels = {}
    comp_levels = {}
    for k, v in (cfg.get("levels") or {}).items():
        u, c = parse_key(k)
        if c is None:
            unit_levels[u] = float(v)
        else:
            comp_levels[(u, c)] = float(v)

    rows = []
    for npz in sorted(BASE.glob("*.npz")):
        unit = npz.stem
        cur = comp_current(npz)
        if not cur:
            continue
        for comp, rec in cur.items():
            key = (unit, comp)
            mz = mix / f"{unit}.npz"
            if not mz.exists():
                continue
            after = comp_current(mz).get(comp, rec)
            now_r = routes.get(key, "?")
            ratio = comp_levels.get(key)
            ul = unit_levels.get(unit)
            if ratio is None and ul is not None and abs(ul - 1.0) > 1e-9:
                ratio = ul
            best_save = 0
            for r, v in (cages["units"].get(unit, {}).get("components", {}).get(str(comp), {})
                         .get("ratios", {}) or {}).items():
                best_save = max(best_save, int(v.get("saved_patches", 0)))
            saved = int(rec["quads"]) - int(after["quads"])
            if saved > 0:
                status = "reduced"
            elif best_save > 0:
                status = "reducible_not_applied"
            else:
                status = "stuck"
            rows.append({
                "unit": unit, "comp": comp, "route_now": now_r,
                "route_final": ("quadsimp" if (ratio is not None and saved != 0)
                                else now_r),
                "ratio": ratio, "category": cages["units"].get(unit, {}).get("category", ""),
                "points_before": int(rec["points"]), "quads_before": int(rec["quads"]),
                "points_after": int(after["points"]), "quads_after": int(after["quads"]),
                "saved": saved, "best_possible_saving": best_save, "status": status})
    by_status = Counter()
    by_status_quads = Counter()
    by_route = Counter()
    by_route_saved = Counter()
    for r in rows:
        by_status[r["status"]] += 1
        by_status_quads[r["status"]] += r["quads_after"]
        by_route[r["route_final"]] += r["quads_after"]
        by_route_saved[r["route_now"]] += r["saved"]
    total_before = sum(r["quads_before"] for r in rows)
    total_after = sum(r["quads_after"] for r in rows)
    res = {"config": str(a.config), "name": name,
           "patches_before": int(total_before), "patches_after": int(total_after),
           "saved": int(total_before - total_after),
           "by_status": dict(by_status), "by_status_quads": dict(by_status_quads),
           "by_route_after": dict(by_route), "by_route_saved": dict(by_route_saved),
           "rows": rows}
    a.out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    lines = ["| 状态 | 分量数 | 这些分量最终占的片数 |", "|---|---:|---:|"]
    for k in ("reduced", "reducible_not_applied", "stuck"):
        lines.append(f"| {k} | {by_status.get(k, 0)} | {by_status_quads.get(k, 0)} |")
    lines += ["", "| 最终路线 | 片数 |", "|---|---:|"]
    for k, v in sorted(by_route.items(), key=lambda kv: -kv[1]):
        lines.append(f"| {k} | {v} |")
    lines += ["", "| 原路线（被减过的分量） | 省下的片数 |", "|---|---:|"]
    for k, v in sorted(by_route_saved.items(), key=lambda kv: -kv[1]):
        if v > 0:
            lines.append(f"| {k} | {v} |")
    a.md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n合计 {total_before} → {total_after}（省 {total_before - total_after}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
