#!/usr/bin/env python
"""M2.45：新旧模式并排表 + 「最低可用档」判定（基准 = 旧模式 1.0 档）。

只读 `tmp/rd/<零件>/rd.json`（旧模式）与 `tmp/rd45/<零件>/rd.json`（修后的新模式）。
门槛沿用 `scripts/m2_42_rd.py` 里的四个常数（不改）。

  python scripts/m2_45_table.py --parts 身体皮肤 头发-主发块 脸皮 衣服-上身 衣服-裙摆
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import m2_42_rd as RD  # noqa: E402

KEYS = ("iou_mean", "iou_worst", "depth_p50_mean", "depth_p95_mean",
        "color_mae_1px_mean")


def load(root, part):
    p = Path(root) / RD.part_key(part) / "rd.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def rows_by_ratio(doc):
    out = {}
    for r in (doc or {}).get("rows", []):
        if r.get("error") or not r.get("agg"):
            continue
        out[float(r["ratio"])] = r
    return out


def lowest_acceptable_vs(base_agg, rows, ratios):
    """按门槛在 rows 里找最低可用档（基准 = base_agg，与被判定的模式无关）。"""
    best = None
    checked = []
    for ratio in ratios:
        r = rows.get(ratio)
        if r is None:
            continue
        a = r["agg"]
        d_mean = float(base_agg["iou_mean"]) - float(a["iou_mean"])
        d_worst = float(base_agg["iou_worst"]) - float(a["iou_worst"])
        d_p95 = (float(a["depth_p95_mean"]) - float(base_agg["depth_p95_mean"])) \
            / max(float(base_agg["depth_p95_mean"]), 1e-9)
        d_col = float(a["color_mae_1px_mean"]) - float(base_agg["color_mae_1px_mean"])
        ok = (d_mean <= RD.TH_MEAN_IOU_DROP + 1e-12
              and d_worst <= RD.TH_WORST_IOU_DROP + 1e-12
              and d_p95 <= RD.TH_DEPTH_P95_GROWTH + 1e-12
              and d_col <= RD.TH_COLOR_1PX_GROWTH + 1e-12)
        checked.append({"ratio": ratio, "ok": bool(ok), "d_iou_mean": d_mean,
                        "d_iou_worst": d_worst, "d_depth_p95_rel": d_p95,
                        "d_color_1px": d_col, "patches": r["patches"]})
        if ok:
            best = checked[-1]
    return best, checked


def main(argv=None):
    ap = argparse.ArgumentParser(description="M2.45 新旧并排表")
    ap.add_argument("--parts", nargs="+", required=True)
    ap.add_argument("--old-root", default=str(REPO / "tmp" / "rd"))
    ap.add_argument("--new-root", default=str(REPO / "tmp" / "rd45"))
    ap.add_argument("--out", default=str(REPO / "tmp" / "rd45" / "table.json"))
    a = ap.parse_args(argv)
    table = {}
    lines = ["# M2.45 新旧并排（基准 = 旧模式 1.0）\n"]
    for part in a.parts:
        old = rows_by_ratio(load(a.old_root, part))
        new = rows_by_ratio(load(a.new_root, part))
        if not old or not new:
            print("skip", part, "old" if not old else "", "new" if not new else "")
            continue
        ratios = sorted(set(old) & set(new), reverse=True)
        base = old[max(old)]["agg"]
        best_new, checked_new = lowest_acceptable_vs(base, new, ratios)
        best_old, _ = lowest_acceptable_vs(old[max(old)]["agg"], old, ratios)
        rec = {"ratios": {}, "base": "old 1.0",
               "accept_new": best_new, "accept_old": best_old,
               "checked_new": checked_new}
        for r in ratios:
            o, n = old[r], new[r]
            rec["ratios"][str(r)] = {
                "old": {k: o["agg"].get(k) for k in KEYS} | {"patches": o["patches"],
                                                             "bytes": o.get("bake_bytes")},
                "new": {k: n["agg"].get(k) for k in KEYS} | {"patches": n["patches"],
                                                             "bytes": n.get("bake_bytes")},
            }
        table[part] = rec
        lines.append(f"\n## {part}\n")
        lines.append("| 比例 | 片数(旧/新) | IoU 均 旧→新 | 最差 旧→新 | 深度中位 旧→新 | "
                     "深度 95 旧→新 | 颜色 1px 旧→新 |")
        lines.append("|---|---|---|---|---|---|---|")
        for r in ratios:
            d = rec["ratios"][str(r)]
            o, n = d["old"], d["new"]
            lines.append(
                f"| {r:g} | {o['patches']}/{n['patches']} | "
                f"{o['iou_mean']:.4f} → **{n['iou_mean']:.4f}** | "
                f"{o['iou_worst']:.4f} → **{n['iou_worst']:.4f}** | "
                f"{o['depth_p50_mean']:.2f} → **{n['depth_p50_mean']:.2f}** | "
                f"{o['depth_p95_mean']:.2f} → **{n['depth_p95_mean']:.2f}** | "
                f"{o['color_mae_1px_mean']:.2f} → **{n['color_mae_1px_mean']:.2f}** |")
        acc = (f"\n最低可用档（基准 = 旧 1.0）：旧模式 "
               f"{best_old['ratio'] if best_old else None}，新模式 "
               f"{best_new['ratio'] if best_new else None}（"
               f"{best_new['patches'] if best_new else 0} 片，省 "
               f"{int(base and old[max(old)]['patches'] - (best_new['patches'] if best_new else 0))} 片）\n")
        lines.append(acc)
        print(part, "accept new", best_new and best_new["ratio"],
              "old", best_old and best_old["ratio"], flush=True)
    Path(a.out).write_text(json.dumps(table, indent=1, ensure_ascii=False), encoding="utf-8")
    (Path(a.out).parent / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
