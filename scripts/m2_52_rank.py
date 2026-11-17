#!/usr/bin/env python
"""M2.52 B3：用单分量结果排序「每省一片的代价」。

输入：
  `tmp/m252_comp/cages.json`   每个 (分量, 档位) 的点数 / 片数（建笼表）
  `tmp/m252_comp/metrics/*.json` 每个 (分量, 档位) 与 `existing` 的画面指标
  `tmp/m252_comp/weights.json`  每个分量在整套口径的 3 镜头 + 24 环绕视角里占的像素

每个 (分量, 档位)：
  saved        = 现有多边形数 − 该档多边形数
  Δcolor       = 单分量 1 像素口径颜色误差（该档 − existing）
  Δdepth95     = 单分量深度 95 分位（mm，该档 − existing）
  Δresid95     = 单分量残差 95 分位（mm，该档 − existing；M2.45 口径）
  Δiou_mean    = existing − 该档（正数 = 变差）
  Δiou_worst   = existing − 该档（最差视角）
  代价估计     cost = w × ( max(0,Δcolor) + 0.1×max(0,Δdepth95) + 0.1×max(0,Δresid95)
                            + 50×max(0,Δiou_mean) )
  w            = 该分量在整套环绕视角里的可见像素占比（跨视角相加后归一）

  每省一片的代价 = cost / saved（从小到大排）。

「单分量门槛」与 M2.42/M2.47 的同名四条一致（相对 existing）：平均 IoU 下降
≤0.002、最差视角 ≤0.005、深度 95 分位 ≤+20%、颜色 1 像素口径 ≤+0.3。过不了的
档位在表里标 `over`，不进 C 的候选池（C 仍会实测，但先验上排最后）。

    python scripts/m2_52_rank.py --out tmp/m252_comp/rank.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "tmp" / "m252_comp"

TH_IOU_MEAN = 0.002
TH_IOU_WORST = 0.005
TH_DEPTH_P95_REL = 0.20
TH_COLOR_1PX = 0.30


def load_metrics():
    out = {}
    for p in sorted((ROOT / "metrics").glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        key = (d["unit"], int(d["comp"]), "existing" if d.get("existing") else float(d["ratio"]))
        out[key] = d
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "rank.json")
    ap.add_argument("--md", type=Path, default=ROOT / "rank.md")
    ap.add_argument("--weights", type=Path, default=ROOT / "weights.json")
    a = ap.parse_args(argv)
    cages = json.loads((ROOT / "cages.json").read_text(encoding="utf-8"))
    met = load_metrics()
    weights = {}
    if a.weights.exists():
        wj = json.loads(a.weights.read_text(encoding="utf-8"))
        weights = {k: v["share"] for k, v in wj["components"].items()}
    rows = []
    for unit, ur in cages["units"].items():
        for comp, e in ur["components"].items():
            ci = int(comp)
            base = met.get((unit, ci, "existing"))
            if base is None:
                continue
            b = base["agg"]
            w = float(weights.get(f"{unit}#{ci}", 0.0))
            for r, v in e["ratios"].items():
                m = met.get((unit, ci, float(r)))
                if m is None or v.get("saved_patches", 0) <= 0:
                    continue
                g = m["agg"]
                d_color = float(g["color_mae_1px_mean"]) - float(b["color_mae_1px_mean"])
                d_iou_mean = float(b["iou_mean"]) - float(g["iou_mean"])
                d_iou_worst = float(b["iou_worst"]) - float(g["iou_worst"])
                d_depth = float(g["depth_p95_mean"]) - float(b["depth_p95_mean"])
                d_depth_rel = d_depth / max(float(b["depth_p95_mean"]), 1e-9)
                d_resid = float(m["residual_p95_mm"]) - float(base["residual_p95_mm"])
                ok = (d_iou_mean <= TH_IOU_MEAN and d_iou_worst <= TH_IOU_WORST
                      and d_depth_rel <= TH_DEPTH_P95_REL and d_color <= TH_COLOR_1PX)
                why = []
                if d_iou_mean > TH_IOU_MEAN:
                    why.append(f"IoU均+{d_iou_mean:.4f}")
                if d_iou_worst > TH_IOU_WORST:
                    why.append(f"IoU差+{d_iou_worst:.4f}")
                if d_depth_rel > TH_DEPTH_P95_REL:
                    why.append(f"深度95+{d_depth_rel*100:.0f}%")
                if d_color > TH_COLOR_1PX:
                    why.append(f"颜色+{d_color:.2f}")
                cost = w * (max(0.0, d_color) + 0.1 * max(0.0, d_depth)
                            + 0.1 * max(0.0, d_resid) + 50.0 * max(0.0, d_iou_mean))
                saved = int(v["saved_patches"])
                rows.append({
                    "unit": unit, "comp": ci, "ratio": float(r), "saved": saved,
                    "weight": w, "cost": cost, "cost_per_patch": cost / max(saved, 1),
                    "d_color": d_color, "d_iou_mean": d_iou_mean,
                    "d_iou_worst": d_iou_worst, "d_depth95": d_depth,
                    "d_resid95": d_resid, "accept_single": bool(ok),
                    "over_why": "; ".join(why),
                    "quads": int(v["quads"]), "points": int(v["points"]),
                    "current_quads": int(e["current_quads"]),
                    "current_points": int(e["current_points"]),
                    "routes": e["routes"],
                    "clearance_p50_mm": (e.get("clearance") or {}).get("p50_mm"),
                    "single": {"iou_mean": g["iou_mean"], "iou_worst": g["iou_worst"],
                               "depth_p95": g["depth_p95_mean"],
                               "color_1px": g["color_mae_1px_mean"],
                               "resid_p95": m["residual_p95_mm"]},
                    "existing": {"iou_mean": b["iou_mean"], "iou_worst": b["iou_worst"],
                                 "depth_p95": b["depth_p95_mean"],
                                 "color_1px": b["color_mae_1px_mean"],
                                 "resid_p95": base["residual_p95_mm"]}})
    rows.sort(key=lambda r: (not r["accept_single"], r["cost_per_patch"]))
    (a.out).write_text(json.dumps({"thresholds": {"iou_mean": TH_IOU_MEAN,
                                                  "iou_worst": TH_IOU_WORST,
                                                  "depth_p95_rel": TH_DEPTH_P95_REL,
                                                  "color_1px": TH_COLOR_1PX},
                                   "weights_total_share": sum(weights.values()),
                                   "rows": rows}, indent=1, ensure_ascii=False),
                       encoding="utf-8")
    lines = ["| # | 分量 | 档 | 片数 前→后 | 省 | 权重 | ΔIoU均 | Δ颜色 | Δ深度95 | Δ残差95 | 代价/片 | 单分量门槛 |",
             "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for i, r in enumerate(rows[:80], 1):
        lines.append(
            f"| {i} | `{r['unit']}#{r['comp']}` | {r['ratio']:g} | "
            f"{r['current_quads']}→{r['quads']} | {r['saved']} | {r['weight']*100:.2f}% | "
            f"{r['d_iou_mean']:+.4f} | {r['d_color']:+.2f} | {r['d_depth95']:+.2f} | "
            f"{r['d_resid95']:+.2f} | {r['cost_per_patch']*1e4:.2f}e-4 | "
            f"{'过' if r['accept_single'] else '**over**：' + r['over_why']} |")
    a.md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:40]))
    print(f"\nwrote {a.out} / {a.md}（{len(rows)} 行）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
