#!/usr/bin/env python
"""M2.60 曲线图：片数 – 轮廓重合度 / 深度 95 分位，五条线并排。

读两份评估 JSON（同一套参考缓存 `tmp/spot/q_ref/s512`、同一套 16 视角口径）：
- `tmp/spot/q_eval_all.json`：M2.57/M2.59 的 quadsimp、QuadriFlow、理想笼；
- `tmp/spot/h_eval.json`：本轮 A / B / C 三条路线。

    python scripts/m2_60_curves.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SPOT = REPO / "tmp" / "spot"
DOC = REPO / "docs" / "images"
CRIT_IOU = 0.98
CRIT_DEPTH_REL = 0.007


def _rows(path, kind):
    if not Path(path).exists():
        return []
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for rec in d.get("assets", []):
        agg, geo = rec["agg"], rec["geom"]
        out.append({"src": Path(rec["asset"]).stem, "kind": kind,
                    "patches": rec["patches"],
                    "iou": agg.get("iou_mean", 0.0),
                    "depth_rel": agg.get("depth_p95_mean", 0.0) / geo["bbox_diag_mm"],
                    "depth95": agg.get("depth_p95_mean", 0.0)})
    return out


def collect():
    rows = []
    for r in _rows(SPOT / "q_eval_all.json", "existing"):
        s = r["src"]
        if s.startswith("spot_") and s != "spot_ideal180":
            r["line"] = "现有（三角配对 + 弦收缩）"
        elif s == "spot_ideal180":
            r["line"] = "理想控制网格"
        elif s.startswith("q_"):
            r["line"] = "QuadriFlow（均匀密度）"
        else:
            continue
        rows.append(r)
    for r in _rows(SPOT / "h_eval.json", "new"):
        s = r["src"]
        if s.startswith("h_aq"):
            r["line"] = "A 弦收缩（原代价：按省下片数摊）"
        elif s.startswith("h_a"):
            r["line"] = "A 弦收缩（按误差 / 特征尺寸）"
        elif s.startswith("h_b"):
            r["line"] = "B QuadriFlow 密网格 + 弦收缩"
        elif s.startswith("h_c"):
            r["line"] = "C 局部弦段收缩"
        else:
            continue
        rows.append(r)
    return rows


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for _f in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"):
        if Path(_f).exists():
            matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
            matplotlib.rcParams["axes.unicode_minus"] = False
            break

    rows = collect()
    lines = ["现有（三角配对 + 弦收缩）", "QuadriFlow（均匀密度）",
             "A 弦收缩（原代价：按省下片数摊）", "A 弦收缩（按误差 / 特征尺寸）",
             "B QuadriFlow 密网格 + 弦收缩", "C 局部弦段收缩", "理想控制网格"]
    style = {
        lines[0]: dict(color="#1f77b4", marker="o"),
        lines[1]: dict(color="#ff7f0e", marker="s"),
        lines[2]: dict(color="#2ca02c", marker="^", linestyle="--"),
        lines[3]: dict(color="#2ca02c", marker="^"),
        lines[4]: dict(color="#9467bd", marker="v"),
        lines[5]: dict(color="#8c564b", marker="D"),
        lines[6]: dict(color="#d62728", marker="*", markersize=14, linestyle="none"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=130)
    for name in lines:
        sel = [r for r in rows if r.get("line") == name]
        if not sel:
            continue
        sel.sort(key=lambda r: r["patches"])
        x = [r["patches"] for r in sel]
        st = style[name]
        if name == lines[6]:
            axes[0].plot(x, [r["iou"] for r in sel], label=f"{name}（{x[0]} 片）", **st)
            axes[1].plot(x, [100 * r["depth_rel"] for r in sel], label=name, **st)
            continue
        axes[0].plot(x, [r["iou"] for r in sel], label=name, **st)
        axes[1].plot(x, [100 * r["depth_rel"] for r in sel], label=name, **st)
    axes[0].axhline(CRIT_IOU, color="#999999", linestyle=":", linewidth=1)
    axes[0].text(120, CRIT_IOU + 0.002, "判据 平均 IoU ≥ 0.98", fontsize=8, color="#666666")
    axes[0].set_xlabel("面片数")
    axes[0].set_ylabel("平均轮廓重合度（16 视角）")
    axes[0].set_xscale("log")
    axes[0].set_xticks([40, 80, 120, 180, 244, 300, 400, 600, 900, 1200])
    axes[0].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axes[1].axhline(100 * CRIT_DEPTH_REL, color="#999999", linestyle=":", linewidth=1)
    axes[1].text(120, 100 * CRIT_DEPTH_REL + 0.05,
                 "判据 深度 p95 ≤ 0.7% 对角线", fontsize=8, color="#666666")
    axes[1].set_xlabel("面片数")
    axes[1].set_ylabel("深度 p95（% 包围盒对角线）")
    axes[1].set_xscale("log")
    axes[1].set_xticks([40, 80, 120, 180, 244, 300, 400, 600, 900, 1200])
    axes[1].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axes[0].set_title("Spot：片数 – 轮廓重合度（右上更好）")
    axes[1].set_title("Spot：片数 – 深度 95 分位（右下更好）")
    for ax in axes:
        ax.grid(alpha=0.25, which="both")
        ax.legend(fontsize=7.5, loc="best")
    fig.tight_layout()
    DOC.mkdir(parents=True, exist_ok=True)
    out = DOC / "m2_60_curves.png"
    fig.savefig(out)
    fig.savefig(SPOT / "m2_60_curves.png")
    print("saved", out)

    # 表
    L = ["| 路线 | 片 | IoU均 | 深度p95 %对角 |", "|---|---:|---:|---:|"]
    for name in lines:
        for r in sorted([r for r in rows if r.get("line") == name],
                        key=lambda r: r["patches"]):
            L.append(f"| {name} | {r['patches']} | {r['iou']:.4f} | "
                     f"{100 * r['depth_rel']:.2f}% |")
    (SPOT / "m2_60_curve_table.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.exit(main())
