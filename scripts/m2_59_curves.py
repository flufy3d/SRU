#!/usr/bin/env python
"""M2.59 B：三条建笼曲线的图（IoU / 深度 p95 / 位移后曲面 p95 对面片数）。

输入 `tmp/spot/q_summary.json`（`scripts/m2_59_spot.py` 的输出）。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt

_CJK = None
for _p in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
           "C:/Windows/Fonts/simsun.ttc"):
    if Path(_p).exists():
        font_manager.fontManager.addfont(_p)
        _CJK = font_manager.FontProperties(fname=_p).get_name()
        break
if _CJK:
    plt.rcParams["font.family"] = _CJK
plt.rcParams["axes.unicode_minus"] = False


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, default=Path("tmp/spot/q_summary.json"))
    ap.add_argument("--out", type=Path, default=Path("docs/images/m2_59_curves.png"))
    a = ap.parse_args(argv)
    d = json.loads(a.json.read_text(encoding="utf-8"))
    rows = d["rows"]
    series = {}
    for route in ("quadsimp", "QuadriFlow", "理想笼"):
        pts = [r for r in rows if r["label"] == route]
        pts.sort(key=lambda r: r["patches"])
        series[route] = pts
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    specs = [("iou_mean", "IoU 平均（越高越好）", 0.94, None),
             ("depth_p95_rel", "深度 p95 / 包围盒对角线（%，越低越好）", None, None),
             ("surface_p95", "位移后曲面 p95（mm，越低越好）", None, None)]
    styles = {"quadsimp": ("o", "#c0504d"), "QuadriFlow": ("s", "#2f6fb0"),
              "理想笼": ("*", "#2e8b57")}
    for ax, (key, title, ymin, ymax) in zip(axes, specs):
        for route, pts in series.items():
            if not pts:
                continue
            x = [p["patches"] for p in pts]
            y = [p[key] * (100 if key == "depth_p95_rel" else 1) for p in pts]
            mk, col = styles[route]
            ax.plot(x, y, marker=mk, color=col, label=route, lw=1.8,
                    ms=10 if route == "理想笼" else 5)
        ax.set_xscale("log")
        ax.set_xlabel("面片数")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        if ymin is not None:
            ax.set_ylim(bottom=ymin)
        if key == "iou_mean":
            ax.axhline(0.98, color="k", ls="--", lw=1, label="判据 0.98")
            ax.axhline(0.97, color="k", ls=":", lw=1, label="判据 0.97（最差）")
    axes[0].legend(fontsize=8)
    fig.suptitle("M2.59 Spot：quadsimp | QuadriFlow | 理想笼 244", fontsize=11)
    fig.tight_layout()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=130)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
