"""M2.44：(b) 旧模式 / 新模式并排 + M2.42 四条门槛判定。

基准 = **旧模式 1.0 档**（现在正式资产的质量）。阈值沿用 M2.42：
平均 IoU 下降 ≤0.002、最差视角 ≤0.005、深度 p95 增加 ≤20%、颜色 1 像素 ≤0.3。
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RATIOS = ["1.0", "0.9", "0.8", "0.7", "0.5", "0.35", "0.25"]
PARTS = ["身体皮肤", "头发-主发块", "脸皮", "衣服-上身", "衣服-裙摆"]
KEYS = ("iou_mean", "iou_worst", "depth_p50_mean", "depth_p95_mean",
        "color_mae_1px_mean")


def load(root, part, ratio, fixed=False):
    d = REPO / root / part / ratio
    for name in (("metrics_fixed.json", "metrics.json") if fixed
                 else ("metrics.json",)):
        p = d / name
        if p.exists():
            m = json.loads(p.read_text(encoding="utf-8"))
            return m
    return None


def main():
    out = {}
    for part in PARTS:
        base = load("tmp/rd", part, "1.0")
        if base is None:
            continue
        b = base["agg"]
        rows = []
        for r in RATIOS:
            old = load("tmp/rd", part, r)
            new = load("tmp/rd44", part, r, fixed=True)
            row = {"ratio": r}
            if old:
                row["old"] = {k: float(old["agg"][k]) for k in KEYS}
                row["old_patches"] = int(old.get("patches", 0))
                row["old_bytes"] = int(old.get("bake_bytes", 0))
            if new:
                row["new"] = {k: float(new["agg"][k]) for k in KEYS}
                row["new_patches"] = int(new.get("patches", 0))
                row["new_bytes"] = int(new.get("bake_bytes", 0))
                row["new_edge_bytes"] = int(new.get("edge_bytes", 0))
                d_iou = b["iou_mean"] - new["agg"]["iou_mean"]
                d_worst = b["iou_worst"] - new["agg"]["iou_worst"]
                d_dep = new["agg"]["depth_p95_mean"] / max(b["depth_p95_mean"], 1e-9) - 1
                d_col = new["agg"]["color_mae_1px_mean"] - b["color_mae_1px_mean"]
                row["verdict"] = bool(d_iou <= 0.002 and d_worst <= 0.005
                                      and d_dep <= 0.20 and d_col <= 0.30)
                row["delta"] = {"iou": d_iou, "worst": d_worst, "depth": d_dep,
                                "color": d_col}
            rows.append(row)
        out[part] = {"base_old_1.0": {k: float(b[k]) for k in KEYS},
                     "rows": rows}
    (REPO / "tmp/rd44/table.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    for part, d in out.items():
        print("==", part, "base", {k: round(v, 4) for k, v in d["base_old_1.0"].items()})
        for r in d["rows"]:
            line = "  %-5s" % r["ratio"]
            if "old" in r:
                line += " old %d片 IoU %.4f/%.4f dep %.2f/%.2f col %.2f" % (
                    r["old_patches"], r["old"]["iou_mean"], r["old"]["iou_worst"],
                    r["old"]["depth_p50_mean"], r["old"]["depth_p95_mean"],
                    r["old"]["color_mae_1px_mean"])
            if "new" in r:
                line += " | new %d片 IoU %.4f/%.4f dep %.2f/%.2f col %.2f" % (
                    r["new_patches"], r["new"]["iou_mean"], r["new"]["iou_worst"],
                    r["new"]["depth_p50_mean"], r["new"]["depth_p95_mean"],
                    r["new"]["color_mae_1px_mean"])
                line += "  %s" % ("过" if r.get("verdict") else "不过")
            print(line, flush=True)


if __name__ == "__main__":
    main()
