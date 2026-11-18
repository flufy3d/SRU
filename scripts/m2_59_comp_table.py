#!/usr/bin/env python
"""M2.59 C：把逐分量度量 JSON 汇总成表（成功/失败、同质量片数比、边界）。

读 `scripts/m2_59_mingyue.py metric` 的输出（可多份），每行是：
  - existing：现有笼在该分量里的那一部分；
  - qf@r：QuadriFlow 在「现有片数 × r」建的笼；
  - quadsimp@r：同片数附近、用 `m2_52_comp.build_component_cage` 重建的笼。

“同质量片数比” = 在所有 qf 档里找 IoU ≥ existing 且 残差 p95 ≤ existing 的最小片数，
除以现有片数；找不到写 “—”。

    python scripts/m2_59_comp_table.py --json tmp/m259_comp/rest_metrics_a.json ... \
        --out tmp/m259_comp/table.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load(paths):
    comps = {}
    for p in paths:
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        for k, c in d.get("components", {}).items():
            base = comps.setdefault(k, {"unit": c["unit"], "comp": c["comp"],
                                        "current_points": c.get("current_points"),
                                        "current_quads": c.get("current_quads"),
                                        "input_topology": c.get("input_topology"),
                                        "existing": None, "runs": {}})
            for m in c.get("metrics", []):
                if m["tag"] == "existing":
                    base["existing"] = m
            for r in c.get("runs", []):
                slot = base["runs"].setdefault(r["ratio"], {"run": r})
                for m in r.get("metrics", []):
                    slot[m["tag"]] = m
                slot.setdefault("run", r)
    return comps


def fmt(m):
    if not m:
        return ["—"] * 9
    return [f"{m['points']}/{m['quads']}",
            f"{m['iou_mean']:.3f}", f"{m['iou_worst']:.3f}",
            f"{m['depth_p50_mean']:.1f}", f"{m['depth_p95_worst']:.1f}",
            f"{m['color_mae_1px']:.2f}", f"{m['resid_p50_mm']:.2f}",
            f"{m['resid_p95_mm']:.2f}", f"{m['severity']:.1f}"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    comps = load(a.json)
    lines = ["# M2.59 C：溟月分量的 QuadriFlow 对照（单分量口径：5 视角 320² 或 256²）", "",
             "IoU/深度/颜色/残差/severity 与 `m2_54_audit` 同口径；"
             "「点/片」是笼的控制点/四边形数。", ""]
    summary = {}
    for key in sorted(comps, key=lambda k: (comps[k]["unit"], comps[k]["comp"])):
        c = comps[key]
        top = c.get("input_topology") or {}
        cur_q = c.get("current_quads") or 0
        lines += [f"## {key}", "",
                  f"原网格 {top.get('verts')} 顶点 / {top.get('tris')} 三角形；"
                  f"边界 {top.get('boundary_edges')} 边 / {top.get('boundary_loops')} 环；"
                  f"非流形边 {top.get('nonmanifold_edges')}；"
                  f"现有笼 {c.get('current_points')} 点 / {cur_q} 片。", "",
                  "| 路线 | 点/片 | IoU均 | IoU最差 | 深度p50 | 深度p95(最差) | 颜色1px | 残差p50 | 残差p95 | severity |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        lines.append("| existing | " + " | ".join(fmt(c["existing"])) + " |")
        rows = []
        for r in sorted(c["runs"]):
            slot = c["runs"][r]
            run = slot["run"]
            qf = slot.get(f"qf@{r:g}")
            qs = slot.get(f"quadsimp@{r:g}")
            if qf:
                lines.append(f"| qf @{r:g} | " + " | ".join(fmt(qf)) + " |")
                rows.append(("qf", qf, run))
            if qs:
                lines.append(f"| quadsimp @{r:g} | " + " | ".join(fmt(qs)) + " |")
        lines.append("")
        # 边界：QuadriFlow 原始输出 / 拟合后（控制顶点）/ 极限曲面
        bnd_lines = []
        for r in sorted(c["runs"]):
            run = c["runs"][r]["run"]
            raw = run.get("boundary_raw") or {}
            fit = run.get("boundary_fitted") or {}
            lim = run.get("boundary_limit") or {}
            cage = run.get("cage") or {}
            bnd_lines.append(
                f"@{r:g}: QF {run['quadriflow'].get('face_count', '—')} 面"
                f"（目标 {run.get('target_faces')}，偏 "
                f"{100 * (run.get('face_deviation') or 0):.1f}%），"
                f"边界点 {raw.get('boundary_vertices', 0)}"
                f"/{raw.get('boundary_vertices_orig', 0)}，"
                f"原始偏 p95 {raw.get('boundary_dev_p95_mm', float('nan')):.2f} mm，"
                f"极限偏 p95 {lim.get('boundary_dev_p95_mm', float('nan')):.2f} mm；"
                f"长宽比 p95 {cage.get('aspect_p95', float('nan')):.2f}，"
                f">90° {100 * (cage.get('dihedral_gt90') or 0):.1f}%")
        shapes = [x for x in c["runs"].values() if "run" in x]
        if bnd_lines:
            lines += ["边界与笼质量：", ""] + [f"- {s}" for s in bnd_lines] + [""]
        # 同质量最小片数
        ex = c["existing"]
        best = None
        if ex:
            for r in sorted(c["runs"]):
                qf = c["runs"][r].get(f"qf@{r:g}")
                if not qf:
                    continue
                if (qf["iou_mean"] >= ex["iou_mean"] - 0.005
                        and qf["resid_p95_mm"] <= ex["resid_p95_mm"] + 0.5):
                    if best is None or qf["quads"] < best["quads"]:
                        best = qf
        if ex and best:
            ratio = best["quads"] / max(ex["quads"], 1)
            lines += [f"**同质量片数比**：QuadriFlow {best['quads']} 片 / 现有 "
                      f"{ex['quads']} 片 = **{ratio:.2f}×**"
                      f"（IoU {best['iou_mean']:.3f} 对 {ex['iou_mean']:.3f}，"
                      f"残差 p95 {best['resid_p95_mm']:.2f} 对 {ex['resid_p95_mm']:.2f} mm）", ""]
            summary[key] = {"quads": best["quads"], "existing": ex["quads"],
                            "ratio": ratio, "iou": best["iou_mean"],
                            "iou_existing": ex["iou_mean"],
                            "r95": best["resid_p95_mm"],
                            "r95_existing": ex["resid_p95_mm"]}
        else:
            lines += ["**同质量片数比**：无（没有任何 QuadriFlow 档同时不差于现有笼的 "
                      "IoU 与残差）", ""]
            summary[key] = {"quads": None, "existing": ex["quads"] if ex else None,
                            "ratio": None}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    (Path(a.out).with_suffix(".json")).write_text(
        json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
