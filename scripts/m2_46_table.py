#!/usr/bin/env python
"""M2.46：新旧两套资产的并排表（三镜头 + 按零件类别）。

    .venv/Scripts/python.exe -X utf8 scripts/m2_46_table.py \
        --old-json tmp/m2_5_eval_m2_40_base.json \
        --new-json tmp/m2_5_eval_m246_shared.json \
        --old-tag zero --new-tag shared --out tmp/m246_table.md

输入是两个 `scripts/m2_5_eval.py` 的输出。默认只打印 Markdown，不改任何数字。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

SHOT_NAME = {"upper": "胸像", "face": "脸部", "full": "全身"}
CATS = ["脸皮", "眼睛-眼白", "眼睛-虹膜", "头发-主发块", "头发-摇摆束",
        "身体皮肤", "头部-后脑皮肤", "衣服-上身", "衣服-下身", "衣服-裙摆",
        "配饰", "配饰-丝带", "配饰-鲸尾", "眉毛", "睫毛", "口内-内壁", "口内-牙",
        "口内-唇", "口内-舌"]


def _get(d, *keys, default=0.0):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _fmt(x, nd=4, scale=1.0):
    return f"{float(x) * scale:.{nd}f}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-json", type=Path, required=True)
    ap.add_argument("--new-json", type=Path, required=True)
    ap.add_argument("--old-tag", default="old")
    ap.add_argument("--new-tag", default="new")
    ap.add_argument("--out", type=Path, default=REPO / "tmp" / "m246_table.md")
    a = ap.parse_args(argv)
    old = json.loads(a.old_json.read_text(encoding="utf-8"))
    new = json.loads(a.new_json.read_text(encoding="utf-8"))
    lines = []

    def w(s=""):
        lines.append(s)

    w(f"# M2.46 整套资产 {a.old_tag} vs {a.new_tag}")
    w()
    w(f"- 旧：`{a.old_json}`（{old['patches']} 片 / {old['control_points']} 点，"
      f"烘焙 {old['bake_bytes']} B）")
    w(f"- 新：`{a.new_json}`（{new['patches']} 片 / {new['control_points']} 点，"
      f"烘焙 {new['bake_bytes']} B）")
    w()
    w("## 三镜头")
    w()
    w("| 镜头 | 指标 | " + a.old_tag + " | " + a.new_tag + " | 差 |")
    w("|---|---|---:|---:|---:|")
    for shot in ("upper", "face", "full"):
        if shot not in old["shots"] or shot not in new["shots"]:
            continue
        o, n = old["shots"][shot]["dispcolor"], new["shots"][shot]["dispcolor"]
        rows = [
            ("轮廓 IoU", o["iou"], n["iou"], 4),
            ("类别一致率", o["category_agreement"], n["category_agreement"], 4),
            ("深度中位 mm", o["depth_median_mm"], n["depth_median_mm"], 3),
            ("深度 95 分位 mm", o["depth_p95_mm"], n["depth_p95_mm"], 2),
            ("颜色 MAE 1px", o.get("color_mae_1px", 0), n.get("color_mae_1px", 0), 2),
            ("颜色 MAE 原口径", o.get("color_mae", 0), n.get("color_mae", 0), 2),
            ("覆盖像素", o.get("covered_pixels", 0), n.get("covered_pixels", 0), 0),
        ]
        for name, ov, nv, nd in rows:
            if nd == 0:
                w(f"| {SHOT_NAME[shot]} | {name} | {int(ov)} | {int(nv)} | "
                  f"{int(nv) - int(ov):+d} |")
            else:
                w(f"| {SHOT_NAME[shot]} | {name} | {ov:.{nd}f} | {nv:.{nd}f} | "
                  f"{nv - ov:+.{nd}f} |")
    w()
    w("## 按零件类别：深度（类别一致的像素上）")
    w()
    w("| 类别 | 镜头 | " + a.old_tag + " 中位/95 | " + a.new_tag + " 中位/95 | 像素 |")
    w("|---|---|---|---|---:|")
    for shot in ("upper", "face", "full"):
        if shot not in old["shots"] or shot not in new["shots"]:
            continue
        od = old["shots"][shot]["dispcolor"].get("depth_by_category", {})
        nd = new["shots"][shot]["dispcolor"].get("depth_by_category", {})
        for c in CATS:
            if c not in od or c not in nd:
                continue
            w(f"| {c} | {SHOT_NAME[shot]} | "
              f"{od[c]['depth_median_mm']:.2f}/{od[c]['depth_p95_mm']:.2f} | "
              f"{nd[c]['depth_median_mm']:.2f}/{nd[c]['depth_p95_mm']:.2f} | "
              f"{nd[c]['pixels']} |")
    w()
    w("## 按零件类别：颜色（MAE，原口径 / 1 像素口径按像素集近似）")
    w()
    w("| 类别 | 镜头 | " + a.old_tag + " | " + a.new_tag + " | 差 |")
    w("|---|---|---:|---:|---:|")
    for shot in ("upper", "face", "full"):
        if shot not in old["shots"] or shot not in new["shots"]:
            continue
        oc = old["shots"][shot]["dispcolor"].get("color_by_category", {})
        nc = new["shots"][shot]["dispcolor"].get("color_by_category", {})
        for c in CATS:
            if c not in oc or c not in nc:
                continue
            w(f"| {c} | {SHOT_NAME[shot]} | {oc[c]['color_mae']:.2f} | "
              f"{nc[c]['color_mae']:.2f} | {nc[c]['color_mae'] - oc[c]['color_mae']:+.2f} |")
    w()
    w("## 按零件类别：轮廓（该类的 IoU / 召回 / 精度）")
    w()
    w("| 类别 | 镜头 | IoU 旧→新 | 召回 旧→新 | 精度 旧→新 |")
    w("|---|---|---|---|---|")
    for shot in ("upper", "face", "full"):
        if shot not in old["shots"] or shot not in new["shots"]:
            continue
        os_ = old["shots"][shot]["dispcolor"].get("category_split", {})
        ns_ = new["shots"][shot]["dispcolor"].get("category_split", {})
        for c in CATS:
            if c not in os_ or c not in ns_:
                continue
            w(f"| {c} | {SHOT_NAME[shot]} | {os_[c]['iou']:.4f}→{ns_[c]['iou']:.4f} | "
              f"{os_[c]['recall']:.4f}→{ns_[c]['recall']:.4f} | "
              f"{os_[c]['precision']:.4f}→{ns_[c]['precision']:.4f} |")
    txt = "\n".join(lines) + "\n"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(txt, encoding="utf-8")
    print(txt)
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
