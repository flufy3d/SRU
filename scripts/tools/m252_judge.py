#!/usr/bin/env python
"""M2.52 C：判定一份整套评估 JSON 是否可接受。

规则（与任务一致，全部相对旧模式基线 `tmp/m248_eval/m249_zero.json`）：
  - IoU / 类别一致率：每项允许 0.0005 的下降；
  - 深度中位 / 95 分位、颜色两种口径：每项允许 2% 的上升；
  - 孤立色点：每项允许 max(+2 个, +2%)；**嘴部近景**另按「不多于新模弐 1.0
    资产（`tmp/m248_eval/m249_shared.json`）的值 +2」判（该镜头正式新模式自己就
    是 110 对 87，用旧基线不可达）；
  - 表情转移 40/40、变形后内部破洞率 ≤ 0.05%（只在最终配置上跑）。

    python tmp/m252_judge.py tmp/m248_eval/m252_s0a.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import m2_48_eval as EV  # noqa: E402

ZERO = REPO / "tmp" / "m248_eval" / "m249_zero.json"
SHARED = REPO / "tmp" / "m248_eval" / "m249_shared.json"


def judge(cand_path: Path, zero_path: Path = ZERO, shared_path: Path = SHARED,
          verbose: bool = True):
    cand = json.loads(Path(cand_path).read_text(encoding="utf-8"))
    zero = json.loads(Path(zero_path).read_text(encoding="utf-8"))
    shared = json.loads(Path(shared_path).read_text(encoding="utf-8"))
    items = EV.compare(cand, zero)
    # 孤立色点：统一改成 max(+2, +2%)
    for k, v in items.items():
        if k.endswith(".color_dots"):
            lim = max(2.0, 0.02 * abs(float(v["base"])))
            v["ok"] = bool(float(v["cand"]) <= float(v["base"]) + lim)
            v["limit"] = lim
    # 嘴部近景：基线换成新模式 1.0 的 +2
    mk = "shot_mouth_closeup.color_dots"
    if mk in items and shared.get("shots", {}).get("mouth_closeup"):
        b = float(shared["shots"]["mouth_closeup"]["color_dots"])
        c = float(items[mk]["cand"])
        items[mk].update({"base": b, "delta": c - b, "limit": 2.0,
                          "ok": bool(c <= b + 2.0), "baseline": "m249_shared"})
    extra = cand.get("extra") or {}
    items.update(EV.compare_checks(extra, zero.get("extra") or {}))
    bad = {k: v for k, v in items.items() if not v["ok"]}
    if verbose:
        print(f"{Path(cand_path).stem}: {len(items) - len(bad)}/{len(items)} 项通过"
              f"（{cand.get('patches')} 片 / {cand.get('control_points')} 点）")
        for k, v in bad.items():
            print(f"  越线 {k}: cand {v.get('cand')} base {v.get('base')} "
                  f"limit {v.get('limit')} rel {v.get('rel')}")
    return items, bad


if __name__ == "__main__":
    for p in sys.argv[1:]:
        judge(Path(p))
