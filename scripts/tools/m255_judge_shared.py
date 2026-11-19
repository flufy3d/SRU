#!/usr/bin/env python
"""M2.55：对「旧规则 + 新位移模式 1.0」（`tmp/m248_eval/m249_shared.json`）判定。

与 `tmp/m252_judge.py` 相同的容差（深度 / 颜色 2%，IoU / 类别 0.0005，孤立色点
max(+2, +2%)），只是基线换成旧规则 1.0。用于回答「任何镜头的颜色不比旧规则差
超过 2%」这一条。

    .venv/Scripts/python.exe -X utf8 tmp/m255_judge_shared.py \
        tmp/m248_eval/m255_a.json tmp/m248_eval/m255_reduced.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import m2_48_eval as EV  # noqa: E402

SHARED = REPO / "tmp" / "m248_eval" / "m249_shared.json"


def judge(cand_path, base_path=SHARED, verbose=True):
    cand = json.loads(Path(cand_path).read_text(encoding="utf-8"))
    base = json.loads(Path(base_path).read_text(encoding="utf-8"))
    items = EV.compare(cand, base)
    for k, v in items.items():
        if k.endswith(".color_dots"):
            lim = max(2.0, 0.02 * abs(float(v["base"])))
            v["ok"] = bool(float(v["cand"]) <= float(v["base"]) + lim)
            v["limit"] = lim
    extra = cand.get("extra") or {}
    items.update(EV.compare_checks(extra, base.get("extra") or {}))
    bad = {k: v for k, v in items.items() if not v["ok"]}
    if verbose:
        print(f"{Path(cand_path).stem}: {len(items) - len(bad)}/{len(items)} 项通过"
              f"（基线 {Path(base_path).stem}）")
        for k, v in bad.items():
            print(f"  越线 {k}: cand {v.get('cand')} base {v.get('base')} "
                  f"limit {v.get('limit')} rel {v.get('rel')}")
        # 颜色专项
        print("  颜色（1px 口径，相对旧规则 1.0）：")
        for k, v in items.items():
            if k.endswith(".color_mae_1px") or k.endswith(".color_mae"):
                print(f"    {k:42s} cand {v['cand']:.3f} base {v['base']:.3f} "
                      f"rel {100.0 * (v['cand'] / max(v['base'], 1e-9) - 1):+.2f}%")
    return items, bad


if __name__ == "__main__":
    for p in sys.argv[1:]:
        judge(Path(p))
