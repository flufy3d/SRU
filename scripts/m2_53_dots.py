#!/usr/bin/env python
"""M2.53：孤立色点按类别并排（噪声证据）。

    python scripts/m2_53_dots.py --tags m249_shared m253_int_shared m253_int_probe \
        --view bust_h090

打印：
- 指定视角的「类别 × 资产」色点数（M2.52 4.5 节那张表的格式）；
- 24 个环绕视角按类别相加；
- 每个资产的总数（最差视角 / 环绕和）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EV = REPO / "tmp" / "m248_eval"


def load(tag):
    p = EV / f"{tag}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--view", default="bust_h090")
    ap.add_argument("--out", type=Path, default=REPO / "tmp" / "m253_dots.json")
    a = ap.parse_args(argv)
    rows = {t: load(t) for t in a.tags}
    cats = []
    for d in rows.values():
        if not d:
            continue
        for v in (d.get("orbit_views") or {}).values():
            for c in (v.get("color_dots_by_cat") or {}):
                if c not in cats:
                    cats.append(c)
    out = {"view": a.view, "tags": a.tags, "view_table": {}, "orbit_sum": {},
           "orbit_worst": {}}
    print(f"| 类别 | " + " | ".join(a.tags) + " |")
    print("|---|" + "---:|" * len(a.tags))
    for c in cats:
        cells = []
        for t in a.tags:
            d = rows[t]
            n = 0
            if d:
                n = int(((d.get("orbit_views") or {}).get(a.view) or {})
                        .get("color_dots_by_cat", {}).get(c, 0))
            cells.append(str(n))
            out["view_table"].setdefault(c, {})[t] = n
        print(f"| {c} | " + " | ".join(cells) + " |")
    tot = []
    for t in a.tags:
        d = rows[t]
        n = 0
        if d:
            v = (d.get("orbit_views") or {}).get(a.view) or {}
            n = int(v.get("color_dots", 0))
        tot.append(str(n))
        out["orbit_worst"].setdefault("view_total", {})[t] = n
    print(f"| **该视角合计** | " + " | ".join(tot) + " |")

    print()
    print(f"| 类别（24 环绕相加） | " + " | ".join(a.tags) + " |")
    print("|---|" + "---:|" * len(a.tags))
    allcats = []
    for t in a.tags:
        d = rows[t]
        for c, n in ((d or {}).get("orbit", {}) or {}).get("color_dots_by_cat", {}).items():
            if c not in allcats:
                allcats.append(c)
    for c in allcats:
        cells = []
        for t in a.tags:
            d = rows[t]
            n = int(((d or {}).get("orbit", {}) or {}).get("color_dots_by_cat", {}).get(c, 0))
            cells.append(str(n))
            out["orbit_sum"].setdefault(c, {})[t] = n
        print(f"| {c} | " + " | ".join(cells) + " |")
    worst = []
    for t in a.tags:
        d = rows[t]
        worst.append(str(int(((d or {}).get("orbit", {}) or {}).get("color_dots_worst", 0))))
    print(f"| **环绕最差视角** | " + " | ".join(worst) + " |")
    out["orbit_worst"]["worst"] = {t: int(((rows[t] or {}).get("orbit", {}) or {})
                                           .get("color_dots_worst", 0)) for t in a.tags}
    a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
