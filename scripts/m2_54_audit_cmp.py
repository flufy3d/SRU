#!/usr/bin/env python
"""M2.54：把两份（或多份）体检 JSON 并成「修前 → 修后」对照表。

    python scripts/m2_54_audit_cmp.py --old tmp/m254_audit/m247_shared/audit.json \
        --new tmp/m254_audit/m254_equal/audit.json --top 20 --out tmp/m254_cmp.md

匹配键是 (单元 safe_name, 分量号)，不涉及零件名。表格按「修后的严重度」降序，
并额外给出每个分量的严重度、IoU、残差 p95、深度 p95、翻面比例的前后值。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import m2_54_audit as A  # noqa: E402


def load(p: Path):
    d = json.loads(Path(p).read_text(encoding="utf-8"))
    out = {}
    for r in d["components"]:
        # 旧表可能没有分布闸门后的 severity，用当前公式重算
        sev, terms, px = A.severity_of(r)
        r["severity"], r["severity_terms"], r["iou_px_mean"] = sev, terms, px
        out[(r["unit"], int(r["comp"]))] = r
    return out


def fmt(v, nd=2):
    return "—" if v is None else f"{v:.{nd}f}"


def row(k, o, n):
    def g(d, key, default=None):
        return None if d is None else d.get(key, default)
    return (f"| `{k[0]}` | {k[1]} | {g(o, 'points')}→{g(n, 'points')} "
            f"| {g(o, 'quads')}→{g(n, 'quads')} "
            f"| {fmt(g(o, 'severity'))}→{fmt(g(n, 'severity'))} "
            f"| {fmt(g(o, 'iou_mean'), 3)}→{fmt(g(n, 'iou_mean'), 3)} "
            f"| {fmt(g(o, 'resid_p95_mm'))}→{fmt(g(n, 'resid_p95_mm'))} "
            f"| {fmt(g(o, 'depth_p95_worst'))}→{fmt(g(n, 'depth_p95_worst'))} "
            f"| {fmt(100 * g(o, 'cage')['flip_frac'] if o else None, 1)}→"
            f"{fmt(100 * g(n, 'cage')['flip_frac'] if n else None, 1)} "
            f"| {fmt(g(o, 'color_mae_1px'))}→{fmt(g(n, 'color_mae_1px'))} |")


def main(argv=None):
    ap = argparse.ArgumentParser(description="M2.54 体检前后对照")
    ap.add_argument("--old", type=Path, required=True)
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--keys", nargs="*", default=None,
                    help="额外列出的分量（<单元>#<分量>）")
    a = ap.parse_args(argv)
    old, new = load(a.old), load(a.new)
    keys = sorted(set(old) | set(new))
    rows = []
    for k in keys:
        o, n = old.get(k), new.get(k)
        sev_new = n["severity"] if n else (o["severity"] if o else 0.0)
        sev_old = o["severity"] if o else 0.0
        rows.append((sev_new, sev_old, k, o, n))
    lines = ["| 单元 | 分量 | 点 | 片 | severity | IoU 均 | 残差p95 mm | 深度p95 mm "
             "| 翻面% | 颜色1px |", "|---|---:|---|---|---|---|---|---|---|---|"]
    head = rows
    if a.keys:
        want = set()
        for s in a.keys:
            u, _, c = s.rpartition("#")
            want.add((u, int(c)))
        head = [r for r in rows if r[2] in want] + \
               [r for r in rows if r[2] not in want][:a.top]
    else:
        rows.sort(key=lambda r: -r[0])
        head = rows[:a.top]
    for sev_new, sev_old, k, o, n in head:
        lines.append(row(k, o, n))
    txt = "\n".join(lines) + "\n"
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(txt, encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
