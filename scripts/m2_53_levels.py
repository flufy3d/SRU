#!/usr/bin/env python
"""M2.53：等级数组的逐单元比较与「等级 × 类别」直方图。

    python scripts/m2_53_levels.py \
        --item view_shared=tmp/m247_shared.sru:tmp/cage_grid/5000 \
        --item int_zero=tmp/m253_int_zero.sru:tmp/cage_grid/5000 \
        --out tmp/m253_levels.json

每项是 `tag=asset.sru:cage_dir`。笼目录用来恢复「面片顺序 = 单元顺序」的逐单元
切分（编译时就是这样拼的）；只读 npz 的 quads 数，不读控制点。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sru.asset.cage import load_units  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402


def parse_item(s: str):
    tag, rest = s.split("=", 1)
    asset, cage = rest.split(":", 1)
    return tag, Path(asset), Path(cage)


def levels_by_unit(asset_path: Path, cage_dir: Path):
    asset = read_sru(asset_path)
    units = load_units(5000, root=cage_dir)
    # M2.58：这里比的是颜色/alpha 等级表（旧资产与位移同一张）
    lv = (1 << np.asarray(asset.level_log2_tables()[0], np.int64)).reshape(-1)
    out = {}
    off = 0
    for u in units:
        n = int(np.asarray(u.quads).shape[0])
        if off + n > lv.size:
            raise SystemExit(f"{asset_path}: 面片数比笼少（{lv.size}）")
        out[u.safe_name] = (u.category, lv[off:off + n].copy())
        off += n
    if off != lv.size:
        raise SystemExit(f"{asset_path}: 笼面片数 {off} != 资产 {lv.size}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--item", action="append", required=True)
    ap.add_argument("--out", type=Path, default=REPO / "tmp" / "m253_levels.json")
    a = ap.parse_args(argv)
    items = [parse_item(s) for s in a.item]
    data = {tag: levels_by_unit(p, c) for tag, p, c in items}
    report = {"items": [tag for tag, _p, _c in items], "hist": {}, "by_category": {},
              "compare": {}}
    cats = sorted({cat for d in data.values() for cat, _l in d.values()})
    for tag, d in data.items():
        lv = np.concatenate([l for _c, l in d.values()]) if d else np.zeros(0, np.int64)
        report["hist"][tag] = {int(k): int(v) for k, v in zip(*np.unique(lv, return_counts=True))}
        tab = {}
        for cat in cats:
            arr = np.concatenate([l for c, l in d.values() if c == cat]) \
                if any(c == cat for c, _l in d.values()) else np.zeros(0, np.int64)
            tab[cat] = {int(k): int(v) for k, v in zip(*np.unique(arr, return_counts=True))}
        report["by_category"][tag] = tab
    base_tag = items[0][0]
    base = data[base_tag]
    for tag, d in data.items():
        if tag == base_tag:
            continue
        same, diff = [], []
        for name in base:
            if name not in d:
                continue
            a0 = base[name][1]
            b0 = d[name][1]
            if a0.shape == b0.shape and np.array_equal(a0, b0):
                same.append(name)
            else:
                diff.append(name)
        report["compare"][f"{base_tag}_vs_{tag}"] = {
            "same_units": len(same), "diff_units": len(diff),
            "same": same, "diff": diff}
        print(f"{base_tag} vs {tag}: 逐片相同 {len(same)} 单元，不同 {len(diff)} 单元"
              f"（{', '.join(x.split('_')[0] for x in diff[:8])}…）")
    a.out.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print("hist:")
    for tag in report["hist"]:
        print(f"  {tag:14s} {report['hist'][tag]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
