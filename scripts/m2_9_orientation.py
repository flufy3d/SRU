"""M2.9：朝向一致率与「最终可见像素落在正面顶点上的比例」。

  python scripts/m2_9_orientation.py --asset tmp/mingyue_5000.sru --budget 5000

输出：逐单元的朝向一致率（笼四边面法线 · 原网格最近点法线 > 0）、double_sided、
胸像镜头里最终可见像素按顶点法线 vnz 符号的分布（旧口径：vnz<0 = 正面）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import m1_7c_reference as ref3  # noqa: E402
import m1_9_cycles as mc  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset", default="tmp/mingyue_5000.sru")
    ap.add_argument("--budget", type=int, default=5000)
    ap.add_argument("--preset", default="upper")
    ap.add_argument("--json", type=Path, default=ROOT / "tmp" / "m2_9_orientation.json")
    a = ap.parse_args(argv)
    man = json.loads((ROOT / "tmp" / "cage_grid" / str(a.budget) / "_manifest.json")
                     .read_text(encoding="utf-8"))
    units = man["units"]
    rows = []
    for u in units:
        rows.append({
            "unit": u["safe_name"], "category": u.get("category", ""),
            "patches": int(u.get("target", 0)), "method": u.get("method", ""),
            "orientation_before": u.get("orientation_before"),
            "orientation_after": u.get("orientation_after"),
            "double_sided": int(u.get("double_sided", 1)),
        })
    with_before = [r for r in rows if r["orientation_before"] is not None]
    print("单元数", len(rows), "有朝向统计", len(with_before))
    for r in with_before:
        print(f"  {r['unit'][:44]:44s} {r['category']:12s} {r['patches']:5d} "
              f"before {r['orientation_before']:.3f} -> after {r['orientation_after']:.3f} "
              f"{'双面' if r['double_sided'] else '单面'}")
    if with_before:
        print("加权一致率（按片数）before %.4f -> after %.4f"
              % (sum(r["orientation_before"] * r["patches"] for r in with_before)
                 / max(sum(r["patches"] for r in with_before), 1),
                 sum(r["orientation_after"] * r["patches"] for r in with_before)
                 / max(sum(r["patches"] for r in with_before), 1)))
    bad = [r for r in with_before if r["orientation_after"] < 0.99]
    print("修正后仍 < 99% 的单元：", [(r["unit"], r["orientation_after"]) for r in bad])

    case = ref3.mingyue_cases([a.preset], asset_path=a.asset)[0]
    t = mc.patch_table(case, 4.0, hiz=False)
    P = t["P"]
    vp = np.asarray(t["prep"].vpatch)
    vnz = t["vnz"]
    pos = np.bincount(vp, weights=(vnz > 0), minlength=P)
    neg = np.bincount(vp, weights=(vnz < 0), minlength=P)
    live = t["nv"] > 0
    fp = pos / np.maximum(t["nv"], 1)
    tot_px = int(t["nfin"].sum())
    front_px = int((t["nfin"] * fp).sum())
    back_px = tot_px - front_px
    print(f"\n[{a.preset}] 最终可见像素 {tot_px}：vnz<0（正面）{front_px} "
          f"({100 * front_px / max(tot_px, 1):.1f}%)，vnz>0 {back_px} "
          f"({100 * back_px / max(tot_px, 1):.1f}%)")
    allback = (pos == t["nv"]) & live
    print("整片背向（所有顶点 vnz>0）的片 %d，周期 %d（%.1f%%），最终像素 %d（%.1f%%）"
          % (int(allback.sum()), int(t["cyc"][allback].sum()),
             100 * t["cyc"][allback].sum() / max(int(t["cyc"].sum()), 1),
             int(t["nfin"][allback].sum()), 100 * t["nfin"][allback].sum() / max(tot_px, 1)))
    out = {"units": rows, "preset": a.preset, "visible_pixels": tot_px,
           "front_pixels": front_px, "back_pixels": back_px,
           "allback_patches": int(allback.sum()),
           "allback_cycles": int(t["cyc"][allback].sum()),
           "allback_final_px": int(t["nfin"][allback].sum())}
    a.json.parent.mkdir(parents=True, exist_ok=True)
    a.json.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("数字：", a.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
