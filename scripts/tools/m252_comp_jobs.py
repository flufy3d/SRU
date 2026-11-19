#!/usr/bin/env python
"""M2.52 B：跑「分量 × 比例」的画面指标（多进程，断点续跑）。

候选来自 `scripts/m2_52_comp.py cages` 的 `cages.json`：只取「减面后片数确实比
现有少」的（分量, 档位），并为每个选中分量先跑一个 `existing`（现有笼里那一片）
作为基线与排序的分母。

    python tmp/m252_comp_jobs.py --min-saved 40 --jobs 3
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = str(REPO / ".venv" / "Scripts" / "python.exe")
ROOT = REPO / "tmp" / "m252_comp"


def load_cages():
    return json.loads((ROOT / "cages.json").read_text(encoding="utf-8"))


def select(cages, min_saved, max_comps, skip_units):
    cand = []
    for unit, ur in cages["units"].items():
        if unit in skip_units:
            continue
        for comp, e in ur["components"].items():
            best = max((v.get("saved_patches", -999) for v in e["ratios"].values()),
                       default=-999)
            if best >= min_saved:
                cand.append((best, unit, int(comp), e))
    cand.sort(reverse=True, key=lambda r: r[0])
    return cand[:max_comps]


def jobs_for(unit, comp, entry):
    out = [(unit, comp, None, True)]
    prev = None
    for r in ("0.8", "0.6", "0.5", "0.4", "0.3"):
        v = entry["ratios"].get(r)
        if not v or v.get("saved_patches", 0) <= 0:
            continue
        key = (v["points"], v["quads"])
        if key == prev:
            continue
        prev = key
        out.append((unit, comp, float(r), False))
    return out


def out_path(unit, comp, ratio, existing):
    tag = "existing" if existing else f"{ratio:g}"
    return ROOT / "metrics" / f"{unit}_{comp}_{tag}.json"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-saved", type=int, default=40)
    ap.add_argument("--max-comps", type=int, default=26)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--skip-units", nargs="*", default=[])
    a = ap.parse_args(argv)
    cages = load_cages()
    sel = select(cages, a.min_saved, a.max_comps, set(a.skip_units))
    todo = []
    for best, unit, comp, e in sel:
        for (u, c, r, ex) in jobs_for(unit, comp, e):
            p = out_path(u, c, r, ex)
            if p.exists():
                continue
            todo.append((u, c, r, ex, p))
    print(f"{len(sel)} 个分量，{len(todo)} 个作业", flush=True)

    def run(job):
        u, c, r, ex, p = job
        cmd = [PY, "-X", "utf8", str(REPO / "scripts" / "m2_52_comp.py"), "metric",
               "--unit", u, "--comp", str(c), "--out", str(p)]
        if ex:
            cmd.append("--existing")
        else:
            cmd += ["--ratio", f"{r:g}"]
        rr = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                            errors="replace")
        ok = p.exists()
        print(f"  {u}#{c} @{'existing' if ex else f'{r:g}'}: "
              f"{'ok' if ok else 'FAIL ' + (rr.stderr or '')[-300:]}", flush=True)
        return ok

    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        list(ex.map(run, todo))
    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
