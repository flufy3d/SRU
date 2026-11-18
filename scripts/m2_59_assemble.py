#!/usr/bin/env python
"""M2.59 D：把指定分量的笼替换成给定的四边形笼，装出一整套可编译的笼目录。

与 `scripts/m2_48_mix.py` 的分量级装配同一条路：复制 `tmp/cage_grid/5000` 与
`tmp/fit/5000`，只把指定分量在现有笼里的段换成给定的纯四边形笼
（`m2_52_comp.assemble_unit` 负责保留原顶点/段顺序），其余单元逐位不变。
笼文件由调用方给：`<单元 safe_name>:<分量号>=<npz>`，npz 里有 `vertices` / `quads`
（可选 `cage_comp` / `crease_edges`）。

工具里没有零件名/类别名/分量号：分量由命令行给。

    python scripts/m2_59_assemble.py --name m259_qf \
        --set lower_body_Body_p1:1=tmp/m259_comp/cages/lower_body_Body_p1#1@0.7.npz \
        --set lower_body_Body_p1:2=tmp/m259_comp/cages/lower_body_Body_p1#2@0.7.npz
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import m2_52_comp as C  # noqa: E402

BASE_CAGE = REPO / "tmp" / "cage_grid" / "5000"
BASE_FIT = REPO / "tmp" / "fit" / "5000"


def parse_set(s):
    spec, _, path = str(s).partition("=")
    unit, _, comp = spec.rpartition(":")
    if not unit or not path:
        raise SystemExit(f"--set 应为 <单元>:<分量>=<npz>，收到 {s!r}")
    return unit, int(comp), Path(path)


def build(name, sets, cage_root=REPO / "tmp" / "cage_mix",
          fit_root=REPO / "tmp" / "fit_mix"):
    out_cage = Path(cage_root) / name
    out_fit = Path(fit_root) / name
    for p in (out_cage, out_fit):
        if p.resolve() in (BASE_CAGE.resolve(), BASE_FIT.resolve()):
            raise SystemExit(f"拒绝写入基准目录 {p}")
    if out_cage.exists():
        shutil.rmtree(out_cage)
    if out_fit.exists():
        shutil.rmtree(out_fit)
    out_cage.mkdir(parents=True)
    out_fit.mkdir(parents=True)
    for p in BASE_CAGE.glob("*.npz"):
        shutil.copy2(p, out_cage / p.name)
    if (BASE_CAGE / "orig").is_dir():
        shutil.copytree(BASE_CAGE / "orig", out_cage / "orig")
    for p in BASE_FIT.glob("*.npz"):
        shutil.copy2(p, out_fit / p.name)
    for extra in ("_summary.json", "_manifest.json"):
        src = BASE_CAGE / extra
        if src.exists():
            shutil.copy2(src, out_cage / extra)

    by_unit = {}
    for unit, comp, path in sets:
        if not path.exists():
            raise SystemExit(f"缺笼文件 {path}")
        by_unit.setdefault(unit, {})[int(comp)] = path
    report = {"name": name, "units": {}, "before": {}, "after": {}}
    for unit, comps in sorted(by_unit.items()):
        src = BASE_CAGE / f"{unit}.npz"
        if not src.exists():
            raise SystemExit(f"缺基准笼 {src}")
        d = np.load(src)
        before_v = int(np.asarray(d["vertices"]).shape[0])
        before_q = int(np.asarray(d["quads"]).shape[0])
        built = {}
        detail = {}
        for ci, path in sorted(comps.items()):
            z = np.load(path)
            v = np.asarray(z["vertices"], np.float64)
            q = np.asarray(z["quads"], np.int64).reshape(-1, 4)
            cc = (np.asarray(z["cage_comp"], np.int64) if "cage_comp" in z.files
                  else np.full(len(v), ci, np.int64))
            ce = (np.asarray(z["crease_edges"], np.int64).reshape(-1, 2)
                  if "crease_edges" in z.files else np.zeros((0, 2), np.int64))
            built[ci] = (v, q, cc, ce)
            detail[str(ci)] = {"source": str(path), "points": int(len(v)),
                               "quads": int(len(q))}
        v, q, cc, ce, info = C.assemble_unit(src, built)
        fields = {k: np.asarray(d[k]) for k in d.files}
        fields["vertices"] = np.asarray(v, np.float64)
        fields["quads"] = np.asarray(q, np.int32)
        fields["cage_comp"] = np.asarray(cc, np.int32)
        fields["crease_edges"] = np.asarray(ce, np.int32).reshape(-1, 2)
        fields["no_fit"] = np.array(1, np.int8)
        fields["pin_boundary"] = np.array(0, np.int8)
        np.savez(out_cage / f"{unit}.npz", **fields)
        np.savez(out_fit / f"{unit}.npz", vertices=np.asarray(v, np.float64),
                 quads=np.asarray(q, np.int64), target=np.array(int(len(v)), np.int32))
        report["units"][unit] = {"before_points": before_v, "before_quads": before_q,
                                 "after_points": int(len(v)),
                                 "after_quads": int(len(q)),
                                 "components": detail, "assemble": info}
    tot_v = tot_q = tot_v0 = tot_q0 = 0
    man = json.loads((BASE_CAGE / "_manifest.json").read_text(encoding="utf-8"))
    for row in man["units"]:
        f = out_cage / f"{row['safe_name']}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        tot_v += int(np.asarray(z["vertices"]).shape[0])
        tot_q += int(np.asarray(z["quads"]).shape[0])
        b = BASE_CAGE / f"{row['safe_name']}.npz"
        if b.exists():
            zb = np.load(b)
            tot_v0 += int(np.asarray(zb["vertices"]).shape[0])
            tot_q0 += int(np.asarray(zb["quads"]).shape[0])
    report["control_points"] = tot_v
    report["patches"] = tot_q
    report["points_before"] = tot_v0
    report["quads_before"] = tot_q0
    (out_cage / "_mix.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: report[k] for k in
                      ("name", "points_before", "control_points",
                       "quads_before", "patches")}, indent=1, ensure_ascii=False))
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description="M2.59 按分量替换笼并装配整套")
    ap.add_argument("--name", required=True)
    ap.add_argument("--set", nargs="+", required=True,
                    help="<单元 safe_name>:<分量号>=<npz>")
    ap.add_argument("--cage-root", type=Path, default=REPO / "tmp" / "cage_mix")
    ap.add_argument("--fit-root", type=Path, default=REPO / "tmp" / "fit_mix")
    a = ap.parse_args(argv)
    build(a.name, [parse_set(s) for s in a.set], a.cage_root, a.fit_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
