"""M2.4e 摸底：逐类别 pair_quads -> build_mesh -> 单独收缩到 40/25/15%。

输出：tmp/m2_4e_survey.json + 终端表。
"""
import copy
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path('.').resolve()))
from sru.asset import quadsimp, ribbon  # noqa: E402
from sru.asset.parts import build_unit_set, load_model  # noqa: E402

CATS = ["衣服-上身", "衣服-下身", "衣服-裙摆", "配饰", "配饰-丝带", "配饰-鲸尾",
        "身体皮肤", "头部-后脑皮肤", "眼睛-眼白", "眼睛-虹膜", "眼睛-高光",
        "睫毛", "眉毛", "口内-内壁", "口内-牙", "口内-舌", "口内-唇",
        "脸部-额头", "脸部-耳朵", "脸部-鼻子", "脸部-未识别"]
RATIOS = (0.40, 0.25, 0.15)

m = load_model(Path('../deepseek-chan-vrm/DeepSeek-chan.vrm'))
us = build_unit_set(m)
units = [u for u in us.units if u.category in CATS]
print("units", len(units), "cats", len(set(u.category for u in units)))

rows = []
t0 = time.time()
for u in units:
    for c in u.components:
        if c.triangles.shape[0] < 2:
            continue
        q, t, qinfo = ribbon.pair_quads(c.positions, c.triangles)
        mesh = quadsimp.build_mesh(c.positions, c.triangles, q, t)
        st = quadsimp.mesh_stats(mesh)
        n0 = len(mesh.v)
        row = {"unit": u.safe_name, "category": u.category, "comp": int(c.index),
               "v0": n0, "t0": int(c.triangles.shape[0]),
               "quad_ratio": round(float(qinfo.get("quad_ratio", 0.0)), 3),
               "tris_left": int(len(t)), "nonmanifold": int(st["nonmanifold_edges"]),
               "pinch": int(st["boundary_pinch"]), "boundary_edges": int(st["boundary_edges"]),
               "euler": int(st["euler"]),
               "area_mm2": round(float(c.stats.surface_area * 1e6), 1)}
        for r in RATIOS:
            tgt = max(4, int(round(n0 * r)))
            mm = copy.deepcopy(mesh)
            t1 = time.time()
            quadsimp.simplify(mm, tgt)
            quadsimp._compact(mm)
            quadsimp.fit_limit_to_surface(mm)
            res = quadsimp.residual_to_original(mm)
            used = np.zeros(len(mm.v), bool)
            used[mm.quads.ravel()] = True
            row[f"r{int(r*100)}"] = {
                "target": tgt, "actual": int(used.sum()),
                "over": int(used.sum()) - tgt,
                "quads": int(len(mm.quads)),
                "med": round(float(res["median_mm"]), 3),
                "p95": round(float(res["p95_mm"]), 3),
                "sec": round(time.time() - t1, 2)}
        rows.append(row)
        print(f"{u.category:12s} {u.safe_name[:36]:36s} c{c.index:2d} v0={n0:5d} "
              f"q={row['quad_ratio']:.2f} nm={row['nonmanifold']:3d} p={row['pinch']:3d} | "
              f"40% {row['r40']['actual']:5d} {row['r40']['med']:7.2f}/{row['r40']['p95']:8.2f} | "
              f"25% {row['r25']['actual']:5d} {row['r25']['med']:7.2f}/{row['r25']['p95']:8.2f} | "
              f"15% {row['r15']['actual']:5d} {row['r15']['med']:7.2f}/{row['r15']['p95']:8.2f}",
              flush=True)

# 按类别汇总（顶点数加权的中位/95 分位近似：用各分量 p95 按 v0 加权）
agg = defaultdict(lambda: defaultdict(list))
for r in rows:
    a = agg[r["category"]]
    a["v0"].append(r["v0"])
    a["n"].append(1)
    a["quad_ratio"].append(r["quad_ratio"])
    a["tris_left"].append(r["tris_left"])
    a["nonmanifold"].append(r["nonmanifold"])
    a["pinch"].append(r["pinch"])
    for k in ("r40", "r25", "r15"):
        a[k].append(r[k])

summary = []
for cat, a in agg.items():
    n0 = sum(a["v0"])
    line = {"category": cat, "comps": len(a["n"]), "v0": n0,
            "quad_ratio": round(float(np.average(a["quad_ratio"], weights=a["v0"])), 3),
            "tris_left": int(sum(a["tris_left"])),
            "nonmanifold": int(sum(a["nonmanifold"])), "pinch": int(sum(a["pinch"]))}
    for k in ("r40", "r25", "r15"):
        vv = a[k]
        w = np.array(a["v0"], float)
        line[k] = {
            "actual": int(sum(x["actual"] for x in vv)),
            "target": int(sum(x["target"] for x in vv)),
            "over": int(sum(x["over"] for x in vv)),
            "quads": int(sum(x["quads"] for x in vv)),
            "med": round(float(np.average([x["med"] for x in vv], weights=w)), 3),
            "p95": round(float(np.average([x["p95"] for x in vv], weights=w)), 3),
            "maxmed": round(float(max(x["med"] for x in vv)), 3)}
    summary.append(line)
    print(f"SUM {cat:12s} n={line['comps']:3d} v0={n0:6d} q={line['quad_ratio']:.2f} "
          f"nm={line['nonmanifold']:4d} p={line['pinch']:4d} | "
          f"40% {line['r40']['actual']:6d}/{line['r40']['target']:6d} {line['r40']['med']:6.2f}/{line['r40']['p95']:7.2f} | "
          f"25% {line['r25']['actual']:6d}/{line['r25']['target']:6d} {line['r25']['med']:6.2f}/{line['r25']['p95']:7.2f} | "
          f"15% {line['r15']['actual']:6d}/{line['r15']['target']:6d} {line['r15']['med']:6.2f}/{line['r15']['p95']:7.2f}")

Path('tmp/m2_4e_survey.json').write_text(json.dumps({"rows": rows, "summary": summary},
                                                    indent=1, ensure_ascii=False), encoding="utf-8")
print("elapsed", round(time.time() - t0, 1), "s")
