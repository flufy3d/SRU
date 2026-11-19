"""按类别统计折痕边（40/50/60°）与三角形边占比。"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path('.').resolve()))
from sru.asset import quadsimp
from sru.asset.parts import build_unit_set, load_model

m = load_model(Path('../deepseek-chan-vrm/DeepSeek-chan.vrm'))
units = list(build_unit_set(m).units)
from collections import defaultdict
agg = defaultdict(lambda: [0, 0, 0, 0, 0])  # comps, edges, c40, c50, c60
per = []
for u in units:
    for c in u.components:
        v = np.asarray(c.positions); t = np.asarray(c.triangles)
        if len(t) < 4:
            continue
        ne = len(np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0))
        cs = [len(quadsimp.detect_creases(v, t, angle_deg=a)) for a in (40, 50, 60)]
        a = agg[u.category]
        a[0] += 1; a[1] += ne; a[2] += cs[0]; a[3] += cs[1]; a[4] += cs[2]
        if cs[1]:
            per.append((u.category, u.safe_name, int(c.index), len(v), ne, cs))
print(f"{'category':16s} {'comps':>5s} {'edges':>7s} {'c40':>5s} {'c50':>5s} {'c60':>5s} {'50%':>6s}")
for cat, a in sorted(agg.items(), key=lambda x: -x[1][3]):
    print(f"{cat:16s} {a[0]:5d} {a[1]:7d} {a[2]:5d} {a[3]:5d} {a[4]:5d} {100*a[3]/max(a[1],1):5.1f}%")
print("--- components with 50° creases (top 15 by count) ---")
for row in sorted(per, key=lambda r: -r[5][1])[:15]:
    print(f"  {row[0]:14s} {row[1][:36]:36s} c{row[2]:2d} v={row[3]:5d} edges={row[4]:5d} c40/50/60={row[5]}")
