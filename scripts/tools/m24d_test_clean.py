"""M2.4d: 测 clean_cage_topology 与真实笼的捏点/退化面统计。"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sru.asset import gridcage as gc
from sru.asset.cage import load_units
from sru.asset.stencil import check_patch_geometry

# 合成：两个四边面只共享一个顶点（捏点）+ 一个零面积四边面
v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
              [2, 2, 0], [3, 2, 0], [3, 3, 0], [2, 3, 0],
              [5, 0, 0], [5, 0, 0], [6, 0, 0], [6, 0, 0]], dtype=float)
q = np.array([[0, 1, 2, 3], [2, 4, 5, 6], [4, 5, 7, 6],
              [8, 9, 10, 11]], dtype=np.int64)
v2, q2, st = gc.clean_cage_topology(v, q)
print("synthetic", v2.shape, q2.shape, st)
rep = check_patch_geometry(v2, q2)
print("synthetic selfcheck nonmanifold", rep["nonmanifold_count"],
      "degenerate warn", rep["inflated_count"])

# 真实笼
units = load_units(5000)
vs, qs = [], []
off = 0
for u in units:
    vs.append(u.vertices)
    qs.append(u.quads + off)
    off += u.vertices.shape[0]
V = np.concatenate(vs)
Q = np.concatenate(qs)
r0 = check_patch_geometry(V, Q)
print("cage before: V", V.shape[0], "Q", Q.shape[0],
      "nonmanifold patches", r0["nonmanifold_count"],
      "inflated", r0["inflated_count"], "collapsed", r0["collapsed_count"])
V2, Q2, s = gc.clean_cage_topology(V, Q)
r1 = check_patch_geometry(V2, Q2)
print("after: V", V2.shape[0], "Q", Q2.shape[0], s)
print("after selfcheck nonmanifold", r1["nonmanifold_count"],
      "inflated", r1["inflated_count"], "collapsed", r1["collapsed_count"],
      "area min %.2e med %.3f" % (r1["area_ratio_min"], r1["area_ratio_median"]))
