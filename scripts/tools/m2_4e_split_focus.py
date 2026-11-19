import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path('.').resolve()))
from sru.asset import quadsimp, ribbon, meshpatch
from sru.asset.parts import build_unit_set, load_model

m = load_model(Path('../deepseek-chan-vrm/DeepSeek-chan.vrm'))
us = build_unit_set(m)
units = {u.safe_name: u for u in us.units}

CASES = [("upper_body_Body_p0", [6, 8, 0, 2]),
         ("head_back_Head_p0", [1]),
         ("eyewhite_Head_p0_xneg", [5]),
         ("body_skin_Body_p3", [1]),
         ("skirt_Spring_59_skirt_p0", [1, 3])]

for name, comps in CASES:
    u = units[name]
    for ci in comps:
        c = next(x for x in u.components if x.index == ci)
        v, t = np.asarray(c.positions), np.asarray(c.triangles)
        patches = meshpatch.split_all(v, t)
        print(f"--- {name} c{ci} v0={len(v)} tris={len(t)} -> patches={len(patches)} "
              f"vsum={sum(len(p[0]) for p in patches)}", flush=True)
        for scale in (0.25, 0.15):
            # 不拆
            q, tr, _ = ribbon.pair_quads(v, t)
            mm = quadsimp.build_mesh(v, t, q, tr)
            n0 = len(mm.v)
            t0 = time.time()
            quadsimp.simplify(mm, int(n0 * scale))
            quadsimp._compact(mm)
            used = np.zeros(len(mm.v), bool); used[mm.quads.ravel()] = True
            a0 = int(used.sum())
            r0 = quadsimp.residual_to_original(mm)
            # 拆
            mss = []
            for pv, pt in patches:
                if len(pt) < 2:
                    continue
                q2, tr2, _ = ribbon.pair_quads(pv, pt)
                mss.append(quadsimp.build_mesh(pv, pt, q2, tr2))
            n1 = sum(len(x.v) for x in mss)
            t1 = time.time()
            quadsimp.simplify_group(mss, int(n1 * scale), floors=[4] * len(mss))
            a1 = 0
            ws, vals = [], []
            for x in mss:
                quadsimp._compact(x)
                used = np.zeros(len(x.v), bool); used[x.quads.ravel()] = True
                a1 += int(used.sum())
                rr = quadsimp.residual_to_original(x)
                ws.append(int(used.sum())); vals.append((rr["median_mm"], rr["p95_mm"]))
            med = np.average([x[0] for x in vals], weights=ws)
            p95 = np.average([x[1] for x in vals], weights=ws)
            print(f"  {int(scale*100)}% no-split {a0:5d}/{int(n0*scale):5d} {r0['median_mm']:6.2f}/"
                  f"{r0['p95_mm']:7.2f} ({time.time()-t0:.0f}s) | split {a1:5d}/{int(n1*scale):5d} "
                  f"{med:6.2f}/{p95:7.2f} ({time.time()-t1:.0f}s)", flush=True)
