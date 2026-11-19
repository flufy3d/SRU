import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path('.').resolve()))
from sru.asset import quadsimp
from sru.asset.parts import build_unit_set, load_model
from sru.asset import ribbon
from sru.asset.quadsimp import _boundary_and_nonmanifold, _trace_chords, _plan, _corner_mask

m = load_model(Path('../deepseek-chan-vrm/DeepSeek-chan.vrm'))
us = build_unit_set(m)
u = {x.safe_name: x for x in us.units}["upper_body_Body_p0"]
ov = np.concatenate([np.asarray(c.positions, np.float64) for c in u.components])
ot = np.concatenate([np.asarray(c.triangles, np.int64) + sum(
    x.positions.shape[0] for x in u.components[:k]) for k, c in enumerate(u.components)])
q, tr, _ = ribbon.pair_quads(ov, ot)
mm = quadsimp.build_mesh(ov, ot, q, tr)
quadsimp.simplify(mm, 3333)
quadsimp._compact(mm)
n = len(mm.v)
print("v", n, "quads", len(mm.quads), "tris", len(mm.tris),
      "fixed", int(mm.fixed.sum()), "feature", int(mm.feature.sum()), "soft", int(mm.soft.sum()))
val = np.bincount(mm.quads.ravel(), minlength=n)
print("valence hist", np.bincount(val))
bkeys, nm, nb = _boundary_and_nonmanifold(mm.quads, mm.tris, n)
print("boundary edges", nb, "nonmanifold", nm)
bm = np.zeros(n, bool); bm[bkeys // n] = True; bm[bkeys % n] = True
print("boundary verts", int(bm.sum()))
bedges = set(zip((bkeys // n).tolist(), (bkeys % n).tolist()))
ch = [c for c in _trace_chords(mm.quads, mm.tris, n) if not c.self_cross]
print("chords", len(ch), "touch tri", sum(c.touches_tri for c in ch),
      "closed", sum(c.closed for c in ch))
pl = [c for c in ch if _plan(mm, c, bm, bedges) is not None]
print("plannable", len(pl), "of", len(ch))
bad = [c for c in ch if _plan(mm, c, bm, bedges) is None][:5]
for c in bad:
    print("blocked chord faces", len(c.faces), "rungs", len(c.rungs), "closed", c.closed,
          "touch tri", c.touches_tri)
