"""只看 hair_main 的前刘海分量的候选得分（先验证打分管线）。"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import m2_4b_cage as cage
import numpy as np
from sru.asset.parts import build_unit_set, load_model

model = load_model(cage.DEFAULT_MODEL)
units = list(build_unit_set(model).units)
u = next(x for x in units if x.safe_name == "hair_main_Hair_p0")
print("components", [(c.index, c.positions.shape[0], c.triangles.shape[0]) for c in u.components])
targets, routes = cage.allocate(units, 5000)
tgt = targets[u.safe_name]
print("targets", tgt)
for c in u.components:
    cc = cage.build_component_cage(c, int(tgt.get(c.index, 7)), "hair", u.category, c.stats)
    if cc is None:
        print("comp", c.index, "None")
        continue
    print("comp", c.index, "chosen", cc.route, "V", cc.vertices.shape[0], "Q", cc.quads.shape[0])
    for cand in cc.meta.get("candidates", []):
        print("   ", cand)
