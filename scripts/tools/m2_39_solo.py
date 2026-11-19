"""m2_39：在真实的分片/建笼路径上比较 head_back_Head_p0 分量的折痕开/关与点数上限。

复现 build_quadsimp_cages 里这一片的全部步骤（拆片、配对、build_mesh、solo 收缩、
_compact、fit_limit_to_surface、退化四边、orient_quads_each、fit_open_boundary），
只改折痕和 target，然后量双向距离。用法: m2_39_solo.py
"""
import sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import m2_4b_cage as cage  # noqa: E402
from sru.asset import gridcage as gc, meshpatch, quadsimp, ribbon  # noqa: E402
from sru.asset.parts import build_unit_set, hard_edges_for_mesh, load_model  # noqa: E402
sys.path.insert(0, str(REPO / "tmp"))
from m2_39_probe import measure, load  # noqa: E402

MODEL = Path(r"D:\Projects\deepseek-chan-vrm\DeepSeek-chan.vrm")
model = load_model(MODEL)
units = list(build_unit_set(model).units)
u = next(x for x in units if x.safe_name == "head_back_Head_p0")
c = next(c for c in u.components if c.index == 1)
v0 = np.asarray(c.positions, np.float64)
t0 = np.asarray(c.triangles, np.int64)
patches = [p for p in meshpatch.split_all(v0, t0) if p[1].shape[0] >= 4]
print("patches", [p[0].shape[0] for p in patches])
pv, pt = max(patches, key=lambda p: p[0].shape[0])
he = hard_edges_for_mesh(model, c.source_mesh, c.prim_index, pv, pt)
print("model hard edges", 0 if he is None else len(he))
ov, ot = load()


def build(crease, target, label):
    cr = he if (crease and he is not None and len(he)) else None
    q, t, _ = ribbon.pair_quads(pv, pt, forbid=cr if cr is not None else None)
    w = np.full(pv.shape[0], cage._category_weight(u.category))
    m = quadsimp.build_mesh(pv, pt, q, t, weight=w, crease=cr)
    tau = quadsimp.simplify_group([m], target, max_tau=cage.QS_MAX_TAU)
    quadsimp._compact(m)
    quadsimp.fit_limit_to_surface(m)
    tri = np.asarray(m.tris, np.int64).reshape(-1, 3)
    degq = (np.stack([tri[:, 0], tri[:, 1], tri[:, 2], tri[:, 2]], 1)
            if len(tri) else np.zeros((0, 4), np.int64))
    qq = np.concatenate([np.asarray(m.quads, np.int64), degq], 0)
    used = np.zeros(len(m.v), bool)
    used[qq.ravel()] = True
    remap = -np.ones(len(m.v), np.int64)
    remap[used] = np.arange(int(used.sum()))
    vv, qq = m.v[used], remap[qq]
    vv = gc.fit_open_boundary(vv, qq, m.orig_v, m.orig_t)
    qq = gc.orient_quads_each(vv, qq, m.orig_v, m.orig_t)
    ce = np.zeros((0, 2), np.int64)
    if m.crease is not None and len(m.crease):
        ce2 = remap[np.asarray(m.crease, np.int64)]
        ce = ce2[(ce2 >= 0).all(1)]
    print(f"\n== {label} target={target} crease={crease} tau={tau:.2e} "
          f"折痕边 {len(ce)} 三角面片 {len(tri)}")
    measure(vv, qq, ov, ot, ce, label)
    measure(vv, qq, ov, ot, None, label + "（忽略折痕）")


for target in (0, 900, 1100):
    build(True, target, f"折痕 target{target}")
build(False, 0, "无折痕")
build(False, 900, "无折痕")
