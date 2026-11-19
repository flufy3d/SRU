"""嘴的竖直剖面（x=0）：原网格 vs 我们的笼（Catmull-Clark 细分两次后的曲面）。

输出 tmp/m2_4f_mouth.png，并打印各件在剖面里的 y/z 范围（米）。
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path('.').resolve()))
from sru.asset import quadsimp
from sru.asset.parts import build_unit_set, load_model

BUDGET = 5000
m = load_model(Path('../deepseek-chan-vrm/DeepSeek-chan.vrm'))
units = {u.safe_name: u for u in build_unit_set(m).units}

NAMES = [("face_skin_Head_p0", "face skin", "tan"),
         ("mouth_lip_Head_p4", "lip", "crimson"),
         ("mouth_inner_Head_p1", "mouth inner", "darkred"),
         ("mouth_teeth_Head_p2", "teeth", "gray"),
         ("mouth_tongue_Head_p3", "tongue", "orchid")]


def tri_section(v, t, x=0.0):
    """三角形与 x=x0 平面的交线段，返回 [(y,z), (y,z)] 列表。"""
    out = []
    for tri in t:
        p = v[tri]
        d = p[:, 0] - x
        if (d > 0).all() or (d < 0).all():
            continue
        pts = []
        for k in range(3):
            a, b = p[k], p[(k + 1) % 3]
            da, db = d[k], d[(k + 1) % 3]
            if (da > 0) != (db > 0):
                u = da / (da - db)
                pts.append(a + u * (b - a))
        if len(pts) >= 2:
            out.append((pts[0][1:], pts[1][1:]))
    return out


class _Cage:
    def __init__(self, vertices, quads):
        self.vertices, self.quads = vertices, quads


def fit_units():
    out = {}
    for name, _, _ in NAMES:
        f = Path(f'tmp/fit/{BUDGET}/{name}.npz')
        if f.exists():
            d = np.load(f)
            out[name] = _Cage(np.asarray(d['vertices'], np.float64),
                              np.asarray(d['quads'], np.int64))
    return out


fitted = fit_units()
fig, axes = plt.subplots(1, 2, figsize=(11, 7), dpi=100)
for ax, (tag, use_cage) in zip(axes, (("original mesh", False), ("our cage (CC x2)", True))):
    for name, label, color in NAMES:
        if use_cage:
            u = fitted.get(name)
            if u is None:
                continue
            sv, sq, _, _ = quadsimp.subdivide_cc(np.asarray(u.vertices), np.asarray(u.quads))
            sv, sq, _, _ = quadsimp.subdivide_cc(sv, sq)
            # 细分后的四边面：每个拆两个三角形求截面
            tri = np.concatenate([sq[:, [0, 1, 2]], sq[:, [0, 2, 3]]])
            segs = tri_section(sv, tri)
        else:
            unit = units[name]
            v = np.concatenate([c.positions for c in unit.components])
            t = np.concatenate([c.triangles + (0 if k == 0 else 0)
                                for k, c in enumerate(unit.components)]) if False else None
            # 逐分量做截面（顶点编号各自独立）
            segs = []
            for c in unit.components:
                segs += tri_section(np.asarray(c.positions), np.asarray(c.triangles))
        for a, b in segs:
            ax.plot([a[1], b[1]], [a[0], b[0]], color=color, lw=1.2)
        if segs:
            ys = [p[1] for s in segs for p in s]
            zs = [p[0] for s in segs for p in s]
            print(f"{tag:20s} {label:12s} z[{min(zs):+.4f},{max(zs):+.4f}] "
                  f"y[{min(ys):+.4f},{max(ys):+.4f}]")
    ax.set_title(tag)
    ax.set_xlabel("z (m, forward)")
    ax.set_ylabel("y (m, up)")
    ax.grid(alpha=0.3)
    ax.set_xlim(0.285, 0.375)
    ax.set_ylim(1.435, 1.475)
handles = [plt.Line2D([], [], color=c, label=l) for _, l, c in NAMES]
axes[0].legend(handles=handles, fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig("tmp/m2_4f_mouth.png")
print("wrote tmp/m2_4f_mouth.png")
