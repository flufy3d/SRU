"""M2.4e 线框图：上衣/裙摆/头饰收缩到 25% 后，线框叠在原网格的浅色面上（正面 + 侧面）。

实现是一个小的正交 z-buffer 光栅器：原三角形按 Lambert 着色成浅灰，笼的每条边
采样后只画在「深度不落后于原表面 + 容差」的像素上，这样线框能贴在被遮挡前的表面上，
又不会穿透到背面。
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path('.').resolve()))
from sru.asset import quadsimp, ribbon, meshpatch
from sru.asset.parts import build_unit_set, load_model

W = H = 640


def look(vert, target):
    vert = np.asarray(vert, float); target = np.asarray(target, float)
    f = target - vert
    f /= np.linalg.norm(f)
    up = np.array([0.0, 1.0, 0.0])
    r = np.cross(f, up); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return r, u, f


def raster(v, t, r, u, f, center, scale):
    """返回 (depth, shade)；正交投影到 r/u 平面，depth 是沿 f 的深度（越小越近）。"""
    p = v - center
    x = p @ r; y = p @ u; z = p @ f
    sx = W / 2 + x / scale * W
    sy = H / 2 - y / scale * H
    depth = np.full((H, W), np.inf)
    shade = np.full((H, W), 1.0)
    # 光照：从相机方向偏左上一半
    L = f - 0.5 * r + 0.4 * u
    L /= np.linalg.norm(L)
    tri = t
    n = np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]])
    ln = np.linalg.norm(n, axis=1); ln[ln == 0] = 1
    n = n / ln[:, None]
    lam = np.abs(n @ L)
    for k in range(len(tri)):
        a, b, c = sx[tri[k]], sy[tri[k]], z[tri[k]]
        # 少量离群三角形（细长翻片）会拉出贯穿画面的长条，直接跳过
        if (max(abs(a[0] - b[0]), abs(b[0] - c[0]), abs(a[0] - c[0])) > W * 0.5
                or max(abs(a[1] - b[1]), abs(b[1] - c[1]), abs(a[1] - c[1])) > H * 0.5):
            continue
        x0 = max(0, int(np.floor(min(a[0], b[0], c[0])))); x1 = min(W - 1, int(np.ceil(max(a[0], b[0], c[0]))))
        y0 = max(0, int(np.floor(min(a[1], b[1], c[1])))); y1 = min(H - 1, int(np.ceil(max(a[1], b[1], c[1]))))
        if x1 <= x0 or y1 <= y0:
            continue
        X, Y = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(d) < 1e-9:
            continue
        w0 = ((b[1] - c[1]) * (X - c[0]) + (c[0] - b[0]) * (Y - c[1])) / d
        w1 = ((c[1] - a[1]) * (X - c[0]) + (a[0] - c[0]) * (Y - c[1])) / d
        w2 = 1 - w0 - w1
        inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
        if not inside.any():
            continue
        zz = w0 * a[2] + w1 * b[2] + w2 * c[2]
        sub = depth[y0:y1 + 1, x0:x1 + 1]
        take = inside & (zz < sub)
        if not take.any():
            continue
        sub[take] = zz[take]
        shade[y0:y1 + 1, x0:x1 + 1][take] = 0.55 + 0.45 * float(lam[k])
    return depth, shade, sx, sy, z


def draw_edges(ax_img, depth, v, edges, r, u, f, center, scale, tol=0.008):
    p = v - center
    x = p @ r; y = p @ u; z = p @ f
    sx = W / 2 + x / scale * W
    sy = H / 2 - y / scale * H
    for (i, j) in edges:
        n = max(2, int(np.hypot(sx[j] - sx[i], sy[j] - sy[i])) + 1)
        tt = np.linspace(0, 1, n)
        px = np.clip((sx[i] + (sx[j] - sx[i]) * tt).astype(int), 0, W - 1)
        py = np.clip((sy[i] + (sy[j] - sy[i]) * tt).astype(int), 0, H - 1)
        pz = z[i] + (z[j] - z[i]) * tt
        ok = pz <= depth[py, px] + tol
        ax_img[py[ok], px[ok]] = 0.0


def quad_edges(q):
    q = np.asarray(q, int)
    e = np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]])
    key = np.sort(e, axis=1)
    _, idx = np.unique(key, axis=0, return_index=True)
    return e[idx]


def view_fig(v, t, q, title, out, views=(("front", (0, 0.15, 1)), ("side", (1, 0.15, 0)))):
    lo, hi = np.percentile(v, 2, axis=0), np.percentile(v, 98, axis=0)
    c = 0.5 * (lo + hi)
    span = np.maximum(hi - lo, 1e-3)
    scale = 0.62 * float(max(span[0], span[1]))
    edges = quad_edges(q)
    fig, axes = plt.subplots(1, len(views), figsize=(6 * len(views), 6), dpi=110)
    for ax, (name, d) in zip(np.atleast_1d(axes), views):
        r, u, f = look(np.asarray(d, float) * 3 + c, c)
        depth, shade, _, _, _ = raster(v, t, r, u, f, c, scale)
        img = np.ones((H, W, 3))
        img[depth < np.inf] = 0.93 * shade[depth < np.inf, None]
        draw_edges(img, depth, v, edges, r, u, f, c, scale)
        ax.imshow(img)
        ax.set_title(f"{title} - {name}  (orig {len(v)} v / {len(t)} tri, cage {len(q)} quad)")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


m = load_model(Path('../deepseek-chan-vrm/DeepSeek-chan.vrm'))
us = build_unit_set(m)
units = {u.safe_name: u for u in us.units}

CASES = [("upper_body_Body_p0", "上衣 25%"), ("skirt_Spring_59_skirt_p0", "裙摆 25%"),
         ("accessory_Body_p2", "头饰 25%")]
for name, title in CASES:
    u = units[name]
    ov = np.concatenate([np.asarray(c.positions, np.float64) for c in u.components])
    ot = np.concatenate([np.asarray(c.triangles, np.int64) + sum(
        x.positions.shape[0] for x in u.components[:k]) for k, c in enumerate(u.components)])
    patches = meshpatch.split_all(ov, ot)
    meshes = []
    for pv, pt in patches:
        if len(pt) < 2:
            continue
        q, tr, _ = ribbon.pair_quads(pv, pt)
        meshes.append(quadsimp.build_mesh(pv, pt, q, tr))
    n0 = sum(len(x.v) for x in meshes)
    quadsimp.simplify_group(meshes, int(n0 * 0.25))
    vs, qs = [], []
    off = 0
    for x in meshes:
        quadsimp._compact(x)
        quadsimp.fit_limit_to_surface(x)
        used = np.zeros(len(x.v), bool); used[x.quads.ravel()] = True
        vv = x.v[used]
        remap = -np.ones(len(x.v), np.int64); remap[used] = np.arange(int(used.sum()))
        vs.append(vv); qs.append(remap[x.quads] + off); off += len(vv)
    cv = np.concatenate(vs); cq = np.concatenate(qs)
    view_fig(ov, ot, cq, f"{len(cv)} pts", f"tmp/m2_4e_wire_{name.split('_')[0]}.png")
