"""逐单元诊断：参考像素 / 金模型像素 / 缺失像素，脸部与上半身镜头。"""
import sys, json
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import m2_4b_eval as ev
from sru.asset.cage import load_units
from sru.asset.format import read_sru


def rasterize_ids(units, cam):
    h, w = int(cam.height), int(cam.width)
    invd = np.zeros((h, w), dtype=np.float64)
    uid = np.full((h, w), -1, dtype=np.int32)
    for ui, u in enumerate(units):
        verts = np.asarray(getattr(u, "orig_vertices"), dtype=np.float64)
        tris = np.asarray(u.orig_tris, dtype=np.int64)
        if tris.size == 0:
            continue
        x, y, depth = ev.project(cam, verts)
        ok = depth[tris].min(axis=1) > cam.near
        sel = np.nonzero(ok)[0]
        if sel.size == 0:
            continue
        xa = x[tris[sel]][:, 0]; xb = x[tris[sel]][:, 1]; xc = x[tris[sel]][:, 2]
        ya = y[tris[sel]][:, 0]; yb = y[tris[sel]][:, 1]; yc = y[tris[sel]][:, 2]
        xmin = np.clip(np.floor(np.minimum.reduce([xa, xb, xc])), 0, w - 1).astype(np.int64)
        xmax = np.clip(np.ceil(np.maximum.reduce([xa, xb, xc])), 0, w - 1).astype(np.int64)
        ymin = np.clip(np.floor(np.minimum.reduce([ya, yb, yc])), 0, h - 1).astype(np.int64)
        ymax = np.clip(np.ceil(np.maximum.reduce([ya, yb, yc])), 0, h - 1).astype(np.int64)
        for k, ti in enumerate(sel):
            xs, xe = int(xmin[k]), int(xmax[k])
            ys, ye = int(ymin[k]), int(ymax[k])
            if xe <= xs or ye <= ys:
                continue
            p0 = np.array([x[tris[ti, 0]], y[tris[ti, 0]]])
            p1 = np.array([x[tris[ti, 1]], y[tris[ti, 1]]])
            p2 = np.array([x[tris[ti, 2]], y[tris[ti, 2]]])
            X, Y = np.meshgrid(np.arange(xs, xe + 1) + 0.5, np.arange(ys, ye + 1) + 0.5)
            d = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
            if abs(d) < 1e-12:
                continue
            uu = ((p1[1] - p2[1]) * (X - p2[0]) + (p2[0] - p1[0]) * (Y - p2[1])) / d
            vv = ((p2[1] - p0[1]) * (X - p2[0]) + (p0[0] - p2[0]) * (Y - p2[1])) / d
            ww = 1.0 - uu - vv
            inside = (uu >= -1e-9) & (vv >= -1e-9) & (ww >= -1e-9)
            if not inside.any():
                continue
            inv = (uu / depth[tris[ti, 0]] + vv / depth[tris[ti, 1]]
                   + ww / depth[tris[ti, 2]])
            sub = invd[ys:ye + 1, xs:xe + 1]
            take = inside & (inv > sub)
            if not take.any():
                continue
            sub[take] = inv[take]
            uid[ys:ye + 1, xs:xe + 1][take] = ui
    return uid, invd


def main():
    budget = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    preset = sys.argv[2] if len(sys.argv) > 2 else "face"
    asset = read_sru(REPO / "tmp" / f"mingyue_{budget}.sru")
    units = load_units(budget)
    for u in units:
        p = REPO / "tmp" / "fit" / str(budget) / f"{u.safe_name}.npz"
        if p.exists():
            u.vertices = np.asarray(np.load(p)["vertices"], dtype=np.float64)
    cam = ev.make_camera(preset)
    frame = ev.render_golden(asset, cam)
    pid = np.asarray(frame.patch_id, dtype=np.int64)
    # patch -> unit 反推（compile 的顺序）
    patch_unit = np.concatenate([np.full(u.quads.shape[0], i, dtype=np.int64)
                                 for i, u in enumerate(units)])
    print("patches", pid.size, len(patch_unit))
    uid_ref, invd = rasterize_ids(units, cam)
    ref_mask = invd > 0
    uid_gold = np.full(pid.shape, -1, dtype=np.int64)
    cov = pid >= 0
    uid_gold[cov] = patch_unit[pid[cov]]
    rows = []
    for i, u in enumerate(units):
        r = int((uid_ref == i).sum())
        g = int((uid_gold == i).sum())
        if r < 20 and g < 20:
            continue
        rows.append((r - g, u.safe_name, u.category, u.quads.shape[0], u.vertices.shape[0], r, g))
    rows.sort(reverse=True)
    print(f"{'unit':42s} {'cat':12s} {'V':>5s} {'Q':>5s} {'ref':>7s} {'gold':>7s} {'lost':>7s}")
    for lost, name, cat, q, v, r, g in rows:
        print(f"{name[:42]:42s} {cat[:12]:12s} {v:5d} {q:5d} {r:7d} {g:7d} {lost:7d}")
    json.dump([{"unit": n, "cat": c, "V": v, "Q": q, "ref": r, "gold": g}
               for _, n, c, q, v, r, g in rows],
              open(REPO / "tmp" / f"m24b_units_{preset}.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
