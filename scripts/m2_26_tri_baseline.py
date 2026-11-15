"""M2.26 三角面基线：把原模型减面到与面片资产相同的顶点数，用同一套三镜头指标对比。

回答的问题：同样多的「需要蒙皮的点」，三角网格和双三次面片谁更接近原模型。

    python scripts/m2_26_tri_baseline.py --targets 10000 5000 20000

- 原模型按单元焊接后的网格（与 m2_4b_eval 的参考同源），拼成一份，交给 Blender 的塌边减面
  （scripts/m2_26_blender_decimate.py），预算在各单元之间由二次误差自动分配。
- 顶点数按「焊接后被面用到的顶点」算，这对三角网格有利：真正渲染时 UV 接缝处的顶点还要拆开。
- 指标与 m2_4b_eval 相同：轮廓 IoU、类别一致率、合并头发类别一致率、深度中位/95 分位。
  另加一项轮廓折线度量：轮廓边界像素到参考轮廓的距离（像素）。
- 输出 tmp/m2_26/baseline.json 和对比图 docs/images/m2_26_*.png。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import m2_4b_eval as ev  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.parts import build_unit_set, load_model  # noqa: E402

BLENDER = Path("D:/Tools/blender-4.5.16-windows-x64/blender.exe")
MODEL = ROOT.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"
OUT = ROOT / "tmp" / "m2_26"
SHOTS = ("upper", "face", "full")


def edge_distance(mask, ref_mask):
    """mask 的轮廓边界像素到 ref_mask 轮廓边界的距离（像素）：均值、95 分位。"""
    from scipy.ndimage import binary_erosion, distance_transform_edt
    eb = mask & ~binary_erosion(mask)
    er = ref_mask & ~binary_erosion(ref_mask)
    if not eb.any() or not er.any():
        return 0.0, 0.0
    dist = distance_transform_edt(~er)
    d = dist[eb]
    return float(d.mean()), float(np.percentile(d, 95))


def decimate(units, target):
    OUT.mkdir(parents=True, exist_ok=True)
    vs, ts, us, off = [], [], [], 0
    for ui, u in enumerate(units):
        v = np.asarray(u.positions, np.float64)
        t = np.asarray(u.triangles, np.int64)
        vs.append(v)
        ts.append(t + off)
        us.append(np.full(len(t), ui, np.int64))
        off += len(v)
    src = OUT / "in.npz"
    np.savez(src, vertices=np.concatenate(vs), triangles=np.concatenate(ts),
             tri_unit=np.concatenate(us))
    dst = OUT / f"dec_{target}.npz"
    r = subprocess.run([str(BLENDER), "-b", "--python",
                        str(ROOT / "scripts" / "m2_26_blender_decimate.py"), "--",
                        str(src), str(dst), str(target)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    line = [x for x in r.stdout.splitlines() if x.startswith("[decimate]")]
    if not dst.exists() or not line:
        raise RuntimeError("Blender 减面失败:\n" + r.stdout[-2000:] + r.stderr[-2000:])
    print(line[-1])
    d = np.load(dst)
    V, T, U = d["vertices"], d["triangles"].astype(np.int64), d["tri_unit"].astype(np.int64)
    fake = []
    for ui, u in enumerate(units):
        sel = U == ui
        fake.append(SimpleNamespace(positions=V, triangles=T[sel], category=u.category))
    return fake, int(d["used_vertices"]), int(len(T))


def shade(units, cam, cats):
    """按面法线着色的预览图（看轮廓和折面）。"""
    h, w = int(cam.height), int(cam.width)
    img = np.full((h, w, 3), 255, np.uint8)
    zb = np.zeros((h, w))
    _, colors = ev.category_table()
    cid = {c: i for i, c in enumerate(cats)}
    view = np.asarray(cam.view, np.float64)
    for u in units:
        V = np.asarray(u.positions, np.float64)
        T = np.asarray(u.triangles, np.int64)
        if not len(T):
            continue
        x, y, dep = ev.project(cam, V)
        n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        sh = np.abs(n @ view[2, :3])
        base = colors[cid.get(u.category, len(cats) - 1)].astype(np.float64)
        for ti, t in enumerate(T):
            px, py, pz = x[t], y[t], dep[t]
            if pz.min() <= cam.near:
                continue
            x0, x1 = int(max(0, np.floor(px.min()))), int(min(w - 1, np.ceil(px.max())))
            y0, y1 = int(max(0, np.floor(py.min()))), int(min(h - 1, np.ceil(py.max())))
            if x1 < x0 or y1 < y0:
                continue
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + .5, np.arange(y0, y1 + 1) + .5)
            den = (py[1] - py[2]) * (px[0] - px[2]) + (px[2] - px[1]) * (py[0] - py[2])
            if abs(den) < 1e-12:
                continue
            a = ((py[1] - py[2]) * (gx - px[2]) + (px[2] - px[1]) * (gy - py[2])) / den
            b = ((py[2] - py[0]) * (gx - px[2]) + (px[0] - px[2]) * (gy - py[2])) / den
            c = 1 - a - b
            inv = a / pz[0] + b / pz[1] + c / pz[2]
            sub = zb[y0:y1 + 1, x0:x1 + 1]
            m = (a >= 0) & (b >= 0) & (c >= 0) & (inv > sub)
            sub[m] = inv[m]
            img[y0:y1 + 1, x0:x1 + 1][m] = (base * (0.35 + 0.65 * sh[ti])).astype(np.uint8)
    return img


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", type=int, nargs="*", default=[10000])
    ap.add_argument("--asset", type=Path, default=ROOT / "tmp" / "mingyue_5000.sru")
    ap.add_argument("--no-images", action="store_true")
    a = ap.parse_args(argv)
    model = load_model(MODEL)
    units = list(build_unit_set(model).units)
    cats, _ = ev.category_table()
    n_orig_v = int(sum(len(u.positions) for u in units))
    n_orig_t = int(sum(len(u.triangles) for u in units))
    print(f"原模型（按单元焊接后）顶点 {n_orig_v} 三角形 {n_orig_t}")
    asset = read_sru(a.asset)
    result = {"original": {"vertices": n_orig_v, "triangles": n_orig_t},
              "asset": {"control_points": int(asset.num_vertices) if hasattr(asset, "num_vertices")
                        else None, "patches": int(asset.num_patches)}, "rows": []}
    refs, gold = {}, {}
    for shot in SHOTS:
        cam = ev.make_camera(shot)
        refs[shot] = ev.rasterize_ref(units, cam, cats)
        fr = ev.render_golden(asset, cam, rate=1.0)
        gmask = np.asarray(fr.patch_id) >= 0
        gold[shot] = (gmask, ev.golden_cat(fr, asset, cats),
                      np.asarray(fr.depth, np.float64) / 65536.0)
        m = ev.shot_metrics(*gold[shot], *refs[shot], cats)
        em, e95 = edge_distance(gold[shot][0], refs[shot][0])
        row = {"what": "面片资产", "points": result["asset"]["control_points"], "shot": shot,
               "iou": m["iou"], "cat": m["category_agreement"],
               "cat_hair_merged": m["category_agreement_merged_hair"],
               "depth_med_mm": m["depth_median_mm"], "depth_p95_mm": m["depth_p95_mm"],
               "edge_mean_px": em, "edge_p95_px": e95}
        result["rows"].append(row)
        print(row)
    for target in a.targets:
        fake, used, ntri = decimate(units, target)
        for shot in SHOTS:
            cam = ev.make_camera(shot)
            tm, tc, td = ev.rasterize_ref(fake, cam, cats)
            m = ev.shot_metrics(tm, tc, td, *refs[shot], cats)
            em, e95 = edge_distance(tm, refs[shot][0])
            row = {"what": f"三角网格 {used} 顶点 / {ntri} 三角形", "points": used, "shot": shot,
                   "iou": m["iou"], "cat": m["category_agreement"],
                   "cat_hair_merged": m["category_agreement_merged_hair"],
                   "depth_med_mm": m["depth_median_mm"], "depth_p95_mm": m["depth_p95_mm"],
                   "edge_mean_px": em, "edge_p95_px": e95}
            result["rows"].append(row)
            print(row)
        if not a.no_images:
            for shot in ("face", "upper"):
                cam = ev.make_camera(shot)
                fr = ev.render_golden(asset, cam, rate=1.0)
                row_img = [shade(units, cam, cats), shade(fake, cam, cats),
                           np.asarray(ev.recolor(fr, asset))[:, :, :3]]
                Image.fromarray(np.concatenate(row_img, axis=1)).save(
                    ROOT / "docs" / "images" / f"m2_26_{shot}_{target}.png")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "baseline.json").write_text(json.dumps(result, indent=1, ensure_ascii=False),
                                       encoding="utf-8")


if __name__ == "__main__":
    main()
