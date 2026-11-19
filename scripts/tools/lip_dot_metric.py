#!/usr/bin/env python
"""度量上唇正中那一个孤立的口腔内壁像素（逐帧）。

对 expression_combo 的前 N 帧（默认 90），胸像机位 800x600，在嘴部框
x 360-440、y 120-175 内统计：

  * 孤立内壁点：材质为「口内-内壁」、且 8 邻域连成的块小于 6 像素的像素。
    张嘴时嘴里那一大块内壁不算（块足够大）。
  * 嘴唇像素数、脸皮像素数（同一框内），用于确认 underlap 没有把嘴唇撑大。

用法：
  .venv/Scripts/python.exe tmp/lip_dot_metric.py --asset tmp/mingyue_5000.sru
  .venv/Scripts/python.exe tmp/lip_dot_metric.py --asset tmp/lipdot.sru --crop tmp/a.png

--crop 存第 --crop-frame 帧嘴部放大 8 倍的图，用于修改前后对照。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from sru import xp  # noqa: E402

xp.set_backend("cuda")

from sru import clips, control_update as C, motion as M, spring as SP, golden, quantize  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.raster import Camera, look_at  # noqa: E402
from scipy import ndimage  # noqa: E402

BOX = (360, 440, 120, 175)          # x0, x1, y0, y1（含端点）
CROP = (382, 418, 130, 158)         # 对照图的显示范围
ISOLATED_MAX = 6                    # 块小于 6 像素算孤立

CAT_WALL = "口内-内壁"
CAT_LIP = "口内-唇"
CAT_SKIN = "脸皮"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset", default=str(REPO / "tmp" / "mingyue_5000.sru"))
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--clip", default="expression_combo")
    ap.add_argument("--crop", default="", help="第 --crop-frame 帧嘴部 8 倍放大图输出路径")
    ap.add_argument("--crop-frame", type=int, default=1, help="存第几帧（从 1 数）")
    ap.add_argument("--json", default="", help="把逐帧统计写到这个 json")
    ap.add_argument("--box", default="", help="统计框 x0,x1,y0,y1（默认 360,440,120,175）")
    a = ap.parse_args()
    if a.box:
        globals()["BOX"] = tuple(int(x) for x in a.box.split(","))

    asset = read_sru(a.asset)
    pm = np.asarray(asset.patch_material)
    cats = [str(m.get("category")) for m in asset.materials]
    m_wall = np.array([c == CAT_WALL for c in cats])
    m_lip = np.array([c == CAT_LIP for c in cats])
    m_skin = np.array([c == CAT_SKIN for c in cats])
    if not m_wall.any() or not m_lip.any() or not m_skin.any():
        raise SystemExit(f"资产里找不到类别 {CAT_WALL}/{CAT_LIP}/{CAT_SKIN}: {cats}")

    data = C.ControlUpdateData.from_asset(asset)
    pose = M.PoseRig.from_asset(asset)
    rig = SP.SpringRig(pose, asset.spring_data, asset.bone_nodes)
    motion, fps, _ = clips.clip_argument(a.clip)
    dm, cm, am = None, None, None
    need_crop = bool(a.crop)
    if need_crop:
        sys.path.insert(0, str(REPO / "scripts"))
        import m2_5_eval as E
        dm, cm, _ = E.dense_maps(asset)

    cam = Camera(width=800, height=600, fov_y_deg=30.0,
                 view=look_at((0.0, 1.35, 1.45), (0.0, 1.30, 0.0)))
    sim = SP.SpringSimulator(rig)
    first = np.asarray(motion[0], dtype=np.float64)
    for _ in range(120):
        sim.advance(first, 1.0 / 60.0)

    x0, x1, y0, y1 = BOX
    st8 = np.ones((3, 3), dtype=bool)
    rows = []
    dot_frames = []
    total_dots = 0
    n = min(int(a.frames), int(motion.shape[0]))
    dt = 1.0 / float(fps)
    for f in range(n):
        m = np.asarray(motion[f], dtype=np.float64)
        skin = pose.skin_matrices_float(m, sim, dt)
        weights_q = M.quantize_expression_weights(
            M.expression_weight_vector(m, asset.expression_names))
        rot, tr = M.quantize_skin_matrices(skin)
        ctrl = np.asarray(C.update(data, weights_q, rot, tr), np.int64)
        fr = golden.render_stencil(
            ctrl, asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
            asset.stencil_weights, quantize.quantize_camera(cam, rate=1.0),
            stencil_frac_bits=int(asset.stencil_frac_bits),
            double_sided=np.asarray(asset.patch_double_sided),
            flip=np.asarray(asset.patch_flip), visibility="microquad",
            disp_map=dm, disp_step_q16=(np.asarray(asset.bake_disp_step_q16, np.int64)
                                        if dm is not None else None))
        pid = np.asarray(fr.patch_id, np.int64)[y0:y1 + 1, x0:x1 + 1]
        pmat = pm[pid]
        wall = m_wall[pmat]
        lab, nlab = ndimage.label(wall, structure=st8)
        sizes = np.bincount(lab.reshape(-1), minlength=nlab + 1)
        iso = wall & (sizes[lab] < ISOLATED_MAX)
        n_iso = int(iso.sum())
        yy, xx = np.nonzero(iso)
        pts = [(int(x + x0), int(y + y0)) for y, x in zip(yy, xx)]
        lip_px = int(m_lip[pmat].sum())
        skin_px = int(m_skin[pmat].sum())
        wall_px = int(wall.sum())
        rows.append({"frame": f, "isolated": n_iso, "points": pts,
                     "wall_px": wall_px, "lip_px": lip_px, "skin_px": skin_px})
        if n_iso:
            dot_frames.append(f)
            total_dots += n_iso
        if need_crop and f == int(a.crop_frame) - 1:
            rgb, keep = golden.deferred_color(fr, color_map=cm, ambient=255, diffuse=0)
            img = np.full(rgb.shape, 235, np.uint8)
            img[keep] = np.asarray(rgb, np.uint8)[keep]
            cx0, cx1, cy0, cy1 = CROP
            crop = img[cy0:cy1 + 1, cx0:cx1 + 1]
            from PIL import Image
            big = Image.fromarray(crop).resize(
                (crop.shape[1] * 8, crop.shape[0] * 8), Image.NEAREST)
            Path(a.crop).parent.mkdir(parents=True, exist_ok=True)
            big.save(a.crop)
            print(f"saved crop of frame {f + 1}: {a.crop} ({big.width}x{big.height})")
        if (f + 1) % 10 == 0 or f == n - 1:
            print(f"  frame {f + 1}/{n}: isolated {n_iso}, dots so far {total_dots}",
                  flush=True)

    lip = np.array([r["lip_px"] for r in rows])
    sk = np.array([r["skin_px"] for r in rows])
    wall = np.array([r["wall_px"] for r in rows])
    out = {
        "asset": str(a.asset), "clip": a.clip, "frames": n,
        "isolated_frames": len(dot_frames), "isolated_pixels": int(total_dots),
        "isolated_frame_list": dot_frames,
        "lip_px_mean": float(lip.mean()), "lip_px_min": int(lip.min()),
        "lip_px_max": int(lip.max()), "lip_px_total": int(lip.sum()),
        "skin_px_mean": float(sk.mean()), "skin_px_min": int(sk.min()),
        "skin_px_max": int(sk.max()), "skin_px_total": int(sk.sum()),
        "wall_px_mean": float(wall.mean()), "wall_px_total": int(wall.sum()),
        "per_frame": rows,
    }
    print(json.dumps({k: v for k, v in out.items() if k != "per_frame"},
                     ensure_ascii=False, indent=1))
    print("isolated frame list:", dot_frames)
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        print("wrote", a.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
