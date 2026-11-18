"""M2.57：通用 OBJ -> .sru 入口在程序生成的小模型上跑通。

模型：二十面体细分两次（320 三角形）的球，带球面 UV；贴图：程序生成的棋盘格。
不依赖任何外部文件。验收：200×150 渲染的轮廓 IoU > 0.95，整段（建笼 + 烘焙 +
写文件 + 读回 + 渲染）10 秒内完成。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sru import golden, quantize  # noqa: E402
from sru.asset import generic  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.raster import Camera, look_at  # noqa: E402

import m2_5_eval as E  # noqa: E402


def _icosphere(level: int = 2):
    t = (1.0 + 5.0 ** 0.5) / 2.0
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
                  [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], np.float64)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
                  [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
                  [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
                  [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]], np.int64)
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    for _ in range(level):
        cache = {}
        nv = list(v)
        nf = []
        for tri in f:
            mid = []
            for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                key = (min(a, b), max(a, b))
                j = cache.get(key)
                if j is None:
                    p = nv[a] + nv[b]
                    p = p / np.linalg.norm(p)
                    j = len(nv)
                    nv.append(p)
                    cache[key] = j
                mid.append(j)
            a, b, c = tri
            m0, m1, m2 = mid
            nf += [[a, m0, m2], [m0, b, m1], [m2, m1, c], [m0, m1, m2]]
        v = np.asarray(nv, np.float64)
        f = np.asarray(nf, np.int64)
    return v, f


def _uv_sphere(v):
    u = np.arctan2(v[:, 2], v[:, 0]) / (2 * np.pi) + 0.5
    w = np.arccos(np.clip(v[:, 1], -1, 1)) / np.pi
    return np.stack([u, w], 1)


def _write_model(dirpath: Path):
    v, f = _icosphere(2)
    uv = _uv_sphere(v)
    obj = dirpath / "ball.obj"
    lines = []
    vt = []
    for tri in f:
        pts = uv[tri].copy()
        if float(pts[:, 0].max() - pts[:, 0].min()) > 0.5:
            pts[pts[:, 0] < 0.5, 0] += 1.0
        idx = []
        for k in range(3):
            vt.append(pts[k])
            idx.append(len(vt))
        lines.append("f " + " ".join(f"{int(tri[k]) + 1}/{idx[k]}" for k in range(3)))
    with obj.open("w", encoding="utf-8") as fh:
        for p in v:
            fh.write(f"v {p[0]:.9f} {p[1]:.9f} {p[2]:.9f}\n")
        for p in vt:
            fh.write(f"vt {p[0]:.9f} {p[1]:.9f}\n")
        fh.write("\n".join(lines) + "\n")
    # 8x8 棋盘（128x128，红/蓝两色，边缘清晰便于看颜色）
    n, cell = 128, 16
    yy, xx = np.mgrid[0:n, 0:n]
    board = ((yy // cell + xx // cell) % 2).astype(np.uint8)
    tex = np.zeros((n, n, 3), np.uint8)
    tex[board == 0] = (220, 60, 50)
    tex[board == 1] = (40, 70, 200)
    png = dirpath / "checker.png"
    Image.fromarray(tex).save(png)
    return obj, png


def _camera(w=200, h=150):
    # 球归一化后直径 1.6 m，相机放 3.4 m 处
    return Camera(width=w, height=h, fov_y_deg=30.0,
                  view=look_at((0.0, 0.0, 3.4), (0.0, 0.0, 0.0)))


def test_generic_obj_roundtrip(tmp_path):
    t0 = time.time()
    obj_path, tex_path = _write_model(tmp_path)
    out = tmp_path / "ball.sru"
    asset, obj, meta = generic.compile_obj(
        obj_path, tex_path, patches=40, out=out, level=8, fit=True,
        fit_samples=4, fit_iterations=1)
    assert out.exists()
    assert asset.num_patches >= 30
    assert asset.has_disp_edge

    a2 = read_sru(out)
    assert a2.num_patches == asset.num_patches
    assert np.array_equal(np.asarray(a2.control_points),
                          np.asarray(asset.control_points))

    unit = type("U", (), {})()
    unit.positions = obj.positions
    unit.triangles = obj.triangles
    unit.category = "mesh"
    uvtex = [(np.zeros((obj.positions.shape[0], 2)), obj.texture, obj.tri_uv)]
    cam = _camera()
    rmask, _rc, _rd, _rrgb = E.rasterize_ref([unit], cam, ["mesh"], uvtex)

    a = a2
    dm, cm, am = E.dense_maps(a)
    fr = golden.render_stencil(
        np.asarray(a.control_points, np.int64),
        a.patch_neighbors, a.patch_row_template, a.patch_row_local,
        a.stencil_weights, quantize.quantize_camera(cam, rate=1.0),
        stencil_frac_bits=int(a.stencil_frac_bits),
        double_sided=np.asarray(a.patch_double_sided),
        flip=np.asarray(a.patch_flip), visibility="microquad",
        disp_map=dm, disp_step_q16=np.asarray(a.bake_disp_step_q16, np.int64),
        disp_edge=a.disp_edge)
    gmask = np.asarray(fr.depth) != -1
    iou = float((gmask & rmask).sum() / max((gmask | rmask).sum(), 1))
    assert iou > 0.95, f"IoU {iou:.4f}"
    elapsed = time.time() - t0
    assert elapsed < 10.0, f"generic compile+render 用时 {elapsed:.2f}s"
