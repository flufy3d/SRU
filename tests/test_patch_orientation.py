"""M2.9：片级保守背面剔除与四边面绕向对齐（合成用例）。"""

from __future__ import annotations

import numpy as np

from sru.core import fill, quantize
from sru.asset import gridcage as gc
from sru.scene.raster import Camera, look_at
from sru.scene.scenes import PatchScene


def _cube():
    """6 个平面片拼成的立方体，每片 4×4 控制点，绕向朝外。"""
    pts, index = [], []
    for axis, sign in ((0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1)):
        base = len(pts)
        a0, a1 = [(1, 2), (0, 2), (0, 1)][axis]
        for ia in range(4):
            for ib in range(4):
                p = np.zeros(3)
                p[axis] = 0.5 * sign
                p[a0] = -0.5 + ia / 3.0
                p[a1] = -0.5 + ib / 3.0
                pts.append(p)
        idx = np.empty((4, 4), np.int64)
        for ia in range(4):
            for ib in range(4):
                idx[ia, ib] = base + ia * 4 + ib
        if sign < 0:
            idx = idx[::-1].copy()          # 反向面要翻绕向，法线才朝外
        index.append(idx)
    return PatchScene(ctrl=np.asarray(pts, np.float64),
                      index=np.asarray(index, np.int64), basis="bezier")


def _prep(cull, ds=None, w=320, h=240):
    scene = _cube()
    cam = Camera(width=w, height=h, fov_y_deg=40,
                 view=look_at((0.0, 0.0, 3.0), (0, 0, 0)))
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    ctrl_q, index, basis = quantize.quantize_scene(scene)
    dens = fill.density_from_g(4 * 16, 0)
    return fill.prepare(ctrl_q, index, basis, cam_q, dens,
                        cull_backface=cull, double_sided=ds)


def _mask(prep):
    fr = fill.render_prepared(prep, rule="exact_interp")
    return np.asarray(fr.depth) != -1


def test_single_sided_cube_culls_only_back_faces_and_keeps_image():
    front_only = np.zeros(6, dtype=np.uint8)          # 全单面
    a = _prep(False, front_only)
    b = _prep(True, front_only)
    assert int(b.cull_backface_count) == 3            # 立方体背对相机的三面
    ma, mb = _mask(a), _mask(b)
    assert ma.sum() > 0
    assert np.array_equal(ma, mb)                     # 画面逐位不变


def test_double_sided_patches_are_not_culled():
    p = _prep(True, np.ones(6, dtype=np.uint8))
    assert int(p.cull_backface_count) == 0


def test_flat_patch_facing_away_is_culled():
    # 单张平面片，法线朝 +z，相机在 +z 一侧：正面不被剔；翻 180° 后（朝 -z）被剔
    pts = []
    for ia in range(4):
        for ib in range(4):
            pts.append([-0.5 + ia / 3.0, -0.5 + ib / 3.0, 1.5])
    idx = np.arange(16).reshape(4, 4)
    front = PatchScene(ctrl=np.asarray(pts, float), index=idx[None], basis="bezier")
    back = PatchScene(ctrl=np.asarray(pts, float), index=idx[None][:, :, ::-1].copy(), basis="bezier")
    cam = Camera(width=320, height=240, fov_y_deg=40,
                 view=look_at((0.0, 0.0, 3.0), (0, 0, 0)))
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    dens = fill.density_from_g(4 * 16, 0)
    out = []
    for scene in (front, back):
        ctrl_q, index, basis = quantize.quantize_scene(scene)
        out.append(fill.prepare(ctrl_q, index, basis, cam_q, dens,
                                cull_backface=True, double_sided=np.zeros(1, np.uint8)))
    assert int(out[0].cull_backface_count) == 0
    assert int(out[1].cull_backface_count) == 1


def test_orient_quads_matches_original_normals():
    # 一张平面网格，原三角形法线朝 +z；四边面随机翻绕向，对齐后应全部与 +z 同向
    xs = np.linspace(-1, 1, 6)
    ys = np.linspace(-1, 1, 5)
    ov = np.array([[x, y, 0.0] for y in ys for x in xs], float)
    nx = len(xs)
    ot = []
    for j in range(len(ys) - 1):
        for i in range(nx - 1):
            a = j * nx + i
            ot.append([a, a + 1, a + nx + 1])
            ot.append([a, a + nx + 1, a + nx])
    ot = np.asarray(ot, np.int64)
    q = np.array([[j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i]
                  for j in range(len(ys) - 1) for i in range(nx - 1)], np.int64)
    # 人为翻掉一半
    q[::2] = q[::2][:, ::-1]
    q2 = gc.orient_quads_each(ov, q, ov, ot)
    p = ov[q2]
    fn = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
    assert (fn[:, 2] > 0).all()
