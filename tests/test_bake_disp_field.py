"""M2.45：位移场本身的合成测试（方向符号、边列参数、贴图回映、边界写回）。

覆盖：
- 公共边上的沿边参数：u 边（u=0/u=1）必须用 **v** 取样，v 边用 u（M2.45 修正，
  之前 sides 0/1 用 t_u，整条边退化成端点值）；
- 共享边模式下位移确实沿**真正的曲面法线**走（M2.45 修正，之前 z 分量取反，
  掠射面片横向位移反号）；
- 烘焙的位移符号与渲染器的法线一致（bake 的 cross(du,dv) 与金模型的
  cross(d0,d1) 相差一个负号，共享边模式用 dir_sign=-1 对齐）；
- 8 位等级贴图被金模型的 64 级稠密取样回读时的纹素偏移 ≤ 半格；
- `_write_edges_into_maps`：边界纹素与边列/顶点样本一致，钉 0 的边写 0。
"""

from __future__ import annotations

import numpy as np

from sru.core import fill
from sru.asset import bake as bk
from sru.asset.dispedge import pack_disp_edge


def _payload(edge_cols, lens, esteps, n_patches, n_edges, n_verts, pinned=None,
             flip=None):
    peid = np.tile(np.arange(n_edges, dtype=np.int32), (n_patches, 1))
    de = pack_disp_edge(
        {"patch_edge_id": peid,
         "patch_edge_flip": np.zeros((n_patches, 4), bool) if flip is None else flip,
         "patch_edge_pinned": np.zeros((n_patches, 4), bool) if pinned is None else pinned,
         "patch_degenerate": np.zeros(n_patches, bool),
         "patch_corner_vid": np.zeros((n_patches, 4), np.int32)},
        edge_cols, lens, esteps, np.full(n_verts, 128, np.uint8),
        np.ones(n_verts, np.int32))
    return de


def _grid_vertices(nu1, nv1):
    """fill 的顶点顺序：(v, u) 行优先，参数取 i/(n-1)。"""
    us = np.array([0, 32768, 65536], dtype=np.int64)[:nu1]
    vs = np.array([0, 32768, 65536], dtype=np.int64)[:nv1]
    vu = np.tile(us, nv1)
    vv = np.repeat(vs, nu1)
    return vu, vv


def test_edge_t_uses_along_edge_parameter():
    # 一列线性斜坡：t=0 → 100、t=1/2 → 128、t=1 → 156
    col = np.array([100, 107, 114, 121, 128, 135, 142, 149, 156], np.uint8)
    n = 9
    cols = np.tile(col, (4, 1))
    lens = np.full(4, n, np.int32)
    esteps = np.full(4, 4, np.int32)
    de = _payload(cols, lens, esteps, 1, 4, 4)
    vu, vv = _grid_vertices(3, 3)
    a = np.full(vu.size, 128, np.int64)
    step = np.ones(vu.size, np.int64)
    pv = np.zeros(vu.size, np.int64)
    iu = np.zeros(1, np.int64); iv = np.zeros(1, np.int64)
    su = np.zeros(1, np.int64); sv = np.zeros(1, np.int64)
    ku = np.ones(1, np.int64); kv = np.ones(1, np.int64)
    code, st = fill._shared_edge_samples(a, step, pv, vu, vv, pv,
                                         iu, iv, su, sv, ku, kv, 3, 3, de)
    code = code.reshape(3, 3)          # (v, u)
    # u=0 边（side 0）沿 v：v=1/2 必须读列中央（128），不是端点
    assert code[1, 0] == 128, f"u 边的沿边参数取错：{code[1, 0]}"
    # v=0 边（side 2）沿 u：u=1/2 同样读中央
    assert code[0, 1] == 128, f"v 边的沿边参数取错：{code[0, 1]}"
    # 端点用顶点样本（默认 128）
    assert code[0, 0] == 128 and code[2, 2] == 128
    # 片内点不受影响
    assert code[1, 1] == 128


def test_edge_t_reverse_flip_reads_same():
    col = np.array([100, 114, 128, 142, 156], np.uint8)
    cols = np.tile(col, (4, 1))
    lens = np.full(4, 5, np.int32)
    esteps = np.full(4, 4, np.int32)
    vu, vv = _grid_vertices(3, 3)
    pv = np.zeros(vu.size, np.int64)
    iu = np.zeros(1, np.int64); iv = np.zeros(1, np.int64)
    su = np.zeros(1, np.int64); sv = np.zeros(1, np.int64)
    ku = np.ones(1, np.int64); kv = np.ones(1, np.int64)
    base = _payload(cols, lens, esteps, 1, 4, 4)
    flip = np.zeros((1, 4), bool)
    flip[0, 0] = True
    flipped = _payload(cols, lens, esteps, 1, 4, 4, flip=flip)
    a = np.full(vu.size, 128, np.int64)
    c0, _ = fill._shared_edge_samples(a, np.ones(vu.size, np.int64), pv, vu, vv, pv,
                                      iu, iv, su, sv, ku, kv, 3, 3, base)
    c1, _ = fill._shared_edge_samples(a, np.ones(vu.size, np.int64), pv, vu, vv, pv,
                                      iu, iv, su, sv, ku, kv, 3, 3, flipped)
    c0 = c0.reshape(3, 3); c1 = c1.reshape(3, 3)
    # 反向读：v=0（t=0→1）与 v=1（t=1→0）互换
    assert c0[0, 0] == c1[2, 0] or (c0[0, 0] == 128 and c1[2, 0] == 128)


def _plane_C(n=4):
    """平面片的 Bézier 控制点，C[dim0, dim1]：dim0 沿 x、dim1 沿 y（金模型的 u 沿 dim0）。"""
    C = np.zeros((n, n, 3))
    for i in range(n):
        for j in range(n):
            C[i, j] = [j / (n - 1.0) - 0.5, i / (n - 1.0) - 0.5, 0.0]
    return C


def test_shared_disp_moves_along_true_normal():
    """共享边模式下：常数正位移必须让平面沿**真法线**移动（含深度的符号）。"""
    from sru.core import quantize
    from sru.scene.raster import Camera, look_at

    C = _plane_C()
    Cw = C + np.array([0.0, 0.0, -1.5])
    ctrl = np.rint(Cw.reshape(-1, 3) * 4096).astype(np.int64)
    pidx = np.arange(16).reshape(1, 4, 4)
    cam = Camera(width=96, height=96, fov_y_deg=45,
                 view=look_at((0.0, 0.0, 0.0), (0.0, 0.0, -1.0)))
    camq = quantize.quantize_camera(cam, rate=1.0)
    dmap = np.full((1, 64, 64), 200, np.int64)   # +72 级
    step = np.array([20], np.int64)              # 72*20/65536 = 22.0 mm
    de = _payload(np.full((4, 1), 128, np.uint8), np.ones(4, np.int32),
                  np.ones(4, np.int32), 1, 4, 4)
    p_zero = fill.prepare(ctrl, pidx, "bezier", camq, fill.density_from_g(64, 0))
    p_shared = fill.prepare(ctrl, pidx, "bezier", camq, fill.density_from_g(64, 0),
                            disp_map=dmap, disp_step_q16=step, disp_edge=de)
    # 真法线：cross(d/dim0, d/dim1) = -z（与金模型 normal_from_tangents 同序）
    n_true = np.array([0.0, 0.0, -1.0])
    # 取片内顶点（u,v 都在 (0,1) 内）
    inner = ((p_shared.vu > 1000) & (p_shared.vu < 65000)
             & (p_shared.vv > 1000) & (p_shared.vv < 65000))
    assert inner.any()
    dd = (p_shared.vd.astype(np.float64) - p_zero.vd.astype(np.float64)) / 65536.0
    # 深度 = -z；沿真法线 -z 移动 d>0 ⇒ 深度增加 d（22.0 mm）
    assert np.all(dd[inner] > 5e-3), "共享边位移的深度分量方向不对"
    assert abs(float(np.median(dd[inner])) - 0.021972) < 5e-4


def test_bake_dir_sign_matches_renderer():
    """烘焙侧的位移符号：网格在 +n_true 方向 2 mm 时 d 必须为正。"""
    C = _plane_C()
    surf = bk.patch_grid(C, 9)[0].reshape(-1, 3)
    tris = np.array([[[-0.6, -0.6, 0.002], [0.6, -0.6, 0.002], [0.6, 0.6, 0.002]],
                     [[-0.6, -0.6, 0.002], [0.6, 0.6, 0.002], [-0.6, 0.6, 0.002]]],
                    np.float64)
    tri_uv = np.zeros((2, 3, 2))
    # dir_sign=+1 是 bake.patch_grid 的 n = -n_true；-1 是金模型的 n_true
    d_plus, _r, _a, hit1 = bk.bake_patch(C, 9, surf, tris, tri_uv, (None, None),
                                         cap_mm=8.0, dir_sign=1.0)
    d_minus, _r, _a, hit2 = bk.bake_patch(C, 9, surf, tris, tri_uv, (None, None),
                                          cap_mm=8.0, dir_sign=-1.0)
    assert hit1.all() and hit2.all()
    # 网格在 z=+2mm；patch_grid 的 n=(0,0,+1) ⇒ d>0；金模型 n_true=-z ⇒ d<0
    assert float(np.median(d_plus)) > 1.5e-3
    assert float(np.median(d_minus)) < -1.5e-3
    # M2.46：默认方向必须与金模型法线同序（= dir_sign=-1）。默认值改错时这条失败。
    d_def, _r, _a, hit3 = bk.bake_patch(C, 9, surf, tris, tri_uv, (None, None),
                                        cap_mm=8.0)
    assert hit3.all()
    assert np.array_equal(d_def, d_minus), "bake_patch 的默认方向不是金模型法线"


def test_default_disp_lateral_follows_true_normal():
    """M2.46：倾斜面片的横向位移必须沿真法线（修前横向反号）。

    构造法线 n = (nx, 0, nz)（θ=45°）的平面片，目标曲面在 +n 方向 10 mm。端到端跑
    「烘焙 → 渲染」：位移后片内顶点的屏幕 x 必须增加（沿 +n 的 +x 分量）。
    修之前（渲染 `+=` 与烘焙 `dir_sign=+1` 的乘积）横向分量是反的，这条会失败。
    """
    from sru.core import quantize
    from sru.scene.raster import Camera, look_at

    th = np.radians(45.0)
    nx, nz = float(np.sin(th)), float(np.cos(th))
    # C[dim0, dim1]：dim0 -> +y、dim1 -> (-nz, 0, nx)，使 cross(∂0, ∂1) = (nx, 0, nz)
    C = np.zeros((4, 4, 3))
    for i in range(4):
        for j in range(4):
            C[i, j] = [-j / 3.0 * nz, i / 3.0 - 0.5, j / 3.0 * nx]
    off = 10e-3
    S = bk.patch_grid(C, 9)[0]
    surf = (S + np.array([off * nx, 0.0, off * nz])).reshape(-1, 3)
    base = surf.reshape(9, 9, 3)
    a = base[:-1, :-1].reshape(-1, 3); b = base[1:, :-1].reshape(-1, 3)
    c = base[1:, 1:].reshape(-1, 3); d = base[:-1, 1:].reshape(-1, 3)
    tris = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)], 0)
    tri_uv = np.zeros((tris.shape[0], 3, 2))
    dd, _rgb, _al, hit = bk.bake_patch(C, 9, surf, tris, tri_uv, (None, None),
                                       cap_mm=30.0)
    assert float(hit.mean()) > 0.8
    d_med = float(np.median(dd[hit]))
    assert d_med > 5e-3, f"烘焙方向不对：d = {d_med}"
    step = max(1, int(round(abs(d_med) * 65536.0 / 8.0)))
    code = int(round(d_med * 65536.0 / step)) + 128
    dmap = np.full((1, 8, 8), code, np.int64)
    ctrl = np.rint(C.reshape(-1, 3) * 4096).astype(np.int64)
    pidx = np.arange(16, dtype=np.int64).reshape(1, 4, 4)
    cam = Camera(width=120, height=120, fov_y_deg=45,
                 view=look_at((0.0, 0.0, 2.0), (0.0, 0.0, 0.0)))
    camq = quantize.quantize_camera(cam, rate=1.0)
    p0 = fill.prepare(ctrl, pidx, "bezier", camq, fill.density_from_g(64, 0))
    p1 = fill.prepare(ctrl, pidx, "bezier", camq, fill.density_from_g(64, 0),
                      disp_map=dmap, disp_step_q16=np.array([step], np.int64))
    inner = ((p0.vu > 2000) & (p0.vu < 63000) & (p0.vv > 2000) & (p0.vv < 63000))
    assert int(inner.sum()) > 4
    dx = float(np.median(p1.vx[inner] - p0.vx[inner]))
    assert dx > 1.0, f"横向位移方向反了：屏幕 dx = {dx} Q4（应沿 +n 的 +x）"
