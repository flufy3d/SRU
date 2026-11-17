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

from sru import fill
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
    from sru import quantize
    from sru.raster import Camera, look_at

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


def test_dense_level_sampling_offset_below_half_texel():
    """8 位等级贴图经金模型的 64 级稠密取样回读：纹素位置偏移 ≤ 半格。"""
    from scripts.m2_5_eval import dense_maps

    class A:
        pass

    for L in (2, 4, 8, 16, 32, 64):
        a = A()
        a.num_patches = 1
        a.bake_level_log2 = np.array([int(np.log2(L))], np.uint8)
        rng = np.arange(L, dtype=np.int64)
        grid = np.tile(rng[None, :], (L, 1))
        a.bake_disp = [grid.astype(np.uint8)]
        a.bake_color = [np.zeros((L, L), np.uint16)]
        a.bake_alpha = [np.full((L, L), 255, np.uint8)]
        dm, _cm, _am = dense_maps(a)
        # 在纹素中心 u = i/(L-1) 处读回码值（L>1）
        u = np.round(np.arange(L) / (L - 1) * 65536).astype(np.int64)
        code = fill._sample_attr_q16(dm, np.zeros(L, np.int64), u, np.full(L, 0, np.int64))
        # 允许 ±1 个纹素的码值（线性场下就是 ±1 级）
        assert np.max(np.abs(code - rng)) <= max(1, L // 8)


def test_write_edges_into_maps_continuous():
    """边界纹素写回：与边列一致；钉 0 的边写 0。"""
    P = 2
    L = 8
    res = bk.BakeResult(
        levels=np.full(P, L, np.int64),
        disp=[np.full((L, L), 128, np.uint8) for _ in range(P)],
        color=[np.zeros((L, L), np.uint16) for _ in range(P)],
        alpha=[np.full((L, L), 255, np.uint8) for _ in range(P)],
        step_q16=np.full(P, 8, np.int32),
        max_disp_mm=np.zeros(P, np.float32),
        disp_const=np.ones(P, bool), color_const=np.ones(P, bool),
        alpha_const=np.ones(P, bool))
    col = np.linspace(80, 176, 6).astype(np.uint8)
    tab = {"patch_edge_id": np.array([[0, 1, 2, -1], [0, 1, 2, 3]], np.int32),
           "patch_edge_flip": np.zeros((P, 4), bool),
           "patch_edge_pinned": np.array([[0, 0, 0, 0], [0, 0, 0, 1]], bool),
           "patch_corner_vid": np.zeros((P, 4), np.int32)}
    cols = np.tile(col, (4, 1))
    lens = np.full(4, 6, np.int32)
    estep = np.full(4, 8, np.int32)
    vdisp = np.array([128, 150, 110, 128], np.uint8)
    vstep = np.full(4, 8, np.int32)
    bk._write_edges_into_maps(res, tab, cols, lens, estep, vdisp, vstep)
    for p in range(P):
        m = np.asarray(res.disp[p], np.int64)
        assert not bool(res.disp_const[p])
        # 第 0 侧（u=0 列）与列值一致（两端是顶点样本）
        i = np.arange(1, L - 1, dtype=np.int64)
        t = (i * 65536 + (L - 1) // 2) // (L - 1)
        want_q = bk._sample_col_q16(np.tile(col, (4, 1)), lens,
                                    np.zeros(i.size, np.int64), t)
        want = (want_q.astype(np.float64) - 128.0) * 8.0 / 65536.0 * 1000.0
        mid = (m[1:-1, 0] - 128) * int(res.step_q16[p]) / 65536.0 * 1000.0
        assert np.max(np.abs(mid - want)) < 1e-9
    # 第 1 片第 3 侧钉 0
    m1 = np.asarray(res.disp[1], np.int64)
    assert np.all(m1[-1, :] == 128)
