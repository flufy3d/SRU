"""M2.50：颜色取在「位移后的点」上（开关 `COLOR_SAMPLE` / `--color-sample`）。

覆盖三件事：
1. **烘焙侧重建的位移与渲染器取样逐位一致**：构造一片正对相机、法线恰好是 −z 的平面片，
   用带斜坡的位移贴图 + 共享边表（含钉 0 的一条边）跑 `fill.prepare`，再从渲染器
   实际用的深度差反解出它读到的位移码值，与 `bake.displaced_color_points` 在同一个
   (u,v) 上重建的码值逐位比较。平面片的法线恰为 (0,0,−1) 时 Δ深度 = d，可以精确反解。
2. **两层平行薄片**：粗面片斜穿在两层之间、靠下层的那一侧「未位移最近点」会串层；
   位移把它送回上层（渲染器读到的 d），位移后的点上最近点不再串层。
3. `sample_disp_code` 在钉 0 的边上取 0、在公共边上读边列（与 `fill._shared_edge_samples`
   同一个规则）。
"""

from __future__ import annotations

import numpy as np

from sru import fill, quantize
from sru.asset import bake
from sru.asset.dispedge import pack_disp_edge
from sru.raster import Camera, look_at
from scipy.spatial import cKDTree


# ---------------------------------------------------------------- 合成数据

def _plane_C(n=4):
    """C[第一个下标, 第二个下标]：第一个下标沿 y、第二个沿 x，平面在 z=0。"""
    C = np.zeros((n, n, 3))
    for i in range(n):
        for j in range(n):
            C[i, j] = [j / (n - 1.0) - 0.5, i / (n - 1.0) - 0.5, 0.0]
    return C


def _sheet(x0, x1, y0, y1, z, up=True, nx=40, ny=8):
    """一块 z 常数的细网格片（1 mm 左右一格）；up=True 时三角形法线 +z。"""
    xs = np.linspace(x0, x1, int(nx) + 1)
    ys = np.linspace(y0, y1, int(ny) + 1)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    v = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, z)], axis=1)
    t = []
    for i in range(int(nx)):
        for j in range(int(ny)):
            a = i * (int(ny) + 1) + j
            b = a + (int(ny) + 1)          # 下一个 x
            c = a + 1                      # 下一个 y
            d = b + 1
            if up:
                t += [[a, b, d], [a, d, c]]
            else:
                t += [[a, d, b], [a, c, d]]
    return v, np.asarray(t, np.int64)


def _payload(cols, lens, esteps, n_patches, n_edges, n_verts,
             pinned=None, corner_vid=None, vert=None, vert_step=None):
    peid = np.tile(np.arange(n_edges, dtype=np.int32), (n_patches, 1))
    cv = (np.tile(np.arange(4, dtype=np.int32), (n_patches, 1))
          if corner_vid is None else corner_vid)
    return pack_disp_edge(
        {"patch_edge_id": peid,
         "patch_edge_flip": np.zeros((n_patches, 4), bool),
         "patch_edge_pinned": (np.zeros((n_patches, 4), bool) if pinned is None
                               else pinned),
         "patch_degenerate": np.zeros(n_patches, bool),
         "patch_corner_vid": cv},
        cols, lens, esteps,
        (np.full(n_verts, 128, np.uint8) if vert is None else vert),
        (np.ones(n_verts, np.int32) if vert_step is None else vert_step))


def _ramp_map(L=8, lo=100, hi=156):
    """一片 (L,L) 的位移码值：沿第一个下标从 lo 变到 hi。"""
    t = np.linspace(0.0, 1.0, int(L))
    return np.rint(lo + (hi - lo) * t)[:, None].repeat(int(L), 1).astype(np.uint8)


# ---------------------------------------------------------------- 1. 与渲染器逐位一致

def test_baked_disp_reconstruction_matches_renderer_vertices():
    C = _plane_C()
    Cw = C + np.array([0.0, 0.0, -1.5])
    ctrl = np.rint(Cw.reshape(-1, 3) * 4096).astype(np.int64)
    pidx = np.arange(16).reshape(1, 4, 4)
    cam = Camera(width=96, height=96, fov_y_deg=45,
                 view=look_at((0.0, 0.0, 0.0), (0.0, 0.0, -1.0)))
    camq = quantize.quantize_camera(cam, rate=1.0)

    L = 8
    code = bake.dense_row(_ramp_map(L), bake.N_MAX)          # 渲染器读的 (64,64)
    step = np.array([7], np.int64)
    col = _ramp_map(9, 96, 160).reshape(-1)
    cols = np.tile(col, (4, 1))
    lens = np.full(4, col.size, np.int32)
    esteps = np.full(4, int(step[0]), np.int32)               # 各步长统一，便于从深度反解
    pinned = np.zeros((1, 4), bool)
    pinned[0, 2] = True                                      # v0 边钉 0
    de = _payload(cols, lens, esteps, 1, 4, 4, pinned=pinned,
                  vert_step=np.full(4, int(step[0]), np.int32))

    p0 = fill.prepare(ctrl, pidx, "bezier", camq, fill.density_from_g(64, 0))
    p1 = fill.prepare(ctrl, pidx, "bezier", camq, fill.density_from_g(64, 0),
                      disp_map=code[None], disp_step_q16=step, disp_edge=de)
    m = (p0.vu >= 0) & (p0.vv >= 0)
    assert int(m.sum()) > 40
    # 平面法线沿渲染器的 n = (0,0,-1)：Δ深度 = d ⇒ code = Δ深度/step + 128
    dd = (p1.vd[m].astype(np.int64) - p0.vd[m].astype(np.int64))
    assert int(np.abs(dd).max()) > 100, "位移没有生效，测试没有意义"
    code_r = dd // int(step[0]) + 128
    assert np.all(dd % int(step[0]) == 0)

    got, st = bake.sample_disp_code(code, int(step[0]), 0, p0.vu[m], p0.vv[m], de)
    assert st.shape == got.shape
    assert np.array_equal(got, code_r), (
        f"烘焙侧重构的位移与渲染器取样不一致：{np.count_nonzero(got != code_r)} 个点；"
        f"例 {[(int(a), int(b)) for a, b in zip(got[got != code_r][:5],
                                             code_r[got != code_r][:5])]}")
    # 钉 0 的边（v0）上必须是 0（码值 128）
    on_v0 = (p0.vv[m] == 0) & (p0.vu[m] > 0) & (p0.vu[m] < 65535)
    if bool(on_v0.any()):
        assert np.all(got[on_v0] == 128), "钉 0 的边没有取 0"


def test_sample_disp_code_follows_edge_column_and_interior():
    """同一个 (u,v)：片内读贴图、公共边读边列、角点读顶点样本。"""
    L = 8
    m = bake.dense_row(np.full((L, L), 128, np.uint8), bake.N_MAX)
    cols = np.tile(np.arange(8, dtype=np.uint8) * 4 + 100, (4, 1))
    de = _payload(cols, np.full(4, 8, np.int32), np.full(4, 3, np.int32), 1, 4, 4,
                  vert=np.array([200, 200, 200, 200], np.uint8))
    q = np.array([0, 32768, 65535], np.int64)
    got, st = bake.sample_disp_code(m, 2, 0, np.array([32768, 0, 0, 65535]),
                                    np.array([32768, 0, 32768, 65535]), de)
    assert got[0] == 128 and st[0] == 2          # 片内：贴图常数
    assert got[1] == 200                         # 角点：顶点样本
    assert got[2] == 100 or 100 <= got[2] <= 128  # u=0 边：边列（t=1/2）
    assert got[3] == 200                         # 角点


# ---------------------------------------------------------------- 2. 两层薄片

def _layer_scene():
    """两层平行薄片 + 一片偏离表面 1 mm 的粗面片（cage 在内、网格在外）。

    - 上片（**正确**的那一层，渲染时看到的面）：z=0，法线 +z（朝外），贴图左半红；
    - 下片（折回去的那一层，在粗面片与正确层之间）：z=−0.6 mm，法线 −z（朝内），
      贴图右半蓝。法线朝内 ⇒ 渲染器的射线（沿 +z）打在它的背面，`same_face` 会跳过它；
      但「最近点」不看朝向，粗面片离它 0.4 mm、离正确层 1.0 mm，所以最近点落在它上面。
    - 粗面片：z=−1.0 mm、法线 +z（与正确层同向），x 40–50 mm、y 0–10 mm。

    这就是嘴缝折回面 / 头饰褶边 / 裙摆内层的那套几何：错层在法线方向上被跳过，
    在最近点度量里却更近。两层代表同一个连通分量的正反两面，所以「按分量限定」
    分不开它们（这里不传 comp_ids，等价于同一分量）。
    """
    va, ta = _sheet(0.0, 0.1, 0.0, 0.010, 0.0, up=True)       # 法线 +z（朝外）
    vb, tb = _sheet(0.0, 0.1, 0.0, 0.010, -0.6e-3, up=False)   # 法线 −z（朝内）
    tris = np.concatenate([va[ta], vb[tb]], axis=0).astype(np.float64)
    tuv = np.zeros((tris.shape[0], 3, 2))
    tuv[:len(ta)] = [[0.25, 0.5]] * 3
    tuv[len(ta):] = [[0.75, 0.5]] * 3
    tex = (np.array([[[255, 0, 0], [0, 0, 255]]], np.uint8),
           np.full((1, 2), 255, np.uint8))
    # 第一个下标沿 x、第二个沿 y ⇒ 渲染器法线 cross(∂/∂a, ∂/∂b) = +z
    C = np.zeros((4, 4, 3))
    for i in range(4):
        for j in range(4):
            C[i, j] = [40e-3 + 10e-3 * i / 3.0, 10e-3 * j / 3.0, -1.0e-3]
    return tris, tuv, tex, C


def test_displaced_color_does_not_cross_parallel_layers():
    tris, tuv, tex, C = _layer_scene()
    surf = bake.patch_grid(C, 9)[0].reshape(-1, 3)
    d, _rgb, _al, hit = bake.bake_patch(C, 9, surf, tris, tuv, tex,
                                       comp_ids=None, comps=None, cap_mm=5.0,
                                       tree=cKDTree(tris.mean(axis=1)),
                                       same_face_hits=True, validate_hits=True,
                                       nohit_fallback=True, cap_probe_mm=5.0)
    assert float(hit.mean()) > 0.7        # 9×9 试点的最外圈射线擦边打空，烘焙会外推
    d = bake._fill_invalid(d, hit)
    step = max(1, int(np.ceil(np.abs(d).max() * 65536.0 / 127.0)))
    code = np.clip(np.rint(d * 65536.0 / step).astype(np.int64) + 128, 0, 255).astype(np.uint8)
    # 公共边模式：边界纹素读边列 / 顶点样本（都是同一个 +1 mm 的位移）
    edge_code = np.full((4, 9), int(code.max()), np.uint8)
    de = _payload(edge_code, np.full(4, 9, np.int32), np.full(4, step, np.int32),
                  1, 4, 4, vert=np.full(4, int(code.max()), np.uint8),
                  vert_step=np.full(4, step, np.int32))
    S, nrm, P = bake.displaced_color_points(C, 9, code, step, 0, de)
    # 位移朝上片（+z，渲染器的法线约定）并把它送到 z≈0
    assert np.median(nrm.reshape(-1, 3)[:, 2]) > 0.99
    assert np.median(P.reshape(-1, 3)[:, 2]) > -0.10e-3
    assert np.median(S.reshape(-1, 3)[:, 2]) < -0.95e-3

    tree = cKDTree(tris.mean(axis=1))
    uv_s = bake.closest_uv(S.reshape(-1, 3), tris, tuv, tree, k=8)
    uv_p = bake.closest_uv(P.reshape(-1, 3), tris, tuv, tree, k=8)
    rgb_s, _ = bake._sample_tex(tex, uv_s)
    rgb_p, _ = bake._sample_tex(tex, uv_p)
    red = lambda c: (c[:, 0] > 200) & (c[:, 2] < 60)
    blue = lambda c: (c[:, 2] > 200) & (c[:, 0] < 60)
    assert blue(rgb_s).any(), "合成数据本身没有让未位移的最近点串层"
    assert np.all(red(rgb_p)), "位移后的取色仍然串到了折回的那一层"
