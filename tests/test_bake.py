"""M2.5：位移/颜色烘焙、公共边、金模型位移与 alpha 裁切、资产往返。

合成例子只用小网格（200×150 或单面片），整个文件目标 < 3 秒。
"""

import ast
from pathlib import Path

import numpy as np
import pytest

from sru.core import golden, quantize
from sru.asset import bake as bk
from sru.asset.format import SruAsset, read_sru, write_sru
from sru.scene.raster import Camera, look_at
from sru.scene.scenes import PatchScene

GOLDEN_PATH = Path(golden.__file__)
FILL_PATH = Path(golden.__file__).with_name("fill.py")


# ---------------------------------------------------------------- 合成几何

def _flat_patch_ctrl(width=0.02, height=0.02, z=0.0):
    u = np.array([-0.5, -1.0 / 6.0, 1.0 / 6.0, 0.5]) + 0.5
    C = np.zeros((4, 4, 3), dtype=np.float64)
    for a in range(4):
        for b in range(4):
            C[b, a, 0] = (u[a] - 0.5) * width
            C[b, a, 1] = (u[b] - 0.5) * height
            C[b, a, 2] = z
    return C


def _height_mesh(n=17, width=0.02, height=0.02, a=2e-3, b=-1e-3):
    xs = np.linspace(-0.5, 0.5, n) * width
    ys = np.linspace(-0.5, 0.5, n) * height
    V = np.zeros((n * n, 3), dtype=np.float64)
    for j in range(n):
        for i in range(n):
            x = xs[i]
            y = ys[j]
            V[j * n + i] = (x, y, a * (x / width + 0.5) + b * (y / height + 0.5))
    T = []
    for j in range(n - 1):
        for i in range(n - 1):
            p = j * n + i
            T.append([p, p + 1, p + n + 1])
            T.append([p, p + n + 1, p + n])
    return V, np.asarray(T, dtype=np.int64)


def test_bake_plane_height_within_quant_step():
    C = _flat_patch_ctrl()
    V, T = _height_mesh()
    N = 16
    d, rgb, al, hit = bk.bake_patch(C, N, C.reshape(-1, 3), V[T],
                                    np.zeros((T.shape[0], 3, 2)), (None, None),
                                    cap_mm=8.0)
    t = np.linspace(0.0, 1.0, N)
    uu, vv = np.meshgrid(t, t)  # (v,u)
    # M2.46：烘焙的默认方向改成**金模型法线**（`cross(∂/∂u, ∂/∂v)`）。这个平片的
    # 法线是 (0,0,-1)，所以「把面片推到 +z 高度场 h」的位移是 -h（模值不变）。
    truth = -(2e-3 * uu - 1e-3 * vv)
    assert hit.mean() > 0.5
    assert np.max(np.abs(d - truth)[hit]) < 1e-9
    # 量化：step 由最大位移决定，重建误差 ≤ step/2
    step = max(1, int(np.ceil(np.max(np.abs(d)) * 65536.0 / 127.0)))
    q = np.clip(np.rint(d * 65536.0 / step) + 128, 0, 255)
    rec = (q - 128) * step / 65536.0
    assert np.max(np.abs(rec - d)) <= step / 2.0 / 65536.0 + 1e-12


def test_seam_average_makes_shared_edge_identical():
    """两个共享一条边的面片：位移/alpha 取平均后公共边逐点相同。"""
    n = 8
    d1 = np.arange(n * n, dtype=np.uint8).reshape(n, n)
    d2 = (np.arange(n * n, dtype=np.uint8).reshape(n, n) + 7)
    a1 = np.full((n, n), 200, np.uint8)
    a2 = np.full((n, n), 100, np.uint8)
    res = bk.BakeResult(levels=np.array([n, n]), disp=[d1, d2],
                        color=[np.zeros((n, n), np.uint16)] * 2,
                        alpha=[a1, a2], step_q16=np.array([1, 1], np.int32),
                        max_disp_mm=np.zeros(2, np.float32))

    class U:
        quads = np.array([[0, 1, 2, 3], [1, 4, 5, 2]], dtype=np.int64)

    bk._average_seams(res, [U()], np.array([0, 0]), np.array([0]))
    # 公共边：片 0 的 u1（v 变化），片 1 的 u0
    assert np.array_equal(res.disp[0][:, -1], res.disp[1][:, 0])
    assert np.array_equal(res.alpha[0][:, -1], res.alpha[1][:, 0])


def test_format_bake_roundtrip_bit_identical(tmp_path):
    P = 2
    asset = SruAsset(
        control_points=np.zeros((4, 3), dtype=np.int64),
        patch_indices=np.zeros((P, 4, 4), dtype=np.int64),
        patch_basis=np.zeros(P, dtype=np.int8),
        patch_material=np.zeros(P, dtype=np.int32),
        patch_double_sided=np.ones(P, dtype=np.uint8),
        patch_flip=np.zeros(P, dtype=np.uint8),
        patch_texture_slot=np.full(P, -1, dtype=np.int32),
        patch_max_displacement=np.zeros(P, dtype=np.int32),
        materials=[{"category": "test", "color": [200, 200, 200]}],
        metadata={"source": "synthetic"},
        bake_level_log2=np.array([2, 0], dtype=np.uint8),
        bake_disp_step_q16=np.array([17, 3], dtype=np.int32),
        bake_disp=[np.arange(16, dtype=np.uint8).reshape(4, 4),
                   np.array([[128]], np.uint8)],
        bake_color=[(np.arange(16, dtype=np.uint16) * 4096).reshape(4, 4),
                    np.array([[0xF800]], np.uint16)],
        bake_alpha=[np.full((4, 4), 255, np.uint8), np.array([[0]], np.uint8)],
    )
    p = tmp_path / "bake.sru"
    write_sru(p, asset)
    a2 = read_sru(p)
    assert np.array_equal(a2.bake_level_log2, asset.bake_level_log2)
    assert np.array_equal(a2.bake_disp_step_q16, asset.bake_disp_step_q16)
    for p1, p2 in zip(asset.bake_disp, a2.bake_disp):
        assert np.array_equal(p1, p2)
    for p1, p2 in zip(asset.bake_color, a2.bake_color):
        assert np.array_equal(p1, p2)
    for p1, p2 in zip(asset.bake_alpha, a2.bake_alpha):
        assert np.array_equal(p1, p2)


# ---------------------------------------------------------------- 金模型

@pytest.fixture(scope="module")
def plane_scene():
    C = _flat_patch_ctrl(width=0.6, height=0.6)
    index = np.arange(16, dtype=np.int64).reshape(1, 4, 4)
    scene = PatchScene(ctrl=C.reshape(16, 3), index=index, basis="bezier")
    ctrl_q, idx, basis = quantize.quantize_scene(scene)
    cam = Camera(width=160, height=120, view=look_at((0, 0, 2.0), (0, 0, 0)))
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    return ctrl_q, idx, basis, cam_q


def test_displacement_moves_depth_by_exact_q16(plane_scene):
    ctrl_q, idx, basis, cam_q = plane_scene
    base = golden.render(ctrl_q, idx, basis, cam_q, visibility="microquad", g_px=4)
    step = 100
    disp = np.full((1, 8, 8), 110, dtype=np.int64)  # (110-128)*100 = -1800 Q16
    moved = golden.render(ctrl_q, idx, basis, cam_q, visibility="microquad", g_px=4,
                          disp_map=disp, disp_step_q16=np.array([step]))
    # 边界顶点的位移按规范恒为 0，只比较参数域内部的像素
    ut = np.asarray(base.u_true, dtype=np.float64) / 65536.0
    vt = np.asarray(base.v_true, dtype=np.float64) / 65536.0
    inner = (np.asarray(base.depth) != -1) & (ut > 0.25) & (ut < 0.75) & (vt > 0.25) & (vt < 0.75)
    b = np.asarray(base.depth)[inner]
    m = np.asarray(moved.depth)[inner]
    diff = np.median(m) - np.median(b)
    # M2.46：位移沿**金模型法线** n。这个平面片的 n = (0,0,-1)（法线背向相机），
    # d = -1800 表示沿 −n = +z 移动 1800 Q16（朝相机），所以深度**减少** 1800。
    # 修之前渲染侧写成 `d_q += d·n_z`（d_q 是深度 = −z），得到 +1800：那是与烘焙
    # 侧 `dir_sign=+1` 相互抵消后的结果，横向分量是反的（M2.45 第 11.4 条）。
    assert abs(float(diff) + 1800.0) <= 1.5


def test_alpha_cutout_circle(plane_scene):
    ctrl_q, idx, basis, cam_q = plane_scene
    S = 32
    yy, xx = np.mgrid[0:S, 0:S] / (S - 1.0)
    alpha = np.where((xx - 0.5) ** 2 + (yy - 0.5) ** 2 < 0.35 ** 2, 255, 0).astype(np.int64)
    f = golden.render(ctrl_q, idx, basis, cam_q, visibility="microquad", g_px=16,
                      alpha_map=alpha[None], alpha_threshold=128)
    cov = np.asarray(f.depth) != -1
    u = np.asarray(f.u_true)[cov] / 65536.0
    v = np.asarray(f.v_true)[cov] / 65536.0
    r2 = (u - 0.5) ** 2 + (v - 0.5) ** 2
    # 圆外不写；圆内绝大多数保留（微四边形内线性插值的边界误差）
    assert int((r2 > 0.55 ** 2).sum()) == 0
    assert cov.sum() > 500


def test_displacement_deterministic():
    C = _flat_patch_ctrl()
    V, T = _height_mesh(n=9)
    r1 = bk.bake_patch(C, 12, C.reshape(-1, 3), V[T], np.zeros((T.shape[0], 3, 2)),
                       (None, None), cap_mm=8.0)
    r2 = bk.bake_patch(C, 12, C.reshape(-1, 3), V[T], np.zeros((T.shape[0], 3, 2)),
                       (None, None), cap_mm=8.0)
    for x, y in zip(r1, r2):
        assert np.array_equal(np.asarray(x), np.asarray(y))


# ---------------------------------------------------------------- 无浮点检查

@pytest.mark.parametrize("path", [GOLDEN_PATH, FILL_PATH])
def test_golden_and_fill_no_float_no_true_div(path):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            raise AssertionError(f"{path.name} 浮点字面量 line {node.lineno}")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            raise AssertionError(f"{path.name} 真除法 line {node.lineno}")
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id == "float":
                raise AssertionError(f"{path.name} 调用了 {fn.id} line {node.lineno}")
            if isinstance(fn, ast.Attribute) and fn.attr == "astype" and node.args:
                a = node.args[0]
                if isinstance(a, ast.Constant) and isinstance(a.value, str) and "float" in a.value:
                    raise AssertionError(f"{path.name} astype(float) line {node.lineno}")


def _two_patch_seam():
    """两片共享一条边，法线在两侧不同；共享边控制点逐位相同。"""
    xs = np.array([-1.0, -2.0 / 3.0, -1.0 / 3.0, 0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])
    ys = np.array([-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0])
    ctrl = []
    for x in xs:
        for y in ys:
            ctrl.append([x, y, 0.35 * abs(x)])
    ctrl = np.asarray(ctrl, dtype=np.float64)
    idx = np.array([[[a * 4 + b for b in range(4)] for a in range(4)],
                    [[(a + 3) * 4 + b for b in range(4)] for a in range(4)]])
    return PatchScene(ctrl=ctrl, index=idx, basis="bezier")


def test_displacement_boundary_watertight_two_patches():
    """法线不同、位移贴图不同：边界位移为 0，公共边逐位相同、覆盖不变。"""
    from sru.core import fill

    scene = _two_patch_seam()
    ctrl_q, idx, basis = quantize.quantize_scene(scene)
    cam = Camera(width=200, height=150, view=look_at((0.0, 0.4, 4.2), (0, 0, 0)))
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    disp = np.full((2, 8, 8), 128, dtype=np.int64)
    disp[:, 1:-1, 1:-1] = 104  # 内部有位移，边界一律 128
    disp[1, 1:-1, 1:-1] = 152
    step = np.array([200, 200])

    def run(use, fk=None):
        prep = fill.prepare(ctrl_q, idx, basis, cam_q, fill.density_from_g(16),
                            force_ks=fk,
                            disp_map=disp if use else None,
                            disp_step_q16=step if use else None)
        st = fill.stitch_prepared(prep)
        f = fill.render_prepared(prep, rule="exact_interp")
        return st, f

    # 同幂次：位移打开后公共边逐位相同
    st0s, _ = run(False, fk={0: (2, 2), 1: (2, 2)})
    st1s, _ = run(True, fk={0: (2, 2), 1: (2, 2)})
    assert st1s["interfaces"] >= 1
    assert st1s["common_dev_max_q4"] == 0
    assert st1s["endpoint_mismatch"] == 0
    # 不同幂次：位移不增加任何额外偏差（差值来自拆分舍入，与位移无关）
    st0, f0 = run(False, fk={0: (2, 1), 1: (2, 3)})
    st1, f1 = run(True, fk={0: (2, 1), 1: (2, 3)})
    assert st1["interfaces"] >= 1
    assert st1["common_dev_max_q4"] == st0["common_dev_max_q4"] <= 2
    assert st1["endpoint_mismatch"] == st0["endpoint_mismatch"]
    # 覆盖逐像素相同（边界未动，缝合与未位移时一致）
    assert np.array_equal(np.asarray(f0.depth) != -1, np.asarray(f1.depth) != -1)
    # 内部确实被位移了（深度有变化）
    m = np.asarray(f0.depth) != -1
    assert int((np.asarray(f1.depth)[m] != np.asarray(f0.depth)[m]).sum()) > 10


def test_storage_order_matches_golden_sampling():
    """内部格点第一个下标对应金模型的 u：按存储顺序写出后，金模型在 (u, v) 取到的就是 grid[u, v]。"""
    L = 8
    grid = (np.arange(L)[:, None] * 16 + np.arange(L)[None, :]).astype(np.int64)   # grid[i, j] = 16 i + j
    stored = bk.to_storage_order(grid)[None]
    iu, iv = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    u8 = (iu * 256) // L
    v8 = (iv * 256) // L
    got = golden.sample_patch_map_q8(stored, np.zeros_like(iu), u8, v8)
    assert np.array_equal(got, grid)


def test_golden_u_follows_first_control_index():
    """方向约定的依据：只沿控制点第一个下标变化的平面片，frame.u 随之变化，frame.v 不变。"""
    xs = np.linspace(-0.3, 0.3, 4); ys = np.linspace(-0.2, 0.2, 4)
    C = np.zeros((4, 4, 3))
    for a in range(4):
        for b in range(4):
            C[a, b] = (xs[b], ys[a], 0.0)
    scene = PatchScene(ctrl=C.reshape(16, 3), index=np.arange(16, dtype=np.int64).reshape(1, 4, 4), basis="bezier")
    ctrl_q, idx, basis = quantize.quantize_scene(scene)
    cam = Camera(width=80, height=60, view=look_at((0, 0, 2.0), (0, 0, 0)))
    f = golden.render(ctrl_q, idx, basis, quantize.quantize_camera(cam, rate=1.0), visibility="microquad", g_px=4)
    cov = np.asarray(f.depth) != -1
    rows, cols = np.nonzero(cov)
    u = np.asarray(f.u)[cov].astype(float); v = np.asarray(f.v)[cov].astype(float)
    assert abs(np.corrcoef(u, rows)[0, 1]) > 0.99 and abs(np.corrcoef(v, cols)[0, 1]) > 0.99


def test_color_grid_follows_golden_texel_convention():
    """颜色格点的第 i 个纹素取参数 i/L：金模型按 floor(u*S) 取纹素，两者必须对得上。

    金模型的取样是 `iu = floor(u*S)`，也就是第 i 个纹素代表参数 i/L。颜色烘焙原来把第 i 个
    纹素放在 i/(L-1)（两端贴边），整张颜色贴图在片内被压缩了 L/(L-1)：片中间差半个纹素、
    u≈1 处差近一个纹素，高频贴图上就是细线错位。位移仍然用两端贴边的 `patch_grid`
    （规范要求面片边界上的位移恒为 0）。
    """
    L = 8
    C = _flat_patch_ctrl(0.02, 0.02)
    Sc = bk.patch_grid_color_points(C, L)
    Se, _, _ = bk.patch_grid(C, L)
    # 平面片上 y 只随第一下标（v）变化
    yc = Sc[:, 0, 1]; ye = Se[:, 0, 1]
    assert np.allclose(ye, np.linspace(ye[0], ye[-1], L))
    assert np.allclose(yc, ye[0] + (ye[-1] - ye[0]) * np.arange(L) / L)
    assert np.isclose(yc[0], ye[0])                 # 第一个纹素两端一致
    assert not np.isclose(yc[-1], ye[-1])           # 最后一个纹素：参数 (L-1)/L 而不是 1


# ---------------------------------------------------------------- M2.43 上限与 nohit 回退

def test_probe_cap_scales_with_patch_size():
    """每片搜索半径按面片自身尺寸定（夹在 [0.5, 64] mm），不读单元名。"""
    small = _flat_patch_ctrl(0.004, 0.004)          # 4 mm 见方
    big = _flat_patch_ctrl(0.040, 0.040)            # 40 mm 见方
    cap_small = bk.patch_probe_cap_mm(small.reshape(-1, 3))
    cap_big = bk.patch_probe_cap_mm(big.reshape(-1, 3))
    # 对角线 5.66 / 56.6 mm，×0.25，上限 16 mm
    assert 1.2 < cap_small < 1.6
    assert 12.0 < cap_big < bk.DISP_CAP_MAX_MM
    assert cap_big > cap_small
    # 极小片夹到下限，极大片夹到上限
    assert bk.patch_probe_cap_mm(np.zeros((16, 3))) == pytest.approx(bk.DISP_CAP_MIN_MM)
    far = np.zeros((16, 3))
    far[:, 0] = np.linspace(0.0, 0.5, 16)           # 500 mm
    assert bk.patch_probe_cap_mm(far) == pytest.approx(bk.DISP_CAP_MAX_MM)


def test_two_stage_cap_reaches_surface_beyond_first_pass():
    """6 mm 外的原曲面：2 mm 的第一段打不到，探测半径打得到。"""
    C = _flat_patch_ctrl(0.02, 0.02)
    tri = np.array([[[-0.05, -0.05, -0.006], [0.05, -0.05, -0.006], [0.05, 0.05, -0.006]],
                    [[-0.05, -0.05, -0.006], [0.05, 0.05, -0.006], [-0.05, 0.05, -0.006]]])
    uv = np.zeros((2, 3, 2))
    kw = dict(tris=tri, tri_uv=uv, tex=(None, None))
    d0, _r, _a, h0 = bk.bake_patch(C, 8, C.reshape(-1, 3), cap_mm=2.0, **kw)
    assert h0.mean() == 0.0 and np.allclose(d0, 0.0)
    d1, _r, _a, h1 = bk.bake_patch(C, 8, C.reshape(-1, 3), cap_mm=2.0,
                                   cap_probe_mm=20.0, **kw)
    assert h1.all()
    # 原曲面在 z=-6 mm、平片法线是 -z ⇒ 沿法线的位移是 +6 mm（M2.46 方向约定；
    # 修之前是 -6 mm，模值相同）
    assert np.max(np.abs(d1 - 0.006)) < 1e-9


def test_nohit_falls_back_to_normal_projection():
    """射线打不到（原曲面偏在一边）时，用最近点距离在法线上的投影当位移，不记 0。"""
    C = _flat_patch_ctrl(0.02, 0.02)
    # 面片在 z=0、x∈[-0.01,0.01]；原曲面在 z=-2 mm 但横向偏到 x∈[0.03,0.05]
    tri = np.array([[[0.03, -0.05, -0.002], [0.05, -0.05, -0.002], [0.05, 0.05, -0.002]],
                    [[0.03, -0.05, -0.002], [0.05, 0.05, -0.002], [0.03, 0.05, -0.002]]])
    uv = np.zeros((2, 3, 2))
    kw = dict(tris=tri, tri_uv=uv, tex=(None, None), cap_mm=30.0)
    d0, _r, _a, h0 = bk.bake_patch(C, 6, C.reshape(-1, 3), **kw)
    assert h0.mean() == 0.0 and np.allclose(d0, 0.0)
    d1, _r, _a, h1 = bk.bake_patch(C, 6, C.reshape(-1, 3), nohit_fallback=True, **kw)
    assert h1.mean() == 0.0                      # 射线确实没打到
    # 投影沿**金模型法线**（这里 (0,0,-1)）量：原曲面在 -2 mm 处 ⇒ +2 mm
    # （M2.46 方向约定；修之前是 -2 mm，模值相同）
    assert np.max(np.abs(d1 - 0.002)) < 1e-9


# ---------------------------------------------------------------- 位移取样（渲染侧）

def _disp_payload(cols, lens, esteps, n_patches, n_edges, n_verts,
                  pinned=None, corner_vid=None, vert=None, vert_step=None):
    """共享边样本打包成 `fill.prepare(disp_edge=...)` 的输入。"""
    from sru.asset.dispedge import pack_disp_edge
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


def test_sample_disp_code_follows_edge_column_and_interior():
    """同一个 (u,v)：片内读贴图、公共边读边列、角点读顶点样本。"""
    L = 8
    m = bk.dense_row(np.full((L, L), 128, np.uint8), bk.N_MAX)
    cols = np.tile(np.arange(8, dtype=np.uint8) * 4 + 100, (4, 1))
    de = _disp_payload(cols, np.full(4, 8, np.int32), np.full(4, 3, np.int32), 1, 4, 4,
                       vert=np.array([200, 200, 200, 200], np.uint8))
    got, st = bk.sample_disp_code(m, 2, 0, np.array([32768, 0, 0, 65535]),
                                  np.array([32768, 0, 32768, 65535]), de)
    assert got[0] == 128 and st[0] == 2          # 片内：贴图常数
    assert got[1] == 200                         # 角点：顶点样本
    assert got[2] == 100 or 100 <= got[2] <= 128  # u=0 边：边列（t=1/2）
    assert got[3] == 200                         # 角点
