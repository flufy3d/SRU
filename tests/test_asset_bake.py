"""M2.5：位移/颜色烘焙、公共边、金模型位移与 alpha 裁切、资产往返。

合成例子只用小网格（200×150 或单面片），整个文件目标 < 3 秒。
"""

import ast
from pathlib import Path

import numpy as np
import pytest

from sru import golden, quantize
from sru.asset import bake as bk
from sru.asset.format import SruAsset, read_sru, write_sru
from sru.raster import Camera, look_at
from sru.scenes import PatchScene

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
    truth = 2e-3 * uu - 1e-3 * vv
    assert hit.mean() > 0.8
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
    base = golden.render(ctrl_q, idx, basis, cam_q, visibility="microquad", g_px=16)
    step = 100
    disp = np.full((1, 8, 8), 110, dtype=np.int64)  # (110-128)*100 = -1800 Q16
    moved = golden.render(ctrl_q, idx, basis, cam_q, visibility="microquad", g_px=16,
                          disp_map=disp, disp_step_q16=np.array([step]))
    b = np.asarray(base.depth)[np.asarray(base.depth) != -1]
    m = np.asarray(moved.depth)[np.asarray(moved.depth) != -1]
    diff = np.median(m) - np.median(b)
    # 沿 +z（朝相机）位移 -1800 Q16 -> 深度增加 1800（Q16 距离）
    assert abs(float(diff) - 1800.0) <= 1.5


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
