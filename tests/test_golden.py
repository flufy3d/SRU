import ast
from pathlib import Path

import numpy as np
import pytest

from sru import golden, patch, quantize
from sru.raster import Camera, look_at
from sru.scenes import teapot, torus

GOLDEN_PATH = Path(__file__).resolve().parents[1] / "sru" / "golden.py"


def test_golden_has_no_float_ops():
    src = GOLDEN_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            raise AssertionError(f"float literal at line {node.lineno}")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            raise AssertionError(f"true division at line {node.lineno}")
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id == "float":
                raise AssertionError(f"float() call at line {node.lineno}")
            if isinstance(func, ast.Attribute):
                if func.attr == "float" or func.attr.startswith("float"):
                    raise AssertionError(f"float attribute at line {node.lineno}")
                if func.attr == "astype" and node.args:
                    arg = node.args[0]
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and "float" in arg.value:
                        raise AssertionError(f"astype(float) at line {node.lineno}")
                    if isinstance(arg, ast.Name) and "float" in arg.id:
                        raise AssertionError(f"astype(float) at line {node.lineno}")
    # 不导入 math 的浮点函数
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "math":
                    raise AssertionError("import math is not allowed in golden.py")
        if isinstance(node, ast.ImportFrom) and node.module == "math":
            raise AssertionError("from math import ... is not allowed in golden.py")


def _max_subpixel_error(scene, cam):
    F = golden.SUBPIXEL_BITS
    ctrl_q, idx, basis = quantize.quantize_scene(scene)
    camq = quantize.quantize_camera(cam, rate=2.0)
    ctrl_view_q = golden.view_transform(ctrl_q, camq.view)
    ku_arr, kv_arr, visible = golden.choose_k(ctrl_view_q, idx, camq, golden.MAX_K)
    groups = {}
    for n in range(idx.shape[0]):
        if not visible[n]:
            continue
        groups.setdefault((int(ku_arr[n]), int(kv_arr[n])), []).append(n)

    maxerr = 0.0
    for (ku, kv), idxs in groups.items():
        q_ctrl = ctrl_view_q[idx[idxs]]
        pts_i = patch.dice(q_ctrl, ku, kv, basis=basis)
        fs = patch.fd_scale(ku, kv)
        focal = float(camq.focal)
        m_count, nv1, nu1, _ = pts_i.shape
        for mi in range(m_count):
            for j in range(nv1):
                for i in range(nu1):
                    x_raw = int(pts_i[mi, j, i, 0])
                    y_raw = int(pts_i[mi, j, i, 1])
                    z_raw = int(pts_i[mi, j, i, 2])
                    d_raw = -z_raw
                    if d_raw <= 0:
                        continue
                    d_q = golden.round_div(d_raw << 12, fs)
                    if d_q <= camq.near:
                        continue
                    x_q = golden.round_div(x_raw << 12, fs)
                    y_q = golden.round_div(y_raw << 12, fs)
                    r = golden.reciprocal(d_q, golden.RECIP_FRAC)
                    term_x = golden.round_div(int(camq.focal) * x_q * r, 1 << (golden.RECIP_FRAC - F))
                    px_sub = ((800 // 2) << F) + term_x
                    term_y = golden.round_div(int(camq.focal) * y_q * r, 1 << (golden.RECIP_FRAC - F))
                    py_sub = ((600 // 2) << F) - term_y
                    px = px_sub >> F
                    py = py_sub >> F
                    if px < 0 or px >= 800 or py < 0 or py >= 600:
                        continue
                    pxr = (800 // 2) * (1 << F) + focal * (x_raw / d_raw) * (1 << F)
                    pyr = (600 // 2) * (1 << F) - focal * (y_raw / d_raw) * (1 << F)
                    maxerr = max(maxerr, abs(px_sub - pxr), abs(py_sub - pyr))
    return maxerr


def test_golden_subpixel_error():
    cam = Camera(width=800, height=600, view=look_at((0.0, 2.2, 4.0), (0, 0, 0)))
    for scene in (torus(), teapot()):
        maxerr = _max_subpixel_error(scene, cam)
        # 1/16 像素 = 1 个亚像素单位
        assert maxerr < 1.0, (scene, maxerr)


def test_golden_deterministic_and_order_independent():
    cam = Camera(width=800, height=600, view=look_at((0.0, 2.2, 4.0), (0, 0, 0)))
    scene = teapot()
    ctrl_q, idx, basis = quantize.quantize_scene(scene)
    camq = quantize.quantize_camera(cam, rate=2.0)

    f1 = golden.render(ctrl_q, idx, basis, camq, rate=2.0)
    f2 = golden.render(ctrl_q, idx, basis, camq, rate=2.0)
    assert f1.depth.tobytes() == f2.depth.tobytes()
    assert f1.patch_id.tobytes() == f2.patch_id.tobytes()
    assert f1.u.tobytes() == f2.u.tobytes()
    assert f1.v.tobytes() == f2.v.tobytes()

    rng = np.random.default_rng(123)
    perm = rng.permutation(idx.shape[0])
    idx_perm = idx[perm]
    f3 = golden.render(ctrl_q, idx_perm, basis, camq, rate=2.0)
    assert f3.depth.tobytes() == f1.depth.tobytes()
    # 标识缓冲按逆置换还原后应一致
    mapped = np.where(f3.patch_id != -1, perm[f3.patch_id], -1)
    assert np.array_equal(mapped, f1.patch_id)


def test_reciprocal_error_bound():
    K = golden.RECIP_FRAC
    # 密集抽样 + 边界
    ds = list(range(1, 10001))
    ds += [1 << i for i in range(0, 40)]
    ds += [ (1 << 40) + 1, (1 << 50), (1 << 60) ]
    for d in ds:
        if d <= 0:
            continue
        r = golden.reciprocal(d, K)
        # 0.5 ulp 上界
        assert abs(r * d - (1 << K)) <= (d + 1) // 2, (d, r)


def test_render_golden_runs():
    # 端到端冒烟
    import subprocess, sys
    # 直接调用 golden.render
    cam = Camera(width=800, height=600, view=look_at((0.0, 2.2, 4.0), (0, 0, 0)))
    scene = torus()
    ctrl_q, idx, basis = quantize.quantize_scene(scene)
    camq = quantize.quantize_camera(cam, rate=2.0)
    frame = golden.render(ctrl_q, idx, basis, camq, rate=2.0)
    assert frame.depth.shape == (600, 800)
    assert frame.color.dtype == np.uint8