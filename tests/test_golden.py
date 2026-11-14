import ast
import time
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
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            exp = node.right
            neg = False
            if isinstance(exp, ast.UnaryOp) and isinstance(exp.op, ast.USub):
                neg = True
            elif isinstance(exp, ast.Constant) and isinstance(exp.value, (int, float)) and exp.value < 0:
                neg = True
            if neg:
                raise AssertionError(f"negative exponent power at line {node.lineno}")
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
                    fs_q = fs >> 4
                    if fs_q < 1:
                        fs_q = 1
                    x_q = golden.round_div(x_raw, fs_q)
                    y_q = golden.round_div(y_raw, fs_q)
                    d_q = golden.round_div(d_raw, fs_q)
                    if d_q <= (camq.near << 4):
                        continue
                    term_x = (int(camq.focal) * x_q * (1 << F) + (d_q // 2)) // d_q
                    px_sub = ((800 // 2) << F) + term_x
                    term_y = (int(camq.focal) * y_q * (1 << F) + (d_q // 2)) // d_q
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
    f3 = golden.render(ctrl_q, idx, basis, camq, rate=2.0, order=perm)
    assert f3.depth.tobytes() == f1.depth.tobytes()
    assert f3.patch_id.tobytes() == f1.patch_id.tobytes()
    assert f3.u.tobytes() == f1.u.tobytes()
    assert f3.v.tobytes() == f1.v.tobytes()


def test_reciprocal_error_bound():
    K = golden.RECIP_FRAC
    ds = list(range(1, 10001))
    ds += [1 << i for i in range(0, 40)]
    ds += [(1 << 40) + 1, (1 << 50), (1 << 60)]
    for d in ds:
        if d <= 0:
            continue
        r = golden.reciprocal(d, K)
        assert abs(r * d - (1 << K)) <= (d + 1) // 2, (d, r)


def test_render_golden_runs():
    cam = Camera(width=800, height=600, view=look_at((0.0, 2.2, 4.0), (0, 0, 0)))
    scene = torus()
    frame = quantize.render_scene(scene, cam, rate=2.0)
    assert frame.depth.shape == (600, 800)
    assert frame.color.dtype == np.uint8


def test_golden_perf_smoke():
    cam = Camera(width=800, height=600, view=look_at((0.0, 2.2, 4.0), (0, 0, 0)))
    # teapot
    scene = teapot()
    t0 = time.time()
    frame = quantize.render_scene(scene, cam, rate=2.0)
    dt = time.time() - t0
    assert dt < 5.0, dt
    # torus
    scene = torus()
    t0 = time.time()
    frame = quantize.render_scene(scene, cam, rate=2.0)
    dt = time.time() - t0
    assert dt < 15.0, dt
