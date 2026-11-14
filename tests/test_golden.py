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
        m_count, nv1, nu1, _ = pts_i.shape
        for mi in range(m_count):
            # flatten per patch group
            pass
        # process arrays
        pts_flat = pts_i.reshape(-1, 3)
        x_raw = pts_flat[:, 0].astype(np.int64)
        y_raw = pts_flat[:, 1].astype(np.int64)
        z_raw = pts_flat[:, 2].astype(np.int64)
        fs_q = fs >> 4
        if fs_q < 1:
            fs_q = 1
        x_q = golden.round_div(x_raw, fs_q)
        y_q = golden.round_div(y_raw, fs_q)
        d_raw = -z_raw
        d_q = golden.round_div(d_raw, fs_q)

        px_sub, py_sub, valid = golden.project(x_q, y_q, d_q, camq)
        # exact reference (integer rational) in subpixel units
        w = camq.width
        h = camq.height
        focal = int(camq.focal)
        center_x = (w // 2) << F
        center_y = (h // 2) << F
        # error = |px_sub - (center_x + focal*x_q*2^F/d_q)|
        err_x = np.abs(px_sub.astype(np.int64) * d_q - (center_x * d_q + focal * x_q * (1 << F))) / np.maximum(d_q, 1).astype(np.float64)
        err_y = np.abs(py_sub.astype(np.int64) * d_q - (center_y * d_q - focal * y_q * (1 << F))) / np.maximum(d_q, 1).astype(np.float64)
        if valid.any():
            maxerr = max(maxerr, float(err_x[valid].max()) if valid.any() else 0.0, float(err_y[valid].max()) if valid.any() else 0.0)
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

    f1 = golden.render(ctrl_q, idx, basis, camq)
    f2 = golden.render(ctrl_q, idx, basis, camq)
    assert f1.depth.tobytes() == f2.depth.tobytes()
    assert f1.patch_id.tobytes() == f2.patch_id.tobytes()
    assert f1.u.tobytes() == f2.u.tobytes()
    assert f1.v.tobytes() == f2.v.tobytes()

    rng = np.random.default_rng(123)
    perm = rng.permutation(idx.shape[0])
    f3 = golden.render(ctrl_q, idx, basis, camq, order=perm)
    assert f3.depth.tobytes() == f1.depth.tobytes()
    assert f3.patch_id.tobytes() == f1.patch_id.tobytes()
    assert f3.u.tobytes() == f1.u.tobytes()
    assert f3.v.tobytes() == f1.v.tobytes()


def test_reciprocal_error_bound():
    # 密集抽样：尾数全范围 (E=0)
    ms = np.arange(1 << 23, 1 << 24, dtype=np.int64)
    r, s = golden.reciprocal(ms)
    pow2s = 1 << 47
    rel = np.abs(r.astype(object) * ms.astype(object) - pow2s) / float(pow2s)
    assert float(rel.max()) <= 1.0 / (1 << 22)

    # 全部 256 个区间的两端 (E=0..4)
    for E in range(5):
        scale = 1 << E
        for i in range(1 << golden.RECIP_LUT_INDEX_BITS):
            lo = ((1 << (golden.RECIP_MANTISSA_BITS - 1)) + (i << (golden.RECIP_MANTISSA_BITS - golden.RECIP_LUT_INDEX_BITS - 1))) * scale
            hi = lo + ((1 << (golden.RECIP_MANTISSA_BITS - golden.RECIP_LUT_INDEX_BITS - 1)) - 1) * scale
            for d in (lo, hi):
                if d <= 0 or d >= (1 << golden.RECIP_INPUT_MAX_BITS):
                    continue
                rr, ss = golden.reciprocal(int(d))
                rel_e = abs(rr * d - (1 << ss)) / float(1 << ss)
                assert rel_e <= 1.0 / (1 << 22), (E, i, d, rel_e)

    # 随机跨范围
    rng = np.random.default_rng(42)
    ds = rng.integers(1, 1 << golden.RECIP_INPUT_MAX_BITS, size=200000, dtype=np.int64)
    r, s = golden.reciprocal(ds)
    for j in range(ds.size):
        d = int(ds[j])
        rr = int(r[j]); ss = int(s[j])
        rel_e = abs(rr * d - (1 << ss)) / float(1 << ss)
        assert rel_e <= 1.0 / (1 << 22), (d, rel_e)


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
