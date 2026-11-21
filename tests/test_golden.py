import ast
import time
from pathlib import Path

import numpy as np
import pytest

from sru.core import golden, patch, quantize
from sru.scene.raster import Camera, look_at
from sru.scene.scenes import teapot, torus

GOLDEN_PATH = Path(__file__).resolve().parents[1] / "sru" / "core" / "golden.py"


REPO_ROOT = Path(__file__).resolve().parents[1]
CHECKED_FILES = [
    REPO_ROOT / "sru" / "core" / "golden.py",
    REPO_ROOT / "sru" / "core" / "normal.py",
    REPO_ROOT / "sru" / "core" / "zbuffer.py",
    # M1.8 可见性一级：微四边形填充与接缝缝合（与硬件对应，同样不允许浮点）
    REPO_ROOT / "sru" / "core" / "fill.py",
    REPO_ROOT / "sru" / "core" / "stitch.py",
]
PATCH_PATH = REPO_ROOT / "sru" / "core" / "patch.py"
PATCH_FLOAT_WHITELIST = {"eval_float", "max_ctrl_step", "bspline_to_bezier"}


def _assert_no_float(node):
    for n in ast.walk(node):
        if isinstance(n, ast.Constant) and isinstance(n.value, float):
            raise AssertionError(f"float literal at line {getattr(n, 'lineno', '?')}")
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div):
            raise AssertionError(f"true division at line {getattr(n, 'lineno', '?')}")
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Pow):
            exp = n.right
            neg = False
            if isinstance(exp, ast.UnaryOp) and isinstance(exp.op, ast.USub):
                neg = True
            elif isinstance(exp, ast.Constant) and isinstance(exp.value, (int, float)) and exp.value < 0:
                neg = True
            if neg:
                raise AssertionError(f"negative exponent power at line {getattr(n, 'lineno', '?')}")
        if isinstance(n, ast.Call):
            func = n.func
            if isinstance(func, ast.Name) and func.id == "float":
                raise AssertionError(f"float() call at line {getattr(n, 'lineno', '?')}")
            if isinstance(func, ast.Attribute):
                if func.attr == "float" or func.attr.startswith("float"):
                    raise AssertionError(f"float attribute at line {getattr(n, 'lineno', '?')}")
                if func.attr == "astype" and n.args:
                    arg = n.args[0]
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and "float" in arg.value:
                        raise AssertionError(f"astype(float) at line {getattr(n, 'lineno', '?')}")
                    if isinstance(arg, ast.Name) and "float" in arg.id:
                        raise AssertionError(f"astype(float) at line {getattr(n, 'lineno', '?')}")


def test_golden_has_no_float_ops():
    src = GOLDEN_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    _assert_no_float(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "math":
                    raise AssertionError("import math is not allowed in golden.py")
        if isinstance(node, ast.ImportFrom) and node.module == "math":
            raise AssertionError("from math import ... is not allowed in golden.py")


def test_checked_modules_have_no_float_ops():
    for path in CHECKED_FILES:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        _assert_no_float(tree)


def test_patch_dicing_functions_no_float():
    src = PATCH_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in PATCH_FLOAT_WHITELIST:
                continue
            _assert_no_float(node)


def test_golden_imports_restricted():
    src = GOLDEN_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root in ("numpy",), f"disallowed import {alias.name}"
        if isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                mod = node.module or ""
                root = mod.split(".")[0] if mod else ""
                assert root in ("", "patch", "normal", "zbuffer"), f"disallowed relative import {node.module}"
            else:
                mod = node.module or ""
                root = mod.split(".")[0]
                assert root in ("__future__", "numpy"), f"disallowed import from {node.module}"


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
    # 只验证逐位确定性与顺序无关，与分辨率无关，用小帧
    cam = Camera(width=128, height=96, view=look_at((0.0, 2.2, 4.0), (0, 0, 0)))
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
    # 不缝合时整帧与提交顺序无关（深度相等时的裁决键是 G-buffer 字）
    g1 = golden.render(ctrl_q, idx, basis, camq, fill_stitch=False)
    g3 = golden.render(ctrl_q, idx, basis, camq, order=perm, fill_stitch=False)
    assert g3.depth.tobytes() == g1.depth.tobytes()
    assert g3.patch_id.tobytes() == g1.patch_id.tobytes()
    assert g3.u.tobytes() == g1.u.tobytes()
    assert g3.v.tobytes() == g1.v.tobytes()

    # 缝合时几何（深度）仍与顺序无关；缝合三角形带的是「正在处理的面片」的面片号与
    # 参数，哪一侧后到随提交顺序变，所以只有缝合三角形盖住的少数像素的面片号 / u / v 可以不同。
    f3 = golden.render(ctrl_q, idx, basis, camq, order=perm)
    assert f3.depth.tobytes() == f1.depth.tobytes()
    covered = int((f1.depth != -1).sum())
    differ = (f3.patch_id != f1.patch_id) | (f3.u != f1.u) | (f3.v != f1.v)
    assert int(differ.sum()) * 100 < covered, (int(differ.sum()), covered)
    # 这些像素不缝合时是空洞，或者缝合后内容变了（即它们确实由缝合三角形写入）
    seam_px = (g1.depth != f1.depth) | (g1.patch_id != f1.patch_id) | (g1.u != f1.u) | (g1.v != f1.v)
    seam_px3 = (g3.depth != f3.depth) | (g3.patch_id != f3.patch_id) | (g3.u != f3.u) | (g3.v != f3.v)
    assert bool(np.all(~differ | seam_px | seam_px3))


def _recip_relative_error(ds):
    """逐元素的 |r*d - 2^s| / 2^s。

    d < 2^28、r < 2^24，乘积 < 2^52，int64 精确；2^s < 2^53 也能精确转成 float，
    除以 2 的幂是二进制精确缩放，所以结果与逐元素 Python 整数除法逐位相同。
    """
    ds = np.asarray(ds, dtype=np.int64)
    r, s = golden.reciprocal(ds)
    pow2s = np.left_shift(np.ones_like(s, dtype=np.int64), s)
    num = np.abs(r * ds - pow2s)
    return num / pow2s.astype(np.float64)


def test_reciprocal_error_bound():
    bound = 1.0 / (1 << 22)
    # 密集抽样：尾数全范围 (E=0)
    ms = np.arange(1 << 23, 1 << 24, dtype=np.int64)
    rel = _recip_relative_error(ms)
    assert float(rel.max()) <= bound

    # 全部 256 个区间的两端 (E=0..4)
    lo_list, hi_list = [], []
    for E in range(5):
        scale = 1 << E
        for i in range(1 << golden.RECIP_LUT_INDEX_BITS):
            lo = ((1 << (golden.RECIP_MANTISSA_BITS - 1)) + (i << (golden.RECIP_MANTISSA_BITS - golden.RECIP_LUT_INDEX_BITS - 1))) * scale
            hi = lo + ((1 << (golden.RECIP_MANTISSA_BITS - golden.RECIP_LUT_INDEX_BITS - 1)) - 1) * scale
            lo_list.append(lo)
            hi_list.append(hi)
    ends = np.asarray(lo_list + hi_list, dtype=np.int64)
    ends = ends[(ends > 0) & (ends < (1 << golden.RECIP_INPUT_MAX_BITS))]
    rel_ends = _recip_relative_error(ends)
    worst = int(rel_ends.argmax())
    assert float(rel_ends[worst]) <= bound, (int(ends[worst]), float(rel_ends[worst]))

    # 随机跨范围
    rng = np.random.default_rng(42)
    ds = rng.integers(1, 1 << golden.RECIP_INPUT_MAX_BITS, size=200000, dtype=np.int64)
    rel_e = _recip_relative_error(ds)
    worst = int(rel_e.argmax())
    assert float(rel_e[worst]) <= bound, (int(ds[worst]), float(rel_e[worst]))


def test_render_golden_runs():
    cam = Camera(width=200, height=150, view=look_at((0.0, 2.2, 4.0), (0, 0, 0)))
    scene = torus()
    frame = quantize.render_scene(scene, cam, rate=1.0)
    assert frame.depth.shape == (150, 200)
    assert frame.color.dtype == np.uint8
