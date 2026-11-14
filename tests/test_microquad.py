"""M1.7 微面元实验的测试（小分辨率，15 秒内）。"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from sru import golden, quantize, reference
from sru.experimental import microquad as mq
from sru.raster import Camera, look_at
from sru.scenes import PatchScene, teapot

MICRO_PATH = Path(__file__).resolve().parents[1] / "sru" / "experimental" / "microquad.py"


def _plane_scene(nx: int = 9, ny: int = 9, half: float = 1.0):
    xs = np.linspace(-half, half, nx)
    ys = np.linspace(-half, half, ny)
    ctrl = np.array([[x, y, 0.0] for y in ys for x in xs], dtype=np.float64)
    index = []
    for j in range(ny - 3):
        for i in range(nx - 3):
            index.append([[(j + b) * nx + (i + a) for a in range(4)] for b in range(4)])
    return PatchScene(ctrl=ctrl, index=np.array(index), basis="bspline")


@pytest.fixture(scope="module")
def teapot_small():
    scene = teapot()
    cam = Camera(width=200, height=150, view=look_at((0.0, 2.2, 4.0), (0, 0, 0)))
    ctrl_q, index, basis = quantize.quantize_scene(scene)
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    return scene, cam, ctrl_q, index, basis, cam_q


@pytest.fixture(scope="module")
def teapot_ref(teapot_small):
    _scene, cam, ctrl_q, index, basis, cam_q = teapot_small
    view_ctrl = (golden.view_transform(ctrl_q, cam_q.view).astype(np.float64)
                 / (1 << 12))[index]
    return reference.render_reference_patches(view_ctrl, basis, cam, steps=192)


def _baseline(teapot_small, safety=3):
    _scene, _cam, ctrl_q, index, basis, cam_q = teapot_small
    prep = mq.prepare(ctrl_q, index, basis, cam_q, mq.density_safety(safety, 16))
    return prep, mq.render_prepared(prep, rule="point")


def test_point_rule_matches_golden(teapot_small):
    """点采样规则必须逐位复现 golden（锁定拆分控制流的重写与整数舍入）。"""
    _scene, _cam, ctrl_q, index, basis, cam_q = teapot_small
    g = golden.render(ctrl_q, index, basis, cam_q)
    prep, f = _baseline(teapot_small)
    assert prep.subpatches == g.stats["subpatches"]
    assert prep.stats["dicer_bits"] == g.stats["dicer_bits"]
    assert np.array_equal(f.depth, g.depth)
    assert np.array_equal(f.patch_id, g.patch_id)
    assert np.array_equal(f.u_q16, g.u_true)
    assert np.array_equal(f.v_q16, g.v_true)
    assert f.stats["writes"] == g.stats["samples"]


@pytest.mark.parametrize("g_q4", [32, 64])
def test_flat_grid_covers_each_pixel_once(g_q4):
    """平面片被微四边形铺满时：每个内部像素恰好写一次，不重不漏。"""
    scene = _plane_scene()
    cam = Camera(width=200, height=150, view=look_at((0.0, 0.0, 4.0), (0, 0, 0)))
    ctrl_q, index, basis = quantize.quantize_scene(scene)
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    prep = mq.prepare(ctrl_q, index, basis, cam_q, mq.density_from_g(g_q4))
    assert prep.subpatches == scene.num_patches
    writes = mq._fill_quads(prep, "exact_flat", 0, "flat")
    pix = np.concatenate(writes["pixel"])
    uniq, cnt = np.unique(pix, return_counts=True)
    assert pix.size == uniq.size           # 每像素最多一次
    assert int(cnt.max()) == 1
    frame = mq.render_prepared(prep, rule="exact_flat")
    ys, xs = np.nonzero(frame.covered)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    inner = frame.covered[y0 + 4:y1 - 3, x0 + 4:x1 - 3]
    assert bool(inner.all())               # 内部没有孔洞


def test_determinism(teapot_small):
    _scene, _cam, ctrl_q, index, basis, cam_q = teapot_small
    prep = mq.prepare(ctrl_q, index, basis, cam_q, mq.density_from_g(32))
    f1 = mq.render_prepared(prep, rule="exact_interp", dilate_q4=8)
    f2 = mq.render_prepared(prep, rule="exact_interp", dilate_q4=8)
    assert np.array_equal(f1.depth, f2.depth)
    assert np.array_equal(f1.patch_id, f2.patch_id)
    assert np.array_equal(f1.u_q16, f2.u_q16)
    assert np.array_equal(f1.normal, f2.normal)


def test_teapot_holes_below_point_baseline(teapot_small, teapot_ref):
    """方案 C + 半像素外扩的覆盖孔洞率低于现有点采样基线。"""
    _scene, _cam, ctrl_q, index, basis, cam_q = teapot_small
    p0, f0 = _baseline(teapot_small)
    m0 = reference.compare_render(f0.depth, f0.patch_id, f0.u_q16, f0.v_q16,
                                  f0.normal, teapot_ref, exclude_patches=~p0.accepted)
    prep = mq.prepare(ctrl_q, index, basis, cam_q, mq.density_from_g(32))
    fr = mq.render_prepared(prep, rule="exact_interp", dilate_q4=8)
    m1 = reference.compare_render(fr.depth, fr.patch_id, fr.u_q16, fr.v_q16,
                                  fr.normal, teapot_ref, exclude_patches=~prep.accepted)
    assert m1["coverage_hole_rate"] < m0["coverage_hole_rate"]
    assert m1["coverage_hole_rate"] < 0.002
    # 同一目标间距下，纯点采样必然漏掉大量像素
    pp = mq.prepare(ctrl_q, index, basis, cam_q, mq.density_from_g(32))
    fp = mq.render_prepared(pp, rule="point")
    mp = reference.compare_render(fp.depth, fp.patch_id, fp.u_q16, fp.v_q16,
                                  fp.normal, teapot_ref, exclude_patches=~pp.accepted)
    assert m1["coverage_hole_rate"] < mp["coverage_hole_rate"] / 20.0


def test_seam_dilation_reduces_holes(teapot_ref, teapot_small):
    _scene, _cam, ctrl_q, index, basis, cam_q = teapot_small
    prep = mq.prepare(ctrl_q, index, basis, cam_q, mq.density_from_g(32))
    f0 = mq.render_prepared(prep, rule="exact_interp", dilate_q4=0)
    f8 = mq.render_prepared(prep, rule="exact_interp", dilate_q4=8)
    s0 = mq.seam_stats(f0, teapot_ref["coverage"])
    s8 = mq.seam_stats(f8, teapot_ref["coverage"])
    assert s0["seam_holes"] > 0
    assert s8["seam_holes"] * 4 < s0["seam_holes"]
    # 外扩的副作用：写入次数上升
    assert f8.stats["writes"] > f0.stats["writes"]


def test_vertices_decrease_with_g(teapot_small):
    _scene, _cam, ctrl_q, index, basis, cam_q = teapot_small
    counts = []
    for g_q4 in (16, 32, 64):
        prep = mq.prepare(ctrl_q, index, basis, cam_q, mq.density_from_g(g_q4))
        counts.append(prep.n_vertices)
    assert counts[0] > counts[1] > counts[2]


def test_density_mapping_matches_safety_formula():
    """目标间距 g 与 golden 安全系数的映射：safety = 16/g。"""
    lengths = np.array([10, 37, 100], dtype=np.int64)
    ku_g, kv_g = mq._ks_from_lengths(lengths, lengths, mq.density_from_g(32))
    assert list(ku_g) == list(kv_g)
    assert list(ku_g) == [3, 5, 6]  # ceil(log2(length/2))
    # golden 公式 safety=1、rate=Q4(8) 等价于 g=2
    ku_s, kv_s = mq._ks_from_lengths(lengths, lengths, mq.density_safety(1, 8))
    assert list(ku_s) == list(ku_g)
    ku_1, _ = mq._ks_from_lengths(lengths, lengths, mq.density_safety(1, 16))
    assert list(ku_1) == list(mq._ks_from_lengths(lengths, lengths, mq.density_from_g(16))[0])


def test_microquad_no_float_and_allowed_imports():
    src = MICRO_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            raise AssertionError("microquad 里有浮点字面量: line %s" % node.lineno)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            raise AssertionError("microquad 里有真除法: line %s" % node.lineno)
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id == "float":
                raise AssertionError("microquad 里调用了 float()")
            if isinstance(func, ast.Attribute) and func.attr == "astype" and node.args:
                arg = node.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and "float" in arg.value:
                    raise AssertionError("microquad 里有 astype(float): line %s" % node.lineno)
    allowed = {"numpy", "golden", "patch", "normal"}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] == "numpy", alias.name
        if isinstance(node, ast.ImportFrom):
            if node.level:
                mod = (node.module or "").split(".")[0]
                assert mod in ("", "golden", "patch", "normal"), node.module
            else:
                assert (node.module or "").split(".")[0] == "__future__", node.module
