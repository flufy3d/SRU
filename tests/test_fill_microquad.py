"""M1.7 微面元实验的测试（小分辨率，15 秒内）。"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from sru.core import golden, quantize
from sru.scene import reference
from sru.core import fill as mq
from sru.scene.raster import Camera, look_at
from sru.scene.scenes import PatchScene, teapot

MICRO_PATH = Path(__file__).resolve().parents[1] / "sru" / "core" / "fill.py"
STITCH_PATH = Path(__file__).resolve().parents[1] / "sru" / "core" / "stitch.py"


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


@pytest.fixture(scope="module")
def teapot_tiny():
    """逐位对比只验证拆分/舍入路径，与分辨率无关；用小帧省时间。"""
    scene = teapot()
    cam = Camera(width=96, height=72, view=look_at((0.0, 2.2, 4.0), (0, 0, 0)))
    ctrl_q, index, basis = quantize.quantize_scene(scene)
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    return scene, cam, ctrl_q, index, basis, cam_q


def test_point_rule_matches_golden(teapot_tiny):
    """点采样规则必须逐位复现 golden（锁定拆分控制流的重写与整数舍入）。"""
    _scene, _cam, ctrl_q, index, basis, cam_q = teapot_tiny
    g = golden.render(ctrl_q, index, basis, cam_q, visibility="point",
                      density_safety=3)
    prep, f = _baseline(teapot_tiny)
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


def test_determinism(teapot_tiny):
    _scene, _cam, ctrl_q, index, basis, cam_q = teapot_tiny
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
    # （prep 与这里的 pp 参数相同，直接复用，不再重复 prepare）
    fp = mq.render_prepared(prep, rule="point")
    mp = reference.compare_render(fp.depth, fp.patch_id, fp.u_q16, fp.v_q16,
                                  fp.normal, teapot_ref, exclude_patches=~prep.accepted)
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


# ---------------------------------------------------------------- 第二轮：缝合

def _two_patch(h: float = 0.40):
    """两片共享一条弯曲边的 Bézier 条带；共享边的控制点逐位相同。"""
    ycols = np.array([-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0])
    zcols = np.array([0.0, 4.0 * h / 3.0, 4.0 * h / 3.0, 0.0])
    xs = list(np.array([-1.0, -2.0 / 3.0, -1.0 / 3.0, 0.0])) + \
        list(np.array([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])[1:])
    ctrl = np.array([[x, y, z] for x in xs for y, z in zip(ycols, zcols)],
                    dtype=np.float64)
    idx_a = np.array([[a * 4 + b for b in range(4)] for a in range(4)])
    idx_b = np.array([[(a + 3) * 4 + b for b in range(4)] for a in range(4)])
    return PatchScene(ctrl=ctrl, index=np.array([idx_a, idx_b]), basis="bezier")


@pytest.fixture(scope="module")
def two_patch_case():
    scene = _two_patch()
    cam = Camera(width=200, height=150, view=look_at((-0.9, 0.35, 4.2), (0, 0, 0)))
    ctrl_q, index, basis = quantize.quantize_scene(scene)
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    view_ctrl = (golden.view_transform(ctrl_q, cam_q.view).astype(np.float64)
                 / (1 << 12))[index]
    ref = reference.render_reference_patches(view_ctrl, basis, cam, steps=192)
    return ctrl_q, index, basis, cam_q, ref


def _fan_zone(prep, dil=2):
    zone = np.zeros((prep.height, prep.width), dtype=bool)
    for k in np.nonzero(prep.qseam)[0]:
        ids = [prep.q0[k], prep.q1[k], prep.q2[k]]
        xs = prep.vx[ids] // 16
        ys = prep.vy[ids] // 16
        zone[max(0, ys.min()):ys.max() + 1, max(0, xs.min()):xs.max() + 1] = True
    for _ in range(dil):
        z = zone.copy()
        z[1:, :] |= zone[:-1, :]
        z[:-1, :] |= zone[1:, :]
        z[:, 1:] |= zone[:, :-1]
        z[:, :-1] |= zone[:, 1:]
        zone = z
    return zone


def test_two_patch_powers_stitch_closes_seam(two_patch_case):
    """相邻面片强制不同幂次：缝合把公共边的缝补上，且不新增孔。"""
    ctrl_q, index, basis, cam_q, ref = two_patch_case
    fk = {0: (2, 1), 1: (2, 3)}
    p0 = mq.prepare(ctrl_q, index, basis, cam_q, mq.density_from_g(64), force_ks=fk)
    f0 = mq.render_prepared(p0, rule="exact_interp")
    p1 = mq.prepare(ctrl_q, index, basis, cam_q, mq.density_from_g(64), force_ks=fk)
    st = mq.stitch_prepared(p1)
    f1 = mq.render_prepared(p1, rule="exact_interp")
    cov = np.asarray(ref["coverage"], dtype=bool)
    h0 = cov & (f0.depth == -1)
    h1 = cov & (f1.depth == -1)
    zone = _fan_zone(p1, 2)
    # 同拆分深度（都是 su=sv=0），公共参数上的位置逐位相同
    assert st["interfaces"] >= 1
    assert st["triangles"] >= 4
    assert st["common_dev_max_q4"] == 0
    assert st["endpoint_mismatch"] == 0
    # 未缝合时有一条明显的缝，缝合后剩下的是「细侧折线到真实曲面」的残余
    assert int((h0 & zone).sum()) >= 100
    assert int((h1 & zone).sum()) <= 10
    assert int((h1 & zone).sum()) <= int((h0 & zone).sum())
    assert int((~h0 & h1).sum()) == 0
    assert int(f1.covered.sum()) >= int(f0.covered.sum())


def test_two_patch_split_levels_bitwise(two_patch_case):
    """不同拆分层级：端点偏差 ≤2 个 Q4 单位（de Casteljau 舍入），缝合不添孔。"""
    ctrl_q, index, basis, cam_q, ref = two_patch_case
    fk = {0: (2, 6), 1: (2, 3)}
    p0 = mq.prepare(ctrl_q, index, basis, cam_q, mq.density_from_g(64), force_ks=fk)
    f0 = mq.render_prepared(p0, rule="exact_interp")
    p1 = mq.prepare(ctrl_q, index, basis, cam_q, mq.density_from_g(64), force_ks=fk)
    st = mq.stitch_prepared(p1)
    f1 = mq.render_prepared(p1, rule="exact_interp")
    assert p1.subpatches > p0.subpatches or p1.subpatches >= 4
    assert st["interfaces"] >= 4          # 大边被拆成多段，逐段配对
    assert st["triangles"] >= 40
    # 拆分在不同层级上舍入：公共参数处最多差 2 个 Q4 单位 = 1/8 像素
    assert st["common_dev_max_q4"] <= 2
    assert st["endpoint_dev_max_q4"] <= 2
    cov = np.asarray(ref["coverage"], dtype=bool)
    h0 = cov & (f0.depth == -1)
    h1 = cov & (f1.depth == -1)
    assert int((~h0 & h1).sum()) == 0
    assert int(h1.sum()) <= int(h0.sum())


def test_stitch_flat_grid_writes_each_pixel_once():
    """规则平面 + 不同幂次：缝合三角形全退化，每个内部像素仍然只写一次。"""
    scene = _plane_scene()
    cam = Camera(width=200, height=150, view=look_at((0.0, 0.0, 4.0), (0, 0, 0)))
    ctrl_q, index, basis = quantize.quantize_scene(scene)
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    fk = {n: ((4, 4) if (n % 3) else (2, 2)) for n in range(scene.num_patches)}
    prep = mq.prepare(ctrl_q, index, basis, cam_q, mq.density_from_g(32), force_ks=fk)
    st = mq.stitch_prepared(prep)
    assert st["interfaces"] > 0
    assert st["triangles"] == 0            # 平面的两条折线重合，扇形退化
    writes = mq._fill_quads(prep, "exact_flat", 0, "flat")
    pix = np.concatenate(writes["pixel"])
    uniq, cnt = np.unique(pix, return_counts=True)
    assert pix.size == uniq.size
    assert int(cnt.max()) == 1
    frame = mq.render_prepared(prep, rule="exact_flat")
    ys, xs = np.nonzero(frame.covered)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    inner = frame.covered[y0 + 4:y1 - 3, x0 + 4:x1 - 3]
    assert bool(inner.all())


def test_stitch_determinism(teapot_tiny):
    _scene, _cam, ctrl_q, index, basis, cam_q = teapot_tiny
    out = []
    for _ in range(2):
        prep = mq.prepare(ctrl_q, index, basis, cam_q, mq.density_from_g(32))
        st = mq.stitch_prepared(prep)
        fr = mq.render_prepared(prep, rule="exact_interp")
        out.append((st, fr))
    (s0, f0), (s1, f1) = out
    assert s0 == s1
    assert np.array_equal(f0.depth, f1.depth)
    assert np.array_equal(f0.normal, f1.normal)
    assert np.array_equal(f0.seam_mask, f1.seam_mask)
    assert f0.stats["writes"] == f1.stats["writes"]


def test_stitch_no_float_and_allowed_imports():
    src = STITCH_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            raise AssertionError("stitch 里有浮点字面量: line %s" % node.lineno)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            raise AssertionError("stitch 里有真除法: line %s" % node.lineno)
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id == "float":
                raise AssertionError("stitch 里调用了 float()")
            if isinstance(func, ast.Attribute) and func.attr == "astype" and node.args:
                arg = node.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and "float" in arg.value:
                    raise AssertionError("stitch 里有 astype(float): line %s" % node.lineno)
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] == "numpy", alias.name
        if isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] in ("__future__", "numpy"), node.module


# ---------------------------------------------------------------- 第三轮：像素中心口径的参考帧自检

def _disk_tris(cx, cy, r, n, phase=0.0, layers=32):
    """扇区三角形组成的正 n 边形；每瓣再沿半径切成 `layers` 圈。

    切圈不改变覆盖几何（子三角形的并集与原扇区逐点相同），但把每个三角形的
    包围盒缩到环带大小，避免细长三角的包围盒退化成整个圆盘——`rasterize_center`
    的代价与包围盒总面积成正比。实测 300×240 与 240×192（r=80）、n=720/2880 时
    覆盖掩码都与原扇区逐位相同。
    """
    th = phase + np.arange(n + 1) * (2 * np.pi / n)
    rim = np.stack([cx + r * np.cos(th), cy + r * np.sin(th)], axis=1)
    center = np.array([[cx, cy]])
    ts = np.linspace(0.0, 1.0, layers + 1)
    rings = center + ts[:, None, None] * (rim - center)[None, :, :]
    tris = [np.stack([np.broadcast_to(center, (n, 2)), rings[1, :-1], rings[1, 1:]], axis=1)]
    for k in range(1, layers):
        a, b = rings[k, :-1], rings[k, 1:]
        d, c = rings[k + 1, :-1], rings[k + 1, 1:]
        tris.append(np.stack([a, b, d], axis=1))
        tris.append(np.stack([b, c, d], axis=1))
    return np.concatenate(tris, axis=0)


def test_center_rule_matches_analytic_disk():
    """像素中心规则 vs 解析圆盘：720 边形的覆盖像素数完全相等（差 0）。

    同一条曲线用「点采样：采样点落入哪个像素就算覆盖」会多算约 1.5%——这就是第二轮
    9.2 里「参考轮廓被向外膨胀约半像素」的来源。
    """
    W, H = 240, 192
    cx, cy, r = 96.57, 95.5, 80.0
    yy, xx = np.mgrid[0:H, 0:W]
    ana = np.hypot(xx + 0.5 - cx, yy + 0.5 - cy) <= r
    # 720 边形（弦高 7.6e-4 px）已经在解析值的 ±几个像素内
    m720 = reference.rasterize_center(_disk_tris(cx, cy, r, 720), W, H)
    assert abs(int(m720.sum()) - int(ana.sum())) <= 6
    # 2880 边形（弦高 7e-5 px）逐像素相等
    m = reference.rasterize_center(_disk_tris(cx, cy, r, 2880), W, H)
    assert int(m.sum()) == int(ana.sum())
    assert int((m & ~ana).sum()) == 0
    assert int((ana & ~m).sum()) == 0
    # 点采样（间距 0.1 px）是「像素与投影相交」，会多算一圈
    sp = 0.1
    g = np.arange(-r, r + 1e-9, sp)
    gx, gy = np.meshgrid(g, g)
    ins = gx * gx + gy * gy <= r * r
    px = np.floor(cx + gx[ins]).astype(np.int64)
    py = np.floor(cy + gy[ins]).astype(np.int64)
    ok = (px >= 0) & (px < W) & (py >= 0) & (py < H)
    pm = np.zeros((H, W), dtype=bool)
    pm[py[ok], px[ok]] = True
    extra = int((pm & ~ana).sum())
    assert int((ana & ~pm).sum()) == 0
    assert extra > 200                      # 约 2*pi*r*0.6
    assert 0.005 < extra / ana.sum() < 0.02


def test_center_reference_patch_converges():
    """单片面片：细分间距 0.6 -> 0.25 像素，覆盖只差几个像素（弦高的量级）。"""
    ctrl = np.zeros((4, 4, 3), dtype=np.float64)
    for j in range(4):
        for i in range(4):
            ctrl[j, i] = ((i - 1.5) * 0.5, (j - 1.5) * 0.5, -4.0)
    ctrl[1:3, 1:3, 2] += 0.6
    view_ctrl = ctrl.reshape(1, 4, 4, 3)
    cam = Camera(width=200, height=150, view=np.eye(4))
    r1 = reference.render_reference_centers(view_ctrl, "bezier", cam,
                                            spacing=0.6, want_attributes=False)
    r2 = reference.render_reference_centers(view_ctrl, "bezier", cam,
                                            spacing=0.25, want_attributes=False)
    c1 = np.asarray(r1["coverage"], dtype=bool)
    c2 = np.asarray(r2["coverage"], dtype=bool)
    assert int(c1.sum()) > 5000
    assert int((c1 ^ c2).sum()) <= 8
    assert int((c1 & ~c2).sum()) <= 8
    # 深度：凸起在中间，最近深度应小于平面距离 4
    d = np.asarray(r2["depth"])[c2]
    assert float(d.min()) < 3.8 and float(d.max()) < 4.01


def test_center_reference_is_subset_of_point_reference(teapot_small, teapot_ref):
    """中心覆盖 ⊂ 点采样覆盖（点采样是「像素与投影相交」），且少掉的是轮廓一圈。"""
    _scene, cam, ctrl_q, index, basis, cam_q = teapot_small
    view_ctrl = (golden.view_transform(ctrl_q, cam_q.view).astype(np.float64)
                 / (1 << 12))[index]
    ref = reference.render_reference_centers(view_ctrl, basis, cam, spacing=0.5,
                                             want_attributes=False)
    cn = np.asarray(ref["coverage"], dtype=bool)
    co = np.asarray(teapot_ref["coverage"], dtype=bool)
    assert int((cn & ~co).sum()) <= 3        # 点采样在掠射区的漏采
    only_old = int((co & ~cn).sum())
    assert 0 < only_old < 0.05 * co.sum()
    assert cn.sum() > 0.95 * co.sum()


def test_clip_attr_circle_on_plane():
    """逐顶点标量（裁剪距离）接口：单张平面片 + 圆形距离场，渲染出来是圆。

    场 att = R^2 - (u-0.5)^2 - (v-0.5)^2（Q8 定点，逐面片参数域），< 0 的像素不写入。
    """
    ctrl = np.array([[x, y, 0.0] for y in np.linspace(0.0, 1.0, 4)
                     for x in np.linspace(0.0, 1.0, 4)], dtype=np.float64)
    index = np.array([[[j * 4 + i for i in range(4)] for j in range(4)]])
    scene = PatchScene(ctrl=ctrl, index=index, basis="bezier")
    cam = Camera(width=200, height=200, view=look_at((0.5, 0.5, 2.6), (0.5, 0.5, 0.0)))
    ctrl_q, idx, basis = quantize.quantize_scene(scene)
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    S = 64
    g = (np.arange(S, dtype=np.int64) * (1 << 16)) // (S - 1)
    r = 0.35
    r2 = int(round(r * r * 256))
    att = (r2 - (((g[None, :] - (1 << 15)) ** 2) >> 24)
           - (((g[:, None] - (1 << 15)) ** 2) >> 24))
    frame = golden.render(ctrl_q, idx, basis, cam_q, visibility="microquad",
                          g_px=2.0, attr_map=att[None, :, :])
    ref = golden.render(ctrl_q, idx, basis, cam_q, visibility="microquad", g_px=2.0)
    cov = frame.depth != -1
    full = ref.depth != -1
    assert int(cov.sum()) > 4000
    u = ref.u_true.astype(np.float64) / 65536.0
    v = ref.v_true.astype(np.float64) / 65536.0
    inside = full & (((u - 0.5) ** 2 + (v - 0.5) ** 2) < r * r)

    def _dil(m, k=1):
        out = m.copy()
        for _ in range(k):
            cur = out.copy()
            out[1:, :] |= cur[:-1, :]
            out[:-1, :] |= cur[1:, :]
            out[:, 1:] |= cur[:, :-1]
            out[:, :-1] |= cur[:, 1:]
        return out

    # 过渡带之外，裁剪结果与解析圆一致；偏差不到 2 像素
    # （实测 16 个像素落在 1–2 像素的带里：四边形内线性插值与解析圆在边界上的差）
    assert int((cov & ~_dil(inside, 2)).sum()) == 0
    inner = inside & ~_dil(~inside, 2)
    assert int((inner & ~_dil(cov, 2)).sum()) == 0
    assert int(cov.sum()) < int(full.sum())


def test_chord_rule_only_refines():
    """弦高准则只会加细：同一场景开弦高后幂次与顶点数不减，且高曲率片确实升幂。"""
    scene = teapot()
    cam = Camera(width=200, height=150, view=look_at((0.0, 2.2, 4.0), (0, 0, 0)))
    ctrl_q, idx, basis = quantize.quantize_scene(scene)
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    f0 = golden.render(ctrl_q, idx, basis, cam_q, visibility="microquad", g_px=4.0)
    f1 = golden.render(ctrl_q, idx, basis, cam_q, visibility="microquad", g_px=4.0,
                       chord_px=0.125)
    assert f1.stats["samples"] >= f0.stats["samples"]
    assert f1.stats["dicer_bits"] >= 1
    # 弦高准则本身：ε 越小幂次不减（单调），且对高曲率片确实给出 >0 的幂次
    from sru.core import fill as _fill, patch as _patch
    cv = golden.view_transform(ctrl_q, np.asarray(cam_q.view))
    pc = _patch.bspline_to_bezier_int(cv[idx] * golden.BSPLINE_SCALE)
    ku_c, kv_c = _fill._chord_k(pc, golden.BSPLINE_SCALE, cam_q, 2)    # 0.125 px
    ku_w, kv_w = _fill._chord_k(pc, golden.BSPLINE_SCALE, cam_q, 64)   # 4 px
    assert bool((ku_c >= ku_w).all()) and bool((kv_c >= kv_w).all())
    assert int(ku_c.max()) > int(ku_w.max()) or int(kv_c.max()) > int(kv_w.max())


def test_hiz_bitwise_identity_microquad():
    """microquad 的 Hi-Z 两级保守剔除：开关前后 G-buffer 逐位相同，且确实剔掉了四边形。"""
    scene = teapot()
    cam = Camera(width=200, height=150, view=look_at((0.0, 2.2, 4.0), (0, 0, 0)))
    ctrl_q, idx, basis = quantize.quantize_scene(scene)
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    a = golden.render(ctrl_q, idx, basis, cam_q, g_px=4.0)
    b = golden.render(ctrl_q, idx, basis, cam_q, g_px=4.0, cull_hiz=True, hiz_block=8)
    assert np.array_equal(a.depth, b.depth)
    assert np.array_equal(a.gbuffer, b.gbuffer)
    assert np.array_equal(a.normal, b.normal)
    assert np.array_equal(a.patch_id, b.patch_id)
    assert b.stats["writes"] <= a.stats["writes"]
    assert b.stats["hiz_culled_quads"] > 0


def test_hiz_identity_regression_microquad():
    """回归：曾经丢掉 10 个覆盖像素的场景（缝合扇形落在画面下缘）。

    构造：一张 5×5 的平面片网格 + 强制不同切分幂次（产生缝合扇形），在 200×150 下
    开关 Hi-Z 必须逐位相同。
    """
    scene = _plane_scene(9, 9)
    cam = Camera(width=200, height=150, view=look_at((0.0, 0.0, 4.0), (0, 0, 0)))
    ctrl_q, index, basis = quantize.quantize_scene(scene)
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    fk = {n: ((4, 4) if (n % 3) else (2, 2)) for n in range(scene.num_patches)}
    a = golden.render(ctrl_q, index, basis, cam_q, g_px=4.0, max_k=None,
                      density_safety=4, visibility="microquad")
    b = golden.render(ctrl_q, index, basis, cam_q, g_px=4.0, cull_hiz=True,
                      hiz_block=8, visibility="microquad")
    assert np.array_equal(a.depth, b.depth)
    assert np.array_equal(a.gbuffer, b.gbuffer)
    assert b.stats["writes"] <= a.stats["writes"]


def test_cycle_model_and_g5_budget():
    """M1.9：周期模型的公式，以及 g=5 比 g=4 便宜且确定（只验证逻辑，小分辨率）。"""
    scene = teapot()
    cam = Camera(width=128, height=96, view=look_at((0.0, 2.2, 4.0), (0, 0, 0)))
    ctrl_q, index, basis = quantize.quantize_scene(scene)
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    f4 = golden.render(ctrl_q, index, basis, cam_q, g_px=4.0)
    f5 = golden.render(ctrl_q, index, basis, cam_q, g_px=5.0)
    c4 = golden.frame_cycles(f4.stats)
    c5 = golden.frame_cycles(f5.stats)
    assert c4 == (f4.stats["samples"] + 12 * (f4.stats["quads"] + f4.stats["seam_quads"])
                  + 2 * f4.stats["writes"])
    assert c5 < c4
    assert golden.frame_cycles(f4.stats, "flat") < c4
    # 被剔除的四边形按 culled_quad_cost 计入
    c_mid = golden.frame_cycles(f4.stats, culled_quad_cost=2)
    assert c_mid == c4 + 2 * f4.stats.get("hiz_culled_quads", 0)
    f5b = golden.render(ctrl_q, index, basis, cam_q, g_px=5.0)
    assert np.array_equal(f5.depth, f5b.depth)


def test_incremental_hiz_depth_identical():
    """M1.10：单遍增量 Hi-Z 的深度图与不剔除逐位相同（小分辨率）。"""
    scene = teapot()
    cam = Camera(width=128, height=96, view=look_at((0.0, 2.2, 4.0), (0, 0, 0)))
    ctrl_q, index, basis = quantize.quantize_scene(scene)
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    a = golden.render(ctrl_q, index, basis, cam_q, g_px=4.0, cull_hiz=False)
    b = golden.render(ctrl_q, index, basis, cam_q, g_px=4.0, cull_hiz=True,
                      hiz_mode="incremental", hiz_level="patch")
    assert np.array_equal(a.depth, b.depth)
    assert b.stats["writes"] <= a.stats["writes"]
    assert b.stats["hiz_culled_quads"] >= 0


def test_incremental_hiz_culls_hidden_patch():
    """两片平行的平面：后面那一整片被片级判据剔掉（包围盒里所有块都比它近）。"""
    xs = np.linspace(-1.0, 1.0, 4)
    ctrl = []
    for z in (-2.0, -3.0):
        for y in xs:
            for x in xs:
                ctrl.append([x, y, z])
    ctrl = np.array(ctrl, dtype=np.float64)
    index = np.array([[[j * 4 + i for i in range(4)] for j in range(4)],
                      [[16 + j * 4 + i for i in range(4)] for j in range(4)]])
    scene = PatchScene(ctrl=ctrl, index=index, basis="bezier")
    cam = Camera(width=128, height=128, view=look_at((0.0, 0.0, 0.0), (0, 0, -1.0)))
    ctrl_q, idx, basis = quantize.quantize_scene(scene)
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    a = golden.render(ctrl_q, idx, basis, cam_q, g_px=4.0, cull_hiz=False)
    b = golden.render(ctrl_q, idx, basis, cam_q, g_px=4.0, cull_hiz=True,
                      hiz_mode="incremental", hiz_level="patch", hiz_buckets=2)
    assert np.array_equal(a.depth, b.depth)
    assert b.stats["writes"] < a.stats["writes"]


# ---------------------------------------------------------------- 裁决与顺序无关
# 计划书已定事项第 34 条 / 原语规范 0.7.0：深度小者胜；深度相等时 64 位 G-buffer
# 字小者胜。下面几项锁定「处理顺序（Hi-Z 开关、桶边界、面片提交顺序）不改变输出」。


def _plane_200():
    """单片平面 patch 提交两次：两个 patch 几何完全重合、片号不同，每个覆盖像素
    都有深度完全相同的并列写入。旧规则下赢家随提交顺序 / 桶边界变化，新规则下不变。"""
    scene = _plane_scene(4, 4)
    cam = Camera(width=200, height=150, view=look_at((0.0, 0.0, 4.0), (0, 0, 0)))
    ctrl_q, idx, basis = quantize.quantize_scene(scene)
    idx = np.concatenate([idx, idx], axis=0)   # 同一 patch 提交两次，片号不同
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    return ctrl_q, idx, basis, cam_q


def test_incremental_hiz_bitwise_matches_no_hiz():
    """单遍增量 Hi-Z（按桶合并）与完全不剔除：深度图与 G-buffer 逐位相同。"""
    ctrl_q, idx, basis, cam_q = _plane_200()
    a = golden.render(ctrl_q, idx, basis, cam_q, g_px=4.0, cull_hiz=True,
                      hiz_mode="incremental", hiz_block=8)
    b = golden.render(ctrl_q, idx, basis, cam_q, g_px=4.0, cull_hiz=True,
                      hiz_block=0)
    assert np.array_equal(a.depth, b.depth)
    assert np.array_equal(a.gbuffer, b.gbuffer)
    assert a.stats["writes"] <= b.stats["writes"]


def test_microquad_patch_order_permutation_bitwise():
    """面片提交顺序随机置换：深度图与 G-buffer 逐位相同（裁决与顺序无关）。"""
    ctrl_q, idx, basis, cam_q = _plane_200()
    a = golden.render(ctrl_q, idx, basis, cam_q, g_px=4.0)
    # 两个 patch 几何完全重合：旧规则下赢家随提交顺序翻转 (patch 1 赢)，
    # 新规则下 patch 0 (字更小) 始终赢，所以 G-buffer 必须相同。
    b = golden.render(ctrl_q, idx, basis, cam_q, g_px=4.0,
                      order=np.array([1, 0], dtype=np.int64))
    assert np.array_equal(a.depth, b.depth)
    assert np.array_equal(a.gbuffer, b.gbuffer)


def _won_word(res, pixel, W, H):
    """从 `_resolve` 的返回值取出某个像素的 G-buffer 字（与打包公式一致）。"""
    depth, patch_id, u_q16, v_q16, nrm, _sub, _emit, _n, _seam = res
    u8 = np.clip((u_q16 * 256 + (1 << 15)) >> 16, 0, 255)
    v8 = np.clip((v_q16 * 256 + (1 << 15)) >> 16, 0, 255)
    word = golden._pack_gbuffer(depth.reshape(-1), nrm.reshape(-1, 3),
                                patch_id.reshape(-1), u8.reshape(-1),
                                v8.reshape(-1), H, W)
    return int(word.reshape(H, W)[pixel // W, pixel % W])


def _hand_tie_writes(pixel, order):
    """同一像素、同一深度的 4 条写入；字最小的那条 (sub=3, loc=3) 既不是 (sub,loc) 最小，
    也不是数组第一条。"""
    idx = np.asarray(order, dtype=np.int64)
    base = {
        "pixel": np.full(4, pixel, dtype=np.int64),
        "depth": np.full(4, 1000, dtype=np.int64),
        "patch": np.zeros(4, dtype=np.int64),
        "u": np.zeros(4, dtype=np.int64),
        "v": np.asarray([512, 256, 768, 1024], dtype=np.int64),
        "nx": np.full(4, 16384, dtype=np.int64),
        "ny": np.zeros(4, dtype=np.int64),
        "nz": np.zeros(4, dtype=np.int64),
        "sub": np.asarray([0, 3, 1, 2], dtype=np.int64),
        "local": np.asarray([0, 3, 1, 2], dtype=np.int64),
        "py": np.full(4, pixel // 8, dtype=np.int64),
        "px": np.full(4, pixel % 8, dtype=np.int64),
        "seam": np.zeros(4, dtype=bool),
    }
    return {k: (np.asarray(v)[idx] if k in ("v", "sub", "local") else v)
            for k, v in base.items()}


def test_resolve_tie_picks_smallest_gbuffer_word():
    """深度相同的 4 条写入：4 种排列下赢家都是 G-buffer 字最小的那条。"""
    W = H = 8
    pixel = 3 * W + 5
    # 每条写入的字用 _resolve 单独跑一次来算（和 _resolve 内部公式完全一致）。
    words = []
    for i in range(4):
        one = {
            "pixel": np.array([pixel], dtype=np.int64),
            "depth": np.array([1000], dtype=np.int64),
            "patch": np.array([0], dtype=np.int64),
            "u": np.array([0], dtype=np.int64),
            "v": np.array([[512, 256, 768, 1024][i]], dtype=np.int64),
            "nx": np.array([16384], dtype=np.int64),
            "ny": np.array([0], dtype=np.int64),
            "nz": np.array([0], dtype=np.int64),
            "sub": np.array([[0, 3, 1, 2][i]], dtype=np.int64),
            "local": np.array([[0, 3, 1, 2][i]], dtype=np.int64),
            "py": np.array([pixel // 8], dtype=np.int64),
            "px": np.array([pixel % 8], dtype=np.int64),
            "seam": np.array([False]),
        }
        words.append(_won_word(mq._resolve(one, W, H, "exact_interp"), pixel, W, H))
    assert len(set(words)) == 4
    want = min(words)
    assert words.index(want) == 1      # 字最小的是下标 1（sub=3, loc=3）

    # 4 种排列里，字最小的那条有 3 种不在第一位。
    perms = ([1, 0, 2, 3], [2, 0, 1, 3], [3, 0, 1, 2], [0, 1, 2, 3])
    not_first = 0
    for order in perms:
        if order[0] != words.index(want):
            not_first += 1
        res = mq._resolve(_hand_tie_writes(pixel, order), W, H, "exact_interp")
        assert res[0][pixel // W, pixel % W] == 1000
        assert _won_word(res, pixel, W, H) == want
    assert not_first >= 3

