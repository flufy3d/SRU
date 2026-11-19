"""M2.4b 规则网格控制笼与存储压缩的测试（合成网格，不依赖模型文件）。"""

from __future__ import annotations

import numpy as np
import pytest

from sru.asset import gridcage as gc
from sru.asset.fit import fit_unit, LayerMatcher
from sru.asset.cage import CageUnit


# --------------------------------------------------------------------------- #
# 合成网格
# --------------------------------------------------------------------------- #


def make_cylinder(n_ang=40, n_len=16, r=0.05, length=0.4, wave=0.0):
    v = []
    for j in range(n_len + 1):
        z = length * j / n_len
        for i in range(n_ang):
            a = 2 * np.pi * i / n_ang
            rr = r * (1 + wave * np.sin(3 * a) * np.sin(np.pi * j / n_len))
            v.append([rr * np.cos(a), z, rr * np.sin(a)])
    v = np.asarray(v, dtype=np.float64)
    t = []
    for j in range(n_len):
        for i in range(n_ang):
            i2 = (i + 1) % n_ang
            a = j * n_ang + i
            b = j * n_ang + i2
            c = (j + 1) * n_ang + i2
            d = (j + 1) * n_ang + i
            t.append([a, b, c])
            t.append([a, c, d])
    return v, np.asarray(t, dtype=np.int64)


def make_disc(nx=24, ny=10, w=0.12, length=0.4, wave=0.003):
    v = []
    for j in range(ny + 1):
        for i in range(nx + 1):
            x = w * (i / nx - 0.5)
            y = length * j / ny
            z = wave * np.sin(np.pi * i / nx) * np.sin(2 * np.pi * j / ny)
            v.append([x, y, z])
    v = np.asarray(v, dtype=np.float64)
    row = nx + 1
    t = []
    for j in range(ny):
        for i in range(nx):
            a = j * row + i
            t.append([a, a + 1, a + row + 1])
            t.append([a, a + row + 1, a + row])
    return v, np.asarray(t, dtype=np.int64)


def make_sphere(nu=28, nv=18, rx=0.05, ry=0.3, rz=0.05):
    v = [[0.0, -ry, 0.0]]
    for j in range(1, nv):
        th = np.pi * j / nv
        for i in range(nu):
            ph = 2 * np.pi * i / nu
            v.append([rx * np.sin(th) * np.cos(ph), -ry * np.cos(th),
                      rz * np.sin(th) * np.sin(ph)])
    v.append([0.0, ry, 0.0])
    v = np.asarray(v, dtype=np.float64)
    t = []

    def idx(j, i):
        return 1 + (j - 1) * nu + (i % nu)

    for i in range(nu):
        t.append([0, idx(1, i + 1), idx(1, i)])
    for j in range(1, nv - 1):
        for i in range(nu):
            a, b = idx(j, i), idx(j, i + 1)
            c, d = idx(j + 1, i + 1), idx(j + 1, i)
            t.append([a, b, c])
            t.append([a, c, d])
    top = len(v) - 1
    for i in range(nu):
        t.append([top, idx(nv - 1, i), idx(nv - 1, i + 1)])
    return v, np.asarray(t, dtype=np.int64)


def cage_topology(v, q):
    t = gc.quads_to_tris(q)
    loops, closed = gc.boundary_loops(t)
    chi = gc.euler_characteristic(v, t)
    return len(loops), int(np.searchsorted(np.unique(t.reshape(-1)), v.shape[0])), chi


def valence_hist(v, q):
    val = np.zeros(v.shape[0], dtype=np.int64)
    seen = set()
    for f in q:
        for i in range(4):
            a, b = int(f[i]), int(f[(i + 1) % 4])
            k = (a, b) if a < b else (b, a)
            if k in seen:
                continue
            seen.add(k)
            val[a] += 1
            val[b] += 1
    return val


def fit_error(v, t, target, max_width=4):
    g = gc.grid_component(v, t, target, gc.classify(v, t), max_width=max_width)
    assert g is not None and g.vertices.shape[0] > 0
    u = CageUnit("syn", "", "", g.vertices, g.quads, v, t)
    P, st = fit_unit(u, n_samples=5, iterations=3)
    return g, st


# --------------------------------------------------------------------------- #
# 分类
# --------------------------------------------------------------------------- #


def test_classify_disc_cylinder_sphere():
    v, t = make_disc()
    assert gc.classify(*gc.weld(v, t)[:2]).kind == "disc"
    v, t = make_cylinder()
    assert gc.classify(*gc.weld(v, t)[:2]).kind == "cylinder"
    v, t = make_sphere()
    assert gc.classify(*gc.weld(v, t)[:2]).kind == "sphere"


def test_hole_filling_keeps_disc():
    v, t = make_disc(nx=20, ny=20)
    # 挖掉中间一个小三角形（3 条边的孔），流形化应该补回去
    v2, t2 = gc.weld(v, t)
    keep = np.ones(t2.shape[0], dtype=bool)
    ctr = v2[t2].mean(axis=1)
    k = int(np.argmin(np.linalg.norm(ctr - v2.mean(axis=0), axis=1)))
    keep[k] = False
    t3 = t2[keep]
    loops, closed = gc.boundary_loops(t3)
    assert len(loops) >= 2
    v4, t4, topo, info = gc.classify_component(v2, t3, hole_frac=0.2)
    assert info["holes_filled"] >= 1
    assert topo.kind == "disc"
    assert topo.loops == 1


# --------------------------------------------------------------------------- #
# 网格重采样
# --------------------------------------------------------------------------- #


def test_disc_grid_regular_and_no_flips():
    v, t = make_disc()
    v2, t2, topo, info = gc.classify_component(v, t)
    g = gc.grid_component(v2, t2, 96, topo, max_width=6)
    assert g is not None
    assert g.kind == "disc"
    assert g.quads.shape[0] == g.n * g.m
    assert g.vertices.shape[0] == (g.n + 1) * (g.m + 1)
    # 内部顶点价 4、边界价 3/2；无翻转（四边面法线一致）
    val = valence_hist(g.vertices, g.quads)
    assert (val == 4).sum() >= 0.5 * val.size
    p = g.vertices[g.quads]
    fn = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
    area = np.linalg.norm(fn, axis=1)
    # 允许极少数退化片（参数域反查落在边界上），但不超过 2%
    assert (area > 1e-12).mean() > 0.98
    assert area.sum() > 1e-4
    # 拟合误差小
    u = CageUnit("syn", "", "", g.vertices, g.quads, v2, t2)
    P, st = fit_unit(u, n_samples=5, iterations=3)
    assert st["forward_median_mm"] < 1.0


def test_cylinder_grid_periodic():
    v, t = make_cylinder()
    v2, t2, topo, info = gc.classify_component(v, t)
    g = gc.grid_component(v2, t2, 120, topo)
    assert g is not None and g.periodic
    assert g.vertices.shape[0] == g.n * (g.m + 1)
    assert g.quads.shape[0] == g.n * g.m
    # 周期列必须首尾相接：每条环的相邻点距离一致
    loop = g.vertices[: g.n]
    d = np.linalg.norm(np.diff(np.vstack([loop, loop[:1]]), axis=0), axis=1)
    assert d.max() / max(d.mean(), 1e-12) < 1.6
    u = CageUnit("syn", "", "", g.vertices, g.quads, v2, t2)
    P, st = fit_unit(u, n_samples=5, iterations=3)
    assert st["forward_median_mm"] < 1.5


def test_sphere_grid_is_cylinder_with_tip_holes():
    v, t = make_sphere()
    v2, t2, topo, info = gc.classify_component(v, t)
    assert topo.kind == "sphere"
    g = gc.grid_component(v2, t2, 120, topo)
    assert g is not None
    assert g.note  # 记录了两端小孔
    loops, closed = gc.boundary_loops(gc.quads_to_tris(g.quads))
    assert len(loops) == 2
    u = CageUnit("syn", "", "", g.vertices, g.quads, v2, t2)
    P, st = fit_unit(u, n_samples=5, iterations=3)
    assert st["forward_median_mm"] < 2.5


def test_sheet_grid_sweep():
    v, t = make_disc()
    g = gc.sheet_grid(v, t, 90, max_width=4)
    assert g is not None and g.kind == "sheet"
    assert g.vertices.shape[0] == (g.n + 1) * (g.m + 1)
    # 网格必须覆盖原来片的大部分范围
    d0 = np.linalg.norm(v.max(0) - v.min(0))
    d1 = np.linalg.norm(g.vertices.max(0) - g.vertices.min(0))
    assert d1 > 0.7 * d0


def test_boundary_snap_removes_jaggedness():
    v, t = make_disc()
    # 造一个粗边界笼：中心附近放一个 4x4 网格再抖动边界顶点
    g = gc.grid_component(v, t, 40, gc.classify(v, t), max_width=2)
    assert g is not None
    vv = g.vertices.copy()
    bm = np.zeros(vv.shape[0], dtype=bool)
    for f in g.quads:
        pass
    # 用边界环抖动边界顶点
    loops, closed = gc.boundary_loops(gc.quads_to_tris(g.quads))
    rng = np.random.default_rng(0)
    for loop in loops:
        vv[loop] += rng.normal(0, 0.004, size=(len(loop), 3))
    d_before = gc.boundary_polyline_deviation(vv, g.quads, v, t)["max_mm"]
    snapped, info = gc.snap_boundary_to_original(vv, g.quads, v, t, max_move_frac=0.2)
    d_after = gc.boundary_polyline_deviation(snapped, g.quads, v, t)["max_mm"]
    assert d_after < d_before
    assert d_after < 2.0   # 原边界折线按 1 mm 采样，残差应在采样精度量级


def test_layer_matcher_keeps_layers_apart():
    # 两层平行薄片，z=0 与 z=0.05；笼点在两层之间偏下
    v = []
    t = []
    for k, z in enumerate((0.0, 0.05)):
        base = len(v)
        for j in range(3):
            for i in range(3):
                v.append([0.01 * i, 0.01 * j, z])
        for j in range(2):
            for i in range(2):
                a = base + j * 3 + i
                t.append([a, a + 1, a + 4])
                t.append([a, a + 4, a + 3])
    v = np.asarray(v, dtype=np.float64)
    t = np.asarray(t, dtype=np.int64)
    comp = np.r_[np.zeros(9, dtype=np.int64), np.ones(9, dtype=np.int64)]
    m = LayerMatcher(v, t, comp)
    pts = np.array([[0.01, 0.01, 0.045], [0.01, 0.01, 0.005]])
    cp, dist, on, ok = m.query(pts, np.array([1, 0]))
    assert ok.all()
    assert abs(cp[0, 2] - 0.05) < 1e-6     # 上层点匹配上层
    assert abs(cp[1, 2] - 0.0) < 1e-6      # 下层点匹配下层


# --------------------------------------------------------------------------- #
# 存储：mode=2 与 mode=1 逐位等价
# --------------------------------------------------------------------------- #


def test_asset_mode2_roundtrip_matches_mode1(tmp_path):
    from sru.asset.format import SruAsset, read_sru, write_sru
    from sru.asset.stencil import build_stencils

    v, t = make_cylinder(n_ang=12, n_len=3)
    g = gc.grid_component(v, t, 40, gc.classify(*gc.weld(v, t)[:2]))
    st = build_stencils(g.vertices, g.quads)
    P = g.quads.shape[0]
    base = dict(ctrl_frac_bits=12,
                control_points=np.rint(g.vertices * 4096).astype(np.int64),
                patch_indices=np.zeros((0, 4, 4), dtype=np.int64),
                patch_basis=np.zeros(P, dtype=np.int8),
                patch_material=np.zeros(P, dtype=np.int32),
                patch_double_sided=np.ones(P, dtype=np.uint8),
                patch_flip=np.zeros(P, dtype=np.uint8),
                patch_texture_slot=np.full(P, -1, dtype=np.int32),
                patch_max_displacement=np.zeros(P, dtype=np.int32),
                materials=[], metadata={}, stencil_mode=True,
                patch_neighbors=st.patch_neighbors,
                patch_row_template=st.patch_row_template.astype(np.int64),
                patch_row_local=st.patch_row_local,
                stencil_weights=[np.asarray(w, dtype=np.int64) for w in st.row_template_weights],
                stencil_frac_bits=14)
    a1 = SruAsset(**base)
    p1 = tmp_path / "m1.sru"
    write_sru(p1, a1)
    b1 = read_sru(p1)
    a2 = SruAsset(**{**base, "stencil_slots": st.row_template_slots})
    p2 = tmp_path / "m2.sru"
    write_sru(p2, a2)
    b2 = read_sru(p2)
    # 两种模式的模板项必须完全一致
    for p in range(P):
        for k in range(16):
            assert np.array_equal(b1.patch_row_local[p][k], b2.patch_row_local[p][k])
    # 渲染必须逐位相同
    from sru.core import golden, quantize
    from sru.scene.raster import Camera, look_at

    cam = Camera(width=80, height=60, fov_y_deg=40.0,
                 view=look_at((0, 0.2, 0.6), (0, 0.2, 0.0)))
    f1 = golden.render_stencil(b1.control_points, b1.patch_neighbors, b1.patch_row_template,
                               b1.patch_row_local, b1.stencil_weights,
                               quantize.quantize_camera(cam, rate=1.0))
    f2 = golden.render_stencil(b2.control_points, b2.patch_neighbors, b2.patch_row_template,
                               b2.patch_row_local, b2.stencil_weights,
                               quantize.quantize_camera(cam, rate=1.0))
    assert np.array_equal(f1.depth, f2.depth)
    assert np.array_equal(f1.patch_id, f2.patch_id)
    # mode=2 不应再存逐片局部索引：文件更小
    assert p2.stat().st_size < p1.stat().st_size
