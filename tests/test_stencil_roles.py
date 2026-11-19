"""M2.4c：模板角色排序（mode=1 vs mode=2）、面片几何自检、画面边缘裁剪。

背景：M2.4b 的模板把每片邻域按「规范角色顺序」（`_canonical_slots`）排列，
资产格式 mode=2 只存行模板号 + 规范 slot 序列。这里用一批合成小网格逐位比较
mode=1（逐片存行局部索引，第一轮已验证正确）与 mode=2 的 16 个 Bézier 控制点；
再用与模板实现无关的极限位置/面积检查兜住「静默塌陷」。
"""

from __future__ import annotations

import numpy as np
import pytest

from sru.core import golden, quantize
from sru.asset.format import SruAsset, read_sru, write_sru
from sru.asset.stencil import (
    PatchGeometryError, apply_stencils_float, build_patch_rows, build_stencils,
    build_topology, catmull_clark_limit_positions, check_patch_geometry,
    control_net_area, patch_control_points,
)
from sru.scene.raster import Camera, look_at


# --------------------------------------------------------------------------- #
# 合成网格
# --------------------------------------------------------------------------- #


def plane(nx=4, ny=4, step=0.01):
    v = np.array([[i * step, j * step, 0.0] for j in range(ny) for i in range(nx)])
    q = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            q.append([j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i])
    return v, np.asarray(q, dtype=np.int64)


def cylinder(n=8, m=3, r=0.05, h=0.2):
    """周期圆筒：n 列闭合，m 行。"""
    v = [[r * np.cos(2 * np.pi * i / n), h * j / m, r * np.sin(2 * np.pi * i / n)]
         for j in range(m + 1) for i in range(n)]
    q = []
    for j in range(m):
        for i in range(n):
            i2 = (i + 1) % n
            q.append([j * n + i, j * n + i2, (j + 1) * n + i2, (j + 1) * n + i])
    return np.asarray(v, dtype=np.float64), np.asarray(q, dtype=np.int64)


def ring(n=10, r=0.03):
    """环状：一圈 n 列、两行（嘴唇那条路线的最小形状）。"""
    return cylinder(n=n, m=1, r=r, h=0.01)


def fan(k=5, r=0.05):
    """中心价 k 的四边形扇（k=5 价 5；k=3 价 3）。"""
    v = [[0.0, 0.0, 0.0]]
    ring_v, outer_v = [], []
    for i in range(k):
        a = 2 * np.pi * i / k
        ring_v.append(len(v)); v.append([r * np.cos(a), r * np.sin(a), 0.1 * (i % 2)])
        outer_v.append(len(v)); v.append([2 * r * np.cos(a), 2 * r * np.sin(a), 0.0])
    q = []
    for i in range(k):
        q.append([0, ring_v[i], outer_v[i], ring_v[(i + 1) % k]])
    return np.asarray(v, dtype=np.float64), np.asarray(q, dtype=np.int64)


def variants():
    cases = {
        "plane4x4": plane(4, 4),
        "strip1x8": plane(2, 9),
        "band2x6": plane(3, 7),
        "cylinder": cylinder(8, 3),
        "ring": ring(10),
        "val5": fan(5),
        "val3": fan(3),
    }
    out = {}
    for name, (v, q) in cases.items():
        out[name] = (v, q)
        out[name + "_rev"] = (v, q[:, ::-1].copy())
        out[name + "_mirror"] = (np.column_stack([-v[:, 0], v[:, 1], v[:, 2]]), q.copy())
    return out


# --------------------------------------------------------------------------- #
# mode=1 / mode=2 的控制点逐位比较
# --------------------------------------------------------------------------- #


def mode1_stencil(vertices, quads):
    """第一轮的存法：邻域按 16 行首次出现顺序，逐片存行局部索引。

    不经过 `_canonical_slots`，是完全独立的实现。
    """
    topo = build_topology(vertices, quads)
    rows_all = build_patch_rows(topo)
    neighbours, row_local = [], []
    for rows in rows_all:
        local: dict = {}
        neigh = []
        for row in rows:
            for vi in sorted(row, key=lambda x: (-row[x], int(topo.valence[x]),
                                                 int(topo.boundary[x]), x)):
                if vi not in local:
                    local[vi] = len(neigh)
                    neigh.append(vi)
        neighbours.append(np.asarray(neigh, dtype=np.int64))
        row_local.append([np.asarray([local[vi] for vi in sorted(
            row, key=lambda x: (-row[x], int(topo.valence[x]), int(topo.boundary[x]), x))],
            dtype=np.int64) for row in rows])
    return topo, neighbours, row_local, rows_all


def quantized_weights(rows_all):
    from sru.asset.stencil import _quantize_row
    return [[_quantize_row(r) for r in rows] for rows in rows_all]


_STENCIL_CACHE = {}


def cached_stencils(name):
    """同一合成网格的模板在 5 个用例间复用（build_stencils 是纯函数）。"""
    st = _STENCIL_CACHE.get(name)
    if st is None:
        v, q = variants()[name]
        st = build_stencils(v, q)
        _STENCIL_CACHE[name] = st
    return st


def mode1_control_points(vertices, quads):
    """mode=1 全链路：逐片邻域 + 逐片行局部索引 + Q14 权重（整数路径）。"""
    from sru.asset.stencil import _round_div
    ctrl_q = np.rint(np.asarray(vertices, dtype=np.float64) * (1 << 12)).astype(np.int64)
    topo, neighbours, row_local, rows_all = mode1_stencil(vertices, quads)
    qrows = quantized_weights(rows_all)
    P = len(neighbours)
    C = np.zeros((P, 16, 3), dtype=np.int64)
    for p in range(P):
        neigh = neighbours[p]
        for k in range(16):
            row = qrows[p][k]
            ordered = sorted(row.items(), key=lambda kv: (-kv[1], int(topo.valence[kv[0]]),
                                                          int(topo.boundary[kv[0]]), kv[0]))
            acc = np.zeros(3, dtype=np.int64)
            for vi, w in ordered:
                acc += int(w) * ctrl_q[int(vi)]
            C[p, k] = _round_div(acc, 16384)
    return C.reshape(P, 4, 4, 3)


def mode2_control_points(vertices, quads, tmp_path, name="m.sru", st=None):
    """mode=2 全链路：build_stencils -> 写盘(mode=2) -> 读回 -> 整数模板应用。"""
    if st is None:
        st = build_stencils(vertices, quads)
    ctrl_q = np.rint(np.asarray(vertices) * (1 << 12)).astype(np.int64)
    P = st.num_patches
    asset = SruAsset(
        control_points=ctrl_q,
        patch_indices=np.zeros((0, 4, 4), dtype=np.int64),
        patch_basis=np.zeros(P, dtype=np.int8),
        patch_material=np.zeros(P, dtype=np.int32),
        patch_double_sided=np.ones(P, dtype=np.uint8),
        patch_flip=np.zeros(P, dtype=np.uint8),
        patch_texture_slot=np.full(P, -1, dtype=np.int32),
        patch_max_displacement=np.zeros(P, dtype=np.int32),
        materials=[{"category": "test", "color": [200, 200, 200]}],
        stencil_mode=True,
        patch_neighbors=st.patch_neighbors,
        patch_row_template=st.patch_row_template,
        patch_row_local=st.patch_row_local,
        stencil_weights=st.row_template_weights,
        stencil_slots=st.row_template_slots,
        stencil_frac_bits=14,
    )
    path = tmp_path / name
    write_sru(path, asset)
    a2 = read_sru(path)
    assert len(a2.stencil_slots) == len(a2.stencil_weights) > 0
    idx, w, _ = golden.build_stencil_terms(
        a2.patch_neighbors, a2.patch_row_template, a2.patch_row_local, a2.stencil_weights)
    C = golden.apply_stencils(np.asarray(a2.control_points, np.int64), idx, w, 14)
    return C.reshape(P, 4, 4, 3), st, a2


@pytest.mark.parametrize("name", list(variants()))
def test_mode1_mode2_control_points_identical(name, tmp_path):
    v, q = variants()[name]
    C1 = mode1_control_points(v, q)
    C2, st, a2 = mode2_control_points(v, q, tmp_path, name=f"{name}.sru",
                                      st=cached_stencils(name))
    assert C1.shape == C2.shape
    assert np.array_equal(C1, C2), f"{name}: mode=1 与 mode=2 控制点不一致"


@pytest.mark.parametrize("name", list(variants()))
def test_mode2_asset_roundtrip_matches_stencil(name, tmp_path):
    v, q = variants()[name]
    st = cached_stencils(name)
    C_ref = apply_stencils_float(v, st)
    C2, _, _ = mode2_control_points(v, q, tmp_path, name=f"rt_{name}.sru", st=st)
    assert np.max(np.abs(np.rint(C_ref.reshape(-1, 16, 3) * (1 << 12))
                         - C2.reshape(-1, 16, 3))) <= 2


# --------------------------------------------------------------------------- #
# 与模板实现无关的几何检查
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", list(variants()))
def test_patch_corners_are_limit_positions(name):
    v, q = variants()[name]
    st = cached_stencils(name)
    rep = check_patch_geometry(v, q, st)
    assert rep["corner_bad_count"] == 0, rep["corner_bad"]
    assert rep["corner_err_max_mm"] < 5e-3


@pytest.mark.parametrize("name", list(variants()))
def test_patch_area_same_order_as_cage_quad(name):
    v, q = variants()[name]
    st = cached_stencils(name)
    rep = check_patch_geometry(v, q, st)
    assert rep["collapsed_count"] == 0, rep["collapsed"]
    assert rep["area_ratio_min"] > 0.2
    assert rep["area_ratio_max"] < 5.0, rep["inflated"]


def test_limit_position_matches_manual_formula():
    """价 4 的内部顶点：极限位置 = (16V + 4ΣE + ΣD)/36。"""
    v, q = plane(4, 4)
    limit = catmull_clark_limit_positions(v, q)
    vv = q[4]  # 中间某个面
    c = 5  # 内部顶点 (1,1)
    topo = build_topology(v, q)
    n = int(topo.valence[c])
    acc = n * n * v[c]
    diag = 0.0
    for a, b in topo.vertex_edges[c]:
        acc = acc + 4.0 * v[int(b if a == c else a)]
    for fi in topo.vertex_faces[c]:
        f = [int(x) for x in q[fi]]
        diag = diag + v[f[(f.index(c) + 2) % 4]]
    want = (acc + diag) / (n * (n + 5))
    assert np.allclose(limit[c], want)


# --------------------------------------------------------------------------- #
# 自检必须能抓到塌陷（构造一个坏模板）
# --------------------------------------------------------------------------- #


def _fake_stencil_all_rows_same_patch(v, q, shrink=0.0):
    """把每片 16 行都指到同一个笼顶点：面片塌成一点，笼四边面正常。"""
    st = build_stencils(v, q)
    P = st.num_patches
    for p in range(P):
        for k in range(16):
            st.patch_row_template[p, k] = 0
            st.patch_row_local[p][k] = np.zeros(0, dtype=np.int64)
    # 行模板 0 改成只取邻域第 0 个顶点
    st.row_template_weights[0] = np.asarray([16384], dtype=np.int64)
    for p in range(P):
        st.patch_row_local[p] = [np.asarray([0], dtype=np.int64) for _ in range(16)]
    return st


def test_checker_detects_collapsed_patch_and_names_unit():
    v, q = plane(4, 4)
    st = _fake_stencil_all_rows_same_patch(v, q)
    rep = check_patch_geometry(v, q, st, patch_unit=np.zeros(len(q), dtype=np.int64),
                               unit_names=["face_skin_Head_p0"])
    assert rep["collapsed_count"] == len(q)
    nm, pi, ratio = rep["collapsed"][0]
    assert nm == "face_skin_Head_p0"
    assert ratio < 0.2
    assert pi == 0


def test_compile_rejects_collapsed_patches(tmp_path, monkeypatch):
    """编译期自检：模板塌陷时 compile_asset 直接失败并打印单元名/面片号。"""
    import sru.asset.compile as comp
    from sru.asset.cage import CageUnit

    v, q = plane(4, 4)
    unit = CageUnit("face_skin_Head_p0", "脸皮", "face", v, q,
                    v.copy(), np.zeros((0, 3), dtype=np.int64))
    monkeypatch.setattr(comp, "load_units", lambda budget: [unit])

    def fake_build(vertices, quads, crease=None):
        return _fake_stencil_all_rows_same_patch(vertices, quads)

    monkeypatch.setattr(comp, "build_stencils", fake_build)
    with pytest.raises(SystemExit) as ei:
        comp.compile_asset(5000, fit=False, out=None, rig=False)
    msg = str(ei.value)
    assert "face_skin_Head_p0" in msg and "塌陷" in msg


# --------------------------------------------------------------------------- #
# 渲染：贴画面边缘的面片不能被整片丢弃
# --------------------------------------------------------------------------- #


def _render_quad_patch(ctrl, cam, w=120, h=80):
    C = np.asarray(ctrl, dtype=np.float64).reshape(1, 4, 4, 3)
    ctrl_q = np.rint(C.reshape(-1, 3) * (1 << 12)).astype(np.int64)
    index = np.arange(16, dtype=np.int64).reshape(1, 4, 4)
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    return golden.render(ctrl_q, index, "bezier", cam_q)


def bilinear_ctrl(x0, x1, y0, y1, z=0.0):
    """双线性平面升阶成 4×4 Bézier 控制点。"""
    g = np.zeros((4, 4, 3))
    for j in range(4):
        fy = j / 3.0
        for i in range(4):
            fx = i / 3.0
            g[j, i] = [x0 + (x1 - x0) * fx, y0 + (y1 - y0) * fy, z]
    return g


def test_patch_straddling_frame_edge_is_not_discarded():
    """控制点跨出画面右边一半的面片必须仍然画出画面内的那一半。"""
    cam = Camera(width=120, height=80, fov_y_deg=30.0, view=look_at((0, 0, 3), (0, 0, 0)))
    # 视口在 z=0 处约 ±0.24；面片从 x=0.15 伸到 x=0.9，右半部分在画面外
    ctrl = bilinear_ctrl(0.15, 0.9, -0.15, 0.15)
    frame = _render_quad_patch(ctrl, cam)
    covered = np.asarray(frame.depth) != -1
    assert int(covered.sum()) > 0
    # 右半屏应当被覆盖
    assert int(covered[:, 60:].sum()) > 0


def test_patch_covering_whole_frame_is_not_discarded():
    campath = Camera(width=120, height=80, fov_y_deg=30.0, view=look_at((0, 0, 3), (0, 0, 0)))
    ctrl = bilinear_ctrl(-0.9, 0.9, -0.6, 0.6)
    frame = _render_quad_patch(ctrl, campath)
    covered = np.asarray(frame.depth) != -1
    assert int(covered.sum()) > 0.5 * 120 * 80
