"""M2.44：共享边位移（公共边上位移不为 0）的合成测试。

覆盖：
- 两片共边（同向 / 反向）位移后公共边逐位一致；
- 两侧切分等级不同（force_ks）时公共点逐位一致；
- 奇异点：3 片 / 5 片共用一个顶点，顶点样本只有一个值；
- 钉 0 判据：开放边界、折痕、退化边、两侧法线夹角超阈值；
- 边列取样的整数公式对反向是精确互补（t 与 65536−t 读到同一码值）；
- 全部钉 0 时与不传 disp_edge 逐位相同（默认模式不受影响）。
"""

from __future__ import annotations

import numpy as np
import pytest

from sru.core import fill, golden, quantize
from sru.asset.dispedge import (
    REASON_ANGLE, REASON_CREASE, REASON_DEGENERATE, REASON_OK, REASON_OPEN,
    build_edge_table, pack_disp_edge,
)
from sru.asset.stencil import build_stencils
from sru.scene.raster import Camera, look_at


def grid_case(n=4):
    v = np.array([[float(i), float(j), 0.0] for j in range(n) for i in range(n)])
    q = []
    for j in range(n - 1):
        for i in range(n - 1):
            q.append([j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i])
    return v, np.asarray(q, dtype=np.int64)


def prep(asset, cam, edge=None, force_ks=None):
    P = int(asset.num_patches)
    return fill.prepare(
        np.asarray(asset.control_points, dtype=np.int64),
        np.arange(P * 16, dtype=np.int64).reshape(P, 4, 4), "bezier", cam,
        fill.density_from_g(4 * 16, 0), disp_map=asset.disp_map,
        disp_step_q16=np.ones(P, np.int64), disp_edge=edge, force_ks=force_ks)


def stencil_asset(v, q, cam, crease=None):
    st = build_stencils(np.asarray(v, np.float64), np.asarray(q, np.int64), crease=crease)
    ctrl_q = np.rint(np.asarray(v, np.float64) * 4096).astype(np.int64)
    idx, w, _ = golden.build_stencil_terms(st.patch_neighbors, st.patch_row_template,
                                           st.patch_row_local, st.row_template_weights)
    C = golden.apply_stencils(ctrl_q, idx, w, frac_bits=14)
    P = st.num_patches
    return st, ctrl_q, C, P


def make_payload(tab, ramp_mm=6.0, n=17, vertex_mm=None, n_vertices=None):
    """边列：沿规范方向线性变化 −ramp/2 .. +ramp/2 mm；顶点样本默认 0。"""
    E = int(tab["edge_a"].shape[0])
    cols = np.full((E, n), 128, np.uint8)
    lens = np.ones(E, np.int32)
    steps = np.ones(E, np.int32)
    step = max(1, int(np.ceil(ramp_mm * 1e-3 * 65536 / 127.0)))
    t = np.linspace(-0.5, 0.5, n)
    q = np.clip(np.rint(t * ramp_mm * 1e-3 * 65536 / step).astype(np.int64) + 128,
                0, 255).astype(np.uint8)
    for e in range(E):
        if int(tab["edge_reason"][e]) == REASON_OK:
            cols[e] = q
            lens[e] = n
            steps[e] = step
    nv = int(n_vertices if n_vertices is not None else tab["patch_corner_vid"].max() + 1)
    vdisp = np.full(nv, 128, np.uint8)
    vstep = np.ones(nv, np.int32)
    if vertex_mm:
        for vid, mm in vertex_mm.items():
            s = max(1, int(np.ceil(abs(mm) * 1e-3 * 65536 / 127.0)))
            vdisp[int(vid)] = int(np.clip(round(mm * 1e-3 * 65536 / s) + 128, 0, 255))
            vstep[int(vid)] = s
    return pack_disp_edge(tab, cols, lens, steps, vdisp, vstep)


def seam_arrays(prep_obj):
    fill.stitch_prepared(prep_obj)
    assert prep_obj.seam_pairs is not None, "没有公共边配对"
    a, b = prep_obj.seam_pairs
    dev = (np.abs(prep_obj.vx[a] - prep_obj.vx[b])
           + np.abs(prep_obj.vy[a] - prep_obj.vy[b]))
    ddev = np.abs(prep_obj.vd[a] - prep_obj.vd[b])
    return a, b, dev, ddev


def camera():
    return quantize.quantize_camera(
        Camera(width=140, height=110, view=look_at((0.0, -0.4, 5.0), (1.5, 1.5, 0.0))),
        rate=1.0)


def test_shared_edge_bitwise_same():
    v, q = grid_case(4)
    cam = camera()
    st, ctrl_q, C, P = stencil_asset(v, q, cam)
    tab = build_edge_table(q, C.reshape(P, 4, 4, 3), n_vertices=len(v))
    assert tab["stats"]["reason"].get("ok", 0) >= 4
    de = make_payload(tab, ramp_mm=6.0)
    a = type("A", (), {})()
    a.control_points = C.reshape(P * 16, 3)
    a.num_patches = P
    a.disp_map = np.full((P, 64, 64), 128, np.int64)
    p = prep(a, cam, edge=de)
    ii, jj, dev, ddev = seam_arrays(p)
    assert ii.size > 0
    assert dev.max() == 0
    assert ddev.max() == 0
    # 位移确实生效（不是全 0 的空转）
    assert int(np.max(np.abs(p.vd - prep(a, cam, edge=None).vd))) > 0


def test_reverse_shared_edge_reads_same_column():
    """第二片反向绕序：公共边参数方向相反，flip 后必须读到同一码值。"""
    n = 3
    v = np.array([[float(i), float(j), 0.0] for j in range(n) for i in range(n)])
    # 第二片反向：把 [c0,c1,c2,c3] 写成 [c3,c2,c1,c0]
    q = np.array([[0, 1, 4, 3], [4, 3, 0, 1]], dtype=np.int64)
    cam = camera()
    st, ctrl_q, C, P = stencil_asset(v, q, cam)
    tab = build_edge_table(q, C.reshape(P, 4, 4, 3), n_vertices=len(v))
    assert tab["patch_edge_flip"][1].any(), "反向绕序应产生 flip"
    de = make_payload(tab, ramp_mm=8.0)
    a = type("A", (), {})()
    a.control_points = C.reshape(P * 16, 3)
    a.num_patches = P
    a.disp_map = np.full((P, 64, 64), 128, np.int64)
    p = prep(a, cam, edge=de)
    ii, jj, dev, ddev = seam_arrays(p)
    assert dev.max() == 0, "反向共享时公共边裂开"
    assert ddev.max() == 0


def test_different_split_levels_bitwise_same():
    """两侧切分幂次不同（公共点只是子集）时，公共点仍逐位一致。"""
    v, q = grid_case(4)
    cam = camera()
    st, ctrl_q, C, P = stencil_asset(v, q, cam)
    tab = build_edge_table(q, C.reshape(P, 4, 4, 3), n_vertices=len(v))
    de = make_payload(tab, ramp_mm=7.0)
    a = type("A", (), {})()
    a.control_points = C.reshape(P * 16, 3)
    a.num_patches = P
    a.disp_map = np.full((P, 64, 64), 128, np.int64)
    # 同一行相邻两片强制不同幂次
    p = prep(a, cam, edge=de, force_ks={0: (1, 1), 1: (3, 2)})
    ii, jj, dev, ddev = seam_arrays(p)
    assert ii.size > 0
    assert dev.max() == 0
    assert ddev.max() == 0


def _fan(n_quads):
    """n 个四边面共用一个中心顶点 0（中心价 = n），外圈顶点相邻面共用。"""
    v = [[0.0, 0.0, 0.0]]
    ring = []
    for k in range(n_quads):
        ang = 2 * np.pi * k / n_quads
        v.append([np.cos(ang) * 1.0, np.sin(ang) * 1.0, 0.15])
        ring.append(len(v) - 1)
    q = []
    for k in range(n_quads):
        b = len(v)
        ang = 2 * np.pi * (k + 0.5) / n_quads
        v.append([np.cos(ang) * 1.9, np.sin(ang) * 1.9, 0.35])
        q.append([0, ring[k], b, ring[(k + 1) % n_quads]])
    return np.asarray(v, np.float64), np.asarray(q, np.int64)


@pytest.mark.parametrize("n_quads", [3, 5])
def test_singular_vertex_one_sample(n_quads):
    v, q = _fan(n_quads)
    cam = quantize.quantize_camera(
        Camera(width=140, height=110, view=look_at((0.0, -0.4, 4.0), (0.0, 0.0, 0.0))),
        rate=1.0)
    st, ctrl_q, C, P = stencil_asset(v, q, cam)
    tab = build_edge_table(q, C.reshape(P, 4, 4, 3), n_vertices=len(v), angle_thresh_deg=80.0)
    de = make_payload(tab, ramp_mm=5.0, vertex_mm={0: 5.0}, n_vertices=len(v))
    a = type("A", (), {})()
    a.control_points = C.reshape(P * 16, 3)
    a.num_patches = P
    a.disp_map = np.full((P, 64, 64), 128, np.int64)
    p = prep(a, cam, edge=de)
    ii, jj, dev, ddev = seam_arrays(p)
    assert ii.size > 0
    assert dev.max() == 0
    assert ddev.max() == 0
    # 中心顶点在所有片上必须是同一个位置
    lut = fill._CORNER_LUT
    cen = []
    for i in range(p.n_vertices):
        if p.vu[i] in (0, 65536) and p.vv[i] in (0, 65536):
            ci = int(lut[int(p.vu[i] >= 65535), int(p.vv[i] >= 65535)])
            if int(de["patch_corner_vid"][p.vpatch[i], ci]) == 0:
                cen.append(i)
    xy = {(int(p.vx[i]), int(p.vy[i]), int(p.vd[i])) for i in cen}
    assert len(xy) == 1, "奇异点处的角点位置不唯一"


def test_q16_complement_is_exact():
    """反向共用：N/2^D 与 (2^D−N)/2^D 的 Q16 取整必须精确互补，
    这样 flip 侧算出的 t_col = 65536 − t 与原侧完全相同。"""
    for D in range(1, 13):
        N = np.arange(0, (1 << D) + 1, dtype=np.int64)
        half = np.int64(1 << (D - 1))
        t1 = (N * 65536 + half) >> D
        t2 = (((1 << D) - N) * 65536 + half) >> D
        assert np.array_equal(65536 - t2, t1)


def test_pin_criteria():
    # 开放边界
    v = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    q = np.array([[0, 1, 2, 3]], np.int64)
    tab = build_edge_table(q, None, n_vertices=4)
    assert np.all(tab["edge_reason"] == REASON_OPEN)
    # 折痕
    v2 = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                   [0, 2, 0], [1, 2, 0]])
    q2 = np.array([[0, 1, 2, 3], [3, 2, 5, 4]], np.int64)
    tab2 = build_edge_table(q2, None, n_vertices=6,
                            crease_edges=np.array([[2, 3]], np.int64))
    shared = np.nonzero(tab2["edge_reason"] == REASON_CREASE)[0]
    assert shared.size == 1
    # 退化边（四边面 [a,b,c,c]）
    q3 = np.array([[0, 1, 2, 2]], np.int64)
    tab3 = build_edge_table(q3, None, n_vertices=3)
    assert np.any(tab3["edge_reason"] == REASON_DEGENERATE)
    # 90° 折角 > 45° -> 钉 0；20° -> 共享
    def folded(deg):
        th = np.radians(deg)
        return np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                         [1 + np.cos(th), 0, np.sin(th)],
                         [1 + np.cos(th), 1, np.sin(th)]])
    for deg, want in ((90.0, REASON_ANGLE), (20.0, REASON_OK)):
        vv = folded(deg)
        qq = np.array([[0, 1, 2, 3], [1, 4, 5, 2]], np.int64)
        tt = build_edge_table(qq, None, n_vertices=6, angle_thresh_deg=45.0,
                              vertices=vv)
        e = np.nonzero((tt["edge_reason"] == REASON_OK)
                       | (tt["edge_reason"] == REASON_ANGLE))[0]
        # 共享的那条边（顶点 1-2）
        shared = [int(x) for x in e
                  if set(tt["edge_a"][x].tolist()) == {1, 2}]
        assert shared
        assert tt["edge_reason"][shared[0]] == want


def test_all_pinned_matches_default_bitwise():
    """边全部钉 0 时，传入 disp_edge 与不传逐位相同。"""
    v, q = grid_case(4)
    cam = camera()
    st, ctrl_q, C, P = stencil_asset(v, q, cam)
    tab = build_edge_table(q, C.reshape(P, 4, 4, 3), n_vertices=len(v))
    # 人为把所有边钉 0（模拟全开放/全折痕）
    tab_pin = dict(tab)
    tab_pin["patch_edge_id"] = -np.ones_like(tab["patch_edge_id"])
    de = make_payload(tab_pin)
    a = type("A", (), {})()
    a.control_points = C.reshape(P * 16, 3)
    a.num_patches = P
    a.disp_map = np.full((P, 64, 64), 128, np.int64)
    p0 = prep(a, cam, edge=None)
    p1 = prep(a, cam, edge=de)
    assert np.array_equal(p0.vx, p1.vx)
    assert np.array_equal(p0.vy, p1.vy)
    assert np.array_equal(p0.vd, p1.vd)


def test_owner_is_first_arrived_patch(monkeypatch):
    """公共点的位置取最先到达的一侧算出的值：提交顺序反过来，属主跟着换。"""
    n = 4
    # 弯曲的网格：相邻面片在公共边上的法线不同，两侧各自算出的位置才会不一样
    v = np.array([[float(i), float(j), 0.35 * np.sin(1.3 * i + 0.4) * np.cos(0.9 * j)]
                  for j in range(n) for i in range(n)])
    _, q = grid_case(n)
    cam = camera()
    st, ctrl_q, C, P = stencil_asset(v, q, cam)
    tab = build_edge_table(q, C.reshape(P, 4, 4, 3), n_vertices=len(v))
    de = make_payload(tab, ramp_mm=60.0, vertex_mm={5: 25.0, 6: -25.0})
    ctrl = C.reshape(P * 16, 3)
    index = np.arange(P * 16, dtype=np.int64).reshape(P, 4, 4)

    def run(order, owner=True):
        if not owner:
            monkeypatch.setattr(fill, "_shared_edge_stitch_positions", lambda prep, de: {})
        p = fill.prepare(ctrl, index, "bezier", cam, fill.density_from_g(4 * 16, 0),
                         disp_map=np.full((P, 64, 64), 128, np.int64),
                         disp_step_q16=np.ones(P, np.int64), disp_edge=de, order=order)
        monkeypatch.undo()
        return p

    fwd = np.arange(P, dtype=np.int64)
    rev = fwd[::-1].copy()
    differ = 0
    for order in (fwd, rev):
        raw = run(order, owner=False)
        p = run(order)
        a, b, dev, ddev = seam_arrays(p)
        assert a.size > 0 and dev.max() == 0 and ddev.max() == 0
        assert np.array_equal(raw.vpatch, p.vpatch) and np.array_equal(raw.vsub, p.vsub)
        # 每一对公共点：取子片先到（`vsub` 小）的那个顶点自己算出的位置
        first = np.where(p.vsub[a] <= p.vsub[b], a, b)
        both = np.concatenate([a, b])
        own = np.concatenate([first, first])
        # 角点可能被第三个更早的面片占有，只核对边上的点
        edge_only = ~(((p.vu[both] <= 0) | (p.vu[both] >= 65535))
                      & ((p.vv[both] <= 0) | (p.vv[both] >= 65535)))
        both, own = both[edge_only], own[edge_only]
        assert both.size > 0
        assert np.array_equal(p.vx[both], raw.vx[own])
        assert np.array_equal(p.vy[both], raw.vy[own])
        assert np.array_equal(p.vd[both], raw.vd[own])
        differ += int(np.count_nonzero((raw.vx[a] != raw.vx[b]) | (raw.vy[a] != raw.vy[b])
                                       | (raw.vd[a] != raw.vd[b])))
    assert differ > 0, "两侧各自算出的位置全都相同，这条测试分不出属主"
    # 两种提交顺序下，同一条边的属主确实换了：最终位置不全相同
    pf, pr = run(fwd), run(rev)
    key_f = {(int(pf.vpatch[i]), int(pf.vu[i]), int(pf.vv[i])): (int(pf.vx[i]), int(pf.vy[i]), int(pf.vd[i]))
             for i in range(pf.n_vertices)}
    key_r = {(int(pr.vpatch[i]), int(pr.vu[i]), int(pr.vv[i])): (int(pr.vx[i]), int(pr.vy[i]), int(pr.vd[i]))
             for i in range(pr.n_vertices)}
    assert key_f.keys() == key_r.keys()
    assert any(key_f[k] != key_r[k] for k in key_f)


@pytest.mark.parametrize("force_ks,reverse", [
    (None, False), (None, True),
    ({0: (1, 1), 1: (3, 2), 4: (2, 3)}, False),
    ({0: (3, 3), 1: (1, 2), 5: (2, 1)}, True),
])
def test_owner_stream_model_matches_golden(monkeypatch, force_ks, reverse):
    """流式的属主复制（硬件定义，`owner_stream.fix_positions`）与金模型逐顶点相同。"""
    from sru.core import owner_stream

    n = 4
    v = np.array([[float(i), float(j), 0.35 * np.sin(1.3 * i + 0.4) * np.cos(0.9 * j)]
                  for j in range(n) for i in range(n)])
    _, q = grid_case(n)
    cam = camera()
    st, ctrl_q, C, P = stencil_asset(v, q, cam)
    tab = build_edge_table(q, C.reshape(P, 4, 4, 3), n_vertices=len(v))
    de = make_payload(tab, ramp_mm=60.0, vertex_mm={5: 25.0, 6: -25.0, 9: 12.0})
    ctrl = C.reshape(P * 16, 3)
    index = np.arange(P * 16, dtype=np.int64).reshape(P, 4, 4)
    order = np.arange(P, dtype=np.int64)[::-1].copy() if reverse else None

    def run(owner):
        if not owner:
            monkeypatch.setattr(fill, "_shared_edge_stitch_positions", lambda prep, de: {})
        p = fill.prepare(ctrl, index, "bezier", cam, fill.density_from_g(4 * 16, 0),
                         disp_map=np.full((P, 64, 64), 128, np.int64),
                         disp_step_q16=np.ones(P, np.int64), disp_edge=de, order=order,
                         force_ks=force_ks)
        monkeypatch.undo()
        return p

    gold = run(True)
    raw = run(False)
    assert not (np.array_equal(raw.vx, gold.vx) and np.array_equal(raw.vy, gold.vy)
                and np.array_equal(raw.vd, gold.vd)), "金模型没有改写任何顶点，测不出东西"
    stats = owner_stream.fix_positions(raw, de)
    assert np.array_equal(raw.vx, gold.vx)
    assert np.array_equal(raw.vy, gold.vy)
    assert np.array_equal(raw.vd, gold.vd)
    assert stats["edge_changed"] + stats["corner_changed"] > 0
