"""四边网格弦收缩（sru/asset/quadsimp.py）的合成测试。"""
import numpy as np

from sru.asset import quadsimp as qs


def _grid(nx, ny, fn=None, skip=None):
    """(nx+1)×(ny+1) 个顶点的规则四边网格；返回顶点、四边面、对应的三角形。"""
    xs, ys = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1), indexing="ij")
    v = np.stack([xs.ravel() * 0.01, ys.ravel() * 0.01, np.zeros(xs.size)], 1)
    if fn is not None:
        v = fn(v)
    idx = lambda i, j: i * (ny + 1) + j
    quads = []
    for i in range(nx):
        for j in range(ny):
            if skip is not None and skip(i, j):
                continue
            quads.append([idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)])
    quads = np.array(quads)
    tris = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    return v, quads, tris


def _boundary_vertices(quads, n):
    e = np.sort(np.stack([quads, np.roll(quads, -1, 1)], 2).reshape(-1, 2), 1)
    k, c = np.unique(e[:, 0] * n + e[:, 1], return_counts=True)
    b = k[c == 1]
    return np.unique(np.concatenate([b // n, b % n]))


def test_plane_stays_pure_quad_and_keeps_outline():
    v, q, t = _grid(12, 10)
    m = qs.build_mesh(v, t, q, np.zeros((0, 3), int))
    before = qs.mesh_stats(m)
    qs.simplify(m, 40)
    st = qs.mesh_stats(m)
    assert st["tris"] == 0 and st["vertices"] <= 45
    assert st["euler"] == before["euler"] == 1
    # 四个角还在，外轮廓仍是原来的矩形
    for c in ([0, 0], [0.12, 0], [0, 0.10], [0.12, 0.10]):
        assert np.min(np.linalg.norm(m.v[:, :2] - c, axis=1)) < 1e-9
    b = _boundary_vertices(m.quads, len(m.v))
    p = m.v[b]
    on_edge = (np.isclose(p[:, 0], 0) | np.isclose(p[:, 0], 0.12) |
               np.isclose(p[:, 1], 0) | np.isclose(p[:, 1], 0.10))
    assert on_edge.all()
    assert np.abs(m.v[:, 2]).max() < 1e-9


def test_slit_is_not_glued():
    # 中间一列面从底边起缺掉一半：一条缺口
    v, q, t = _grid(9, 12, skip=lambda i, j: i == 4 and j < 7)
    m = qs.build_mesh(v, t, q, np.zeros((0, 3), int))
    before = qs.mesh_stats(m)
    qs.simplify(m, 40)
    st = qs.mesh_stats(m)
    assert st["euler"] == before["euler"]
    assert st["nonmanifold_edges"] == 0 and st["boundary_pinch"] == 0
    # 缺口两侧的面仍然不相连：缺口中线上不应出现被面覆盖的点
    mid_x = 0.045
    for f in m.quads:
        p = m.v[f]
        if p[:, 1].max() < 0.06:
            assert not (p[:, 0].min() < mid_x - 1e-9 and p[:, 0].max() > mid_x + 1e-9)


def test_tapered_curl_keeps_tip_and_stays_close():
    # 一条卷曲、末端收尖的发带：宽 3 格、长 40 格
    def shape(v):
        s = v[:, 1] / 0.40
        w = (v[:, 0] - 0.015) * (1.0 - 0.95 * s)
        ang = 2.5 * s
        r = 0.08
        return np.stack([w, r * np.sin(ang), r * (1 - np.cos(ang))], 1)
    v, q, t = _grid(3, 40, fn=shape)
    tip = v[np.argmax(v[:, 1] * 0 + np.arange(len(v)) % 41 == 40)]
    m = qs.build_mesh(v, t, q, np.zeros((0, 3), int))
    qs.simplify(m, 36)
    qs.fit_limit_to_surface(m)
    r = qs.residual_to_original(m)
    assert qs.mesh_stats(m)["tris"] == 0
    assert r["p95_mm"] < 1.5, r
    ends = v[[40, 81, 122, 163]]            # 发梢一排四个原顶点
    for e in ends[[0, -1]]:
        assert np.min(np.linalg.norm(m.v - e, axis=1)) < 2e-3


def test_polar_grid_collapses():
    rings, spokes = 8, 16
    v = [[0.0, 0.0, 0.0]]
    for r in range(1, rings + 1):
        for s in range(spokes):
            a = 2 * np.pi * s / spokes
            v.append([0.01 * r * np.cos(a), 0.01 * r * np.sin(a), -0.0004 * r * r])
    v = np.array(v)
    idx = lambda r, s: 1 + (r - 1) * spokes + s % spokes
    quads, tris = [], []
    for s in range(spokes):
        tris.append([0, idx(1, s), idx(1, s + 1)])
        for r in range(1, rings):
            quads.append([idx(r, s), idx(r + 1, s), idx(r + 1, s + 1), idx(r, s + 1)])
    quads, tris = np.array(quads), np.array(tris)
    all_t = np.concatenate([tris, quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    m = qs.build_mesh(v, all_t, quads, tris)
    before = qs.mesh_stats(m)
    qs.simplify(m, 40)
    st = qs.mesh_stats(m)
    assert st["euler"] == before["euler"]
    assert st["vertices"] < before["vertices"] // 2
    assert st["nonmanifold_edges"] == 0


def test_two_overlapping_layers_do_not_interact():
    v1, q1, t1 = _grid(8, 8)
    v2, q2, t2 = _grid(8, 8, fn=lambda v: v + [0.003, 0.002, 0.0005])
    n = len(v1)
    v = np.concatenate([v1, v2]); q = np.concatenate([q1, q2 + n]); t = np.concatenate([t1, t2 + n])
    m = qs.build_mesh(v, t, q, np.zeros((0, 3), int))
    qs.simplify(m, 50)
    qs.fit_limit_to_surface(m)
    # 每个笼顶点代表的原顶点都来自同一层
    for r in m.reps:
        assert (r < n).all() or (r >= n).all()
    z = m.v[:, 2]
    assert np.all((np.abs(z) < 1e-6) | (np.abs(z - 0.0005) < 1e-6))


def test_triangles_are_removed_through_chords():
    v, q, t = _grid(8, 8)
    # 把一个四边面拆回两个三角形，模拟配对失败的零星三角形
    keep = np.ones(len(q), bool); keep[27] = False
    left = np.array([q[27][[0, 1, 2]], q[27][[0, 2, 3]]])
    m = qs.build_mesh(v, t, q[keep], left)
    qs.simplify(m, 60)
    st = qs.mesh_stats(m)
    assert st["tris"] == 0 and st["euler"] == 1


def test_group_budget_goes_to_the_curved_part():
    flat_v, flat_q, flat_t = _grid(10, 10)
    def bend(v):
        a = v[:, 1] / 0.10 * 3.0
        return np.stack([v[:, 0], 0.03 * np.sin(a), 0.03 * (1 - np.cos(a))], 1)
    cur_v, cur_q, cur_t = _grid(10, 10, fn=bend)
    a = qs.build_mesh(flat_v, flat_t, flat_q, np.zeros((0, 3), int))
    b = qs.build_mesh(cur_v, cur_t, cur_q, np.zeros((0, 3), int))
    hist = []
    qs.simplify_group([a, b], 80, history=hist)
    na, nb = qs.mesh_stats(a)["vertices"], qs.mesh_stats(b)["vertices"]
    assert na + nb <= 80
    assert nb > na                       # 弯的那片留下更多控制点
    assert [h[1] for h in hist] == sorted([h[1] for h in hist], reverse=True)


def test_deterministic():
    v, q, t = _grid(10, 9, fn=lambda v: v + np.stack([0 * v[:, 0], 0 * v[:, 0], 0.5 * v[:, 0] ** 2], 1))
    out = []
    for _ in range(2):
        m = qs.build_mesh(v, t, q, np.zeros((0, 3), int))
        qs.simplify(m, 30)
        out.append((m.v.copy(), m.quads.copy()))
    assert np.array_equal(out[0][0], out[1][0]) and np.array_equal(out[0][1], out[1][1])


def test_group_floor_also_holds_while_removing_triangles():
    # 一片全是三角形的平板：没有下限时消三角形阶段会把它削到只剩几个点
    v, q, t = _grid(8, 8)
    a = qs.build_mesh(v, t, np.zeros((0, 4), int), t)
    qs.simplify_group([a], 10, floors=[40])
    assert qs.mesh_stats(a)["vertices"] >= 40
    b = qs.build_mesh(v, t, np.zeros((0, 4), int), t)
    qs.simplify_group([b], 10)
    assert qs.mesh_stats(b)["vertices"] < 40


def test_folded_quads_keep_their_ring_order():
    # 拧过去的四边面：按环绕顺序走的周长（约 4.0）比把对角线当边走（约 2.3）还长。
    # 顶点顺序必须原样保留，否则对角线被当成边，和邻面对不上，拓扑就变了
    # （荷叶边上实测欧拉示性数从 0 变成 -38，收缩卡死）。
    v = np.array([[0, 0, 0], [1, 0, 0], [0.1, 0.1, 0], [1.1, 0.1, 0],
                  [0.1, 1, 0], [1.1, 1, 0]], float)
    q = np.array([[0, 1, 2, 3], [3, 2, 5, 4]])
    t = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    m = qs.build_mesh(v, t, q, np.zeros((0, 3), int))
    assert np.array_equal(m.quads, q)
    assert qs.mesh_stats(m)["euler"] == 1


def test_group_stops_at_max_tau():
    def bend(v):
        a = v[:, 1] / 0.10 * 3.0
        return np.stack([v[:, 0], 0.03 * np.sin(a), 0.03 * (1 - np.cos(a))], 1)
    v, q, t = _grid(10, 10, fn=bend)
    a = qs.build_mesh(v, t, q, np.zeros((0, 3), int))
    tau = qs.simplify_group([a], 8, max_tau=1e-4)
    capped = qs.mesh_stats(a)["vertices"]
    b = qs.build_mesh(v, t, q, np.zeros((0, 3), int))
    qs.simplify_group([b], 8)
    assert tau <= 1e-4 and capped > qs.mesh_stats(b)["vertices"]


def _roof(nx=12, ny=10):
    """一张沿 x = 0.06 这条线折成 90° 的网格（屋脊）。"""
    def fold(v):
        x = v[:, 0]
        z = np.where(x > 0.06, x - 0.06, 0.0)
        xx = np.where(x > 0.06, 0.06, x)
        return np.stack([xx, v[:, 1], z], 1)
    return _grid(nx, ny, fn=fold)


def test_detect_creases_finds_the_fold_only():
    v, q, t = _roof()
    cr = qs.detect_creases(v, t, angle_deg=50.0)
    assert len(cr) == 10                              # 屋脊上的 10 条边
    assert np.allclose(v[cr.ravel()][:, 0], 0.06) and np.allclose(v[cr.ravel()][:, 2], 0.0)
    flat_v, _, flat_t = _grid(6, 6)
    assert len(qs.detect_creases(flat_v, flat_t)) == 0


def test_crease_line_survives_simplification_and_stays_sharp():
    v, q, t = _roof()
    cr = qs.detect_creases(v, t)
    m = qs.build_mesh(v, t, q, np.zeros((0, 3), int), crease=cr)
    qs.simplify(m, 20)
    qs.fit_limit_to_surface(m)
    st = qs.mesh_stats(m)
    assert st["vertices"] <= 24 and st["euler"] == 1
    # 折痕还在，仍是网格的边，并且从一头连到另一头
    assert len(m.crease) >= 1
    n = len(m.v)
    edges = set(map(tuple, np.sort(np.stack([m.quads, np.roll(m.quads, -1, 1)], 2).reshape(-1, 2), 1).tolist()))
    assert all(tuple(e) in edges for e in m.crease.tolist())
    on = np.unique(m.crease)
    assert np.allclose(m.v[on][:, 0], 0.06, atol=1e-9) and np.allclose(m.v[on][:, 2], 0.0, atol=1e-9)
    assert np.isclose(m.v[on][:, 1].min(), 0.0) and np.isclose(m.v[on][:, 1].max(), 0.10)
    # 折痕两侧各是一张平面：有折痕时曲面贴着原网格，没有折痕时屋脊被抹圆
    r_sharp = qs.residual_to_original(m)
    m2 = qs.build_mesh(v, t, q, np.zeros((0, 3), int))
    qs.simplify(m2, 20)
    qs.fit_limit_to_surface(m2)
    r_round = qs.residual_to_original(m2)
    assert r_sharp["max_mm"] < 0.05, r_sharp
    assert r_round["max_mm"] > 10 * max(r_sharp["max_mm"], 0.01), (r_round, r_sharp)


def test_parallel_creases_are_not_glued():
    # 一条窄台阶：两条平行折痕之间只有一格宽，不能被抽成一条
    def step(v):
        x = v[:, 0]
        z = np.clip(x - 0.05, 0.0, 0.01)
        xx = np.where(x > 0.06, x - 0.01, np.where(x > 0.05, 0.05, x))
        return np.stack([xx, v[:, 1], z], 1)
    v, q, t = _grid(11, 8, fn=step)
    cr = qs.detect_creases(v, t)
    assert len(cr) == 16
    m = qs.build_mesh(v, t, q, np.zeros((0, 3), int), crease=cr)
    qs.simplify(m, 12)
    on = np.unique(m.crease)
    z = np.round(m.v[on][:, 2], 6)
    assert set(z.tolist()) == {0.0, 0.01}             # 上下两条折痕都还在
    assert qs.residual_to_original(m)["max_mm"] < 0.05
