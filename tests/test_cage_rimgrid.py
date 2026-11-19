"""M2.25：环形褶带网格（rim_grid）与薄片网格空格子的处理。"""
import numpy as np

from sru.asset import gridcage as gc


def _quad_areas(v, q):
    p = v[q]
    return 0.5 * np.linalg.norm(np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]), axis=1)


def _double_frill(n=48, rings=5, waves=6):
    """正反两层的环形褶带：两层各有自己的根部一圈（半径 1），共用外缘一圈（半径 2，带波浪）。"""
    th = np.arange(n) * 2.0 * np.pi / n
    verts, idx = [], {}

    def add(layer, k):
        r = 1.0 + k / (rings - 1)
        amp = 0.15 * (k / (rings - 1))
        z = amp * np.sin(waves * th) + (0.02 if layer == 0 else -0.02) * (1.0 - k / (rings - 1))
        start = len(verts)
        verts.extend(np.stack([r * np.cos(th), r * np.sin(th), z], axis=1).tolist())
        idx[(layer, k)] = start
    for k in range(rings):
        add(0, k)
    for k in range(rings - 1):
        add(1, k)
    idx[(1, rings - 1)] = idx[(0, rings - 1)]
    tris = []
    for layer in (0, 1):
        for k in range(rings - 1):
            a0, b0 = idx[(layer, k)], idx[(layer, k + 1)]
            for i in range(n):
                j = (i + 1) % n
                quad = [a0 + i, a0 + j, b0 + j, b0 + i]
                if layer == 1:
                    quad = quad[::-1]
                tris.append([quad[0], quad[1], quad[2]])
                tris.append([quad[0], quad[2], quad[3]])
    return np.asarray(verts, np.float64), np.asarray(tris, np.int64)


def test_rim_grid_three_rows_with_creased_outer_edge():
    v, t = _double_frill()
    g = gc.rim_grid(v, t, 72)
    assert g is not None and g.note == "rim"
    n = g.n
    assert g.vertices.shape == (3 * n, 3) and g.quads.shape == (2 * n, 4)
    assert _quad_areas(g.vertices, g.quads).min() > 1e-4
    # 两行根部在半径 1 的圈上，中间一行（折痕）的极限曲线在外缘（半径 2）上
    for row in (g.vertices[:n], g.vertices[2 * n:]):
        assert np.abs(np.linalg.norm(row[:, :2], axis=1) - 1.0).max() < 0.02
    f = g.vertices[n:2 * n]
    lim = (np.roll(f, 1, axis=0) + 4.0 * f + np.roll(f, -1, axis=0)) / 6.0
    assert np.abs(np.linalg.norm(lim[:, :2], axis=1) - 2.0).max() < 0.03
    # 外缘的波浪保住了（每个波只有 4 列，取样点不一定正好在峰顶）
    assert np.ptp(lim[:, 2]) > 0.18
    # 折痕正好是中间一行的一圈边
    assert g.crease.shape == (n, 2)
    assert set(g.crease.ravel().tolist()) == set(range(n, 2 * n))
    # 每列上下对应：根部点与外缘点的极角差不超过一格多一点
    ang = lambda p: np.arctan2(p[:, 1], p[:, 0])
    d = np.angle(np.exp(1j * (ang(g.vertices[:n]) - ang(lim))))
    assert np.abs(d).max() < 2.5 * 2.0 * np.pi / n


def test_rim_grid_needs_two_boundary_loops():
    # 一张开放的平面网格只有一圈边界
    xs, ys = np.meshgrid(np.arange(6.0), np.arange(6.0))
    v = np.stack([xs.ravel(), ys.ravel(), np.zeros(36)], axis=1)
    t = []
    for j in range(5):
        for i in range(5):
            a = j * 6 + i
            t += [[a, a + 1, a + 7], [a, a + 7, a + 6]]
    assert gc.rim_grid(v, np.asarray(t), 60) is None


def test_sheet_grid_has_no_collapsed_cells_when_bins_are_empty():
    # 一条只有两排顶点的长带，网格目标比顶点密：中间的格子没有顶点落进去
    n = 40
    x = np.linspace(0.0, 1.0, n)
    v = np.concatenate([np.stack([x, np.zeros(n), 0.02 * np.sin(12 * x)], axis=1),
                        np.stack([x, np.full(n, 0.2), 0.02 * np.sin(12 * x)], axis=1)])
    t = []
    for i in range(n - 1):
        t += [[i, i + 1, n + i + 1], [i, n + i + 1, n + i]]
    g = gc.sheet_grid(v, np.asarray(t, np.int64), 120)
    assert g is not None
    assert _quad_areas(np.asarray(g.vertices), np.asarray(g.quads)).min() > 1e-7
    _, q2, stats = gc.clean_cage_topology(g.vertices, g.quads)
    assert stats["degenerate_quads_removed"] == 0 and len(q2) == len(g.quads)
