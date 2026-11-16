"""嘴唇外圈压到脸皮下面（underlap_boundary）：边界外扩 + 下沉，远处的边界不动。"""
import numpy as np

from sru.asset import gridcage as gc


def _annulus(n_theta=48, n_rings=4, r_inner=0.3, r_outer=1.0, z=0.0):
    """带圆孔的圆片（环带）：外圈 r_outer 与「平面孔」重合，内圈 r_inner 是另一个孔。"""
    r = np.linspace(r_inner, r_outer, n_rings + 1)
    th = np.arange(n_theta) * 2.0 * np.pi / n_theta
    v = np.stack([
        (r[:, None] * np.cos(th)[None, :]).reshape(-1),
        (r[:, None] * np.sin(th)[None, :]).reshape(-1),
        np.full(n_rings + 1, z * 1.0).repeat(n_theta),
    ], axis=1)
    q = []
    for j in range(n_rings):
        for i in range(n_theta):
            i2 = (i + 1) % n_theta
            a = j * n_theta + i
            b = j * n_theta + i2
            c = (j + 1) * n_theta + i2
            d = (j + 1) * n_theta + i
            q.append([a, d, c, b])
    return v, np.asarray(q, dtype=np.int64), r


def test_underlap_moves_coincident_outer_ring_out_and_down():
    n_theta, n_rings, r_in, r_out = 48, 4, 0.3, 1.0
    width, depth, tol = 0.05, 0.02, 0.01
    v, q, rings = _annulus(n_theta, n_rings, r_in, r_out)
    # 另一个单元的边界 = 平面孔的外圈，与圆片外圈重合
    th = np.arange(n_theta) * 2.0 * np.pi / n_theta
    other = np.stack([r_out * np.cos(th), r_out * np.sin(th), np.zeros(n_theta)], axis=1)

    out, moved = gc.underlap_boundary(v, q, other, width, depth, tol)
    assert moved == n_theta
    # 外圈：半径 +width，z -depth
    outer = out[n_rings * n_theta:(n_rings + 1) * n_theta]
    rad = np.linalg.norm(outer[:, :2], axis=1)
    assert np.allclose(rad, r_out + width, atol=1e-9)
    assert np.allclose(outer[:, 2], -depth, atol=1e-12)
    # 内圈（离 other 远的小孔）与中间各圈原样不动
    inner = out[:n_theta]
    assert np.array_equal(inner, v[:n_theta])
    assert np.array_equal(out[n_theta:n_rings * n_theta],
                          v[n_theta:n_rings * n_theta])
    # 原数组不被修改
    assert np.allclose(v[n_rings * n_theta:, 2], 0.0)


def test_underlap_zero_width_and_depth_is_noop():
    v, q, _ = _annulus()
    th = np.arange(48) * 2.0 * np.pi / 48
    other = np.stack([np.cos(th), np.sin(th), np.zeros(48)], axis=1)
    out, moved = gc.underlap_boundary(v, q, other, 0.0, 0.0, 0.01)
    assert moved == 0
    assert np.array_equal(out, v)


def test_underlap_ignores_boundaries_far_from_other():
    v, q, _ = _annulus()
    # 参考边界离得很远：不应有顶点被选中
    other = np.array([[5.0, 0.0, 0.0], [5.1, 0.0, 0.0]])
    out, moved = gc.underlap_boundary(v, q, other, 0.05, 0.02, 0.01)
    assert moved == 0
    assert np.array_equal(out, v)


def _notched_sheet(apex=0.75):
    """上边界带一个凹口的长片：凹口底部比它内侧那一行还低（嘴唇人中的情形）。"""
    nx, ny = 7, 4
    xs = np.linspace(-3.0, 3.0, nx)
    ys = np.array([0.0, 0.5, 0.8])
    top = np.array([1.2, 1.2, 1.0, apex, 1.0, 1.2, 1.2])
    v = []
    for j in range(ny):
        for i in range(nx):
            y = top[i] if j == ny - 1 else ys[j]
            v.append([xs[i], y, 0.0])
    v = np.asarray(v, dtype=np.float64)
    q = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            b = a + 1
            c = a + nx + 1
            d = a + nx
            q.append([a, d, c, b])
    return v, np.asarray(q, dtype=np.int64), nx, ny


def test_underlap_at_notch_moves_apex_out_of_the_notch():
    """凹口底部的内层点比边界点高，外扩方向不能退化成沿边界（把凹口拉宽）。

    上边界的凹口底部（apex）比它内侧那一行只低 0.05，所以「离开非边界邻点平均位置」
    几乎指向 -y；正确的方向是相邻两条边界边的外法线平均，即离开凹口、朝 +y。
    """
    v, q, nx, ny = _notched_sheet(apex=0.75)
    width, depth, tol = 0.05, 0.0, 0.01
    other = v[(ny - 1) * nx:(ny - 1) * nx + nx]     # 上边界自己
    out, moved = gc.underlap_boundary(v, q, other, width, depth, tol)
    assert moved == nx
    apex = (ny - 1) * nx + nx // 2
    d = out[apex] - v[apex]
    assert d[1] > 0.9 * width, d
    assert abs(d[0]) < 0.2 * width, d
    # 凹口两侧的上边界点也向外
    assert out[(ny - 1) * nx + 2][1] > v[(ny - 1) * nx + 2][1] + 0.9 * width
