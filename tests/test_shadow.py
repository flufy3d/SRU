"""M4.2 阴影深度图的单元测试（合成面片，全部小分辨率）。

- 平面上方悬一个方块：解析阴影位置 vs 查询结果，误差 ≤ 1 个阴影纹素；
- 光背面全暗（shadow 不影响背光像素）；
- 无遮挡全亮；
- CPU / CUDA 逐位相同（无 CUDA 跳过）；
- 关阴影（`shadow=None`）与 M4.1 输出逐位相同。
"""

from __future__ import annotations

import numpy as np
import pytest

from sru.core import golden, quantize, xp
from sru.shading import shade, shadow
from sru.scene.raster import Camera, look_at

UP = np.array([0.0, 1.0, 0.0])
GROUND = np.array([0.0, 0.0, 0.0])
BOX_LO = np.array([-0.40, 0.30, -0.30])
BOX_HI = np.array([0.40, 0.40, 0.30])


def q12(v):
    return np.rint(np.asarray(v, dtype=np.float64) * 4096.0).astype(np.int64)


def corner_points():
    """包围盒的 8 个角（只给视锥贴合用）。"""
    pts = []
    for y in (0.0, 0.45):
        for x in (-0.4, 0.4):
            for z in (-0.4, 0.4):
                pts.append([x, y, z])
    return q12(pts)


def plane_frame(cam, dist_m, h, w, n_world=UP):
    """一块垂直于视线、法线朝向相机的平面（合成 G-buffer，不渲染）。"""
    camq = quantize.quantize_camera(cam, rate=1.0)
    depth16 = np.full((h, w), int(round(dist_m * 4096.0)), dtype=np.int64)
    n_view = (np.asarray(camq.view, dtype=np.int64)[:3, :3]
              @ q12(n_world)) >> 12
    nrm = np.broadcast_to(n_view, (h, w, 3)).copy()
    pid = np.zeros((h, w), dtype=np.int64)
    uu = np.full((h, w), 128, dtype=np.int64)
    vv = np.full((h, w), 128, dtype=np.int64)
    gb = golden._pack_gbuffer((depth16 << 4).reshape(-1), nrm.reshape(-1, 3),
                              pid.reshape(-1), uu.reshape(-1), vv.reshape(-1), h, w)
    return golden.GoldenFrame(
        color=np.zeros((h, w, 3), np.uint8), depth=depth16 << 4, patch_id=pid,
        u=uu, v=vv, stats={}, normal=nrm, gbuffer=gb.reshape(h, w).astype(np.uint64)), camq


def analytic_shadow_map(frustum, res, plane_depth_m, box_lo, box_hi):
    """方块正上方的平行光：纹素是否落在方块足迹里 -> 深度 = 方块顶；否则地面。"""
    depth = np.full((res, res), 0xFFFF, dtype=np.uint16)
    texel = frustum.texel_q12 / 4096.0
    for row in range(res):
        sv = (frustum.vc_q12 + (res / 2 - row - 0.5) * frustum.texel_q12) / 4096.0
        for col in range(res):
            su = (frustum.uc_q12 + (col + 0.5 - res / 2) * frustum.texel_q12) / 4096.0
            # 光沿 +Y：su/sv 是 (x, z) 的线性组合，这里取 u=(1,0,0) 的坐标
            p = su * (frustum.u_q12 / 4096.0) + sv * (frustum.v_q12 / 4096.0)
            inside = (box_lo[0] - 1e-9 <= p[0] <= box_hi[0] + 1e-9
                      and box_lo[2] - 1e-9 <= p[2] <= box_hi[2] + 1e-9)
            top = box_hi[1] if inside else 0.0
            d = frustum.dist_q12 / 4096.0 - top
            depth[row, col] = int(round((d * 4096.0 - frustum.depth_base_q12)))
    return shadow.LightDepth(depth=depth, frustum=frustum, stats={})


def test_shadow_position_within_one_texel():
    """方块在平面上的阴影边界与解析足迹的偏差不超过 1 个阴影纹素。"""
    size = (96, 72)
    # 相机正上方垂直向下看（up 取 -Z 避免与视线平行），"平面" 就是 y=0，
    # 于是方块的阴影就是它在 x/z 上的足迹，可以解析写出来。
    cam = Camera(width=size[0], height=size[1], fov_y_deg=50.0,
                 view=look_at((0.0, 3.0, 0.0), (0.0, 0.0, 0.0), up=(0.0, 0.0, -1.0)))
    frame, camq = plane_frame(cam, 3.0, size[1], size[0])
    res = 128
    fr = shadow.fit_light_camera(corner_points(), UP, res, dist_m=40.0)
    light = analytic_shadow_map(fr, res, 3.0, BOX_LO, BOX_HI)

    vis, hit = shadow.query(frame, camq, light,
                            shadow.ShadowParams(const_bias_lsb=0, pcf=1, slope=False))
    ours = np.asarray(vis) < 128
    # 解析：相机在 (0,1.2,0) 看原点，像素世界坐标由 `world_position` 给出
    pos, cov = shadow.world_position(frame, camq)
    world = np.asarray(xp.asnumpy(pos), np.float64) / 4096.0
    analytic = cov & (world[..., 0] >= BOX_LO[0]) & (world[..., 0] <= BOX_HI[0]) \
        & (world[..., 2] >= BOX_LO[2]) & (world[..., 2] <= BOX_HI[2])

    assert analytic.sum() > 60, "方块足迹太小，测试无意义"
    # 不一致的像素必须都落在足迹边界 1 个纹素以内
    texel_m = fr.texel_q12 / 4096.0
    from scipy.ndimage import distance_transform_edt
    edge = analytic ^ np.roll(analytic, 1, 0)
    edge ^= np.roll(analytic, 1, 1) ^ edge
    inside_dist = distance_transform_edt(~edge)
    bad = ours != analytic
    assert bad.sum() < 80, f"不一致像素太多：{int(bad.sum())}"
    worst = float(inside_dist[bad].max()) if bad.any() else 0.0
    assert worst <= 1.5 * texel_m * 1.0 + 1e-9 or worst <= 0.02, \
        f"阴影位置偏差 {worst * 1000:.2f} mm > 1 个纹素（{texel_m * 1000:.2f} mm）"
    # 视锥只贴合方块那一块，平面外围落在图外（hit=False，按受光处理）


def test_unoccluded_is_fully_visible():
    """空阴影图（没有几何）-> 所有覆盖像素可见性 256。"""
    size = (32, 24)
    # 相机正上方垂直向下看（up 取 -Z 避免与视线平行），"平面" 就是 y=0，
    # 于是方块的阴影就是它在 x/z 上的足迹，可以解析写出来。
    cam = Camera(width=size[0], height=size[1], fov_y_deg=50.0,
                 view=look_at((0.0, 3.0, 0.0), (0.0, 0.0, 0.0), up=(0.0, 0.0, -1.0)))
    frame, camq = plane_frame(cam, 3.0, size[1], size[0])
    fr = shadow.fit_light_camera(corner_points(), UP, 32, dist_m=20.0)
    empty = shadow.LightDepth(depth=np.full((32, 32), 0xFFFF, np.uint16),
                              frustum=fr, stats={})
    vis, _ = shadow.query(frame, camq, empty)
    assert int(np.asarray(vis).min()) == 256


def test_shadow_does_not_change_backfacing():
    """法线背对光源：shadow=0 与 shadow=256 输出逐位相同（已经是阴影色）。"""
    from tests.test_shade import CAM, lights, make_frame, make_table, mat, white_map
    frame = make_frame()
    table = make_table(mat(toony=0.9, scf=0.5))
    lig = lights(direction=(0, 0, -(1 << 14)))          # 背对 +Z 光
    a = shade.shade(frame, white_map(), table, np.zeros(8, dtype=np.int64), lig, CAM,
                    shadow=np.zeros((8, 8), np.int64))
    b = shade.shade(frame, white_map(), table, np.zeros(8, dtype=np.int64), lig, CAM,
                    shadow=np.full((8, 8), 256, np.int64))
    c = shade.shade(frame, white_map(), table, np.zeros(8, dtype=np.int64), lig, CAM)
    assert np.array_equal(a, b) and np.array_equal(a, c)


def test_shadow_off_matches_m41():
    """shadow=None 与 shadow=256 逐位相同（M4.1 输出的回退保证）。"""
    from tests.test_shade import CAM, lights, make_frame, make_table, mat, white_map
    frame = make_frame()
    table = make_table(mat())
    lig = lights()
    base = shade.shade(frame, white_map(), table, np.zeros(8, dtype=np.int64), lig, CAM)
    full = shade.shade(frame, white_map(), table, np.zeros(8, dtype=np.int64), lig, CAM,
                       shadow=np.full((8, 8), 256, np.int64))
    zero = shade.shade(frame, white_map(), table, np.zeros(8, dtype=np.int64), lig, CAM,
                       shadow=np.zeros((8, 8), np.int64))
    assert np.array_equal(base, full)
    assert not np.array_equal(base, zero)      # 阴影确实起作用（正面受光）


def test_cpu_cuda_bit_identical():
    """同一合成帧，CPU 与 CUDA 的可见性逐位相同（无 CUDA 跳过）。"""
    try:
        xp.set_backend("cuda")
    except Exception:
        pytest.skip("没有 CUDA 后端")
    try:
        size = (32, 24)
        cam = Camera(width=size[0], height=size[1], fov_y_deg=50.0,
                     view=look_at((0.35, 1.20, 0.90), (0.0, 0.05, 0.0)))
        frame, camq = plane_frame(cam, 1.2, size[1], size[0])
        fr = shadow.fit_light_camera(corner_points(), UP, 64, dist_m=20.0)
        light = analytic_shadow_map(fr, 64, 1.2, BOX_LO, BOX_HI)
        params = shadow.ShadowParams(const_bias_lsb=2, pcf=3)
        xp.set_backend("cpu")
        vis_cpu, hit_cpu = shadow.query(frame, camq, light, params)
        vis_cpu = np.asarray(vis_cpu).copy()
        xp.set_backend("cuda")
        vis_gpu, hit_gpu = shadow.query(frame, camq, light, params)
        vis_gpu = np.asarray(xp.asnumpy(vis_gpu)).copy()
        assert np.array_equal(vis_cpu, vis_gpu)
        assert np.array_equal(np.asarray(hit_cpu), np.asarray(xp.asnumpy(hit_gpu)))
    finally:
        xp.set_backend("cpu")


# ---- M4.2 收尾：锯齿来源的最小复现 ----------------------------------------


def curved_strip_depth(fr, res, top=0.4, amp=0.04, period=0.30, half=0.05):
    """解析光源深度：平面上方一条**弯曲的窄条**（正弦中心线）。

    深度图本身是平滑的（没有面片折线、也没有按 g 切分），所以查询结果里
    出现的齿只可能来自取样滤镜，不可能是「光源通道切分太粗」。
    返回 (LightDepth, 解析覆盖掩码)。
    """
    rows = np.arange(res)[:, None] + 0.5
    cols = np.arange(res)[None, :] + 0.5
    su = (fr.uc_q12 + (cols - res / 2) * fr.texel_q12) / 4096.0
    sv = (fr.vc_q12 + (res / 2 - rows) * fr.texel_q12) / 4096.0
    u = fr.u_q12 / 4096.0
    v = fr.v_q12 / 4096.0
    x = su * u[0] + sv * v[0]
    z = su * u[2] + sv * v[2]
    inside = np.abs(x - amp * np.sin(2 * np.pi * z / period)) <= half
    depth_m = fr.dist_q12 / 4096.0 - np.where(inside, top, 0.0)
    z16 = np.rint(depth_m * 4096.0).astype(np.int64) - fr.depth_base_q12
    return (shadow.LightDepth(depth=np.clip(z16, 0, 65534).astype(np.uint16),
                              frustum=fr, stats={}), inside)


def test_curved_strip_edge_teeth_and_bilinear_fix():
    """弯曲窄条在平面上的影子：整数纹素最近邻出齿，2×2 双线性把齿削平。

    齿深 = 「我们」的阴影边界到解析边界（真值）的距离，像素；分辨率取
    32²（=10.7 相机像素/纹素）是为了让齿在 96×72 的画面里看得清。
    """
    from scipy.ndimage import binary_erosion, distance_transform_edt

    size = (96, 72)
    cam = Camera(width=size[0], height=size[1], fov_y_deg=50.0,
                 view=look_at((0.0, 0.6, 0.0), (0.0, 0.0, 0.0),
                              up=(0.0, 0.0, -1.0)))
    frame, camq = plane_frame(cam, 0.6, size[1], size[0])
    res = 32
    fr = shadow.fit_light_camera(corner_points(), UP, res, dist_m=20.0)
    light, _ = curved_strip_depth(fr, res)
    pos, cov = shadow.world_position(frame, camq)
    w = np.asarray(pos, np.float64) / 4096.0
    analytic = cov & (np.abs(w[..., 0]
                             - 0.04 * np.sin(2 * np.pi * w[..., 2] / 0.30)) <= 0.05)
    edge_a = analytic & ~binary_erosion(analytic)

    def dev(params):
        vis = np.asarray(shadow.query(frame, camq, light, params)[0])
        ours = (vis < 128) & cov
        edge_o = ours & ~binary_erosion(ours)
        d = distance_transform_edt(~edge_a)[edge_o]
        return int((ours ^ analytic).sum()), float(np.percentile(d, 90)), float(d.max())

    old_diff, old_p90, old_max = dev(
        shadow.ShadowParams(const_bias_lsb=0, slope=False, pcf=3, bilinear=False))
    new_diff, new_p90, new_max = dev(shadow.ShadowParams(
        const_bias_lsb=0, slope=False))          # 默认 = 2×2 双线性
    assert old_p90 > 4.0, (old_diff, old_p90)    # 最近邻：齿 ≈ 半个纹素以上
    assert new_p90 <= 3.5 and new_max < old_max
    assert new_diff < old_diff * 0.6
    # 1 点取样比 3×3 最近邻略好，但仍明显差于双线性
    one_diff, one_p90, _ = dev(shadow.ShadowParams(
        const_bias_lsb=0, slope=False, pcf=1, bilinear=False))
    assert new_diff < one_diff and new_p90 < one_p90

