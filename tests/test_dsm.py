"""M4.3 Deep Shadow Maps 的单元测试（合成数据，小分辨率，< 8 s）。

覆盖：
- 半覆盖遮挡片（16 个子样本里 8 个有遮挡）→ 平面可见性约 0.5，而 M4.2 单层是 0/1；
- 两层各半不透明（α=0.5）→ 约 0.25；
- 全不透明、全覆盖 → 与 M4.2 单层在内部像素上相同；
- 压缩到 N 个节点的误差上界；
- CPU / CUDA 逐位相同（无 CUDA 跳过）；
- 关闭深度阴影（不传 dsm）时与 M4.1/M4.2 的默认输出逐位相同。
"""

from __future__ import annotations

import numpy as np
import pytest

from sru.core import golden, quantize, xp
from sru.shading import dsm, shadow, shade
from sru.scene.raster import Camera, look_at

UP = np.array([0.0, 1.0, 0.0])
BOX_LO = np.array([-0.40, 0.30, -0.30])
BOX_HI = np.array([0.40, 0.40, 0.30])


def q12(v):
    return np.rint(np.asarray(v, dtype=np.float64) * 4096.0).astype(np.int64)


def corner_points():
    pts = []
    for y in (0.0, 0.45):
        for x in (-0.4, 0.4):
            for z in (-0.4, 0.4):
                pts.append([x, y, z])
    return q12(pts)


def plane_frame(cam, dist_m, h, w):
    camq = quantize.quantize_camera(cam, rate=1.0)
    depth16 = np.full((h, w), int(round(dist_m * 4096.0)), dtype=np.int64)
    n_view = (np.asarray(camq.view, dtype=np.int64)[:3, :3] @ q12(UP)) >> 12
    nrm = np.broadcast_to(n_view, (h, w, 3)).copy()
    pid = np.zeros((h, w), dtype=np.int64)
    uu = np.full((h, w), 128, dtype=np.int64)
    vv = np.full((h, w), 128, dtype=np.int64)
    gb = golden._pack_gbuffer((depth16 << 4).reshape(-1), nrm.reshape(-1, 3),
                              pid.reshape(-1), uu.reshape(-1), vv.reshape(-1), h, w)
    return golden.GoldenFrame(
        color=np.zeros((h, w, 3), np.uint8), depth=depth16 << 4, patch_id=pid,
        u=uu, v=vv, stats={}, normal=nrm,
        gbuffer=gb.reshape(h, w).astype(np.uint64)), camq


def analytic_single(frustum, res, plane_depth_m):
    """M4.2 的解析深度图：方块足迹里地面深度；图外空。"""
    depth = np.full((res, res), 0xFFFF, dtype=np.uint16)
    rows = np.arange(res)[:, None] + 0.5
    cols = np.arange(res)[None, :] + 0.5
    su = (frustum.uc_q12 + (cols - res / 2) * frustum.texel_q12) / 4096.0
    sv = (frustum.vc_q12 + (res / 2 - rows) * frustum.texel_q12) / 4096.0
    p = su[..., None] * (frustum.u_q12 / 4096.0) + sv[..., None] * (
        frustum.v_q12 / 4096.0)
    inside = ((p[..., 0] >= BOX_LO[0]) & (p[..., 0] <= BOX_HI[0])
              & (p[..., 2] >= BOX_LO[2]) & (p[..., 2] <= BOX_HI[2]))
    top = np.where(inside, BOX_HI[1], 0.0)
    d = frustum.dist_q12 / 4096.0 - top
    z = np.rint(d * 4096.0).astype(np.int64) - frustum.depth_base_q12
    depth = np.where(inside, np.clip(z, 0, 65534), 0xFFFF).astype(np.uint16)
    return shadow.LightDepth(depth=depth, frustum=frustum, stats={}), inside


def analytic_deep(frustum, res, inside, *, sub=16, covered=None,
                  alpha=255, layers=1, alpha2=0):
    """解析 DSM 输入：方块顶覆盖 `covered` 个子样本（None=全覆盖）。

    `layers=2` 时每个被覆盖的子样本有两层（同深度），第二层不透明度 `alpha2`。
    """
    S = int(sub)
    K = max(int(layers), 1)
    z = np.full((res, res, S, K), dsm.DSM_DEPTH_EMPTY, dtype=np.uint16)
    a = np.zeros((res, res, S, K), dtype=np.uint8)
    d = frustum.dist_q12 / 4096.0 - BOX_HI[1]
    ztop = int(round(d * 4096.0)) - frustum.depth_base_q12
    ncov = S if covered is None else int(covered)
    z[inside, :ncov, 0] = ztop
    a[inside, :ncov, 0] = alpha
    if K >= 2:
        z[inside, :ncov, 1] = ztop
        a[inside, :ncov, 1] = alpha2
    return dsm.LightSamples(z=z, alpha=a, frustum=frustum, stats={})


def setup_scene(res=64):
    size = (96, 72)
    cam = Camera(width=size[0], height=size[1], fov_y_deg=50.0,
                 view=look_at((0.0, 3.0, 0.0), (0.0, 0.0, 0.0),
                              up=(0.0, 0.0, -1.0)))
    frame, camq = plane_frame(cam, 3.0, size[1], size[0])
    fr = shadow.fit_light_camera(corner_points(), UP, res, dist_m=40.0)
    single, inside = analytic_single(fr, res, 3.0)
    return frame, camq, fr, single, inside


def _vis(frame, camq, dsm_map, **kw):
    p = dsm.DSMParams(const_bias_lsb=0, slope=False, **kw)
    return np.asarray(dsm.query(frame, camq, dsm_map, p)[0])


def _footprint(frame, camq):
    pos, cov = shadow.world_position(frame, camq)
    w = np.asarray(pos, np.float64) / 4096.0
    foot = (cov & (w[..., 0] >= BOX_LO[0]) & (w[..., 0] <= BOX_HI[0])
            & (w[..., 2] >= BOX_LO[2]) & (w[..., 2] <= BOX_HI[2]))
    from scipy.ndimage import binary_erosion
    core = binary_erosion(foot, np.ones((5, 5), bool))
    return foot, core


def test_half_covered_is_about_half_and_single_is_binary():
    """16 个子样本里 8 个被挡：DSM ≈ 0.5，单层只有 0/1。"""
    frame, camq, fr, single, inside = setup_scene()
    samples = analytic_deep(fr, 64, inside, sub=16, covered=8, alpha=255)
    deep = dsm.compress(samples, 4)
    vd = _vis(frame, camq, deep)
    vs = np.asarray(shadow.query(
        frame, camq, single, shadow.ShadowParams(const_bias_lsb=0, slope=False))[0])
    foot, core = _footprint(frame, camq)
    assert core.sum() > 100
    assert abs(float(vd[core].mean()) / 256.0 - 0.5) < 0.04, vd[core].mean()
    assert set(np.unique(vs[core]).tolist()) <= {0, 256}
    assert vs[core].mean() < 32


def test_two_half_layers_is_about_quarter():
    """两层各 50% 不透明、同深度：τ = 0.5² = 0.25。"""
    frame, camq, fr, single, inside = setup_scene()
    samples = analytic_deep(fr, 64, inside, sub=16, covered=16,
                            alpha=128, layers=2, alpha2=128)
    deep = dsm.compress(samples, 4)
    vd = _vis(frame, camq, deep)
    foot, core = _footprint(frame, camq)
    assert abs(float(vd[core].mean()) / 256.0 - 0.25) < 0.04, vd[core].mean()


def test_opaque_degenerates_to_single_layer():
    """全不透明、全覆盖：内部像素与 M4.2 单层相同（边缘允许软一档）。"""
    frame, camq, fr, single, inside = setup_scene()
    samples = analytic_deep(fr, 64, inside, sub=16, covered=16, alpha=255)
    deep = dsm.compress(samples, 4)
    vd = _vis(frame, camq, deep)
    vs = np.asarray(shadow.query(
        frame, camq, single, shadow.ShadowParams(const_bias_lsb=0, slope=False))[0])
    foot, core = _footprint(frame, camq)
    assert core.sum() > 100
    assert np.array_equal(vd[core], vs[core])
    assert vd[core].max() <= 8


def test_compression_error_bound():
    """压缩节点与未压缩 16 子样本函数的最大 / 平均误差随 N 下降。"""
    rng = np.random.default_rng(7)
    R, S, K = 16, 16, 4
    z = np.full((R, R, S, K), dsm.DSM_DEPTH_EMPTY, dtype=np.uint16)
    a = np.zeros((R, R, S, K), dtype=np.uint8)
    for s in range(S):
        n = int(rng.integers(0, K + 1))
        if n:
            z[:, :, s, :n] = rng.integers(100, 4000, size=(R, R, n))
            a[:, :, s, :n] = rng.integers(40, 256, size=(R, R, n))
        # 保证每个子样本的层按深度有序
        for k in range(1, K):
            z[:, :, s, k] = np.maximum(z[:, :, s, k], z[:, :, s, k - 1])
    # 把同深度合并成有序（简单排序）
    for s in range(S):
        zz = np.sort(z[:, :, s], axis=-1)
        aa = np.take_along_axis(a[:, :, s], np.argsort(z[:, :, s], axis=-1), -1)
        z[:, :, s], a[:, :, s] = zz, aa
    samples = dsm.LightSamples(z=z, alpha=a, frustum=None, stats={})

    def exact_at(depth):
        prod = np.full((R * R, S), 255, np.int64)
        zz = z.reshape(-1, S, K)
        aa = a.reshape(-1, S, K)
        for k in range(K):
            blk = (zz[:, :, k] != dsm.DSM_DEPTH_EMPTY) & (zz[:, :, k] <= depth) \
                & (aa[:, :, k] > 0)
            f = 255 - aa[:, :, k].astype(np.int64)
            prod = np.where(blk, np.right_shift(prod * f * 257 + 32768, 16), prod)
        return (prod.sum(1) + S // 2) // S

    depths = np.linspace(0, 4200, 41).astype(np.int64)
    prev = 300
    for n in (2, 3, 4, 8):
        dm = dsm.compress(samples, n)
        nz = dm.z.reshape(-1, n).astype(np.int64)
        nt = dm.tau.reshape(-1, n).astype(np.int64)
        worst = 0.0
        for d in depths:
            got = dsm._eval_nodes(np.full(R * R, d, np.int64),
                                  np.arange(R * R), nz, nt, np)
            err = int(np.abs(np.asarray(got) - exact_at(d)).max())
            worst = max(worst, err)
        assert worst <= prev, (n, worst, prev)
        prev = worst
    assert prev <= 40, prev      # N=8 的最大误差 ≤ 40/255


def test_one_layer_versus_ten_layers():
    """一层完全覆盖的头发 α=0.85 → τ≈0.15；十层叠起来 → 接近 0。

    这是「一束头发和十束头发投出的影子不一样暗」的直接证据。
    """
    frame, camq, fr, single, inside = setup_scene()
    foot, core = _footprint(frame, camq)
    K = 10
    z = np.full((64, 64, 16, K), dsm.DSM_DEPTH_EMPTY, dtype=np.uint16)
    a = np.zeros((64, 64, 16, K), dtype=np.uint8)
    d = fr.dist_q12 / 4096.0 - BOX_HI[1]
    ztop = int(round(d * 4096.0)) - fr.depth_base_q12
    for k in range(K):
        z[inside, :, k] = ztop + 8 * k
        a[inside, :, k] = 217
    one = np.full((64, 64, 16, 4), dsm.DSM_DEPTH_EMPTY, dtype=np.uint16)
    one_a = np.zeros((64, 64, 16, 4), dtype=np.uint8)
    one[inside, :, 0] = ztop
    one_a[inside, :, 0] = 217
    v1 = _vis(frame, camq, dsm.compress(
        dsm.LightSamples(z=one, alpha=one_a, frustum=fr, stats={}), 4))
    v10 = _vis(frame, camq, dsm.compress(
        dsm.LightSamples(z=z, alpha=a, frustum=fr, stats={}), 4))
    assert abs(float(v1[core].mean()) / 256.0 - 0.15) < 0.03, v1[core].mean()
    assert float(v10[core].mean()) / 256.0 < 0.02, v10[core].mean()
    assert v10[core].mean() < v1[core].mean() * 0.2


def test_cpu_cuda_bit_identical():
    """同一 DSM 与合成帧，CPU 与 CUDA 的可见性逐位相同。"""
    try:
        xp.set_backend("cuda")
    except Exception:
        pytest.skip("没有 CUDA 后端")
    try:
        frame, camq, fr, single, inside = setup_scene(64)
        samples = analytic_deep(fr, 64, inside, sub=16, covered=8, alpha=200)
        deep = dsm.compress(samples, 4)
        xp.set_backend("cpu")
        v_cpu = np.asarray(dsm.query(frame, camq, deep)[0]).copy()
        xp.set_backend("cuda")
        # 小帧（96×72）低于 `xp.MIN_ELEMS`，不把 gbuffer 放到卡上就还是 numpy；
        # 显式放到卡上，保证这条测试真的走 CUDA 路径。
        frame.gbuffer = xp.cp.asarray(frame.gbuffer)
        v_gpu = np.asarray(xp.asnumpy(dsm.query(frame, camq, deep)[0])).copy()
        assert np.array_equal(v_cpu, v_gpu)
    finally:
        xp.set_backend("cpu")


def test_dsm_off_is_m41_default():
    """不传 dsm（M4.2 路径）与 M4.1 默认输出逐位相同。"""
    from tests.test_shade import CAM, lights, make_frame, make_table, mat, white_map
    frame = make_frame()
    table = make_table(mat())
    lig = lights()
    base = shade.shade(frame, white_map(), table, np.zeros(8, dtype=np.int64), lig, CAM)
    full = shade.shade(frame, white_map(), table, np.zeros(8, dtype=np.int64), lig, CAM,
                       shadow=np.full((8, 8), 256, np.int64))
    assert np.array_equal(base, full)


# ---- 光源通道降成本开关（2026-11-20）：按面片子集 / 按块分组 ---------------


def _bumpy_light_case(res=64, n=5):
    """5×5 网格、高低起伏的小资产 + 斜上方光源视锥（有自遮挡）。"""
    import tests.test_lighting as TL
    from tests.test_stencil_render import grid_case
    v, q = grid_case(n)
    v[:, 2] = 0.35 * np.sin(1.7 * v[:, 0]) * np.cos(1.3 * v[:, 1])
    old = TL.grid_case
    TL.grid_case = lambda _n: (v, q)
    try:
        asset, ctrl, _cam, _cm = TL.tiny_asset()
    finally:
        TL.grid_case = old
    fr = shadow.fit_light_camera(ctrl, np.array([0.3, 0.2, 1.0]), res)
    P = int(np.asarray(asset.patch_material).size)
    return asset, ctrl, fr, P


def test_grouped_build_with_same_grid_is_bit_identical():
    """不透明组也用同一子样本数、或分块计划覆盖全图时，与原路径逐位相同。"""
    asset, ctrl, fr, P = _bumpy_light_case()
    pa = np.full(P, 255, np.uint8)
    pa[::3] = 217
    base = dsm.build_light_samples(asset, ctrl, fr, subsample=2, patch_alpha=pa)
    same = dsm.build_light_samples(asset, ctrl, fr, subsample=2, patch_alpha=pa,
                                   opaque_subsample=2)
    nb = 64 // dsm.DEFAULT_BLOCK
    full = dsm.BlockPlan(block=dsm.DEFAULT_BLOCK, built=np.ones((nb, nb), bool),
                         fine=np.ones((nb, nb), bool), pixels=np.ones((nb, nb), int),
                         texels=np.ones((nb, nb), int))
    planned = dsm.build_light_samples(asset, ctrl, fr, subsample=2, patch_alpha=pa,
                                      plan=full)
    assert base.stats["writes"] > 0
    for s in (same, planned):
        assert np.array_equal(s.z, base.z)
        assert np.array_equal(s.alpha, base.alpha)
        assert s.stats["writes"] == base.stats["writes"]


def test_opaque_coarse_cuts_writes():
    """不透明 1×1：写入 = 头发细网格写入 + 不透明 1×1 写入，远少于全部细网格。"""
    asset, ctrl, fr, P = _bumpy_light_case()
    pa = np.full(P, 255, np.uint8)
    pa[::4] = 217
    base = dsm.build_light_samples(asset, ctrl, fr, subsample=4, patch_alpha=pa)
    split = dsm.build_light_samples(asset, ctrl, fr, subsample=4, patch_alpha=pa,
                                    opaque_subsample=1)
    g = split.stats["groups"]
    assert split.stats["writes"] == g["fine"]["writes"] + g["opaque"]["writes"]
    assert split.stats["writes"] < base.stats["writes"] * 0.6
    cov_b = (base.z[..., 0] != dsm.DSM_DEPTH_EMPTY).any(-1)
    cov_s = (split.z[..., 0] != dsm.DSM_DEPTH_EMPTY).any(-1)
    assert (cov_b ^ cov_s).sum() <= 0.1 * cov_b.sum()


def test_sloped_replicate_is_exact_on_a_plane():
    """平面深度 z = 1000 + 24x + 40y（1×1）：外推出的 4×4 子样本深度在平面上（±1）。"""
    res = 8
    yy, xx = np.mgrid[0:res, 0:res]
    z = 1000 + 24 * xx + 40 * yy
    n = res * res
    w = {"pixel": (yy * res + xx).ravel(), "depth": z.ravel(),
         "patch": np.zeros(n, np.int64), "u": np.zeros(n, np.int64),
         "v": np.zeros(n, np.int64)}
    out = dsm._replicate_sloped(w, res, 1, 4)
    R = res * 4
    fy, fx = out["pixel"] // R, out["pixel"] % R
    want = 1000 + 24 * ((fx + 0.5) / 4 - 0.5) + 40 * ((fy + 0.5) / 4 - 0.5)
    assert np.abs(out["depth"] - want).max() <= 1
    flat = dsm._replicate(w, res, 1, 4)
    assert np.array_equal(np.sort(flat["pixel"]), np.sort(out["pixel"]))


def test_bin_patches_is_conservative():
    """面片包围盒分块：细网格上每个写入都落在它所属面片被分到的块里。"""
    from sru.asset.textures import render_kwargs
    asset, ctrl, fr, P = _bumpy_light_case(res=64)
    C, index = dsm._stencil_controls(asset, ctrl)
    pid, blk = dsm.bin_patches(dsm.patch_light_bbox(C, P, fr), 64, 16)
    allowed = set(zip(pid.tolist(), blk.tolist()))
    w, st = dsm._group_writes(C, index, fr, np.arange(P), 4, 16,
                              render_kwargs(asset), True, None)
    R = 64 * 4
    bx = (w["pixel"] % R) // 4 // 16
    by = (w["pixel"] // R) // 4 // 16
    pairs = set(zip(w["patch"].tolist(), (by * 4 + bx).tolist()))
    assert st["writes"] > 0
    assert pairs <= allowed


def test_plan_blocks_follows_receivers():
    """只建有接收像素的块；阈值越高细块越少。"""
    frame, camq, fr, _single, _inside = setup_scene(64)
    plan0 = dsm.plan_blocks(frame, camq, fr, threshold_q4=0, block=8)
    assert plan0.built.sum() > 0
    assert np.array_equal(plan0.fine, plan0.built)
    hi = dsm.plan_blocks(frame, camq, fr, threshold_q4=10_000, block=8)
    assert hi.fine.sum() == 0 and np.array_equal(hi.built, plan0.built)
    px, py, _z, cov = dsm._light_coords(frame, camq, fr, np)
    tx = np.asarray(px)[np.asarray(cov)] >> 8
    ty = np.asarray(py)[np.asarray(cov)] >> 8
    ok = (tx >= 0) & (tx < 64) & (ty >= 0) & (ty < 64)
    assert plan0.built[ty[ok] // 8, tx[ok] // 8].all()


def test_render_lit_cost_switches_defaults():
    """默认按接收面分块（refine_q4=80，2026-11-20 用户定）；None 回到整图细网格。"""
    import inspect
    from sru.shading import lighting
    from tests.test_lighting import tiny_asset
    sig = inspect.signature(lighting.render_lit).parameters
    assert sig["opaque_subsample"].default is None
    assert sig["refine_q4"].default == 80 == lighting.DEFAULT_REFINE_Q4
    asset, ctrl, cam, cmap = tiny_asset()
    kw = dict(color_map=cmap, res=64, subsample=2)
    a = lighting.render_lit(asset, ctrl, cam, refine_q4=None, **kw)
    assert "light_plan" not in a.stats
    d = lighting.render_lit(asset, ctrl, cam, **kw)
    assert d.stats["light_plan"]["blocks_built"] > 0
    b = lighting.render_lit(asset, ctrl, cam, opaque_subsample=1, refine_q4=0, **kw)
    assert b.rgb.shape == a.rgb.shape
    assert "light_groups" in b.stats and "light_plan" in b.stats
    assert b.stats["writes"] <= a.stats["writes"]
