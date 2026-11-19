"""M4.4 半透明（贴图 alpha 的随机覆盖）单元测试（合成资产，< 5 s）。

覆盖：
- alpha=0 的纹素不写入；alpha=255 与不开 alpha 时逐位相同；
- MASK 的 cutoff 边界（127 丢、128 留）；
- BLEND 在一块均匀 alpha=0.5 的区域上覆盖率 0.5±0.03，且是固定的 8×8 屏幕图案；
- 旧资产（材质表没有 alpha_mode）等同全不透明；
- CPU / CUDA 逐位相同（无 CUDA 跳过）。

资产来自 `sru.asset.alpha_demo`（6×2 面片的小平面，MASK 三列 + BLEND 三列），
不读溟月、不读仓库外的文件。
"""

from __future__ import annotations

import numpy as np
import pytest

from sru.core import xp
from sru.shading import lighting, shade
from sru.asset.alpha_demo import build_demo_asset
from sru.scene.raster import Camera, look_at

W, H = 240, 100


def camera():
    return Camera(width=W, height=H, fov_y_deg=40.0,
                  view=look_at((0.0, 0.0, 2.2), (0.0, 0.0, 0.0)))


def render(asset, cmap, amap, *, alpha=True, shadow=None):
    return lighting.render_lit(asset, np.asarray(asset.control_points),
                               camera(), disp_map=None, color_map=cmap,
                               alpha_map=amap, table=shade.table_from_asset(asset),
                               shadow=shadow, alpha=alpha)


def covered(res):
    return np.asarray(res.frame.depth) != -1


def test_alpha_zero_not_written_and_255_is_identity():
    asset, cmap, amap = build_demo_asset(with_receiver=False)
    off = render(asset, cmap, amap, alpha=False)
    on = render(asset, cmap, amap, alpha=True)
    assert int(covered(on).sum()) < int(covered(off).sum())
    zero = np.zeros_like(amap)
    r0 = render(asset, cmap, zero, alpha=True)
    assert int(covered(r0).sum()) == 0
    full = np.full_like(amap, 255)
    r1 = render(asset, cmap, full, alpha=True)
    assert np.array_equal(r1.rgb, off.rgb)
    assert np.array_equal(covered(r1), covered(off))


def test_mask_cutoff_boundary():
    asset, cmap, amap = build_demo_asset(with_receiver=False)
    # 只留第 2 片（MASK），alpha 分别 127 / 128；cutoff = 0.5 -> Q8 128
    base = np.zeros_like(amap)
    base[2] = 128
    lo = base.copy(); lo[2] = 127
    a = render(asset, cmap, lo)
    b = render(asset, cmap, base)
    assert int(covered(a).sum()) == 0
    assert int(covered(b).sum()) > 100


def test_blend_half_coverage():
    asset, cmap, amap = build_demo_asset(with_receiver=False)
    base = np.zeros_like(amap)
    base[3] = 128               # 第 3 片是 BLEND，均匀 0.5
    on = render(asset, cmap, base)
    off = render(asset, cmap, base, alpha=False)
    cov_on, cov_off = covered(on), covered(off)
    # 用不开 alpha 的覆盖区域当分母，去掉轮廓外扩的边缘
    m = cov_off & (np.asarray(off.frame.patch_id) == 3)
    frac = float((cov_on & m).sum()) / max(int(m.sum()), 1)
    assert abs(frac - 0.5) < 0.03, frac
    # 固定 8×8 屏幕图案：相邻两帧（同输入）逐位相同
    again = render(asset, cmap, base)
    assert np.array_equal(on.rgb, again.rgb)


def test_old_asset_without_alpha_mode_is_opaque():
    asset, cmap, amap = build_demo_asset(with_receiver=False)
    for row in asset.materials:
        row["runtime"].pop("alpha_mode", None)
        row["runtime"].pop("alpha_cutoff_q8", None)
    a = render(asset, cmap, amap, alpha=True)
    b = render(asset, cmap, amap, alpha=False)
    assert np.array_equal(a.rgb, b.rgb)


def test_alpha_zero_casts_no_shadow():
    """alpha=0 的部件既不写入相机通道，也不给 DSM 提供不透明度。"""
    asset, cmap, amap = build_demo_asset()
    cam = Camera(width=240, height=160, fov_y_deg=36.0,
                 view=look_at((0.0, -0.45, 1.30), (0.0, -0.35, -0.20)))
    table = shade.table_from_asset(asset)
    kw = dict(disp_map=None, color_map=cmap, alpha_map=amap, table=table,
              shadow="dsm", res=128, subsample=2, layers=2, g_px=4,
              light_pitch=30.0)
    on = lighting.render_lit(asset, np.asarray(asset.control_points), cam, **kw)
    zero = np.zeros_like(amap)
    none = lighting.render_lit(asset, np.asarray(asset.control_points), cam,
                               **{**kw, "alpha_map": zero})
    pid = np.asarray(on.frame.patch_id)
    recv = pid >= 12
    vis_on = np.asarray(on.vis)[recv]
    vis_none = np.asarray(none.vis)[recv]
    assert vis_on.mean() < vis_none.mean() - 20
    assert vis_none.mean() > 250


def test_bake_patch_returns_texture_alpha():
    """烘焙低层：`bake_patch` 的 alpha 来自贴图（不是只有命中 mask）。"""
    from sru.asset import bake as bk
    from tests.test_bake import _flat_patch_ctrl, _height_mesh
    C = _flat_patch_ctrl()
    V, T = _height_mesh()
    tex = (np.full((8, 8, 3), 128, np.uint8), np.full((8, 8), 100, np.uint8))
    _d, _rgb, al, hit = bk.bake_patch(
        C, 8, C.reshape(-1, 3), V[T], np.zeros((T.shape[0], 3, 2)), tex,
        cap_mm=8.0)
    assert hit.any()
    assert int(al[hit].min()) == 100 and int(al[hit].max()) == 100


def test_cpu_cuda_bit_identical():
    asset, cmap, amap = build_demo_asset(with_receiver=False)
    xp.set_backend("cpu")
    cpu = render(asset, cmap, amap)
    try:
        xp.set_backend("cuda")
    except Exception:
        pytest.skip("没有 CUDA 后端")
    old_min, old_quads = xp.MIN_ELEMS, xp.MIN_QUADS
    try:
        xp.MIN_ELEMS = 0
        xp.MIN_QUADS = 0
        gpu = render(asset, cmap, amap)
        assert np.array_equal(cpu.rgb, np.asarray(xp.asnumpy(gpu.rgb)))
        assert np.array_equal(np.asarray(cpu.frame.depth),
                              np.asarray(xp.asnumpy(gpu.frame.depth)))
    finally:
        xp.MIN_ELEMS, xp.MIN_QUADS = old_min, old_quads
        xp.set_backend("cpu")
