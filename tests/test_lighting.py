"""统一出图入口与默认阴影参数的测试（M4.3 设为默认，< 3 s）。

覆盖：
- `sru/dsm.py` 的默认节点数是 8（DEFAULT_NODES / DSMParams / compress 默认值）；
- `sru/lighting.render_lit` 的默认值是 dsm / N=8 / 1024² / 偏移 4 LSB / 2×2 双线性 / 颜色模式；
- `shadow=None` 时与直接调 `shade.shade` 逐位相同（新入口没有偷偷改着色）；
- `shadow="dsm"` 能出图、返回中间量；同一输入走缓存时结果逐位相同；
- CPU / CUDA 的 `render_lit` 输出逐位相同（无 CUDA 跳过）。

全部用 3×3 网格合成的小资产，不读溟月、不读仓库外的文件。
"""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest

from sru.core import xp
from sru.shading import dsm, lighting, shade
from sru.asset.format import SruAsset
from sru.asset.stencil import build_stencils
from sru.scene.raster import Camera, look_at
from tests.test_shade import mat
from tests.test_stencil_render import grid_case

WHITE565 = (31 << 11) | (63 << 5) | 31

REPO = Path(__file__).resolve().parents[1]
ASSET_M41 = REPO / "tmp" / "m41_shade.sru"


def tiny_asset(materials=None):
    v, q = grid_case(3)
    st = build_stencils(v, q)
    ctrl = np.rint(v * (1 << 12)).astype(np.int64)
    P = st.num_patches
    asset = SruAsset(
        control_points=ctrl,
        patch_indices=np.zeros((0, 4, 4), dtype=np.int64),
        patch_basis=np.zeros(P, dtype=np.int8),
        patch_material=np.zeros(P, dtype=np.int32),
        patch_double_sided=np.ones(P, dtype=np.uint8),
        patch_flip=np.zeros(P, dtype=np.uint8),
        patch_texture_slot=np.full(P, -1, dtype=np.int32),
        patch_max_displacement=np.zeros(P, dtype=np.int32),
        materials=list(materials or [mat()]),
        metadata={"source": "synthetic"},
        stencil_mode=True,
        patch_neighbors=st.patch_neighbors,
        patch_row_template=st.patch_row_template,
        patch_row_local=st.patch_row_local,
        stencil_weights=st.row_template_weights,
        stencil_frac_bits=14,
    )
    cam = Camera(width=32, height=24, fov_y_deg=50.0,
                 view=look_at((0.0, 0.0, 3.0), (0.0, 0.0, 0.0)))
    cmap = np.full((P, 2, 2), WHITE565, dtype=np.int64)
    return asset, ctrl, cam, cmap


def test_dsm_default_nodes_is_eight():
    assert dsm.DEFAULT_NODES == 8
    assert dsm.DSMParams().nodes == 8
    sig = inspect.signature(dsm.compress)
    assert sig.parameters["nodes"].default == 8


def test_render_lit_defaults():
    sig = inspect.signature(lighting.render_lit)
    assert sig.parameters["shadow"].default == "dsm"
    assert sig.parameters["nodes"].default == 8
    assert sig.parameters["res"].default == 1024
    assert sig.parameters["bias_lsb"].default == 4
    assert sig.parameters["bilinear"].default is True
    # 颜色贴图在填充阶段采样（已定事项第 40 条）：2026-11-20 用户看过脸部机位
    # 1 个像素的差别后决定默认启用（深度并列的裁决键低 16 位从 u8v8 变成 RGB565）。
    assert sig.parameters["bind_color"].default is True


def test_render_lit_bind_color_vs_parameter_mode():
    """颜色模式 vs 参数模式：脸部机位、200×150、关闭阴影（已定事项第 40 条）。

    实测 2026-11-20：800×600 三个机位里只有脸部机位 1 个像素不同（upper / full 是 0）。
    那个像素有两个深度相同的写入（同片同子片、相邻局部序号），参数模式的裁决键低 16 位
    是 u8v8、颜色模式是 RGB565，RGB565 恰好小 1 LSB，赢家翻转——不是着色公式的差别。
    所以这里允许 ≤ 1，实测值写在注释里；深度图与 G-buffer 高 48 位必须逐位相同。
    """
    from tools.evaluate_bake import make_camera

    from sru.asset.format import read_sru
    from sru.asset.textures import dense_maps

    if not ASSET_M41.exists():
        pytest.skip(f"缺少 {ASSET_M41}")
    asset = read_sru(ASSET_M41)
    table = shade.table_from_asset(asset)
    dm, cm, am = dense_maps(asset)
    cam = make_camera("face", 200, 150)
    kw = dict(disp_map=dm, color_map=cm, alpha_map=am, table=table, shadow=None)
    a = lighting.render_lit(asset, asset.control_points, cam, bind_color=False, **kw)
    b = lighting.render_lit(asset, asset.control_points, cam, bind_color=True, **kw)
    assert a.frame.color_bound is False
    assert b.frame.color_bound is True
    assert np.array_equal(a.frame.depth, b.frame.depth)
    assert np.array_equal(a.frame.gbuffer >> np.uint64(16),
                          b.frame.gbuffer >> np.uint64(16))
    # 200×150 实测 1 个像素（107,30）不同
    assert np.count_nonzero(np.any(a.rgb != b.rgb, axis=-1)) <= 1


def test_render_lit_default_is_color_mode():
    """默认（不传 `bind_color`）就是颜色模式；显式 False 仍是参数模式。"""
    asset, ctrl, cam, cmap = tiny_asset()
    kw = dict(disp_map=None, color_map=cmap, shadow=None)
    default = lighting.render_lit(asset, ctrl, cam, **kw)
    bound = lighting.render_lit(asset, ctrl, cam, bind_color=True, **kw)
    param = lighting.render_lit(asset, ctrl, cam, bind_color=False, **kw)
    assert default.stats["color_bound"] is True
    assert bound.stats["color_bound"] is True
    assert param.stats["color_bound"] is False
    assert np.array_equal(default.rgb, bound.rgb)
    assert np.array_equal(default.frame.gbuffer, bound.frame.gbuffer)
    # 贴图是纯白，两种模式算出的颜色相同（差别只在 G-buffer 低 16 位的语义）。
    assert np.array_equal(default.rgb, param.rgb)
    assert np.array_equal(default.frame.depth, param.frame.depth)


def test_render_lit_without_color_map_is_parameter_mode():
    """没有颜色贴图时不绑颜色：`color_bound` 为假，帧与直接调 core 逐位相同。"""
    from sru.core import golden, quantize

    asset, ctrl, cam, cmap = tiny_asset()
    # `render_lit` 一直要求 color_map（默认值改动前后都是同一个 ValueError），
    # 不会因为 bind_color 默认 True 就静默改变这一点。
    dm = np.zeros((int(asset.num_patches), 2, 2), dtype=np.int64)
    for kwargs in ({}, {"bind_color": False}):
        with pytest.raises(ValueError):
            lighting.render_lit(asset, ctrl, cam, shadow=None, disp_map=dm,
                                color_map=None, **kwargs)
    param = lighting.render_lit(asset, ctrl, cam, disp_map=None, color_map=cmap,
                                shadow=None, bind_color=False)
    plain = golden.render_stencil(
        ctrl, asset.patch_neighbors, asset.patch_row_template,
        asset.patch_row_local, asset.stencil_weights,
        quantize.quantize_camera(cam, rate=1.0),
        stencil_frac_bits=int(asset.stencil_frac_bits),
        double_sided=np.asarray(asset.patch_double_sided),
        flip=np.asarray(asset.patch_flip), visibility="microquad")
    assert plain.color_bound is False
    assert np.array_equal(plain.gbuffer, param.frame.gbuffer)
    assert np.array_equal(plain.depth, param.frame.depth)


def test_no_shadow_matches_direct_shade():
    asset, ctrl, cam, cmap = tiny_asset()
    lit = lighting.render_lit(asset, ctrl, cam, shadow=None, color_map=cmap,
                              disp_map=None, background=235)
    table = shade.table_from_asset(asset)
    direct = shade.shade(lit.frame, cmap, table, asset.patch_material,
                         lit.lights, lit.camq, unlit_eyes=False, outline=False,
                         background=235)
    assert np.array_equal(lit.rgb, direct)
    assert lit.vis is None


def test_dsm_runs_and_cache_is_identical():
    asset, ctrl, cam, cmap = tiny_asset()
    cache: dict = {}
    a = lighting.render_lit(asset, ctrl, cam, shadow="dsm", color_map=cmap,
                            disp_map=None, res=32, subsample=2, layers=2,
                            g_px=4, light_cache=cache)
    assert a.vis is not None and a.dsm is not None and a.dsm.nodes == 8
    assert a.cache_hit is False and len(cache) == 1
    b = lighting.render_lit(asset, ctrl, cam, shadow="dsm", color_map=cmap,
                            disp_map=None, res=32, subsample=2, layers=2,
                            g_px=4, light_cache=cache)
    assert b.cache_hit is True
    assert np.array_equal(a.rgb, b.rgb)
    assert np.array_equal(np.asarray(a.vis), np.asarray(b.vis))


def test_cpu_cuda_render_lit_bit_identical():
    asset, ctrl, cam, cmap = tiny_asset()
    xp.set_backend("cpu")
    try:
        cpu = lighting.render_lit(asset, ctrl, cam, shadow="dsm", color_map=cmap,
                                  disp_map=None, res=32, subsample=2, layers=2,
                                  g_px=4)
    except Exception:
        pass
    try:
        xp.set_backend("cuda")
    except Exception:
        pytest.skip("没有 CUDA 后端")
    old_min, old_quads = xp.MIN_ELEMS, xp.MIN_QUADS
    try:
        # 小帧低于默认门槛；把门槛压到 0，确保相机通道真的走 CUDA。
        xp.MIN_ELEMS = 0
        xp.MIN_QUADS = 0
        gpu = lighting.render_lit(asset, ctrl, cam, shadow="dsm",
                                  color_map=cmap, disp_map=None, res=32,
                                  subsample=2, layers=2, g_px=4)
        assert np.array_equal(cpu.rgb, np.asarray(xp.asnumpy(gpu.rgb)))
        assert np.array_equal(np.asarray(cpu.vis),
                              np.asarray(xp.asnumpy(gpu.vis)))
    finally:
        xp.MIN_ELEMS, xp.MIN_QUADS = old_min, old_quads
        xp.set_backend("cpu")
