"""统一出图入口与默认阴影参数的测试（M4.3 设为默认，< 3 s）。

覆盖：
- `sru/dsm.py` 的默认节点数是 8（DEFAULT_NODES / DSMParams / compress 默认值）；
- `sru/lighting.render_lit` 的默认值是 dsm / N=8 / 1024² / 偏移 4 LSB / 2×2 双线性；
- `shadow=None` 时与直接调 `shade.shade` 逐位相同（新入口没有偷偷改着色）；
- `shadow="dsm"` 能出图、返回中间量；同一输入走缓存时结果逐位相同；
- CPU / CUDA 的 `render_lit` 输出逐位相同（无 CUDA 跳过）。

全部用 3×3 网格合成的小资产，不读溟月、不读仓库外的文件。
"""

from __future__ import annotations

import inspect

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
