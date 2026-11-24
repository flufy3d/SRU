"""周期模型（`sru.core.cycle_model`）的测试：小场景 + 正式资产 4 路胸像。

小场景用茶壶 200×150（不读溟月资产）；最后一个测试在 `tmp/m41_shade.sru`
存在时按 RTL 实测 2 957 204 拍检查 4 路胸像，误差不超过 ±10%。为了把整个文件
压在 10 秒内，这个测试**不做顶点位移**（省掉读位移贴图与属主复制的开销）；
切分 / 面片数 / 四边形数与正式帧只差 33 个缝合三角形，估算是 −1.3%。
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from sru.core import cycle_model, fill, golden, quantize
from sru.scene.raster import Camera, look_at
from sru.scene.scenes import teapot

RTL_UPPER_4_LANE = 2_957_204


@pytest.fixture(scope="module")
def small_frame():
    """茶壶 200×150、切分间距 2 像素：prep + 深度图（只验证模型逻辑）。"""
    scene = teapot()
    cam = Camera(width=200, height=150, view=look_at((0.0, 2.2, 4.0), (0, 0, 0)))
    ctrl_q, index, basis = quantize.quantize_scene(scene)
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    prep = fill.prepare(ctrl_q, index, basis, cam_q, fill.density_from_g(32))
    fill.stitch_prepared(prep)
    frame = fill.render_prepared(prep, rule="exact_interp")
    return prep, frame.depth


def _est(prep, depth=None, **kw):
    return cycle_model.estimate(prep, hiz=depth is not None, depth=depth, **kw)


def test_estimate_is_integer_and_repeatable(small_frame):
    prep, depth = small_frame
    e1 = _est(prep, depth, lanes=4)
    e2 = _est(prep, depth, lanes=4)
    assert isinstance(e1["total"], int)
    assert all(isinstance(v, int) for v in e1["front"].values())
    assert all(isinstance(v, int) for v in e1["front_per_sub_q8"].values())
    assert all(isinstance(v, int) for v in e1["front_per_sub"].values())
    assert all(isinstance(ln["in_stall"], int) and isinstance(ln["color_wait"], int)
               for ln in e1["lane"])
    for key in ("total", "front", "front_per_sub", "front_per_sub_q8",
                "front_end", "tail", "lane", "lane_quads", "ddr"):
        assert e1[key] == e2[key], key
    # 分项之和 = 整帧
    assert sum(e1["front"].values()) + e1["tail"] == e1["total"]
    assert sum(ln["in_fire"] + ln["in_stall"] + ln["in_idle"]
               for ln in e1["lane"]) >= 0
    assert e1["quads"] <= e1["quads_all"]


def test_more_lanes_never_slower(small_frame):
    prep, depth = small_frame
    totals = [_est(prep, depth, lanes=n)["total"] for n in (1, 2, 4)]
    assert totals[0] >= totals[1] >= totals[2]


def test_deeper_queue_never_slower(small_frame):
    prep, depth = small_frame
    totals = [
        cycle_model.estimate(prep, lanes=4, hiz=True, depth=depth,
                             params=replace(cycle_model.DEFAULT_PARAMS,
                                            quad_depth=q))["total"]
        for q in (8, 32, 64)
    ]
    assert totals[0] >= totals[1] >= totals[2]


def test_hiz_off_has_at_least_as_many_quads(small_frame):
    prep, depth = small_frame
    on = cycle_model.estimate(prep, lanes=4, hiz=True, depth=depth)
    off = cycle_model.estimate(prep, lanes=4, hiz=False)
    assert off["quads"] >= on["quads"]
    assert off["hiz_culled"] == 0
    assert on["hiz_culled"] == on["quads_all"] - on["quads"]


def test_larger_front_constant_never_faster(small_frame):
    prep, depth = small_frame
    base = cycle_model.estimate(prep, lanes=4, hiz=True, depth=depth)
    for field, value in (("corner_cycles", 4), ("query_fixed", 20),
                         ("stitch_base", 80), ("up_per_vert_q8", 800)):
        params = replace(cycle_model.DEFAULT_PARAMS, **{field: value})
        est = cycle_model.estimate(prep, lanes=4, hiz=True, depth=depth,
                                   params=params)
        assert est["total"] >= base["total"], field


@pytest.fixture(scope="module")
def upper_prep(asset_m41):
    """正式资产 4 路胸像的 prep（不做位移，控制 10 秒预算）。"""
    from tools.evaluate_bake import make_camera

    asset = asset_m41
    ti, tw, _k = golden.build_stencil_terms(
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights)
    ctrl = np.asarray(golden.apply_stencils(
        np.asarray(asset.control_points, dtype=np.int64), ti, tw,
        frac_bits=int(asset.stencil_frac_bits)), dtype=np.int64).reshape(-1, 3)
    index = np.arange(ctrl.shape[0], dtype=np.int64).reshape(-1, 4, 4)
    cam = make_camera("upper", 800, 600)
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    order = np.asarray(golden.depth_bucket_order(ctrl, index, cam_q),
                       dtype=np.int64)
    prep = fill.prepare(ctrl, index, "bezier", cam_q, fill.density_from_g(64),
                        order=order)
    fill.stitch_prepared(prep)
    # 只取深度图给 Hi-Z 剔除用；法线用 flat 省时间，深度与 interp 逐位相同。
    frame = fill.render_prepared(prep, rule="exact_interp", normal_mode="flat")
    return prep, frame.depth


def test_miyue_upper_4_lanes_within_10_percent(upper_prep):
    prep, depth = upper_prep
    est = cycle_model.estimate(prep, lanes=4, hiz=True, depth=depth)
    err = est["total"] / RTL_UPPER_4_LANE - 1.0
    assert abs(err) <= 0.10, (est["total"], RTL_UPPER_4_LANE, err)
