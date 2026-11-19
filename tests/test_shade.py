"""M4.1 着色模型的单元测试（全整数、CPU/CUDA 逐位、边界与回退）。

全部用 8×8 的合成 G-buffer，不读资产、不渲染，整套 < 1 秒。
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from sru.core import golden, xp
from sru.shading import shade


# --------------------------------------------------------------------------- #
# 合成 G-buffer
# --------------------------------------------------------------------------- #


def make_frame(h=8, w=8, depth=None, normal=None, patch=None, u=128, v=128):
    h = int(h)
    w = int(w)
    depth = (np.full((h, w), 1000, dtype=np.int64) if depth is None
             else np.asarray(depth, dtype=np.int64))
    normal = (np.zeros((h, w, 3), dtype=np.int64) if normal is None
              else np.asarray(normal, dtype=np.int64))
    if not normal.any():
        normal[..., 2] = 1 << 14
    patch = (np.zeros((h, w), dtype=np.int64) if patch is None
             else np.asarray(patch, dtype=np.int64))
    uu = np.full((h, w), int(u), dtype=np.int64)
    vv = np.full((h, w), int(v), dtype=np.int64)
    gb = golden._pack_gbuffer(depth.reshape(-1), normal.reshape(-1, 3),
                              patch.reshape(-1), uu.reshape(-1), vv.reshape(-1), h, w)
    return golden.GoldenFrame(
        color=np.zeros((h, w, 3), dtype=np.uint8),
        depth=depth, patch_id=patch, u=uu, v=vv, stats={},
        normal=normal, gbuffer=gb.reshape(h, w).astype(np.uint64))


def make_table(*rows):
    return shade.ShadeTable.from_materials(list(rows))


def mat(toony=0.9, shift=0.0, base=1.0, scf=0.5, rim=(0, 0, 0),
        outline_width=0.0, outline_color=(0, 0, 0), emissive=0.0,
        shade_class="skin"):
    return {
        "category": "test", "shade_class": shade_class,
        "mtoon": {
            "base_color_factor": [base, base, base],
            "shade_color_factor": [scf, scf, scf],
            "shade_is_base_texture": True,
            "shading_shift": shift, "shading_toony": toony,
            "rim_color": list(rim), "rim_fresnel_power": 1,
            "rim_lift": 0.0, "rim_lighting_mix": 0.0,
            "outline_width": outline_width, "outline_width_mode":
                ("mesh" if outline_width > 0 else "none"),
            "outline_color": list(outline_color),
            "outline_lighting_mix": 1.0,
            "emissive_factor": [emissive] * 3, "emissive_strength": 1.0,
            "uv_animation": {"scroll_x": 0, "scroll_y": 0, "rotation": 0},
        },
    }


def lights(direction=(0, 0, 1 << 14), weight=(4096, 4096, 4096), hemi=False):
    d = np.asarray(direction, dtype=np.int64).reshape(1, 3)
    w = np.asarray(weight, dtype=np.int64).reshape(1, 3)
    if hemi:
        return shade.Lights(
            dirs_q14=d, weights_q12=w,
            hemi_dir_q14=np.array([0, 0, 1 << 14], dtype=np.int64),
            hemi_sky_q12=np.array([1024, 1024, 1024], dtype=np.int64),
            hemi_ground_q12=np.array([256, 256, 256], dtype=np.int64))
    return shade.Lights(
        dirs_q14=d, weights_q12=w,
        hemi_dir_q14=np.array([0, 0, 1 << 14], dtype=np.int64),
        hemi_sky_q12=np.zeros(3, dtype=np.int64),
        hemi_ground_q12=np.zeros(3, dtype=np.int64))


CAM = SimpleNamespace(focal=100.0, width=8, height=8)


def white_map():
    # 1×1 的 RGB565 白：取样函数要求 S>=2，所以用 2×2 全白。
    return np.full((1, 2, 2), (31 << 11) | (63 << 5) | 31, dtype=np.int64)


def sRGB_from_linear(x):
    x = np.asarray(x, dtype=np.float64)
    y = np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)
    return int(round(float(np.clip(y, 0, 1) * 255)))


# --------------------------------------------------------------------------- #
# 色阶：光照为零 -> 阴影色；N·L=1 -> 底色
# --------------------------------------------------------------------------- #


def test_zero_light_gives_shade_color():
    frame = make_frame()
    table = make_table(mat(toony=0.9, scf=0.5))
    # 光背对法线：dot = -1 -> shading = 0 -> 只剩 shadeColor。
    rgb = shade.shade(frame, white_map(), table, np.zeros(8, dtype=np.int64),
                      lights(direction=(0, 0, -(1 << 14))), CAM)
    expect = sRGB_from_linear(0.5)
    assert np.all(np.abs(rgb.astype(int) - expect) <= 1)


def test_full_light_gives_base_color():
    frame = make_frame()
    table = make_table(mat(toony=0.9, scf=0.5))
    rgb = shade.shade(frame, white_map(), table, np.zeros(8, dtype=np.int64),
                      lights(), CAM)
    # 白底 × 1.0 光，线性 1.0 -> 255。
    assert np.all(rgb == 255)


def test_emissive_is_q12_linear():
    frame = make_frame()
    # 0.25 不会触发「自发光很强 → 不光照」的阈值；白底 + 无光 + 阴影色 0，
    # 只剩自发光，输出应为 sRGB(0.25)。
    table = make_table(mat(emissive=0.25, scf=0.0))
    rgb = shade.shade(frame, white_map(), table, np.zeros(8, dtype=np.int64),
                      lights(direction=(0, 0, -(1 << 14)), weight=(0, 0, 0)), CAM)
    expect = sRGB_from_linear(0.25)
    assert np.all(np.abs(rgb.astype(int) - expect) <= 1), rgb[0, 0]


def test_shade_ratio_tracks_mtoon():
    frame = make_frame()
    for scf in (0.64, 0.5, 0.25):
        table = make_table(mat(scf=scf))
        rgb = shade.shade(frame, white_map(), table, np.zeros(8, dtype=np.int64),
                          lights(direction=(0, 0, -(1 << 14))), CAM)
        expect = sRGB_from_linear(scf)
        assert np.all(np.abs(rgb.astype(int) - expect) <= 1), (scf, rgb[0, 0])


# --------------------------------------------------------------------------- #
# 整数边界 / 溢出
# --------------------------------------------------------------------------- #


def test_overflow_clips_and_does_not_wrap():
    frame = make_frame()
    # 极端：最大光权、白色底、toony=0、shift=1；输出必须夹到 255。
    table = make_table(mat(toony=0.0, shift=1.0, scf=1.0))
    rgb = shade.shade(frame, white_map(), table, np.zeros(8, dtype=np.int64),
                      lights(weight=(65535, 65535, 65535)), CAM)
    assert rgb.min() == 255 and rgb.max() == 255
    # 另一个极端：负 shift、阴影色 0、光背向；输出必须是 0，不能回绕成亮色。
    table = make_table(mat(toony=0.0, shift=-1.0, scf=0.0))
    rgb = shade.shade(frame, white_map(), table, np.zeros(8, dtype=np.int64),
                      lights(direction=(0, 0, -(1 << 14)),
                             weight=(65535, 65535, 65535)), CAM)
    assert rgb.min() == 0 and rgb.max() == 0


def test_extreme_normals_and_depth():
    # 八面体法线的四个极端方向 + 最大 16 位深度，不能抛异常/越界。
    h = w = 4
    normal = np.zeros((h, w, 3), dtype=np.int64)
    normal[0, 0] = (1 << 14, 0, 0)
    normal[0, 1] = (-(1 << 14), 0, 0)
    normal[0, 2] = (0, 1 << 14, 0)
    normal[0, 3] = (0, 0, -(1 << 14))
    frame = make_frame(h, w, depth=np.full((h, w), (1 << 16) - 1),
                       normal=normal)
    table = make_table(mat())
    rgb = shade.shade(frame, white_map(), table, np.zeros(8, dtype=np.int64),
                      lights(hemi=True), CAM)
    assert rgb.shape == (h, w, 3)
    assert rgb.min() >= 0 and rgb.max() <= 255


# --------------------------------------------------------------------------- #
# 描边开关
# --------------------------------------------------------------------------- #


def _edge_frame():
    h, w = 8, 8
    depth = np.full((h, w), 1000, dtype=np.int64)
    depth[:, 4:] = 2000
    patch = np.zeros((h, w), dtype=np.int64)
    patch[:, 4:] = 1
    return make_frame(h, w, depth=depth, patch=patch)


def test_outline_switch():
    frame = _edge_frame()
    table = make_table(mat(outline_width=1.0, outline_color=(0, 0, 0)),
                       mat(outline_width=1.0, outline_color=(0, 0, 0)))
    rgb, stroke = shade.shade(frame, white_map(), table,
                              np.zeros(8, dtype=np.int64), lights(), CAM,
                              outline=True, return_stroke=True)
    assert stroke.sum() > 0
    # 边界两侧都打标，且描边像素是黑色。
    assert stroke[:, 3].any() and stroke[:, 4].any()
    assert np.all(rgb[stroke] == 0)
    _rgb, stroke_off = shade.shade(frame, white_map(), table,
                                   np.zeros(8, dtype=np.int64), lights(), CAM,
                                   outline=False, return_stroke=True)
    assert stroke_off.sum() == 0


def test_outline_disabled_material_is_not_stroked():
    frame = _edge_frame()
    table = make_table(mat(outline_width=0.0), mat(outline_width=0.0))
    _rgb, stroke = shade.shade(frame, white_map(), table,
                               np.zeros(8, dtype=np.int64), lights(), CAM,
                               outline=True, return_stroke=True)
    assert stroke.sum() == 0


# --------------------------------------------------------------------------- #
# 旧资产：没有材质表 -> 平光，逐位相同
# --------------------------------------------------------------------------- #


def test_old_asset_without_material_table_is_flat():
    frame = make_frame()
    cm = white_map()
    table = shade.ShadeTable.from_materials(
        [{"category": "旧", "color": [1, 2, 3]}])
    assert not table.has_table
    a = shade.shade(frame, cm, table, np.zeros(8, dtype=np.int64), lights(), CAM)
    b = shade.flat_image(frame, cm)
    assert np.array_equal(a, b)
    # 完全不给表也一样。
    c = shade.shade(frame, cm, None, None, lights(), CAM)
    assert np.array_equal(c, b)


# --------------------------------------------------------------------------- #
# CPU / CUDA 逐位相同
# --------------------------------------------------------------------------- #


@pytest.mark.skipif(not xp.cp_available(), reason="CuPy/CUDA 不可用")
def test_cpu_cuda_bit_identical():
    frame = _edge_frame()
    cm = white_map()
    table = make_table(mat(outline_width=1.0, outline_color=(0.0, 0.0, 0.0),
                           rim=(0.2, 0.1, 0.3)),
                       mat(shade_class="eye"))
    pmat = np.zeros(8, dtype=np.int64)
    # 先 CPU
    xp.set_backend("cpu")
    cpu_rgb, cpu_stroke = shade.shade(
        frame, cm, table, pmat, lights(hemi=True), CAM,
        outline=True, return_stroke=True)
    try:
        xp.set_backend("cuda")
        cp = xp.cp
        gpu_frame = golden.GoldenFrame(
            color=cp.asarray(frame.color), depth=cp.asarray(frame.depth),
            patch_id=cp.asarray(frame.patch_id), u=cp.asarray(frame.u),
            v=cp.asarray(frame.v), stats={},
            normal=cp.asarray(frame.normal), gbuffer=cp.asarray(frame.gbuffer))
        gpu_rgb, gpu_stroke = shade.shade(
            gpu_frame, cm, table, pmat, lights(hemi=True), CAM,
            outline=True, return_stroke=True)
    finally:
        xp.set_backend("cpu")
    assert np.array_equal(cpu_rgb, gpu_rgb)
    assert np.array_equal(cpu_stroke, gpu_stroke)
