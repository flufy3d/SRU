"""M2.53：等级只由该片自己决定的规则（`sru/asset/levels.py`）。

覆盖三件事：
- 平坦色片落到低等级、带棋盘图案的片拿到高等级（内容自适应代替零件名下限表）；
- 改一个单元的笼，其它单元的等级数组逐片不变（噪声的定义性质）；
- 默认规则（view）的参数仍是原来的值，新增开关不改变默认路径。
"""

import inspect

import numpy as np

from sru.asset import levels as LV
from sru.asset import compile as C


def _plane_net(nx=4, ny=4, size=0.01, z=0.0):
    """一块平面片的 4×4 控制点（米）。"""
    xs = np.linspace(0.0, size, nx)
    ys = np.linspace(0.0, size, ny)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    Cc = np.stack([X, Y, np.full_like(X, z)], axis=-1)
    return Cc


def test_flat_color_falls_to_level_1():
    ref = np.full((32, 32, 3), 137.0)
    assert LV.content_level(ref, 8.0, 4.0) == 1


def test_checkerboard_keeps_high_level():
    # 每个纹素交替 0/255：任何降档都会把黑白平均掉
    ii, jj = np.meshgrid(np.arange(32), np.arange(32), indexing="ij")
    ref = np.where(((ii + jj) % 2)[..., None] > 0, 255.0, 0.0).repeat(3, axis=2)
    assert LV.content_level(ref, 8.0, 4.0) == 32
    # 放宽阈值以后可以降一点，但不该降到 1
    assert LV.content_level(ref, 40.0, 40.0) > 1


def test_content_level_is_monotone_in_threshold():
    rng = np.random.default_rng(1)
    ref = rng.integers(0, 256, size=(32, 32, 3)).astype(np.float64)
    tight = LV.content_level(ref, 8.0, 4.0)
    loose = LV.content_level(ref, 40.0, 20.0)
    assert 1 <= loose <= tight <= 32


def test_smooth_gradient_lands_low():
    x = np.linspace(0.0, 255.0, 32)[None, :].repeat(32, axis=0)
    ref = np.stack([x, x, x], axis=-1)
    # 纯线性渐变在 8 级色阶/半步的边缘误差内可降到 16
    assert LV.content_level(ref, 8.0, 4.0) <= 16


def test_size_levels_use_only_own_patch():
    """改一片的控制点，只有这一片的尺寸等级会变。"""
    Cc = np.stack([_plane_net(size=0.01), _plane_net(size=0.02),
                   _plane_net(size=0.006)], axis=0)
    base = LV.size_levels(Cc, 0.7)
    Cc2 = Cc.copy()
    Cc2[1] = _plane_net(size=0.05)          # 只改第二片
    out = LV.size_levels(Cc2, 0.7)
    assert out[0] == base[0] and out[2] == base[2]
    assert out[1] > base[1]


def test_arc_lengths_are_mm_and_reasonable():
    au, av = LV.patch_arc_lengths(np.stack([_plane_net(size=0.01)], axis=0))
    assert abs(float(au[0]) - 10.0) < 0.05
    assert abs(float(av[0]) - 10.0) < 0.05


def test_disp_level_flat_and_bumpy():
    flat = np.zeros((16, 16))
    assert LV.disp_content_level(flat, 0.1, 0.03) == 1
    ii, jj = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    bumpy = np.where(((ii + jj) % 2) > 0, 0.5, -0.5)
    assert LV.disp_content_level(bumpy, 0.1, 0.03) == 16
    ramp = (ii / 15.0) * 0.2
    assert LV.disp_content_level(ramp, 0.1, 0.03) < 16


def test_default_level_rule_is_view():
    """默认规则仍是 view（逐位不变的默认输出），intrinsic 只在显式选择时启用。"""
    sig = inspect.signature(C.compile_asset)
    assert sig.parameters["level_rule"].default == "view"
    assert sig.parameters["level_opts"].default is None
    assert C.BAKE_LEVEL_MAX == 32
    assert "脸皮" in C.BAKE_LEVEL_FLOORS
