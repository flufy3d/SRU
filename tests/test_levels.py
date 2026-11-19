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


def test_default_level_rule_is_intrinsic():
    """M2.63 起默认规则是 intrinsic（正式资产按它编）；view 改为显式选。
    默认输出从「与 m247_shared.sru 逐字节相同」变成「与 m2.62 的正式资产逐字节相同」。"""
    sig = inspect.signature(C.compile_asset)
    assert sig.parameters["level_rule"].default == "intrinsic"
    assert sig.parameters["level_opts"].default is None
    assert C.BAKE_LEVEL_MAX == 32
    assert "脸皮" in C.BAKE_LEVEL_FLOORS


def test_old_rules_still_reachable():
    """旧模式（zero/view）保留为显式参数，用于复现旧资产。"""
    sig = inspect.signature(C.compile_asset)
    assert sig.parameters["disp_edge"].default == "shared"
    doc = C.compile_asset.__doc__ or ""
    assert "zero" in doc and "view" in doc


# ------------------------------------------------------------------ M2.55
def test_disp_content_adapts_to_the_field():
    """平坦位移 → 低等级；起伏 / 棋盘 → 高等级；阈值越松等级不升。"""
    ii, jj = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    flat = np.zeros((16, 16))
    ramp = (ii / 15.0) * 0.10            # 平滑斜面：0.1 mm 起伏
    bumpy = np.where(((ii + jj) % 2) > 0, 0.5, -0.5)
    assert LV.disp_content_level(flat, 0.05, 0.02) == 1
    assert LV.disp_content_level(ramp, 0.05, 0.02) <= 4
    assert LV.disp_content_level(bumpy, 0.05, 0.02) == 16
    loose = LV.disp_content_level(ramp, 0.20, 0.10)
    tight = LV.disp_content_level(ramp, 0.02, 0.01)
    assert 1 <= loose <= LV.disp_content_level(ramp, 0.05, 0.02) <= tight <= 16


def test_small_patch_can_reach_its_texel_cap():
    """小片（5 mm）只要贴图上有纹素，参考等级就能到 32 —— 不被片尺寸压住。

    `texel_cap_level` 的输入是片尺寸（mm）、该单元「uv 面积 / 三维面积」的比例、
    贴图分辨率；`reference_level` 只做 min(cap, max_level)，与密度/尺寸无关。
    """
    cap = int(LV.texel_cap_level(5.0, 5.0, 16.0, 2048, 2048, 32, slack=4.0))
    assert cap == 32
    assert int(LV.reference_level(np.array([cap]), 32)[0]) == 32
    # 同样大小但贴图几乎没有纹素（低频 uv、小贴图）：上限跟着内容走，不被尺寸抬起来
    cap_lo = int(LV.texel_cap_level(5.0, 5.0, 0.01, 16, 16, 32, slack=4.0))
    assert cap_lo < cap
    assert int(LV.reference_level(np.array([cap_lo]), 32)[0]) == cap_lo


def test_smoothing_does_not_cross_units():
    """改一个单元的笼：只有同一单元内的等级可能被平滑带动，别的单元逐片不变。"""
    from sru.asset.bake import _smooth_levels
    # 每个单元两片，共享一条边 (1,4)
    q = np.array([[0, 1, 4, 3], [1, 2, 5, 4]], dtype=np.int64)
    u0 = type("U", (), {"quads": q})()
    u1 = type("U", (), {"quads": q})()
    offsets = np.array([0, 2], dtype=np.int64)
    # 单元 0 内 16 / 1 -> 抬到 16 / 8；单元 1 两片都是 32，不该被单元 0 拉低
    base = np.array([16, 1, 32, 32], dtype=np.int64)
    out, _b, _a = _smooth_levels(base, [u0, u1], np.array([0, 0, 1, 1]), offsets)
    assert list(map(int, out)) == [16, 8, 32, 32]
    # 只改单元 0 的等级，单元 1 逐片不变
    base2 = base.copy()
    base2[:2] = [32, 1]
    out2, _b, _a = _smooth_levels(base2, [u0, u1], np.array([0, 0, 1, 1]), offsets)
    assert list(map(int, out2[2:])) == [32, 32]
