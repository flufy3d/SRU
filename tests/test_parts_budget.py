"""部件预算表与路线排除规则：领口 / 眼睛 / 头饰的弦收缩预算、荷叶边路线与等级下限。

这些规则都是从实测里提炼出来的纯配置/纯函数（`tools/cage/build.py` 的 `TIER`、
`QS_*` 表、`ruffle_route_allowed`；`sru/asset/compile.py` 的 `apply_level_floors`），
不需要加载模型或渲染。
"""

from pathlib import Path

import numpy as np

from sru.asset.compile import apply_level_floors

from tools.cage import build as _m4b

REPO = Path(__file__).resolve().parents[1]
HEADDRESS = ("head_back_Head_p0", 1)
TIER = _m4b.TIER[5000]


def _groups():
    return {tuple(c): int(n) for c, n in TIER["qs_groups"]}


# ---------------------------------------------------------------- 领口 / 头发 / 脸部小件

def test_ruffle_route_blocked_for_collar():
    """领口立褶领（上衣分量 6）不走荷叶边路线，普通衣片仍然可以走。"""
    assert ("upper_body_Body_p0", 6) in _m4b.QS_KEEP_RUFFLE
    assert not _m4b.ruffle_route_allowed("upper_body_Body_p0", 6, "衣服-上身")
    # 同一单元的其它分量（袖口花边等）不受影响
    assert _m4b.ruffle_route_allowed("upper_body_Body_p0", 3, "衣服-上身")
    assert _m4b.ruffle_route_allowed("skirt_Spring_59_skirt_p0", 0, "衣服-裙摆")


def test_ruffle_route_blocked_for_hair_and_face_parts():
    """头发、脸部小件（_FACE_QS）本来就不走荷叶边路线。"""
    assert not _m4b.ruffle_route_allowed("hair_main_Hair_p0", 0, "头发-主发块")
    assert not _m4b.ruffle_route_allowed("mouth_lip_Head_p4", 0, "口内-唇")
    assert not _m4b.ruffle_route_allowed("body_skin_Body_p3", 3, "身体皮肤")


def test_face_parts_skip_degrade_routes():
    """睫毛 / 眉毛 / 脸皮按脸部小件对待，荷叶边与降级判定都不许命中。"""
    for cat in ("睫毛", "眉毛", "脸皮"):
        assert cat in _m4b._FACE_QS
        assert not _m4b.ruffle_route_allowed("lash_Head_p0_xneg", 11, cat)
    # 头发与脸部小件以外的类别不受影响
    assert _m4b.ruffle_route_allowed("upper_body_Body_p0", 3, "衣服-上身")


# ---------------------------------------------------------------- 5000 档预算

def test_lash_brow_face_have_own_quadsimp_budget():
    """5000 档给这三类单独预算；脸皮预算要压得住 1800 点这一档。"""
    g = _groups()
    assert g[("睫毛",)] >= 100
    assert g[("眉毛",)] >= 80
    assert (("脸皮",) in g) and 1800 <= g[("脸皮",)] <= 2500


def test_lash_brow_not_on_sheet_route_any_more():
    """睫毛 / 眉毛改走弦收缩后，5000 档不再有 laces / brows 的 sheet 目标。"""
    assert "laces" not in TIER
    assert "brows" not in TIER
    # 其它档位仍然是 sheet 路线（4000 / 3000 没有 qs_groups）
    assert "laces" in _m4b.TIER[4000] and "brows" in _m4b.TIER[3000]


# ---------------------------------------------------------------- 头饰褶边

def test_headdress_kept_out_of_ruffle_route():
    """头饰花边不走荷叶边路线（带状网格会把褶子平均成一条鼓包），领口除外其它片仍可走。"""
    assert HEADDRESS in _m4b.QS_KEEP_RUFFLE
    assert not _m4b.ruffle_route_allowed("head_back_Head_p0", 1, "头部-后脑皮肤")
    # 只按 (单元, 分量) 排除，不按类别排除：别处同类别/别的分量的荷叶边照旧走带状网格
    assert _m4b.ruffle_route_allowed("lower_body_Body_p1", 0, "衣服-下身")
    assert _m4b.ruffle_route_allowed("upper_body_Body_p0", 3, "衣服-上身")


def test_headdress_has_no_crease_and_a_solo_cap():
    """头饰片不标折痕（18 条硬边让四边配对不规整），单独收缩有 900 点上限。"""
    assert HEADDRESS in _m4b.QS_NO_CREASE
    assert ("upper_body_Body_p0", 6) not in _m4b.QS_NO_CREASE   # 领口仍然用模板折痕
    assert _m4b.QS_SOLO_TARGET[HEADDRESS] == 900
    # 面片预算：这一片最多净增 600 片（15430 + 600 = 16030），900 点档实测 833 片。
    assert 0 < _m4b.QS_SOLO_TARGET[HEADDRESS] <= 950
    assert set(_m4b.QS_SOLO_TARGET) <= _m4b.QS_KEEP_RUFFLE


# ---------------------------------------------------------------- 烘焙等级下限

def test_level_floors_only_for_visible_patches():
    """可见片按下限提级；看不见、又不在 always_floor 里的片保持原级。"""
    levels = np.array([1, 2, 1, 8], dtype=np.int64)
    vis = np.array([16, 0, 0, 8], dtype=np.int64)
    cats = ["衣服-上身", "衣服-上身", "头发-主发块", "口内-唇"]
    out = apply_level_floors(levels, vis, cats, {"衣服-上身": 32, "头发-主发块": 32, "口内-唇": 32})
    assert out.tolist() == [32, 2, 1, 32]
    assert levels.tolist() == [1, 2, 1, 8]          # 不改原数组


def test_level_floor_for_invisible_tongue():
    """口内-舌在预设镜头里看不见，但下限仍然要生效（近景色带）。"""
    levels = np.array([1, 1], dtype=np.int64)
    vis = np.array([0, 0], dtype=np.int64)
    cats = ["口内-舌", "口内-牙"]
    out = apply_level_floors(levels, vis, cats, {"口内-舌": 32, "口内-牙": 16},
                             always_floor=("口内-舌",))
    assert out.tolist() == [32, 1]
