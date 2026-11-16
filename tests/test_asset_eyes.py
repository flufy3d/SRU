"""M2.38：睫毛 / 眉毛 / 脸皮的路线与预算。

三条规则都是从实测里提炼出来的（见 docs/results/m2_38_eyes.md），都是纯配置/纯函数，
不需要加载模型：
- 睫毛、眉毛、脸皮加入 `_FACE_QS`：不做荷叶边 / 方球 / 鼓形判定，也不做小零件降级；
- 5000 档给这三类各一份弦收缩预算；
- 睫毛、眉毛不再走 sheet / template 路线（`laces` / `brows` 两行预算在 5000 档撤掉）。
"""

import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("m2_4b_cage", REPO / "scripts" / "m2_4b_cage.py")
_m4b = importlib.util.module_from_spec(_spec)
sys.modules["m2_4b_cage"] = _m4b      # dataclass 需要模块已注册
_spec.loader.exec_module(_m4b)

TIER = _m4b.TIER[5000]


def _groups():
    return {tuple(c): int(n) for c, n in TIER["qs_groups"]}


def test_face_parts_skip_degrade_routes():
    """睫毛 / 眉毛 / 脸皮按脸部小件对待，荷叶边与降级判定都不许命中。"""
    for cat in ("睫毛", "眉毛", "脸皮"):
        assert cat in _m4b._FACE_QS
        assert not _m4b.ruffle_route_allowed("lash_Head_p0_xneg", 11, cat)
    # 头发与脸部小件以外的类别不受影响
    assert _m4b.ruffle_route_allowed("upper_body_Body_p0", 3, "衣服-上身")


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
