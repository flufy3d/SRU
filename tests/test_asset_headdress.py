"""M2.39：头饰褶边（`head_back_Head_p0` 分量 1）的路线、折痕与单独预算。

三条规则都是从实测里提炼出来的，各自是纯数据/纯函数，不需要加载模型或渲染：
- `scripts/m2_4b_cage.py` 的 `QS_KEEP_RUFFLE` / `ruffle_route_allowed`：不走荷叶边路线；
- `QS_NO_CREASE`：不标折痕边；
- `QS_SOLO_TARGET`：单独收缩时的点数上限（净增面片压进 +600 的余量）。
"""

import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("m2_4b_cage", REPO / "scripts" / "m2_4b_cage.py")
_m4b = importlib.util.module_from_spec(_spec)
sys.modules["m2_4b_cage"] = _m4b      # dataclass 需要模块已注册
_spec.loader.exec_module(_m4b)

HEADDRESS = ("head_back_Head_p0", 1)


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
