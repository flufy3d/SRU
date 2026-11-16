"""M2.37：领口立褶领的路线选择 + 烘焙等级下限。

两条规则都是从实测里提炼出来的，各自是一个纯函数，不需要加载模型/渲染：
- `scripts/m2_4b_cage.py` 的 `ruffle_route_allowed`：哪些片不能走荷叶边路线；
- `sru/asset/compile.py` 的 `apply_level_floors`：类别烘焙等级下限。
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("m2_4b_cage", REPO / "scripts" / "m2_4b_cage.py")
_m4b = importlib.util.module_from_spec(_spec)
sys.modules["m2_4b_cage"] = _m4b      # dataclass 需要模块已注册
_spec.loader.exec_module(_m4b)

from sru.asset.compile import apply_level_floors  # noqa: E402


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
