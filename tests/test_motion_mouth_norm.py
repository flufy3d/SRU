"""嘴形组归一化（docs/spec/vrm-motion-bridge-v0.md §3.1.1）。

规则：嘴形组 = 名字以 mouth_ 开头且有表情目标的所有 Motion State 维度。
先按映射表算出带 gain、带钳制的权重，合计 S > 1 时整组乘以 1/S；S ≤ 1 时不变。
本文件只验证映射行为，不动 Motion State v0 的 18 维契约。
"""

import numpy as np
import pytest

from sru.rig import motion as M


MOUTH_GROUP_EXPECTED = (
    "mouth_open",
    "mouth_smile",
    "mouth_frown",
    "mouth_o",
    "mouth_u",
    "mouth_close",
)

# 维度 -> (表情名, 增益)，直接取自映射表，测试里不另写一份数值。
MOUTH_TARGETS = {
    dim: M.EXPRESSION_BINDINGS[dim][0] for dim in MOUTH_GROUP_EXPECTED
}


def motion_with(**dims: float) -> np.ndarray:
    m = np.zeros(M.NUM_DIMS, dtype=np.float64)
    for name, value in dims.items():
        m[M.DIM_INDEX[name]] = value
    return m


def raw_weights(motion: np.ndarray) -> dict[str, float]:
    """归一化之前的权重：与 `expression_weights` 相同的 gain、钳制和 max 合并。"""
    m = np.asarray(motion, dtype=np.float64).reshape(M.NUM_DIMS)
    out: dict[str, float] = {}
    for dim, binds in M.EXPRESSION_BINDINGS.items():
        value = M.clamp(float(m[M.DIM_INDEX[dim]]), 0.0, 1.0)
        for name, gain in binds:
            w = M.clamp(value * gain, 0.0, 1.0)
            if w > out.get(name, 0.0):
                out[name] = w
    return out


def test_group_is_exactly_the_mapped_mouth_dims():
    assert M.MOUTH_GROUP_DIMS == MOUTH_GROUP_EXPECTED
    for dim in MOUTH_GROUP_EXPECTED:
        assert dim.startswith("mouth_")
        assert dim in M.EXPRESSION_BINDINGS


@pytest.mark.parametrize("dim", MOUTH_GROUP_EXPECTED)
def test_single_mouth_dim_at_one_is_unchanged(dim):
    """单个嘴形为 1 时 S <= 1，权重保持映射表的原值。"""
    name, gain = MOUTH_TARGETS[dim]
    weights = M.expression_weights(motion_with(**{dim: 1.0}))
    assert weights[name] == pytest.approx(gain, abs=1e-12)
    assert sum(weights.values()) == pytest.approx(gain, abs=1e-12)


@pytest.mark.parametrize("dim", MOUTH_GROUP_EXPECTED)
def test_single_mouth_dim_below_one_is_unchanged(dim):
    name, gain = MOUTH_TARGETS[dim]
    weights = M.expression_weights(motion_with(**{dim: 0.5}))
    assert weights[name] == pytest.approx(0.5 * gain, abs=1e-12)


def test_combo_2_33_sums_to_one_and_keeps_ratios():
    """expression_combo：0.48 + 0.98 + 0.87 = 2.33。"""
    motion = motion_with(mouth_open=0.48, mouth_smile=0.98, mouth_o=0.87)
    before = raw_weights(motion)
    weights = M.expression_weights(motion)

    names = [MOUTH_TARGETS[d][0] for d in ("mouth_open", "mouth_smile", "mouth_o")]
    raw_sum = sum(before[n] for n in names)
    total = sum(weights[n] for n in names)
    assert raw_sum == pytest.approx(2.33, abs=1e-6)
    assert total == pytest.approx(1.0, abs=1e-12)
    assert total < raw_sum

    for name in names:
        assert weights[name] == pytest.approx(before[name] / raw_sum, rel=1e-12)
        # 比例不变：归一化后权重之比等于归一化前权重之比。
        assert weights[name] / weights[names[0]] == pytest.approx(
            before[name] / before[names[0]], rel=1e-12
        )


def test_non_mouth_dims_are_unaffected():
    dims = dict(
        mouth_open=0.48,
        mouth_smile=0.98,
        mouth_o=0.87,
        eye_blink_l=0.7,
        eye_blink_r=0.3,
        brow_raise=0.4,
        brow_furrow=0.2,
        eye_gaze_x=0.5,
        eye_gaze_y=-0.6,
        head_yaw=0.25,
    )
    with_mouth = M.expression_weights(motion_with(**dims))
    without_mouth = M.expression_weights(
        motion_with(**{**dims, "mouth_open": 0.0, "mouth_smile": 0.0, "mouth_o": 0.0})
    )
    non_mouth = set(without_mouth) - {MOUTH_TARGETS[d][0] for d in MOUTH_GROUP_EXPECTED}
    for name in non_mouth:
        assert with_mouth[name] == without_mouth[name]


def test_sum_at_or_below_one_is_bitwise_unchanged():
    motion = motion_with(
        mouth_open=0.2,
        mouth_smile=0.25,
        mouth_o=0.3,
        mouth_frown=0.05,
        mouth_close=0.1,
    )
    raw = raw_weights(motion)
    mouth_sum = sum(raw.get(MOUTH_TARGETS[d][0], 0.0) for d in MOUTH_GROUP_EXPECTED)
    assert mouth_sum <= 1.0

    weights = M.expression_weights(motion)
    assert weights == raw  # 逐位相同：没有乘任何系数


def test_mouth_close_participates_in_the_group():
    """mouth_close 对应 detail_ih（增益 0.65），因此与其它嘴形一起归一化。"""
    name, gain = MOUTH_TARGETS["mouth_close"]
    motion = motion_with(mouth_open=0.6, mouth_close=1.0)
    before = raw_weights(motion)
    weights = M.expression_weights(motion)
    raw_sum = before[name] + before[MOUTH_TARGETS["mouth_open"][0]]

    assert name == "detail_ih"
    assert gain == 0.65
    assert raw_sum == pytest.approx(1.25, abs=1e-6)
    assert weights[name] == pytest.approx(before[name] / raw_sum, rel=1e-12)
    assert weights[MOUTH_TARGETS["mouth_open"][0]] == pytest.approx(
        before[MOUTH_TARGETS["mouth_open"][0]] / raw_sum, rel=1e-12
    )
    assert weights[name] + weights[MOUTH_TARGETS["mouth_open"][0]] == pytest.approx(
        1.0, abs=1e-12
    )


def test_weight_vector_uses_normalized_weights():
    motion = motion_with(mouth_open=0.48, mouth_smile=0.98, mouth_o=0.87)
    names = ["detail_aa", "detail_happy_mouth", "detail_oh", "detail_blink_L"]
    vec = M.expression_weight_vector(motion, names)
    weights = M.expression_weights(motion)
    assert vec.tolist() == [weights.get(n, 0.0) for n in names]
    assert vec[:3].sum() == pytest.approx(1.0, abs=1e-12)
    assert vec[3] == 0.0
