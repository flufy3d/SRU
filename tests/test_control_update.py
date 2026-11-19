"""M3.1 控制点更新（定点模型）测试。

依赖 `tmp/m3_1_mingyue.sru` 的测试在文件缺失时 skip：那是溟月资产的工作副本，
不入仓库，且另一个代理会重做控制笼。
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from sru.rig import control_update as C
from sru.rig import motion as M

REPO = Path(__file__).resolve().parents[1]
ASSET_PATH = REPO / "tmp" / "m3_1_mingyue.sru"
CONTROL_UPDATE_PATH = REPO / "sru" / "rig" / "control_update.py"


# --------------------------------------------------------------------------- #
# 全整数检查
# --------------------------------------------------------------------------- #


def _assert_no_float(node):
    for n in ast.walk(node):
        if isinstance(n, ast.Constant) and isinstance(n.value, float):
            raise AssertionError(f"float literal at line {getattr(n, 'lineno', '?')}")
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div):
            raise AssertionError(f"true division at line {getattr(n, 'lineno', '?')}")
        if isinstance(n, ast.Call):
            func = n.func
            if isinstance(func, ast.Name) and func.id == "float":
                raise AssertionError(f"float() call at line {getattr(n, 'lineno', '?')}")
            if isinstance(func, ast.Attribute):
                if func.attr == "float" or func.attr.startswith("float"):
                    raise AssertionError(f"float attribute at line {getattr(n, 'lineno', '?')}")
                if func.attr == "astype" and n.args:
                    arg = n.args[0]
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and "float" in arg.value:
                        raise AssertionError(f"astype(float) at line {getattr(n, 'lineno', '?')}")


def test_control_update_has_no_float_ops():
    tree = ast.parse(CONTROL_UPDATE_PATH.read_text(encoding="utf-8"))
    _assert_no_float(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "math", "control_update.py 不能 import math"
        if isinstance(node, ast.ImportFrom):
            assert node.module != "math"


# --------------------------------------------------------------------------- #
# 合成数据（不依赖资产）
# --------------------------------------------------------------------------- #


def _synthetic_data(cp, idx, weights, cps=(), dx=(), dy=(), dz=()):
    """最小 ControlUpdateData：cp 为 Q12 整数 (V,3)。"""
    cp = np.asarray(cp, dtype=np.int64).reshape(-1, 3)
    idx = np.asarray(idx, dtype=np.int64).reshape(cp.shape[0], 4)
    weights = np.asarray(weights, dtype=np.int64).reshape(cp.shape[0], 4)
    return C.ControlUpdateData(
        control_points_q12=cp,
        cp_bone_indices=idx,
        cp_bone_weights=weights,
        expr_cps=[np.asarray(cps, dtype=np.int64)],
        expr_dx=[np.asarray(dx, dtype=np.int64)],
        expr_dy=[np.asarray(dy, dtype=np.int64)],
        expr_dz=[np.asarray(dz, dtype=np.int64)],
        expr_names=["synthetic"],
    )


def test_pure_rotation_hand_example():
    """1 个顶点、1 根骨骼：绕 Z 轴 +90°，(1,0,0) -> (0,1,0)。"""
    data = _synthetic_data(
        cp=[[4096, 0, 0]],
        idx=[[0, 0, 0, 0]],
        weights=[[4096, 0, 0, 0]],
    )
    rot = np.zeros((1, 3, 3), dtype=np.int64)
    rot[0] = [[0, -16384, 0], [16384, 0, 0], [0, 0, 16384]]  # Q14
    trans = np.zeros((1, 3), dtype=np.int64)
    out = C.update(data, [0], rot, trans)
    assert out.tolist() == [[0, 4096, 0]]


def test_expression_rounding_is_half_up():
    """α = 1/2（Q16 32768）、Δ = 16 ulp Q16（= 1 ulp Q12）-> 0.5 ulp Q12，半数向上变 1。"""
    data = _synthetic_data(
        cp=[[0, 0, 0]],
        idx=[[0, 0, 0, 0]],
        weights=[[4096, 0, 0, 0]],
        cps=[0], dx=[16], dy=[0], dz=[0],
    )
    rot = np.zeros((1, 3, 3), dtype=np.int64)
    rot[0] = np.eye(3, dtype=np.int64) * 16384
    trans = np.zeros((1, 3), dtype=np.int64)
    out = C.update(data, [32768], rot, trans)
    assert out.tolist() == [[1, 0, 0]]


def test_weights_sum_check_and_saturation():
    data = _synthetic_data(
        cp=[[4096, 0, 0]],
        idx=[[0, 0, 0, 0]],
        weights=[[4096, 0, 0, 0]],
    )
    assert int(data.cp_bone_weights.sum(axis=1)[0]) == C.SKIN_WEIGHT_ONE
    rot = np.zeros((1, 3, 3), dtype=np.int64)
    rot[0] = np.eye(3, dtype=np.int64) * 16384
    # 平移 100 m：Q20 = 104857600，输出会被饱和到 int16 上限。
    trans = np.array([[104857600, 0, 0]], dtype=np.int64)
    out, saturated = C.update(data, [0], rot, trans, return_saturated=True)
    assert saturated == 1
    assert out.tolist() == [[C.INT16_MAX, 0, 0]]


# --------------------------------------------------------------------------- #
# 资产上的整条链路（缺资产时 skip）
# --------------------------------------------------------------------------- #

pytestmark_asset = pytest.mark.skipif(
    not ASSET_PATH.exists(), reason=f"缺少 {ASSET_PATH}")


@pytest.fixture(scope="module")
def asset_bundle():
    if not ASSET_PATH.exists():
        pytest.skip(f"缺少 {ASSET_PATH}")
    from sru.asset.format import read_sru

    asset = read_sru(ASSET_PATH)
    data = C.ControlUpdateData.from_asset(asset)
    pose = M.PoseRig.from_asset(asset)
    return asset, data, pose


def _update(asset, data, pose, motion):
    weights = M.expression_weight_vector(motion, asset.expression_names)
    weights_q = M.quantize_expression_weights(weights)
    skin = pose.skin_matrices_float(motion)
    rot, trans = M.quantize_skin_matrices(skin)
    return C.update(data, weights_q, rot, trans), weights, skin


@pytestmark_asset
def test_neutral_update_is_bitwise_rest(asset_bundle):
    asset, data, pose = asset_bundle
    fixed, weights, skin = _update(asset, data, pose, np.zeros(18))
    assert np.array_equal(fixed, data.control_points_q12)
    assert not np.any(weights)


@pytestmark_asset
@pytest.mark.parametrize("dim,value", [
    ("eye_blink_l", 1.0),
    ("mouth_open", 0.7),
    ("brow_raise", 1.0),
    ("head_yaw", 1.0),
    ("eye_gaze_x", 1.0),
])
def test_fixed_matches_float_within_bound(asset_bundle, dim, value):
    asset, data, pose = asset_bundle
    motion = np.zeros(18)
    motion[M.DIM_INDEX[dim]] = value
    fixed, weights, skin = _update(asset, data, pose, motion)
    reference = M.float_control_points(data, weights, skin)
    err_q12 = np.abs(fixed - reference * float(1 << C.CTRL_FRAC_BITS))
    err_mm = float(err_q12.max()) / float(1 << C.CTRL_FRAC_BITS) * 1000.0
    assert err_mm <= M.CONTROL_UPDATE_ERROR_BOUND_MM, (dim, err_mm)


@pytestmark_asset
def test_weights_and_no_saturation_on_asset(asset_bundle):
    asset, data, pose = asset_bundle
    sums = data.cp_bone_weights.sum(axis=1)
    assert np.all(sums == C.SKIN_WEIGHT_ONE)
    assert data.cp_bone_weights.min() >= 0
    # 极值组合：全部 18 维取端点，仍然不饱和
    motion = np.array([1.0] * 18)
    weights = M.expression_weight_vector(motion, asset.expression_names)
    weights_q = M.quantize_expression_weights(weights)
    rot, trans = _quantized(asset, pose, motion)
    fixed, saturated = C.update(data, weights_q, rot, trans, return_saturated=True)
    assert saturated == 0
    assert int(fixed.max()) <= C.INT16_MAX and int(fixed.min()) >= C.INT16_MIN


def _quantized(asset, pose, motion):
    skin = pose.skin_matrices_float(motion)
    return M.quantize_skin_matrices(skin)


@pytestmark_asset
def test_deterministic(asset_bundle):
    asset, data, pose = asset_bundle
    motion = np.zeros(18)
    motion[0] = 0.6
    motion[3] = 0.9
    motion[9] = 0.4
    a, _, _ = _update(asset, data, pose, motion)
    b, _, _ = _update(asset, data, pose, motion)
    assert np.array_equal(a, b)


@pytestmark_asset
def test_frame_macs_accounting(asset_bundle):
    asset, data, pose = asset_bundle
    motion = np.zeros(18)
    motion[M.DIM_INDEX["eye_blink_l"]] = 1.0
    motion[M.DIM_INDEX["mouth_open"]] = 1.0
    _, weights, _ = _update(asset, data, pose, motion)
    weights_q = M.quantize_expression_weights(weights)
    stats = C.frame_macs(data, weights_q)
    assert stats["active_expressions"] == 2
    assert stats["expression_terms"] > 0
    assert stats["lbs_macs"] == data.num_control_points * 4 * C.LBS_MACS_PER_BONE
    assert stats["total_macs"] > stats["lbs_macs"]
