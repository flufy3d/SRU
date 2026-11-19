"""M2.6 绑定转移测试（合成数据 + 资产往返 + LBS 手算）。

依赖溟月模型/tmp 产物的测试在缺文件时 skip。
"""

import json
from pathlib import Path

import numpy as np
import pytest

from sru.asset.cage import CageUnit
from sru.asset.format import FORMAT_VERSION, SruAsset, SruFormatError, read_sru, write_sru
from sru.asset.rig import (
    EXPR_FRAC_BITS,
    SKIN_WEIGHT_FRAC,
    UnitSource,
    _correspondence,
    _top4,
    expression_control_points,
    lbs_points,
    quantize_expression,
    quantize_skin_weights,
    transfer_unit,
)
from sru.asset.stencil import build_stencils

REPO = Path(__file__).resolve().parents[1]
MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"


# --------------------------------------------------------------------------- #
# 合成曲面：已知细分曲面 + 已知位移场
# --------------------------------------------------------------------------- #


def _grid(n, lo=0.0, hi=1.0):
    x = np.linspace(lo, hi, n)
    X, Y = np.meshgrid(x, x)
    return np.stack([X.ravel(), Y.ravel()], axis=1)


def _bump(xy):
    x, y = xy[:, 0], xy[:, 1]
    return 0.02 * np.sin(np.pi * x) * np.sin(np.pi * y)


def _tri_grid(n):
    """(n×n) 顶点网格的三角形索引。"""
    tris = []
    for j in range(n - 1):
        for i in range(n - 1):
            a = j * n + i
            b = a + 1
            c = a + n
            d = c + 1
            tris.append([a, b, d])
            tris.append([a, d, c])
    return np.asarray(tris, dtype=np.int64)


def _synthetic_case(n_cage=6, n_orig=31):
    base = _grid(n_cage)
    P = np.column_stack([base, _bump(base)])
    quads = []
    for j in range(n_cage - 1):
        for i in range(n_cage - 1):
            a = j * n_cage + i
            quads.append([a, a + 1, a + n_cage + 1, a + n_cage])
    quads = np.asarray(quads, dtype=np.int64)
    ob = _grid(n_orig)
    ov = np.column_stack([ob, _bump(ob)])
    ot = _tri_grid(n_orig)
    # 已知位移场：5 mm 幅度，零边界
    x, y = ob[:, 0], ob[:, 1]
    D = np.zeros_like(ov)
    D[:, 2] = 0.005 * np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y)
    joints = np.zeros((ov.shape[0], 4), dtype=np.int64)
    weights = np.zeros((ov.shape[0], 4), dtype=np.float64)
    weights[:, 0] = 1.0
    src = UnitSource(
        safe_name="synth", ov=ov, ot=ot, joints=joints, weights=weights,
        expr_deltas={"__target_0": D}, node_index=0,
    )
    cu = CageUnit("synth", "脸皮", "face", P, quads, ov, ot, 0, ["synth"])
    return cu, src, D


def test_expression_refit_on_synthetic_surface():
    cu, src, D = _synthetic_case()
    ur = transfer_unit(
        cu, src, ["e"], [[{"node": 0, "index": 0, "weight": 1.0}]],
        n_samples=8, lam_rel_expr=0.01, lam_rel_skin=0.05,
    )
    assert ur.expr_fit.shape[0] == cu.vertices.shape[0]
    # 采样点上的实际位移 vs 目标位移（用拟合时的对应关系）
    actual = np.asarray(ur.M @ ur.expr_fit[:, 0, :])
    target = D[ur.orig_tris[ur.fit_tri]] * ur.fit_bary[:, :, None]
    target = target.sum(axis=1)
    err = np.linalg.norm(actual - target, axis=1)
    amp = np.linalg.norm(D, axis=1).max()
    assert float(np.median(err)) < 0.08 * amp
    assert float(np.percentile(err, 95)) < 0.30 * amp
    # 变形的面片仍贴近「原网格 + D」
    from sru.asset.rig import evaluate_expression_unit
    ev = evaluate_expression_unit(ur, 0, "fit")
    neutral = evaluate_expression_unit(ur, 0, "direct")
    assert ev["surface"]["median_mm"] <= max(0.5, neutral["surface"]["median_mm"] * 3.0)
    assert ev["displacement"]["median_mm"] < 0.5


def test_correspondence_respects_component():
    """两层贴得很近的薄片：每片的采样点只能对到同分量的原三角形。

    上下两排牙齿相距约 2 mm，最近点会跨分量；啮合类表情（下颌下移 25 mm）因此被搬到
    静止的一排上。这里用两片相距 0.5 mm 的平面复现：笼片属于分量 0，但几何上离分量 1
    更近，限制分量后必须仍对到分量 0。
    """

    def sheet(z, n=3, lo=-0.05, hi=0.05):
        xs = np.linspace(lo, hi, n)
        X, Y = np.meshgrid(xs, xs)
        v = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, z)])
        t = _tri_grid(n)
        return v, t

    v0, t0 = sheet(0.0)
    v1, t1 = sheet(0.0005)
    n0 = v0.shape[0]
    ov = np.concatenate([v0, v1])
    ot = np.concatenate([t0, t1 + n0])
    orig_comp = np.concatenate([np.zeros(n0, np.int64), np.ones(n0, np.int64)])

    P = np.array([[-0.005, -0.005, 0.0004], [0.005, -0.005, 0.0004],
                  [0.005, 0.005, 0.0004], [-0.005, 0.005, 0.0004]])
    quads = np.array([[0, 1, 2, 3]], dtype=np.int64)
    st = build_stencils(P, quads)
    M, S, pts, cp, tri, bary, keep, dist = _correspondence(
        P, st, ov, ot, orig_comp=orig_comp, cage_comp=np.zeros(4, np.int64))
    assert (ot[tri, 0] < n0).all(), "采样点跨到了另一个分量"
    # 不限制时确实会跨（否则这个测试没有意义）
    _, _, pts2, _, tri2, _, _, _ = _correspondence(P, st, ov, ot)
    assert (ot[tri2, 0] >= n0).any()

    # 端到端：分量 0 的目标位移是 +y 20 mm，分量 1 不动；笼属于分量 0。
    D = np.zeros_like(ov)
    D[:n0, 1] = 0.02
    joints = np.zeros((ov.shape[0], 4), dtype=np.int64)
    weights = np.zeros((ov.shape[0], 4), dtype=np.float64)
    weights[:, 0] = 1.0
    src = UnitSource("two_sheets", ov, ot, joints, weights,
                     {"__target_0": D}, node_index=0)
    cu = CageUnit("two_sheets", "口内-牙", "mouth", P, quads, ov, ot, 0, ["two_sheets"],
                  orig_comp=orig_comp, cage_comp=np.zeros(4, np.int64))
    ur = transfer_unit(cu, src, ["e"], [[{"node": 0, "index": 0, "weight": 1.0}]],
                       n_samples=8)
    fit_y = np.asarray(ur.expr_fit[:, 0, 1])
    assert np.allclose(fit_y, 0.02, atol=2e-3), f"笼没跟着分量 0 走：{fit_y}"
    # 去掉分量信息就会跟到分量 1（不动）上
    cu2 = CageUnit("two_sheets", "口内-牙", "mouth", P, quads, ov, ot, 0, ["two_sheets"])
    ur2 = transfer_unit(cu2, src, ["e"], [[{"node": 0, "index": 0, "weight": 1.0}]],
                        n_samples=8)
    assert np.abs(np.asarray(ur2.expr_fit[:, 0, 1])).max() < 2e-3


def test_sparse_quantize_and_roundtrip(tmp_path):
    d = np.array([[0.0, 1e-6, -1e-6],
                  [0.001, -0.002, 0.0005],
                  [0.03, -0.02, 0.01]])
    q = quantize_expression(d, EXPR_FRAC_BITS, threshold=2e-5)
    assert q[0, 1] == 0 and q[0, 2] == 0
    assert q[1, 0] == round(-0.002 * (1 << EXPR_FRAC_BITS)) or abs(q[1, 1]) > 0
    # 过大的位移应报错
    bad = np.zeros((1, 3))
    bad[0, 0] = 1.0  # 1 m > int16 Q16 上限
    with pytest.raises(ValueError):
        quantize_expression(bad, EXPR_FRAC_BITS, threshold=0.0)

    cps = np.nonzero(np.any(q != 0, axis=1))[0]
    asset = SruAsset(
        control_points=np.zeros((3, 3), dtype=np.int64),
        patch_indices=np.zeros((0, 4, 4), dtype=np.int64),
        patch_basis=np.zeros(0, dtype=np.int8),
        patch_material=np.zeros(0, dtype=np.int32),
        patch_double_sided=np.zeros(0, dtype=np.uint8),
        patch_flip=np.zeros(0, dtype=np.uint8),
        patch_texture_slot=np.zeros(0, dtype=np.int32),
        patch_max_displacement=np.zeros(0, dtype=np.int32),
        expression_names=["e"],
        expression_increments=[{
            "name": "e", "cps": cps.tolist(),
            "dx": q[cps, 0].tolist(), "dy": q[cps, 1].tolist(), "dz": q[cps, 2].tolist(),
        }],
        expr_frac_bits=EXPR_FRAC_BITS,
        materials=[{"category": "test"}],
        metadata={"source": "synthetic"},
        stencil_mode=True,
        patch_neighbors=[],
        patch_row_template=np.zeros((0, 16), dtype=np.int64),
        patch_row_local=[],
        stencil_weights=[np.array([1 << 14])],
    )
    p = tmp_path / "expr.sru"
    write_sru(p, asset)
    a2 = read_sru(p)
    assert a2.expr_frac_bits == EXPR_FRAC_BITS
    assert a2.expression_increments == asset.expression_increments

    # 应用表情后控制点 = 中性 + 增量（Q16 -> Q12）
    cp0 = np.zeros((3, 3), dtype=np.int64)
    cp0[0, 0] = 4096
    asset.control_points = cp0
    cp = expression_control_points(asset, "e")
    assert cp[0, 0] == 4096 + round(q[0, 0] / (1 << (EXPR_FRAC_BITS - 12)))


def test_skin_top4_and_normalization():
    rng = np.random.default_rng(0)
    V, B = 200, 7
    w = rng.random((V, B))
    idx = np.broadcast_to(np.arange(B), (V, B))
    idx4, w4 = _top4(idx, w)
    qi, qw = quantize_skin_weights(idx4, w4)
    assert (qw >= 0).all()
    assert np.array_equal(qw.sum(axis=1), np.full(V, 1 << SKIN_WEIGHT_FRAC))
    assert (qw > 0).sum(axis=1).max() <= 4
    assert qi.shape == (V, 4)
    # 全零行也能得到一个合法权重
    z = np.zeros((3, 4))
    zi = np.zeros((3, 4), dtype=np.int64)
    zi, zw = quantize_skin_weights(zi, z, fallback_bone=2)
    assert np.array_equal(zw.sum(axis=1), np.full(3, 1 << SKIN_WEIGHT_FRAC))
    assert (zw[:, 0] == (1 << SKIN_WEIGHT_FRAC)).all()
    assert (zi[:, 0] == 2).all()


def test_gltf_ibm_column_major_is_transposed():
    """glTF MAT4 是列主序；`_parse_skins` 必须转成行主序矩阵。"""
    from sru.asset.vrm import _parse_skins

    M = np.array([[1.0, 2.0, 3.0, 4.0],
                  [5.0, 6.0, 7.0, 8.0],
                  [9.0, 10.0, 11.0, 12.0],
                  [13.0, 14.0, 15.0, 16.0]])
    gltf = {
        "skins": [{"joints": [0], "inverseBindMatrices": 0}],
        "accessors": [{"componentType": 5126, "count": 1, "type": "MAT4", "bufferView": 0}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 64}],
    }
    bin_data = M.T.reshape(-1).astype(np.float32).tobytes()
    skins = _parse_skins(gltf, bin_data)
    assert np.allclose(skins[0].inverse_bind_matrices[0], M)


def test_lbs_matches_hand_example():
    # 两个骨骼：bone0 平移 +x 1，bone1 旋转 90° 绕 z 后平移 +y 2
    S0 = np.eye(4)
    S0[0, 3] = 1.0
    R = np.array([[0.0, -1.0, 0.0, 0.0],
                  [1.0, 0.0, 0.0, 0.0],
                  [0.0, 0.0, 1.0, 0.0],
                  [0.0, 0.0, 0.0, 1.0]])
    S1 = R.copy()
    S1[1, 3] = 2.0
    mats = np.stack([S0, S1])
    p = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [2.0, 3.0, 0.0]])
    joints = np.array([[0, 1, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0]], dtype=np.int64)
    weights = np.array([[1.0, 0.0, 0, 0], [0.5, 0.5, 0, 0], [0.25, 0.75, 0, 0]])
    out = lbs_points(p, joints, weights, mats)
    # hand: v0 -> (2,0,0)
    assert np.allclose(out[0], [2.0, 0.0, 0.0])
    # v1: 0.5*(1,1,0) + 0.5*(-1,2,0) = (0,1.5,0)
    assert np.allclose(out[1], [0.0, 1.5, 0.0])
    # v2: 0.25*(3,3,0) + 0.75*(-3,4,0) = (-1.5,3.75,0)
    assert np.allclose(out[2], [-1.5, 3.75, 0.0])


# --------------------------------------------------------------------------- #
# 依赖模型/产物的测试
# --------------------------------------------------------------------------- #


def _compiled_asset_ready() -> bool:
    p = REPO / "tmp" / "mingyue_5000.sru"
    if not p.exists():
        return False
    import struct
    head = p.read_bytes()[:8]
    return len(head) == 8 and struct.unpack("<I", head[4:8])[0] == FORMAT_VERSION


@pytest.mark.skipif(not _compiled_asset_ready(),
                    reason="缺少当前版本的 tmp/mingyue_5000.sru")
def test_compiled_asset_has_rig_blocks():
    asset = read_sru(REPO / "tmp" / "mingyue_5000.sru")
    assert len(asset.bone_names) == 229
    assert asset.bone_inverse_bind_matrices.shape == (229, 4, 4)
    rest = np.asarray(asset.bone_rest_matrices)
    ibm = np.asarray(asset.bone_inverse_bind_matrices)
    for i in range(rest.shape[0]):
        assert np.allclose(rest[i] @ ibm[i], np.eye(4), atol=1e-5)
    assert len(asset.expression_names) == 41
    assert len(asset.expression_increments) == 41
    assert asset.expr_frac_bits == EXPR_FRAC_BITS
    cw = np.asarray(asset.cp_bone_weights, dtype=np.int64)
    assert (cw >= 0).all()
    assert np.array_equal(cw.sum(axis=1), np.full(cw.shape[0], 1 << SKIN_WEIGHT_FRAC))
    assert (cw > 0).sum(axis=1).max() <= 4
    assert np.asarray(asset.cp_bone_indices).max() < len(asset.bone_names)
    # 表情增量都能应用，且非空
    names = set(asset.expression_names)
    used = set()
    for entry in asset.expression_increments:
        used.add(entry["name"])
        cp = expression_control_points(asset, entry["name"])
        assert cp.shape == asset.control_points.shape
    assert names == used
    assert len(asset.spring_data.get("springs", [])) == 40
    assert len(asset.spring_data.get("colliders", [])) == 11
