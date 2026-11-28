"""运行时库整数段 `sru_cage_*`（board/host/rt_cage.c）与 Python 金模型逐位对拍。

对照：
- `sru_cage_update`   ↔ `sru.rig.control_update.update`（含饱和计数）
- `sru_cage_stencils` ↔ `golden.build_stencil_terms` + `golden.apply_stencils`（mode 1 / 2），
                        mode 0 是 `cage[patch_indices]`
- `sru_cage_view`     ↔ `golden.view_transform`
- `sru_cage_order`    ↔ `golden.depth_bucket_order`（视图空间输入，相机取单位视图）
- `sru_cage_edges`    ↔ `stitch_stream.edge_table`
- `sru_cage_patches`  ↔ 上面整条链 + `patchrec.pack`（字段取法同
                        `tools/rtl/cases_gbuf_disp.py::_gbuf_disp_streams`）

合成小资产（mode 0 / 1 / 2）每段都比；正式资产 `tmp/m41_shade.sru` 存在时再用随机量化
输入与 `look_around` 片段的一帧比整条链（金模型一帧约 0.6 s，只比几帧）。线程数 1 与
多线程的结果必须相同。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.test_host_rt import rt  # noqa: F401  （session fixture：编模拟后端 DLL）

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "tmp" / "m41_shade.sru"


# --------------------------------------------------------------------------- 金模型

class _IdentCam:
    """视图空间输入的「相机」：单位视图（Q12），depth_bucket_order 内部的变换不改值。"""
    view = np.diag([4096, 4096, 4096, 4096]).astype(np.int64)


def _py_ctrl(asset, cage):
    """笼顶点 -> 每片 16 个控制点 (P*16, 3) int64。"""
    from sru.core import golden

    cage = np.asarray(cage, dtype=np.int64)
    if asset.stencil_mode:
        ti, tw, _k = golden.build_stencil_terms(
            asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
            asset.stencil_weights)
        out = golden.apply_stencils(cage, ti, tw, frac_bits=int(asset.stencil_frac_bits))
        return np.asarray(out, dtype=np.int64).reshape(-1, 3)
    return cage[np.asarray(asset.patch_indices, dtype=np.int64).reshape(-1)]


def _py_order(cv, buckets=64):
    from sru.core import golden

    P = cv.shape[0] // 16
    idx = np.arange(P * 16, dtype=np.int64).reshape(P, 4, 4)
    return np.asarray(golden.depth_bucket_order(cv, idx, _IdentCam, buckets=buckets),
                      dtype=np.int64)


def _py_pack(cv, order):
    from sru.board import patchrec
    from sru.core import stitch_stream

    P = cv.shape[0] // 16
    pc = cv.reshape(P, 4, 4, 3)
    tab = stitch_stream.edge_table(pc)
    eids = np.asarray(tab["edge_id"], dtype=np.int64)
    ecnt = np.asarray(tab["edge_count"], dtype=np.int64)
    flip = np.sum(np.asarray(tab["edge_flip"]).astype(np.int64)
                  << np.arange(4, dtype=np.int64), axis=1)
    e = eids[order]
    return tab, patchrec.pack(order, e, flip[order], np.minimum(ecnt[e], 7), pc[order])


def _py_chain(asset, cage, view, buckets=64):
    from sru.core import golden

    ctrl = _py_ctrl(asset, cage)
    cv = np.asarray(golden.view_transform(ctrl, view), dtype=np.int64)
    order = _py_order(cv, buckets)
    tab, recs = _py_pack(cv, order)
    return {"ctrl": ctrl, "cv": cv, "order": order, "tab": tab, "recs": recs}


def _check_edges(got, tab):
    np.testing.assert_array_equal(got["edge_id"], tab["edge_id"])
    np.testing.assert_array_equal(got["edge_flip"], np.asarray(tab["edge_flip"], dtype=bool))
    np.testing.assert_array_equal(got["edge_count"], tab["edge_count"])


def _rand_skin(rng, nb, noise=200, trans=1 << 21):
    """接近单位阵的 Q14 旋转 + Q20 平移。"""
    rot = np.tile(np.eye(3, dtype=np.int64) * 16384, (nb, 1, 1))
    rot = rot + rng.integers(-noise, noise + 1, (nb, 3, 3))
    tr = rng.integers(-trans, trans + 1, (nb, 3))
    return rot, tr


def _view(rng, tz=-30000):
    """接近单位阵的 Q12 视图矩阵（行优先 4×4）。"""
    v = np.eye(4, dtype=np.int64) * 4096
    v[:3, :3] += rng.integers(-300, 301, (3, 3))
    v[:3, 3] = [int(rng.integers(-2000, 2001)), int(rng.integers(-2000, 2001)), tz]
    return v


# --------------------------------------------------------------------------- 合成资产

NB = 5


def _skin_expr(rng, V):
    """蒙皮（含全零行、权重 0 的槽）与表情（紧凑形式 + 旧 per-entry 形式，含重复顶点）。"""
    idx = rng.integers(0, NB, (V, 4))
    w = np.zeros((V, 4), dtype=np.int64)
    for v in range(V):
        if v % 7 == 3:
            continue                                    # 全零行：金模型输出 0
        cut = np.sort(rng.integers(0, 4097, 3))
        w[v] = np.diff(np.concatenate([[0], cut, [4096]]))
    exprs = []
    for e in range(4):
        n = int(rng.integers(3, 12))
        cps = rng.integers(0, V, n)
        if e == 1:
            cps[-1] = cps[0]                            # 同一表情里重复顶点：最后一项生效
        d = rng.integers(-30000, 30001, (3, n))
        if e == 2:
            exprs.append({"name": f"e{e}", "increments": [
                {"cp": int(cps[i]), "dx": int(d[0, i]), "dy": int(d[1, i]), "dz": int(d[2, i])}
                for i in range(n)]})
        else:
            exprs.append({"name": f"e{e}", "cps": cps.tolist(), "dx": d[0].tolist(),
                          "dy": d[1].tolist(), "dz": d[2].tolist()})
    exprs.append({"name": "empty"})
    return idx, w, exprs


def _common(P):
    return dict(
        patch_material=np.zeros(P, np.int32), patch_double_sided=np.zeros(P, np.uint8),
        patch_flip=np.zeros(P, np.uint8), patch_texture_slot=np.full(P, -1, np.int32),
        patch_max_displacement=np.zeros(P, np.int32),
        bone_names=[f"b{i}" for i in range(NB)], expr_frac_bits=16)


def _grid_asset():
    """mode 0：13×13 笼顶点上的 4×4 片 Bézier 网格（相邻片共享边），外加一片全退化的片。"""
    from sru.asset.format import SruAsset

    rng = np.random.default_rng(5)
    n = 13
    V = n * n
    r, c = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    ctrl = np.stack([c.reshape(-1) * 300 - 1800, r.reshape(-1) * 300 - 1800,
                     rng.integers(-200, 201, V)], axis=1).astype(np.int64)
    pidx = []
    for i in range(4):
        for j in range(4):
            pidx.append([[(3 * i + a) * n + 3 * j + b for b in range(4)] for a in range(4)])
    pidx.append([[0] * 4] * 4)                          # 退化片：16 个点相同
    pidx = np.asarray(pidx, dtype=np.int64)
    P = pidx.shape[0]
    idx, w, exprs = _skin_expr(rng, V)
    return SruAsset(control_points=ctrl, patch_indices=pidx, patch_basis=np.ones(P, np.int8),
                    cp_bone_indices=idx, cp_bone_weights=w, expression_increments=exprs,
                    **_common(P))


def _stencil_asset(mode):
    """mode 1 / 2：每片 16 个邻域笼顶点，随机行模板（含权重 0 的项与负权重）。"""
    from sru.asset.format import SruAsset

    rng = np.random.default_rng(10 + mode)
    V, P, T = 60, 12, 9
    ctrl = rng.integers(-6000, 6001, (V, 3)).astype(np.int64)
    weights, slots = [], []
    for t in range(T):
        k = int(rng.integers(1, 17))
        wt = rng.integers(-3000, 6000, k)
        if k > 2:
            wt[1] = 0
        wt[-1] += 16384 - int(wt.sum())
        weights.append(wt.astype(np.int64))
        slots.append(rng.permutation(16)[:k].astype(np.int64))
    neigh = [rng.permutation(V)[:16].astype(np.int64) for _ in range(P)]
    rows = rng.integers(0, T, (P, 16)).astype(np.int64)
    if mode == 2:
        local = [[slots[int(rows[p, k])] for k in range(16)] for p in range(P)]
    else:
        # 行局部索引的长度可以与权重个数不同（取 min），超出部分也算进 Kmax。
        local = [[rng.integers(0, 16, int(rng.integers(0, 18))).astype(np.int64)
                  for _ in range(16)] for _ in range(P)]
    idx, w, exprs = _skin_expr(rng, V)
    a = SruAsset(control_points=ctrl, stencil_mode=True, patch_neighbors=neigh,
                 patch_row_template=rows, patch_row_local=local, stencil_weights=weights,
                 stencil_frac_bits=14, cp_bone_indices=idx, cp_bone_weights=w,
                 expression_increments=exprs, **_common(P))
    if mode == 2:
        a.stencil_slots = slots
    return a


@pytest.fixture(scope="session")
def synth(rt, tmp_path_factory):  # noqa: F811
    from sru.asset.format import read_sru, write_sru

    d = tmp_path_factory.mktemp("cage")
    out = {}
    for name, a in (("mode0", _grid_asset()), ("mode1", _stencil_asset(1)),
                    ("mode2", _stencil_asset(2))):
        path = d / f"{name}.sru"
        write_sru(path, a)
        py = read_sru(path)
        out[name] = (path, py, rt.Asset(path, mock=True))
    return out


def _cage(rt, casset, threads=0):  # noqa: F811
    from sru.board import rt_cage

    return rt_cage.Cage(casset, threads=threads)


@pytest.mark.parametrize("name,mode", [("mode0", 0), ("mode1", 1), ("mode2", 2)])
def test_synth_every_stage(rt, synth, name, mode):  # noqa: F811
    from sru.core import golden
    from sru.rig import control_update as CU

    path, py, casset = synth[name]
    assert casset.info()["patch_mode"] == mode
    data = CU.ControlUpdateData.from_asset(py)
    rng = np.random.default_rng(100 + mode)
    with _cage(rt, casset, threads=3) as cg:
        assert cg.info["num_ctrl"] == py.control_points.shape[0]
        assert cg.info["num_patches"] == py.num_patches
        assert cg.info["num_expr"] == len(py.expression_increments)
        assert cg.info["num_bones"] == int(data.cp_bone_indices[data.cp_bone_weights > 0].max()) + 1
        assert cg.info["threads"] == 3
        if mode:
            _ti, _tw, K = golden.build_stencil_terms(
                py.patch_neighbors, py.patch_row_template, py.patch_row_local,
                py.stencil_weights)
            assert cg.info["max_terms"] == K
        for trial in range(3):
            ne = len(py.expression_increments)
            wq = rng.integers(0, 65537, ne) * (rng.random(ne) < 0.7)
            if trial == 1:
                wq = wq[:2]                             # 少给的表情按 0 算
            rot, tr = _rand_skin(rng, NB, trans=(1 << 24) - 1 if trial == 2 else 1 << 21)
            want, wsat = CU.update(data, wq, rot, tr, return_saturated=True)
            got, gsat = cg.update(wq, rot, tr, return_saturated=True)
            np.testing.assert_array_equal(got, want)
            assert gsat == wsat
            if trial == 2:
                assert wsat > 0, "大平移这一组应当触发饱和"

            view = _view(rng)
            ref = _py_chain(py, got, view)
            st = cg.stencils(got)
            np.testing.assert_array_equal(st.reshape(-1, 3), ref["ctrl"])
            cv = cg.view(st, view)
            np.testing.assert_array_equal(cv.reshape(-1, 3), ref["cv"])
            np.testing.assert_array_equal(cg.order(cv), ref["order"])
            for b in (1, 7, 256):
                np.testing.assert_array_equal(cg.order(cv, b), _py_order(ref["cv"], b))
            _check_edges(cg.edges(cv), ref["tab"])
            assert cg.patches(got, view) == ref["recs"]
            t = cg.last_timing
            assert set(t) == {"stencils_s", "view_s", "order_s", "edges_s", "pack_s"}


def test_synth_edges_and_order_stress(rt, synth):  # noqa: F811
    """坐标只取 0 / 1 的随机片：大量意外重合、回文边、同片重复边；深度跨度极大时的排序。"""
    from sru.core import stitch_stream

    path, py, casset = synth["mode0"]
    with _cage(rt, casset, threads=4) as cg:
        P = cg.P
        rng = np.random.default_rng(7)
        for trial in range(20):
            cv = rng.integers(0, 2, (P, 16, 3)).astype(np.int64)
            if trial % 3 == 1:
                cv[:, :, 2] -= rng.integers(0, 3, (P, 1))
            if trial % 3 == 2:
                cv[:, :, 1:] = 0                        # 只剩 16 种边：几乎全部重合
            got = cg.edges(cv)
            tab = stitch_stream.edge_table(cv.reshape(P, 4, 4, 3))
            _check_edges(got, tab)
            if trial % 3 == 2:
                assert len(tab["edge_count"]) < 2 * P
            np.testing.assert_array_equal(cg.order(cv), _py_order(cv.reshape(-1, 3)))
        # 深度跨度大：全部在相机后面（-z < 1）时 step = 1，桶号跨度远超计数数组，
        # 走稳定归并排序的后备路径；前后都有时走计数排序。
        for lo_z in (1, -2_000_000_000):
            cv = rng.integers(-1000, 1000, (P, 16, 3)).astype(np.int64)
            cv[:, :, 2] = rng.integers(lo_z, 2_000_000_000, (P, 1))
            cv[3, :, 2] = cv[5, :, 2]                   # 同桶按面片号升序
            np.testing.assert_array_equal(cg.order(cv), _py_order(cv.reshape(-1, 3)))
            np.testing.assert_array_equal(cg.order(cv, 3), _py_order(cv.reshape(-1, 3), 3))


def test_synth_view_rounding(rt, synth):  # noqa: F811
    """半到偶：acc 恰好是 2048 的奇数倍时与 np.rint 相同；超出 int32 报错。"""
    from sru.board.rt import RtError
    from sru.core import golden

    path, py, casset = synth["mode0"]
    with _cage(rt, casset, threads=2) as cg:
        x = np.array([[k, -k, 2 * k + 1] for k in range(-40, 41)], dtype=np.int64)
        for v in (np.diag([2048, 6144, 1024, 4096]), _view(np.random.default_rng(3))):
            v = np.asarray(v, dtype=np.int64)
            np.testing.assert_array_equal(cg.view(x, v), golden.view_transform(x, v))
        big = np.diag([1 << 40, 4096, 4096, 4096]).astype(np.int64)
        with pytest.raises(RtError):
            cg.view(np.array([[100000, 0, 0]]), big)


def test_synth_threads_identical(rt, synth):  # noqa: F811
    path, py, casset = synth["mode2"]
    rng = np.random.default_rng(9)
    rot, tr = _rand_skin(rng, NB)
    wq = rng.integers(0, 65537, len(py.expression_increments))
    view = _view(rng)
    outs = []
    for th in (1, 2, 5, 0):
        with _cage(rt, casset, threads=th) as cg:
            q = cg.update(wq, rot, tr)
            outs.append((q.tobytes(), cg.patches(q, view)))
    assert all(o == outs[0] for o in outs[1:])


def test_synth_errors(rt, synth):  # noqa: F811
    from sru.board.rt import RtError

    path, py, casset = synth["mode1"]
    with _cage(rt, casset, threads=1) as cg:
        rot, tr = _rand_skin(np.random.default_rng(1), NB)
        with pytest.raises(RtError, match="蒙皮矩阵"):
            cg.update([], rot[:2], tr[:2])
        with pytest.raises(RtError, match="表情权重"):
            cg.update(np.zeros(99, np.int64), rot, tr)


# --------------------------------------------------------------------------- 正式资产

@pytest.fixture(scope="session")
def official(rt):  # noqa: F811
    if not OFFICIAL.is_file():
        pytest.skip("没有正式资产 tmp/m41_shade.sru")
    from sru.asset.format import read_sru
    from sru.core import xp
    from sru.rig import control_update as CU

    xp.set_backend("cpu")
    py = read_sru(OFFICIAL)
    casset = rt.Asset(OFFICIAL, mock=True)
    from sru.board import rt_cage

    cg = rt_cage.Cage(casset, threads=0)
    yield py, CU.ControlUpdateData.from_asset(py), casset, cg
    cg.close()


def _cam_view(preset):
    from sru.core import quantize
    from tools import evaluate_bake as E

    return np.asarray(quantize.quantize_camera(E.make_camera(preset, 800, 600), rate=1.0).view,
                      dtype=np.int64)


def _clip_frame(py, frame):
    from sru.rig import clips
    from sru.rig import motion as M

    mot, _fps, _meta = clips.read_clip(ROOT / "sru" / "data" / "clips" / "look_around.motion.json")
    mv = mot[frame]
    wq = M.quantize_expression_weights(M.expression_weight_vector(mv, py.expression_names))
    rot, tr = M.quantize_skin_matrices(M.PoseRig.from_asset(py).skin_matrices_float(mv))
    return wq, rot, tr


def test_official_random_every_stage(official):
    from sru.core import golden
    from sru.rig import control_update as CU

    py, data, casset, cg = official
    assert cg.info["num_patches"] == py.num_patches
    assert cg.info["num_bones"] <= len(py.bone_names)
    rng = np.random.default_rng(2026)
    nb = len(py.bone_names)
    wq = rng.integers(0, 65537, len(py.expression_increments)) * \
        (rng.random(len(py.expression_increments)) < 0.3)
    rot, tr = _rand_skin(rng, nb, noise=100, trans=1 << 18)
    want = CU.update(data, wq, rot, tr)
    got = cg.update(wq, rot, tr)
    np.testing.assert_array_equal(got, want)

    view = _cam_view("upper")
    ref = _py_chain(py, got, view)
    st = cg.stencils(got)
    np.testing.assert_array_equal(st.reshape(-1, 3), ref["ctrl"])
    cv = cg.view(st, view)
    np.testing.assert_array_equal(cv.reshape(-1, 3), ref["cv"])
    np.testing.assert_array_equal(cg.order(cv), ref["order"])
    _check_edges(cg.edges(cv), ref["tab"])
    assert cg.patches(got, view) == ref["recs"]
    # 同一帧换桶数与线程数 1：整张表的字节仍与金模型 / 多线程相同。
    from sru.board import rt_cage

    with rt_cage.Cage(casset, threads=1) as one:
        assert one.patches(got, view) == ref["recs"]
        np.testing.assert_array_equal(one.update(wq, rot, tr), want)


@pytest.mark.parametrize("frame,preset", [(30, "face"), (75, "full")])
def test_official_clip_frame(official, frame, preset):
    from sru.rig import control_update as CU

    py, data, casset, cg = official
    wq, rot, tr = _clip_frame(py, frame)
    want, wsat = CU.update(data, wq, rot, tr, return_saturated=True)
    got, gsat = cg.update(wq, rot, tr, return_saturated=True)
    np.testing.assert_array_equal(got, want)
    assert gsat == wsat == 0
    view = _cam_view(preset)
    ref = _py_chain(py, got, view)
    assert cg.patches(got, view) == ref["recs"]
