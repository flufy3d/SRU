"""Bézier 子片对半拆分单元（`sru_bezier_split`）与自适应拆分控制器
（`sru_patch_split`）对金模型的对拍测试。

纯 Python 部分始终跑；需要 Questa 的部分在没有仿真器或仿真器正忙时跳过，
整个文件只在 module 级夹具里启动两次仿真（`bezier_split` 与 `patch_split_teapot`）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sru.core import fill, golden, patch, quantize
from sru.scene.raster import Camera, look_at
from sru.scene.scenes import teapot
from tools import rtl_sim
from tools.rtl import gen_consts
from tools.rtl import questa as Q
from tools.rtl.cases import CASES

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()

RECHECK = 100          # 用纯 Python 整数重算的条数
G_Q4 = 64              # 目标间距 4 像素（Q4），与用例相同


# --------------------------------------------------------------------------- 纯 Python

def _rdiv(x: int, k: int) -> int:
    """四舍五入、半数远离零的除法，den = 2^k。

    x >= 0 时 (x + 2^(k-1)) >> k，x < 0 时 -((-x + 2^(k-1)) >> k)，与 RTL 的 rdiv 逐位一致。
    """
    half = 1 << (k - 1)
    if x >= 0:
        return (x + half) >> k
    return -((-x + half) >> k)


def _split_py(ctrl: list, axis: int) -> tuple[list, list]:
    """按定义重算一片 4x4x3 控制点的 left / right（纯 Python 整数，不用金模型）。"""
    left = [[[0] * 3 for _ in range(4)] for _ in range(4)]
    right = [[[0] * 3 for _ in range(4)] for _ in range(4)]
    for outer in range(4):
        for c in range(3):
            if axis == 0:
                p = [ctrl[j][outer][c] for j in range(4)]
            else:
                p = [ctrl[outer][j][c] for j in range(4)]
            p0, p1, p2, p3 = p
            lv = [p0,
                  _rdiv(p0 + p1, 1),
                  _rdiv(p0 + 2 * p1 + p2, 2),
                  _rdiv(p0 + 3 * p1 + 3 * p2 + p3, 3)]
            rv = [lv[3],
                  _rdiv(p1 + 2 * p2 + p3, 2),
                  _rdiv(p2 + p3, 1),
                  p3]
            for j in range(4):
                if axis == 0:
                    left[j][outer][c] = lv[j]
                    right[j][outer][c] = rv[j]
                else:
                    left[outer][j][c] = lv[j]
                    right[outer][j][c] = rv[j]
    return left, right


def test_bezier_split_case_sources():
    case = CASES["bezier_split"]
    assert case.name == "bezier_split"
    assert case.top == "tb_bezier_split"
    assert case.default_n == 20000
    for src in case.sources:
        assert (REPO / src).is_file(), f"缺少源文件 {src}"


def test_bezier_split_export():
    """n = 500：输入输出各 500 条，两个拆分方向都出现，字段顺序与 source 符合约定。"""
    ins, exps = CASES["bezier_split"].export({"n": 500, "seed": 1})
    assert len(ins) == 1 and len(exps) == 1
    stream_in, stream_out = ins[0], exps[0]
    assert stream_in.arg == "in" and stream_out.arg == "out"

    assert [f.name for f in stream_in.fields] == ["tag", "axis"] + [
        f"p_{a}_{b}_{c}" for a in range(4) for b in range(4) for c in range(3)]
    assert [f.name for f in stream_out.fields] == ["tag"] + [
        f"l_{a}_{b}_{c}" for a in range(4) for b in range(4) for c in range(3)] + [
        f"r_{a}_{b}_{c}" for a in range(4) for b in range(4) for c in range(3)]

    assert len(stream_in.columns["tag"]) == 500
    assert len(stream_out.columns["tag"]) == 500
    assert np.array_equal(stream_in.columns["tag"], np.arange(500))
    assert np.array_equal(stream_out.columns["tag"], np.arange(500))

    axis = np.asarray(stream_in.columns["axis"])
    assert set(np.unique(axis).tolist()) == {0, 1}

    assert stream_out.mode == "ordered"
    assert stream_out.source == "sru.core.patch.split_bezier_ctrl"
    assert stream_in.source


def test_bezier_split_export_matches_definition():
    """取 100 条（含两个拆分方向）：用纯 Python 整数按拆分定义重算，与期望值逐位相同。"""
    ins, exps = CASES["bezier_split"].export({"n": 500, "seed": 1})
    stream_in, stream_out = ins[0], exps[0]

    axis_col = np.asarray(stream_in.columns["axis"])
    # 两个拆分方向都要覆盖：axis = 1 的记录全取（最多一半），其余取前面的 axis = 0 记录。
    ones = np.flatnonzero(axis_col == 1)
    zeros = np.flatnonzero(axis_col == 0)
    n_one = min(ones.size, RECHECK // 2)
    recheck = np.concatenate([zeros[:RECHECK - n_one], ones[:n_one]])
    assert len(recheck) == RECHECK
    assert set(axis_col[recheck].tolist()) == {0, 1}

    left = np.zeros((RECHECK, 4, 4, 3), dtype=np.int64)
    right = np.zeros((RECHECK, 4, 4, 3), dtype=np.int64)
    for pos, i in enumerate(recheck):
        i = int(i)
        ctrl = [[[int(stream_in.columns[f"p_{a}_{b}_{c}"][i]) for c in range(3)]
                 for b in range(4)] for a in range(4)]
        axis = int(axis_col[i])
        lv, rv = _split_py(ctrl, axis)
        for a in range(4):
            for b in range(4):
                for c in range(3):
                    left[pos, a, b, c] = lv[a][b][c]
                    right[pos, a, b, c] = rv[a][b][c]

    for a in range(4):
        for b in range(4):
            for c in range(3):
                name = f"l_{a}_{b}_{c}"
                assert np.array_equal(
                    np.asarray(stream_out.columns[name], dtype=np.int64)[recheck],
                    left[:, a, b, c]), name
                name = f"r_{a}_{b}_{c}"
                assert np.array_equal(
                    np.asarray(stream_out.columns[name], dtype=np.int64)[recheck],
                    right[:, a, b, c]), name


# --------------------------------------------------------------------------- 自适应拆分（纯 Python）

def test_bw_thresh_svh_matches_generator():
    """`rtl/src/dice/sru_bw_thresh.svh` 必须与生成函数逐字相同，且表里的常数等于金模型阈值。"""
    path = REPO / "rtl" / "src" / "dice" / "sru_bw_thresh.svh"
    assert path.is_file(), "缺少 rtl/src/dice/sru_bw_thresh.svh（python -m tools.rtl.gen_consts 生成）"
    text = path.read_text(encoding="utf-8")
    assert text == gen_consts.bw_thresh_svh(), "文件与生成函数不一致，重新跑 python -m tools.rtl.gen_consts"
    assert text.splitlines()[0].startswith("// 由 tools/rtl/gen_consts.py 生成")

    # 直接按 `case ({ku, kv})` 的解码（选择子 = ku*8 + kv）检查提交的文件。
    import re
    entries = re.findall(r"6'd(\d+): bw_thresh = 48'd(\d+);", text)
    assert len(entries) == 16
    seen = set()
    for sel_s, val_s in entries:
        sel, val = int(sel_s), int(val_s)
        ku, kv = sel >> 3, sel & 7
        assert 1 <= ku <= 4 and 1 <= kv <= 4, f"选择子 {sel} 解出的 ku={ku} kv={kv} 越界"
        assert val == fill._bw_exceed_threshold(ku, kv), f"bw_thresh({ku},{kv}) 与金模型不符"
        assert val < (1 << 48)
        seen.add((ku, kv))
    assert seen == {(ku, kv) for ku in range(1, 5) for kv in range(1, 5)}


@pytest.fixture(scope="module")
def teapot_prep():
    """茶壶的全量 `fill.prepare` 结果（纯 Python 测试共用一份）。"""
    cam = Camera(width=800, height=600, view=look_at((0.0, 2.2, 4.0), (0, 0, 0)))
    ctrl_q, index, basis = quantize.quantize_scene(teapot())
    assert basis == "bezier"
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    prep = fill.prepare(ctrl_q, index, basis, cam_q, fill.density_from_g(G_Q4))
    return cam_q, np.asarray(prep.pc_all), prep


def test_sub_pc_shape_and_bitwidth(teapot_prep):
    """`prep.sub_pc` 与 `prep.subs` 同序同条数；每个子片的 required_bits 不超过 48。"""
    _, _, prep = teapot_prep
    n = len(prep.subs)
    assert n > 0
    assert prep.sub_pc.shape == (n, 4, 4, 3)
    assert prep.sub_pc.dtype == np.int64

    worst = 0
    for k, sub in enumerate(prep.subs):
        pc = np.asarray(prep.sub_pc[k], dtype=np.int64)
        flat = pc.reshape(-1, 3)
        # 照抄 prepare 里位宽判据那两行：origin = (min + max) // 2，max_abs_rel = max|pc - origin|
        origin = (flat.min(axis=0) + flat.max(axis=0)) // 2
        max_abs_rel = int(np.abs(pc - origin).max())
        bits = int(patch.required_bits(max_abs_rel, int(sub["ku"]), int(sub["kv"]), "bezier"))
        assert bits <= golden.DICER_REG_BITS, f"子片 {k} 的 required_bits = {bits} > 48"
        worst = max(worst, bits)
    assert worst <= golden.DICER_REG_BITS


# 按金模型判定公式写的深度优先参考实现，子片的先后照硬件 `sru_patch_split` 的栈顺序。

def _judge(pc, su, sv, iu, iv, scale, cam_q, density):
    """一个工作项的判定结果；照抄 `fill.prepare` 拆分循环里的公式。"""
    maxdu, maxdv, vis, cross = fill._estimate_lengths(pc.reshape(1, 4, 4, 3), scale, cam_q)
    if not bool(vis[0]) or bool(cross[0]):
        return None
    ku_need, kv_need = fill._ks_from_lengths(maxdu, maxdv, density)
    ku_need, kv_need = int(ku_need[0]), int(kv_need[0])
    ku_sub = max(min(ku_need, int(golden.K_CAP)), 1)
    kv_sub = max(min(kv_need, int(golden.K_CAP)), 1)

    flat = pc.reshape(-1, 3)
    origin = (flat.min(axis=0) + flat.max(axis=0)) // 2
    max_abs_rel = int(np.abs(pc - origin).max())
    bw_exceed = bool(fill._bw_exceed(np.array([max_abs_rel]), np.array([ku_sub]),
                                     np.array([kv_sub]))[0])

    ku_gt = ku_need > int(golden.K_CAP)
    kv_gt = kv_need > int(golden.K_CAP)
    su_ok = su < int(golden.SPLIT_MAX_DEPTH)
    sv_ok = sv < int(golden.SPLIT_MAX_DEPTH)
    su_d = ku_gt and su_ok
    sv_d = kv_gt and sv_ok
    extra_bw = bw_exceed and not (ku_gt or kv_gt)
    su_bw = (extra_bw and su_ok) or (bw_exceed and sv_d and not su_d and su_ok)
    sv_bw = (extra_bw and not su_ok and sv_ok) or (bw_exceed and su_d and not sv_d and sv_ok)
    return {
        "ku": ku_sub, "kv": kv_sub,
        "split_u": su_d or su_bw, "split_v": sv_d or sv_bw,
    }


def _dfs_split(pc_roots, scale, cam_q, density, both_order=(0, 3, 2, 1)):
    """深度优先跑完整棵拆分树，返回接受的子片 (pid, su, sv, iu, iv, ku, kv, pc)。

    访问顺序与硬件相同：只拆一个方向时先低半后高半；两个方向都拆时硬件带着 (L,v0)
    往下走，其余按 (L,v1) (R,v0) (R,v1) 压栈、后进先出，所以四个子片的访问序号是
    (L,v0)=0、(L,v1)=3、(R,v0)=2、(R,v1)=1（`both_order`）。
    """
    accepted = []
    both_splits = 0
    for pid, root in enumerate(pc_roots):
        stack = [(np.asarray(root, dtype=np.int64).copy(), 0, 0, 0, 0)]
        while stack:
            pc, su, sv, iu, iv = stack.pop()
            dec = _judge(pc, su, sv, iu, iv, scale, cam_q, density)
            if dec is None:
                continue
            if not (dec["split_u"] or dec["split_v"]):
                accepted.append((pid, su, sv, iu, iv, dec["ku"], dec["kv"], pc))
                continue
            children = []
            if dec["split_u"] and dec["split_v"]:
                left, right = patch.split_bezier_ctrl(pc, 0)
                l0, l1 = patch.split_bezier_ctrl(left, 1)
                r0, r1 = patch.split_bezier_ctrl(right, 1)
                four = [(l0, su + 1, sv + 1, 2 * iu, 2 * iv),
                        (l1, su + 1, sv + 1, 2 * iu, 2 * iv + 1),
                        (r0, su + 1, sv + 1, 2 * iu + 1, 2 * iv),
                        (r1, su + 1, sv + 1, 2 * iu + 1, 2 * iv + 1)]
                children = [four[both_order.index(k)] for k in range(4)]
                both_splits += 1
            elif dec["split_u"]:
                left, right = patch.split_bezier_ctrl(pc, 0)
                children = [(left, su + 1, sv, 2 * iu, iv),
                            (right, su + 1, sv, 2 * iu + 1, iv)]
            else:
                left, right = patch.split_bezier_ctrl(pc, 1)
                children = [(left, su, sv + 1, iu, 2 * iv),
                            (right, su, sv + 1, iu, 2 * iv + 1)]
            stack.extend(reversed(children))      # 出栈顺序 = children 的顺序
    _dfs_split.both_splits = both_splits
    return accepted


def _key(row):
    return tuple(int(v) for v in row[:5])


def test_dfs_matches_prepare(teapot_prep):
    """逐个面片深度优先（RTL 的处理方式）与 prepare 的按层整批：子片集合与每条内容逐位相同。

    这一条同时确认判定公式抄对了、两种算法的接受集合相同。
    """
    cam_q, pc_all, prep = teapot_prep
    scale = 1                      # 茶壶是 Bézier
    density = fill.density_from_g(G_Q4)

    ref = _dfs_split(pc_all, scale, cam_q, density)
    ref.sort(key=_key)

    got = []
    for k, sub in enumerate(prep.subs):
        got.append((int(sub["orig"]), int(sub["su"]), int(sub["sv"]), int(sub["iu"]),
                    int(sub["iv"]), int(sub["ku"]), int(sub["kv"]),
                    np.asarray(prep.sub_pc[k], dtype=np.int64)))
    got.sort(key=_key)

    assert len(ref) == len(got), f"子片数不同：DFS {len(ref)}，prepare {len(got)}"
    for i, (a, b) in enumerate(zip(ref, got)):
        assert _key(a) == _key(b), f"第 {i} 条的键不同：DFS {_key(a)}，prepare {_key(b)}"
        assert a[5] == b[5] and a[6] == b[6], f"第 {i} 条的 (ku,kv) 不同"
        assert np.array_equal(a[7], b[7]), f"第 {i} 条的控制点不同"


# --------------------------------------------------------------------------- 需要 Questa

@pytest.fixture(scope="module")
def bezier_split_run(rtl_sim_level):
    if rtl_sim_level != "all":
        pytest.skip("RTL 全量仿真：设置 SRU_RTL_SIM=all")
    if QUESTA is None:
        pytest.skip("没有 Questa")
    try:
        with Q.questa_session(wait_s=0):
            pass
    except Q.QuestaBusy:
        pytest.skip("Questa 正忙")
    rc = rtl_sim.run_case("bezier_split", n=1500, seed=1, bp=50, wait_s=0)
    assert rc == 0
    return rc


def test_bezier_split_sim(bezier_split_run):
    assert bezier_split_run == 0


@pytest.fixture(scope="module")
def patch_split_run(rtl_sim_level):
    if rtl_sim_level != "all":
        pytest.skip("RTL 全量仿真：设置 SRU_RTL_SIM=all")
    if QUESTA is None:
        pytest.skip("没有 Questa")
    try:
        with Q.questa_session(wait_s=0):
            pass
    except Q.QuestaBusy:
        pytest.skip("Questa 正忙")
    rc = rtl_sim.run_case("patch_split_teapot", n=8, seed=1, bp=50, wait_s=0)
    assert rc == 0
    return rc


def test_patch_split_sim(patch_split_run):
    assert patch_split_run == 0



def _close_prep():
    """近景茶壶：有两个方向同时拆分的面片，子片顺序的四选一在这里才分得出来。"""
    cam = Camera(width=800, height=600, view=look_at((0.0, 1.2, 2.0), (0.0, 0.0, 0.0)))
    ctrl_q, index, basis = quantize.quantize_scene(teapot())
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    density = fill.density_from_g(G_Q4)
    prep = fill.prepare(ctrl_q, np.asarray(index), basis, cam_q, density)
    ctrl_view = golden.view_transform(ctrl_q, np.asarray(cam_q.view))
    pc_all = np.ascontiguousarray(np.asarray(ctrl_view)[np.asarray(index)], dtype=np.int64)
    return cam_q, pc_all, prep, density


def test_prepare_subpatch_order_is_hardware_depth_first():
    """`prep.subs` 的先后（不排序）就是硬件栈的深度优先顺序，`sub` 按这个顺序编号。"""
    cam_q, pc_all, prep, density = _close_prep()
    ref = _dfs_split(pc_all, 1, cam_q, density)
    assert _dfs_split.both_splits > 0, "这个机位没有两个方向同时拆的面片，测不出顺序"
    got = [(int(s["orig"]), int(s["su"]), int(s["sv"]), int(s["iu"]), int(s["iv"]))
           for s in prep.subs]
    assert got == [_key(r) for r in ref]
    prev, n = -1, 0
    for s in prep.subs:
        n = n + 1 if s["orig"] == prev else 0
        prev = s["orig"]
        assert s["sub"] == n
    # 自然顺序 (L,v0) (L,v1) (R,v0) (R,v1) 与硬件顺序不同：确认这条测试分得出来
    nat = _dfs_split(pc_all, 1, cam_q, density, both_order=(0, 1, 2, 3))
    assert got != [_key(r) for r in nat]
