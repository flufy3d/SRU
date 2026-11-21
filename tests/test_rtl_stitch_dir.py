"""缝合的边缓冲目录（`sru_stitch_dir`）的测试。

三部分：

1. 用例登记：两个用例的顶层、默认条数、源文件都在。
2. 纯 Python（小分辨率 96x72、合计不到 2 秒，module 级夹具只准备一次）：
   - 四个机位、两种提交顺序下，`StitchDirModel` 输出的配对集合与
     `stitch_stream.build_stream` 截获的配对集合相同（按两个接口片的 `prep.subs`
     下标比身份）；
   - 每帧结束后空闲槽数回到 `SLOTS`（没有泄漏），每个事件恰好一条应答；
   - `SLOTS` 给小了 `err_full` 置位，接口片当作 `stored = 0`。
3. 需要 Questa 的仿真（没有设置 `SRU_RTL_SIM=all`、没有仿真器或仿真器正忙就跳过）：
   两个用例各跑一次小规模，退出码都是 0。
"""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from sru.core import fill, golden, quantize, stitch_stream
from sru.scene.raster import Camera, look_at
from sru.scene.scenes import teapot, torus
from tools import rtl_sim
from tools.rtl import cases_stitch_dir as C
from tools.rtl import questa as Q
from tools.rtl.cases import CASES

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()
RTL_SIM_LEVEL = os.environ.get("SRU_RTL_SIM", "")

WIDTH, HEIGHT = 96, 72
SLOTS = C.SLOTS_DEFAULT


# --------------------------------------------------------------------------- 用例登记

def test_stitch_dir_case_registration():
    assert {"stitch_dir_scenes", "stitch_dir_random"} <= set(CASES)
    assert CASES["stitch_dir_scenes"].top == "tb_stitch_dir"
    assert CASES["stitch_dir_scenes"].default_n == 0
    assert CASES["stitch_dir_random"].top == "tb_stitch_dir_small"
    assert CASES["stitch_dir_random"].default_n == 20000
    for name in ("stitch_dir_scenes", "stitch_dir_random"):
        for src in CASES[name].sources:
            assert (REPO / src).is_file(), f"{name} 缺少源文件 {src}"
    assert (REPO / "rtl/src/stitch/sru_stitch_dir.sv").is_file()
    assert (REPO / "rtl/tb/stitch/tb_stitch_dir.sv").is_file()
    out = C.OUT_FIELDS
    assert [f.name for f in out] == [
        "rec", "a_base", "b_base", "a_n", "b_n", "a_num0", "b_num0",
        "a_e", "b_e", "a_flip", "b_flip", "a_first", "a_orig", "b_orig",
        "ev", "stored", "slot", "npairs", "nfree", "err_full", "err_lines",
    ]
    assert C._SOURCE_OUT == "tools.rtl.cases_stitch_dir.StitchDirModel"


# --------------------------------------------------------------------------- 纯 Python

def _capture_pairs(prep, table):
    """跑一次 build_stream，只截获配对（把 `_pair_stats` 换成不画三角形的记录器）。"""
    out: list = []
    orig = stitch_stream._pair_stats

    def hook(pa, pb, _vx, _vy):
        out.append((int(pb["rank"]), int(pa["rank"])))     # (先到的, 新到的)
        return (None, None, None, None, {})

    stitch_stream._pair_stats = hook
    try:
        stitch_stream.build_stream(prep, table)
    finally:
        stitch_stream._pair_stats = orig
    return out


def _cases():
    return [
        ("teapot", teapot, (0.0, 2.2, 4.0), (0.0, 0.0, 0.0)),
        ("torus", torus, (0.0, 2.2, 4.0), (0.0, 0.0, 0.0)),
        ("teapot_close", teapot, (0.0, 1.2, 2.0), (0.0, 0.0, 0.0)),
        ("torus_inside", torus, (1.0, 0.15, 0.0), (0.0, 0.0, 1.0)),
    ]


@pytest.fixture(scope="module")
def frames():
    """四个机位 x 两种提交顺序：每个格子一帧的全部事件、两边的配对、帧末空闲槽数。"""
    out = []
    for name, scene, eye, target in _cases():
        cam = Camera(width=WIDTH, height=HEIGHT, view=look_at(eye, target))
        ctrl_q, index, basis = quantize.quantize_scene(scene())
        cam_q = quantize.quantize_camera(cam, rate=1.0)
        order = golden.depth_bucket_order(ctrl_q, index, cam_q)
        for label, proc, porder in (
                ("natural", None, None),
                ("sorted", order, order)):
            prep = fill.prepare(ctrl_q, index, basis, cam_q,
                                fill.density_from_g(64), order=proc)
            table = stitch_stream.edge_table(prep.pc_all)
            ref = _capture_pairs(prep, table)
            if porder is None:
                porder = np.arange(prep.pc_all.shape[0], dtype=np.int64)
            events, ranks = C.events_from_prep(prep, table, porder)

            model = C.StitchDirModel(slots=SLOTS, lines=C.LINES_DEFAULT)
            model.run([C.frame_start()] + events, [-1] + ranks)
            nfree_end = model.nfree
            recs = model.out
            n_ack = sum(1 for r in recs if r.rec == 1)
            n_pair = sum(1 for r in recs if r.rec == 0)
            out.append({
                "name": name, "order": label,
                "n_events": len(events) + 1,
                "ref": ref, "model": list(model.pairs),
                "nfree_end": nfree_end,
                "n_ack": n_ack, "n_pair": n_pair,
                "last": recs[-1],
            })
    return out


def test_pair_sets_match_build_stream(frames):
    assert len(frames) == 8
    for case in frames:
        ref = Counter(case["ref"])
        got = Counter(case["model"])
        assert got == ref, (case["name"] + "/" + case["order"],
                            (ref - got).most_common(3),
                            (got - ref).most_common(3))
        assert case["n_pair"] == len(case["ref"]), case["name"] + "/" + case["order"]
        assert case["n_pair"] > 0


def test_ack_count_and_free_slots(frames):
    for case in frames:
        # 每个事件恰好一条应答，且应答是每个事件的最后一条记录
        assert case["n_ack"] == case["n_events"], case["name"] + "/" + case["order"]
        assert case["last"].rec == 1
        # 帧末全部槽回到空闲表（没有泄漏）
        assert case["nfree_end"] == SLOTS, (case["name"], case["order"],
                                           case["nfree_end"])
        assert case["last"].nfree == SLOTS


def test_err_full_when_slots_too_small():
    """两个不同边各占一个槽，第三次分配时 slots = 2 已经空了。"""
    evs = [
        C.frame_start(),
        C.piece(C.KIND_EDGE, 1, 10, 0, 2, 1, 0, 1, 0),
        C.piece(C.KIND_EDGE, 2, 11, 0, 2, 1, 0, 1, 0),
        C.piece(C.KIND_EDGE, 3, 12, 0, 2, 1, 0, 1, 0),
    ]
    m = C.StitchDirModel(slots=2)
    m.run(evs)
    acks = [r for r in m.out if r.rec == 1]
    assert [a.stored for a in acks] == [0, 1, 1, 0]
    assert acks[3].err_full == 1
    assert acks[3].nfree == 0
    # 再要一个也还是 stored = 0，错误标志粘滞到下一个 FRAME_START
    m.run([C.piece(C.KIND_EDGE, 4, 13, 0, 2, 1, 0, 1, 0)])
    assert m.out[-1].stored == 0 and m.out[-1].err_full == 1
    m.run([C.frame_start()])
    assert m.out[-1].stored == 0 and m.out[-1].err_full == 0


# --------------------------------------------------------------------------- 需要 Questa

@pytest.fixture(scope="module")
def stitch_dir_runs():
    if RTL_SIM_LEVEL != "all":
        pytest.skip("RTL 全量仿真：设置 SRU_RTL_SIM=all")
    if QUESTA is None:
        pytest.skip("没有 Questa")
    try:
        with Q.questa_session(wait_s=0):
            pass
    except Q.QuestaBusy:
        pytest.skip("Questa 正忙")
    return {
        "stitch_dir_random": rtl_sim.run_case(
            "stitch_dir_random", n=200, seed=1, bp=50, wait_s=0),
        "stitch_dir_scenes": rtl_sim.run_case(
            "stitch_dir_scenes", n=400, seed=1, bp=50, wait_s=0),
    }


def test_stitch_dir_sim(stitch_dir_runs):
    assert stitch_dir_runs == {"stitch_dir_random": 0, "stitch_dir_scenes": 0}
