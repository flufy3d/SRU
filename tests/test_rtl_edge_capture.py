"""缝合的边截取单元（`sru_edge_capture`）的测试。

三部分：

1. 用例登记：四个用例的顶层、默认条数、源文件都在。
2. 纯 Python（小规模，合计不到 1.5 秒）：
   - 导出自洽：每个 PIECE 后面恰好 `n + 1` 条顶点记录、`t` 从 0 连续到 n；
     接口片数 = 4 × 子片数；PATCH_DONE 数 = 提交的面片数，`orig` 顺序与提交顺序相同；
   - 小规模用例覆盖方向位为 1 的面片边界与被剔除面片的 PATCH_DONE。
3. 需要 Questa 的仿真（`SRU_RTL_SIM` 不是 `all`、没有仿真器或仿真器正忙就跳过）：
   `edge_capture_teapot` 小规模返回 0。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from tools import rtl_sim
from tools.rtl import cases_edge_capture as C
from tools.rtl import questa as Q
from tools.rtl.cases import CASES

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()
RTL_SIM_LEVEL = os.environ.get("SRU_RTL_SIM", "")


# --------------------------------------------------------------------------- 用例登记

def test_edge_capture_case_registration():
    names = {f"edge_capture_{n}" for n in
             ("teapot", "torus", "teapot_close", "torus_inside")}
    assert names <= set(CASES)
    for name in names:
        case = CASES[name]
        assert case.top == "tb_edge_capture"
        assert case.default_n == 0
        for src in case.sources:
            assert (REPO / src).is_file(), f"{name} 缺少源文件 {src}"
    assert [f.name for f in C.OUT_FIELDS[:3]] == ["rec", "ev", "kind"]
    assert [f.name for f in C.IN_FIELDS[:2]] == ["pid", "ku"]
    assert C.OUT_FIELDS[-1].name == "x"


# --------------------------------------------------------------------------- 纯 Python


def _check_pieces(out_cols: dict, n_patch: int, n_subs: int) -> dict:
    """检查一条导出流的自洽性，返回统计（供测试断言）。"""
    rec = np.asarray(out_cols["rec"])
    t = np.asarray(out_cols["t"])
    n = np.asarray(out_cols["n"])
    ev = np.asarray(out_cols["ev"])
    orig = np.asarray(out_cols["orig"])
    pieces = 0
    verts = 0
    pds = 0
    pd_orig: list[int] = []
    i = 0
    while i < rec.size:
        if rec[i] == 2:                     # PATCH_DONE
            assert ev[i] == 1
            pds += 1
            pd_orig.append(int(orig[i]))
            i += 1
            continue
        assert rec[i] == 0 and ev[i] == 0, (i, rec[i], ev[i])
        pieces += 1
        nn = int(n[i])
        assert 0 <= nn <= 16
        for k in range(nn + 1):
            j = i + 1 + k
            assert j < rec.size, (i, nn, k)
            assert rec[j] == 1, (i, nn, k, rec[j])
            assert int(t[j]) == k, (i, k, int(t[j]))
        i += nn + 2
        verts += nn + 1
    assert pieces == 4 * n_subs, (pieces, n_subs)
    assert pds == n_patch, (pds, n_patch)
    return {"pieces": pieces, "verts": verts, "pds": pds, "pd_orig": pd_orig}


def test_edge_capture_export_self_consistent():
    # 800x600、只取前 8 个子片：能走到片内拆分线（kind = 1）与方向位为 1 的边界
    ins, outs, stats = C.build_streams("teapot", (0.0, 2.2, 4.0), (0.0, 0.0, 0.0),
                                       C.WIDTH, C.HEIGHT, 8, "selfcheck")
    pi_cols = ins[0].columns
    out_cols = outs[0].columns
    res = _check_pieces(out_cols, stats["patches"], stats["subs"])
    assert res["pieces"] == stats["pieces"]
    assert res["verts"] == stats["verts"]
    assert res["pds"] == stats["pds"] == stats["patches"]
    assert stats["subs"] == 8 and stats["pieces"] == 32
    assert stats["lines"] > 0, "小规模用例没走到片内拆分线"
    assert stats["flip_edges"] > 0, "小规模用例没走到方向位为 1 的边界"
    # PATCH_DONE 的顺序 = 提交顺序 = pi 流的 pid 顺序
    assert res["pd_orig"] == [int(x) for x in pi_cols["pid"]]
    # PATCH_DONE 的 4 个边号 / 计数 = pi 流里这个面片的那一条
    pid = np.asarray(pi_cols["pid"])
    pd_idx = np.flatnonzero(np.asarray(out_cols["rec"]) == 2)
    for k, idx in enumerate(pd_idx):
        o = int(out_cols["orig"][idx])
        row = int(np.flatnonzero(pid == o)[0])
        for s in range(4):
            assert int(out_cols[f"key{s}"][idx]) == int(pi_cols[f"eid{s}"][row])
            assert int(out_cols[f"count{s}"][idx]) == int(pi_cols[f"count{s}"][row])
        assert k < len(res["pd_orig"])


def test_edge_capture_culled_patch_done_order():
    # 96x72 的圆环内部机位：大量被剔除的面片（没有顶点，只有 PATCH_DONE）
    ins, outs, stats = C.build_streams("torus_inside", (1.0, 0.15, 0.0),
                                       (0.0, 0.0, 1.0), 96, 72, 6, "culled")
    pi_cols = ins[0].columns
    out_cols = outs[0].columns
    res = _check_pieces(out_cols, stats["patches"], stats["subs"])
    assert stats["culled_pds"] > 0, "小规模用例里没有被剔除的面片"
    assert res["pds"] == stats["patches"]
    assert res["pd_orig"] == [int(x) for x in pi_cols["pid"]]
    # 被剔除的面片一条 PIECE 都不产生：PIECE 的 orig 只在被接受的面片里
    piece_orig = set(int(x) for i, x in enumerate(out_cols["orig"])
                     if int(out_cols["rec"][i]) == 0)
    assert piece_orig <= set(res["pd_orig"])
    accepted = piece_orig
    culled = set(res["pd_orig"]) - accepted
    assert len(culled) == stats["culled_pds"]


# --------------------------------------------------------------------------- 需要 Questa

@pytest.fixture(scope="module")
def edge_capture_run():
    if RTL_SIM_LEVEL != "all":
        pytest.skip("RTL 全量仿真：设置 SRU_RTL_SIM=all")
    if QUESTA is None:
        pytest.skip("没有 Questa")
    try:
        with Q.questa_session(wait_s=0):
            pass
    except Q.QuestaBusy:
        pytest.skip("Questa 正忙")
    return rtl_sim.run_case("edge_capture_teapot", n=8, seed=1, bp=50, wait_s=0)


def test_edge_capture_sim(edge_capture_run):
    assert edge_capture_run == 0
