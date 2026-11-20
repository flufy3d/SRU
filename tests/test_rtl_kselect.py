"""选切分幂次单元：金模型 `fill._estimate_lengths` / `_ks_from_lengths` 与 RTL
`sru_k_select` 的测试。

纯 Python 部分始终跑；需要 Questa 的部分在没有仿真器或仿真器正忙时跳过，
整个文件只在 module 级夹具里启动一次仿真。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sru.core import fill, golden
from tools import rtl_sim
from tools.rtl import questa as Q
from tools.rtl.cases import CASES

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()


# --------------------------------------------------------------------------- 纯 Python

def test_k_select_case_sources():
    case = CASES["k_select"]
    assert case.top == "tb_k_select"
    assert case.default_n == 0
    assert [s.arg for s in case.export({"n": 8, "seed": 1})[0]] == ["lut", "cam", "in"]
    for src in case.sources:
        assert (REPO / src).is_file(), f"缺少源文件 {src}"


def test_ks_from_lengths_shift_equivalence():
    """不做除法：ku = 满足 (g_q4 << k) >= L*16 的最小 k，与 _ks_from_lengths 逐条相同。"""
    lengths = np.arange(1, 5001, dtype=np.int64)

    def k_shift(length: int, g_q4: int) -> int:
        need = int(length) * 16
        k = 0
        while (int(g_q4) << k) < need:
            k += 1
        return k

    for g_q4 in (16, 24, 32, 48, 64):
        density = fill.density_from_g(g_q4)
        ku, kv = fill._ks_from_lengths(lengths, lengths, density)
        ref = np.array([k_shift(int(v), g_q4) for v in lengths], dtype=np.int64)
        assert np.array_equal(ku, ref), f"g_q4 = {g_q4} 的 ku 与移位判据不一致"
        assert np.array_equal(kv, ref), f"g_q4 = {g_q4} 的 kv 与移位判据不一致"


def test_k_select_export_count():
    """n = 300：三路输入流（lut / cam / in）与一路期望输出，条数与字段取值都对得上。"""
    ins, exps = CASES["k_select"].export({"n": 300, "seed": 1})
    assert [s.arg for s in ins] == ["lut", "cam", "in"]
    assert [s.arg for s in exps] == ["out"]
    lut, cam, stream_in = ins
    stream_out = exps[0]

    assert len(lut.columns["addr"]) == 256
    assert np.array_equal(lut.columns["addr"], np.arange(256))
    assert np.array_equal(lut.columns["data"], np.asarray(golden.RECIP_LUT, dtype=np.int64))

    assert len(cam.columns["focal"]) == 1
    assert int(cam.columns["width"][0]) == 800
    assert int(cam.columns["height"][0]) == 600
    assert int(cam.columns["g_q4"][0]) == 64
    assert 0 < int(cam.columns["focal"][0]) < (1 << 16)
    assert 0 < int(cam.columns["near16"][0]) < (1 << 32)

    count = 300
    assert len(stream_in.columns["tag"]) == count
    assert np.array_equal(stream_in.columns["tag"], np.arange(count))
    assert len(stream_in.fields) == 1 + 48
    for a in range(4):
        for b in range(4):
            for c in range(3):
                assert len(stream_in.columns[f"p_{a}_{b}_{c}"]) == count

    out = stream_out.columns
    assert np.array_equal(out["tag"], np.arange(count))
    assert stream_out.mode == "ordered"
    assert out["maxdu"].min() >= 0 and out["maxdu"].max() < (1 << 13)
    assert out["maxdv"].min() >= 0 and out["maxdv"].max() < (1 << 13)
    assert out["ku_need"].min() >= 0 and out["ku_need"].max() < (1 << 5)
    assert out["kv_need"].min() >= 0 and out["kv_need"].max() < (1 << 5)
    assert set(np.unique(out["visible"])) <= {0, 1}
    assert set(np.unique(out["crossing"])) <= {0, 1}


def test_k_select_full_coverage():
    """全量导出：三类条数（不可见 / 跨近平面 / 两者都为假）都大于 0。"""
    ins, exps = CASES["k_select"].export({"n": 0, "seed": 1})
    out = exps[0].columns
    visible = np.asarray(out["visible"], dtype=bool)
    crossing = np.asarray(out["crossing"], dtype=bool)

    assert int((~visible).sum()) > 0
    assert int(crossing.sum()) > 0
    assert int(((~visible) & (~crossing)).sum()) > 0
    # 每组 1152 个根片：根片 + 拆 2 层 + 四组平移。
    assert len(out["tag"]) == 1152 + 4608 + 4 * 1152


# --------------------------------------------------------------------------- 需要 Questa

@pytest.fixture(scope="module")
def k_select_run(rtl_sim_level):
    if rtl_sim_level != "all":
        pytest.skip("RTL 全量仿真：设置 SRU_RTL_SIM=all")
    if QUESTA is None:
        pytest.skip("没有 Questa")
    try:
        with Q.questa_session(wait_s=0):
            pass
    except Q.QuestaBusy:
        pytest.skip("Questa 正忙")
    rc = rtl_sim.run_case("k_select", n=400, seed=1, bp=50, wait_s=0)
    assert rc == 0
    return rc


def test_k_select_sim(k_select_run):
    assert k_select_run == 0
