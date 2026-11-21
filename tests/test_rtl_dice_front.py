"""切分前端顶层（`sru_dice_front`）对金模型的对拍测试。

纯 Python 部分始终跑（检查用例的输入/期望字段与条数）；需要 Questa 的部分在没有
仿真器或仿真器正忙时跳过，整个文件只启动一次仿真（`dice_front_teapot` 的前 6 个根面片）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tools import rtl_sim
from tools.rtl import questa as Q
from tools.rtl.cases import CASES

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()

CASE = "dice_front_teapot"


# --------------------------------------------------------------------------- 纯 Python

def test_dice_front_case_sources():
    case = CASES[CASE]
    assert case.name == CASE
    assert case.top == "tb_dice_front"
    assert case.default_n == 0
    assert case.sources[0] == "rtl/src/common/sru_pkg.sv"
    assert "rtl/src/dice/sru_dice_front.sv" in case.sources
    for src in case.sources:
        assert (REPO / src).is_file(), f"缺少源文件 {src}"


def test_dice_front_export_counts():
    """前 4 个根面片：期望条数 = Σ (2^ku + 1)(2^kv + 1)，每个子片恰好一条 last = 1。"""
    ins, exps = CASES[CASE].export({"n": 4, "seed": 1})
    assert len(ins) == 3 and len(exps) == 1
    assert [s.arg for s in ins] == ["lut", "cam", "in"]
    stream_in, stream_out = ins[2], exps[0]
    assert stream_in.arg == "in" and stream_out.arg == "out"
    assert [f.name for f in stream_in.fields] == ["pid"] + [
        f"p_{a}_{b}_{c}" for a in range(4) for b in range(4) for c in range(3)]
    assert [f.name for f in stream_out.fields] == [
        "pid", "su", "sv", "iu", "iv", "ku", "kv", "ju", "jv", "last",
        "ox", "oy", "oz", "px", "py", "pz",
        "dux", "duy", "duz", "dvx", "dvy", "dvz"]
    assert stream_out.mode == "sorted"
    assert stream_out.key == ["pid", "su", "sv", "iu", "iv", "jv", "ju"]
    assert stream_out.source == ("sru.core.fill.prepare + "
                                "sru.core.patch.dice_with_tangents")

    assert np.array_equal(np.asarray(stream_in.columns["pid"]), np.arange(4))

    cols = {k: np.asarray(v, dtype=np.int64) for k, v in stream_out.columns.items()}
    keys = np.stack([cols["pid"], cols["su"], cols["sv"], cols["iu"], cols["iv"]], axis=1)
    uniq, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    assert uniq.shape[0] > 0
    # 同一个子片的 (ku, kv) 全一致（每个子片一组，组内每条的 ku/kv 相同）。
    for group in range(uniq.shape[0]):
        sel = np.flatnonzero(inv == group)
        assert np.unique(cols["ku"][sel]).size == 1, f"子片 {tuple(uniq[group])} 的 ku 不一致"
        assert np.unique(cols["kv"][sel]).size == 1, f"子片 {tuple(uniq[group])} 的 kv 不一致"

    last = np.zeros(len(cols["pid"]), dtype=np.int64)
    for group in range(uniq.shape[0]):
        sel = np.flatnonzero(inv == group)
        ku, kv = int(cols["ku"][sel[0]]), int(cols["kv"][sel[0]])
        nu, nv = 1 << ku, 1 << kv
        assert sel.size == (nu + 1) * (nv + 1), \
            f"子片 {tuple(uniq[group])}（ku, kv）= ({ku}, {kv}) 的采样点数 {sel.size} 不对"
        assert int(cols["ju"][sel].min()) == 0 and int(cols["ju"][sel].max()) == nu
        assert int(cols["jv"][sel].min()) == 0 and int(cols["jv"][sel].max()) == nv
        last[sel] = cols["last"][sel]

    assert int(counts.sum()) == len(cols["pid"]), "子片行列号没有覆盖全部记录"
    assert int(last.sum()) == uniq.shape[0], \
        f"last = 1 的记录 {int(last.sum())} 条，子片 {uniq.shape[0]} 个"


# --------------------------------------------------------------------------- 需要 Questa

@pytest.fixture(scope="module")
def dice_front_run():
    if QUESTA is None:
        pytest.skip("没有 Questa")
    try:
        with Q.questa_session(wait_s=0):
            pass
    except Q.QuestaBusy:
        pytest.skip("Questa 正忙")
    rc = rtl_sim.run_case(CASE, n=6, seed=1, bp=50, wait_s=0)
    assert rc == 0
    return rc


def test_dice_front_sim(dice_front_run):
    assert dice_front_run == 0
