"""`tools/rtl_sim.py` 与 `tools/rtl/cases.py` 的测试。

纯 Python 部分始终跑；需要 Questa 的部分在没有仿真器或仿真器正忙时跳过。
整个文件只在 module 级夹具里启动一次仿真（300 条），后面的比较器自检和字节核对
都用 `--no-sim`，不再启动仿真器。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tools import rtl_sim
from tools.rtl import questa as Q
from tools.rtl import vec
from tools.rtl.cases import CASES

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()


# --------------------------------------------------------------------------- 纯 Python

def test_cases_has_stream_reg():
    assert "stream_reg" in CASES
    case = CASES["stream_reg"]
    assert case.name == "stream_reg"
    assert case.top == "tb_stream_reg"
    assert case.default_n > 0
    assert case.sources
    for src in case.sources:
        assert (REPO / src).is_file(), f"缺少源文件 {src}"


def test_stream_reg_export():
    case = CASES["stream_reg"]
    ins, exps = case.export({"n": 50, "seed": 3})
    assert len(ins) == 1 and len(exps) == 1
    stream_in, stream_out = ins[0], exps[0]
    assert stream_in.arg == "in" and stream_out.arg == "out"
    names = [f.name for f in stream_in.fields]
    assert names == ["a", "b", "c", "d"]
    for stream in (stream_in, stream_out):
        assert set(stream.columns) == set(names)
        assert all(len(stream.columns[n]) == 50 for n in names)
    for name in names:
        assert np.array_equal(stream_in.columns[name], stream_out.columns[name])
    assert stream_out.mode == "ordered"

    # 前 4 条钉住各符号字段的最小 / 最大值。
    a, c = stream_in.columns["a"], stream_in.columns["c"]
    assert int(a[0]) == -(1 << 47)
    assert int(a[1]) == (1 << 47) - 1
    assert int(c[2]) == -(1 << 59)
    assert int(c[3]) == (1 << 59) - 1


def test_stream_reg_export_deterministic():
    case = CASES["stream_reg"]
    ins1, exps1 = case.export({"n": 40, "seed": 11})
    ins2, exps2 = case.export({"n": 40, "seed": 11})
    ins3, _ = case.export({"n": 40, "seed": 12})
    for name in ("a", "b", "c", "d"):
        assert np.array_equal(ins1[0].columns[name], ins2[0].columns[name])
        assert np.array_equal(exps1[0].columns[name], exps2[0].columns[name])
    assert any(not np.array_equal(ins1[0].columns[name], ins3[0].columns[name])
               for name in ("a", "b", "c", "d"))


def test_find_questa_none(monkeypatch, tmp_path):
    monkeypatch.setenv("QUESTA_ROOTDIR", str(tmp_path / "no-questa-here"))
    monkeypatch.setattr(Q, "DEFAULT_QUESTA_BIN", tmp_path / "no-default" / "win64")
    assert Q.find_questa() is None


def test_run_case_without_questa(monkeypatch):
    monkeypatch.setattr(Q, "find_questa", lambda: None)
    assert rtl_sim.run_case("stream_reg", n=10, seed=1) == 2


# --------------------------------------------------------------------------- 需要 Questa

@pytest.fixture(scope="module")
def stream_reg_run():
    if QUESTA is None:
        pytest.skip("没有 Questa")
    try:
        with Q.questa_session(wait_s=0):
            pass
    except Q.QuestaBusy:
        pytest.skip("Questa 正忙")
    rc = rtl_sim.run_case("stream_reg", n=300, seed=7, bp=50, wait_s=0)
    assert rc == 0
    return rc


def test_run_case_corrupt(stream_reg_run):
    # 比较器自检：只翻转内存里期望值的第 n//2 条，不该再启动仿真。
    assert rtl_sim.run_case("stream_reg", n=300, seed=7, bp=50,
                            corrupt=True, sim=False) == 1


def test_output_bytes(stream_reg_run):
    work = REPO / "rtl" / "vec" / "stream_reg"
    _, exps = CASES["stream_reg"].export({"n": 300, "seed": 7})
    rb = vec.record_bytes(exps[0].fields)
    data = (work / "out.out.bin").read_bytes()
    assert len(data) == 300 * rb
    assert data == (work / "in.bin").read_bytes()
