"""延迟着色电路 `sru_shade` 的对拍测试。

纯 Python 部分始终跑：用例登记、`shade_random` 小规模导出的自洽检查（导出内部会断言
带计数的逐式复制品与 `shade.shade` 逐位相同）、分支覆盖计数都大于 0。
需要 Questa 的部分在没有设置 `SRU_RTL_SIM=all`、没有仿真器或仿真器正忙时跳过：
`shade_random`（3000 条）与 `shade_asset_face`（中间 40 行，资产不在时跳过）。
资产整帧渲染要十几秒，默认不跑。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tools import rtl_sim
from tools.rtl import cases_shade as CS
from tools.rtl import questa as Q
from tools.rtl.cases import CASES

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()
CASE = "shade_random"
ASSET_CASES = ("shade_asset_upper", "shade_asset_face", "shade_asset_full")


def _normal_z(word):
    """解出每个字的法线 z（用于确认输入里有 nz < 0）。"""
    from sru.core import golden

    n = np.asarray(golden.unpack_gbuffer(np.asarray(word, dtype=np.uint64))["normal"])
    return n[..., 2]


# --------------------------------------------------------------------------- 纯 Python

def test_shade_cases_registered():
    for name in (CASE,) + ASSET_CASES:
        assert name in CASES, f"没有登记用例 {name}"
        case = CASES[name]
        assert case.name == name
        assert case.top == "tb_shade"
        for src in case.sources:
            assert (REPO / src).is_file(), f"{name} 缺少源文件 {src}"
        assert "rtl/src/shade/sru_shade.sv" in case.sources
        assert "rtl/src/common/sru_normalize_core.sv" in case.sources
        assert "rtl/src/common/sru_rsqrt.sv" in case.sources
    assert CASES[CASE].default_n == 50000
    for name in ASSET_CASES:
        assert CASES[name].default_n == 0


def test_shade_random_export():
    """n = 3000、seed = 1：流结构、条数与分支覆盖。"""
    ins, exps = CASES[CASE].export({"n": 3000, "seed": 1})
    assert [s.arg for s in ins] == ["pm", "mat", "s2l", "l2s", "rsq", "cfg", "in"]
    assert [s.arg for s in exps] == ["out"]

    pm = ins[0]
    assert len(pm.columns["addr"]) == 16384
    assert int(np.max(pm.columns["data"])) < CS.NMAT_ROWS

    mat = ins[1]
    assert len(mat.columns["addr"]) == CS.NMAT_ROWS
    assert len(mat.columns["data"]) == CS.NMAT_ROWS

    s2l, l2s, rsq = ins[2], ins[3], ins[4]
    assert len(s2l.columns["addr"]) == 256
    assert len(l2s.columns["addr"]) == 257
    assert len(rsq.columns["addr"]) == 256
    assert int(np.max(rsq.columns["data"])) < (1 << 19)

    cfg = ins[5]
    assert len(cfg.columns["inv2f"]) == 1
    assert int(cfg.columns["inv2f"][0]) <= 256
    assert int(cfg.columns["unlit_eyes"][0]) in (0, 1)

    stream_in = ins[6]
    assert [f.name for f in stream_in.fields] == ["covered", "word", "px", "py", "last"]
    n = len(stream_in.columns["covered"])
    assert n == 3000
    assert int(np.sum(stream_in.columns["last"])) == 1
    assert int(stream_in.columns["last"][-1]) == 1

    # 深度 0 / 1 / 65535、未覆盖、四个角都在输入里。
    word = stream_in.columns["word"]
    depth = (word >> 48) & 0xFFFF
    for d in (0, 1, 65535):
        assert np.any(depth == d), f"输入缺深度 {d}"
    assert np.any(stream_in.columns["covered"] == 0), "输入缺未覆盖像素"
    px = stream_in.columns["px"]; py = stream_in.columns["py"]
    w = int(cfg.columns["width"][0]); h = int(cfg.columns["height"][0])
    corners = {(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)}
    got = {(int(px[i]), int(py[i])) for i in range(n)}
    assert corners <= got, f"缺画面四角：{corners - got}"

    # 法线 18 位全范围：nz < 0（下半球折叠）与全零法线字段都出现。
    nf = (word >> 30) & ((1 << 18) - 1)
    assert np.any(nf == 0), "缺零法线字段"
    assert np.any(_normal_z(word) < 0), "缺 nz < 0"

    out = exps[0]
    assert [f.name for f in out.fields] == ["r", "g", "b"]
    assert out.mode == "ordered"
    assert len(out.columns["r"]) == n

    # 分支覆盖（导出里打印并断言过；这里再确认一遍）。
    counts = CS.LAST_COUNTS
    assert counts, "导出没有留下分支计数"
    assert all(v > 0 for v in counts["flags_bit"]), counts["flags_bit"]
    for key in ("unlit", "lit", "rim_on", "rim_off", "emis_on", "emis_off",
                "sh_lo", "sh_hi", "sh_mid", "ht_lo", "ht_hi", "ht_mid",
                "tt_lo", "tt_hi", "tt_mid", "clamp_hi", "clamp_mid",
                "covered", "uncovered"):
        assert counts[key] > 0, f"分支 {key} 没有像素走到"
    assert all(counts["pow"][k] > 0 for k in range(1, 9)), counts["pow"]
    # 线性色下界 0 不可达（所有项非负，rim_mix 最小为 0），见 rtl/src/shade/sru_shade.sv 的文件头。
    assert counts["clamp_lo"] == 0


# --------------------------------------------------------------------------- 需要 Questa

@pytest.fixture(scope="module")
def random_run(rtl_sim_level):
    if rtl_sim_level != "all":
        pytest.skip("RTL 全量仿真：设置 SRU_RTL_SIM=all")
    if QUESTA is None:
        pytest.skip("没有 Questa")
    try:
        with Q.questa_session(wait_s=0):
            pass
    except Q.QuestaBusy:
        pytest.skip("Questa 正忙")
    return rtl_sim.run_case(CASE, n=3000, seed=1, bp=50, wait_s=0)


def test_shade_random_sim(random_run):
    assert random_run == 0


@pytest.fixture(scope="module")
def asset_run(rtl_sim_level):
    if rtl_sim_level != "all":
        pytest.skip("RTL 全量仿真：设置 SRU_RTL_SIM=all")
    if QUESTA is None:
        pytest.skip("没有 Questa")
    if not CS.ASSET.is_file():
        pytest.skip(f"缺少资产 {CS.ASSET.relative_to(REPO).as_posix()}")
    try:
        with Q.questa_session(wait_s=0):
            pass
    except Q.QuestaBusy:
        pytest.skip("Questa 正忙")
    return rtl_sim.run_case("shade_asset_face", n=40, seed=1, bp=50, wait_s=0)


def test_shade_asset_face_sim(asset_run):
    assert asset_run == 0
