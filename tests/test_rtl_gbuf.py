"""G-buffer 打包单元 `sru_gbuf_pack` 的对拍测试。

纯 Python 部分始终跑：用例登记、向量条数与边界覆盖、用 Python 整数按文档算法重算
500 条（含全部边界）并与期望逐位比较，再用 `golden.unpack_gbuffer` 验证解出的
depth / patch_id / u / v。需要 Questa 的部分在没有设置 `SRU_RTL_SIM=all`、没有仿真器
或仿真器正忙时跳过，整个文件只在 module 级夹具里启动一次仿真。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sru.core import golden
from tools import rtl_sim
from tools.rtl import cases_gbuf as CG
from tools.rtl import questa as Q
from tools.rtl.cases import CASES

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()

CASE = "gbuf_pack"
SCALE = 255


# --------------------------------------------------------------------------- 纯 Python

def _oct_encode_ref(nx: int, ny: int, nz: int) -> tuple[int, int]:
    """照金模型 / RTL 的整数算法重算八面体编码（倒数用 `golden.reciprocal` 的标量调用）。"""
    l1 = abs(nx) + abs(ny) + abs(nz)
    if l1 == 0:
        l1 = 1
    r, s = golden.reciprocal(l1)
    half = 1 << (s - 1)
    ax = (abs(nx) * SCALE * r + half) >> s
    ay = (abs(ny) * SCALE * r + half) >> s
    tx = ax if nx >= 0 else -ax
    ty = ay if ny >= 0 else -ay
    if nz < 0:
        # 下半球折叠：用折叠前的 tx、ty，符号取数值本身的符号（0 视为正）。
        ox, oy = tx, ty
        tx = (1 if ox >= 0 else -1) * (SCALE - abs(oy))
        ty = (1 if oy >= 0 else -1) * (SCALE - abs(ox))
    tx = max(-SCALE, min(SCALE, tx))
    ty = max(-SCALE, min(SCALE, ty))
    return tx, ty


def _pack_ref(depth: int, nx: int, ny: int, nz: int, patch: int,
              low16: int) -> tuple[int, int]:
    """照 `golden._pack_gbuffer` 拼 64 位字，返回 (word, gdepth)。"""
    tx, ty = _oct_encode_ref(nx, ny, nz)
    gdepth = min(max(depth >> 4, 0), (1 << 16) - 1)
    nfield = (tx & 0x1FF) | ((ty & 0x1FF) << 9)
    word = ((gdepth << 48) | (nfield << 30)
            | ((patch & 0x3FFF) << 16) | (low16 & 0xFFFF))
    return word, gdepth


def _sample_indices(n_out: int, n_sim: int) -> list[int]:
    """全部边界（前 n_sim 条真实像素之后）+ 其余均匀抽，凑够 500 条，互不重复。"""
    n_fix = CG._gbuf_boundary()["depth"].size
    n_real = n_out - n_fix - n_sim
    assert n_real >= 0
    boundary = list(range(n_real, n_real + n_fix))
    n_other = 500 - n_fix
    assert n_other > 0
    n_a = n_other // 2
    n_b = n_other - n_a
    idx_a = np.linspace(0, n_real - 1, n_a).round().astype(int).tolist()
    idx_b = np.linspace(n_real + n_fix, n_out - 1, n_b).round().astype(int).tolist()
    idxs = boundary + [int(i) for i in idx_a + idx_b]
    assert len(idxs) == 500 and len(set(idxs)) == 500
    return idxs


def test_gbuf_case_registration():
    assert CASE in CASES
    case = CASES[CASE]
    assert case.name == CASE
    assert case.top == "tb_gbuf_pack"
    assert case.default_n == 50000
    for src in case.sources:
        assert (REPO / src).is_file(), f"缺少源文件 {src}"
    assert "rtl/src/fill/sru_gbuf_pack.sv" in case.sources
    assert "rtl/src/common/sru_recip.sv" in case.sources


def test_gbuf_export():
    """n = 300、seed = 2：条数、字段、边界覆盖，前 500 条（含全部边界）逐位重算一致。"""
    n_sim = 300
    ins, exps = CASES[CASE].export({"n": n_sim, "seed": 2})
    assert [s.arg for s in ins] == ["lut", "in"]
    assert [s.arg for s in exps] == ["out"]
    lut, stream_in = ins
    stream_out = exps[0]

    assert np.array_equal(lut.columns["addr"], np.arange(1 << 8))
    assert np.array_equal(lut.columns["data"], golden.RECIP_LUT)
    assert lut.source == "sru.core.golden.RECIP_LUT"

    assert [f.name for f in stream_in.fields] == [
        "tag", "depth", "patch", "low16", "nx", "ny", "nz"]
    assert [f.name for f in stream_out.fields] == ["tag", "depth", "word"]
    assert [f.bits for f in stream_in.fields] == [32, 28, 14, 16, 16, 16, 16]
    assert [f.signed for f in stream_in.fields[4:]] == [True, True, True]
    assert stream_out.fields[2].bits == 64 and not stream_out.fields[2].signed
    assert stream_out.mode == "ordered"
    assert stream_out.source == "sru.core.golden._pack_gbuffer"

    n_out = len(stream_in.columns["tag"])
    assert np.array_equal(stream_in.columns["tag"], np.arange(n_out))
    assert np.array_equal(stream_out.columns["tag"], np.arange(n_out))

    bnd = CG._gbuf_boundary()
    n_fix = bnd["depth"].size
    n_real = n_out - n_fix - n_sim
    assert n_real == 2 * n_sim
    # 深度的全部边界值、patch 与 low16 的两个极值都出现；法线里有轴端、全零与折叠分界。
    assert set(int(v) for v in bnd["depth"]) == set(CG.BOUNDARY_DEPTHS)
    depth = stream_in.columns["depth"]
    patch = stream_in.columns["patch"]
    low16 = stream_in.columns["low16"]
    assert set(int(v) for v in np.unique(patch[n_real:n_real + n_fix])) == {0, 16383}
    assert set(int(v) for v in np.unique(low16[n_real:n_real + n_fix])) == {0, 0xFFFF}
    for d in CG.BOUNDARY_DEPTHS:
        assert np.any(depth[n_real:n_real + n_fix] == d), f"边界缺深度 {d}"
    nx = stream_in.columns["nx"]
    ny = stream_in.columns["ny"]
    nz = stream_in.columns["nz"]
    bound_normals = {(int(nx[i]), int(ny[i]), int(nz[i]))
                     for i in range(n_real, n_real + n_fix)}
    assert (0, 0, 0) in bound_normals
    assert (0, 0, 16384) in bound_normals and (0, 0, -16384) in bound_normals
    assert any(n[2] == 0 for n in bound_normals), "边界里没有 nz = 0"
    assert any(n[2] == -1 for n in bound_normals), "边界里没有 nz = -1"

    # 解包：depth 是 gdepth，patch_id / u / v 与输入一致。
    word = stream_out.columns["word"]
    for i in _sample_indices(n_out, n_sim):
        got_word, gdepth = _pack_ref(int(depth[i]), int(nx[i]), int(ny[i]),
                                     int(nz[i]), int(patch[i]), int(low16[i]))
        want = int(word[i])
        assert got_word == want, (
            f"第 {i} 条 depth={int(depth[i])} n=({int(nx[i])},{int(ny[i])},"
            f"{int(nz[i])}) patch={int(patch[i])} low16={int(low16[i])}"
            f"：重算 {got_word:#018x}，期望 {want:#018x}")
        un = golden.unpack_gbuffer(want)
        assert un["depth"] == gdepth, f"第 {i} 条的 depth"
        assert un["patch_id"] == int(patch[i]), f"第 {i} 条的 patch_id"
        assert un["u"] == (int(low16[i]) >> 8), f"第 {i} 条的 u"
        assert un["v"] == (int(low16[i]) & 0xFF), f"第 {i} 条的 v"


# --------------------------------------------------------------------------- 需要 Questa

@pytest.fixture(scope="module")
def gbuf_pack_run(rtl_sim_level):
    if rtl_sim_level != "all":
        pytest.skip("RTL 全量仿真：设置 SRU_RTL_SIM=all")
    if QUESTA is None:
        pytest.skip("没有 Questa")
    try:
        with Q.questa_session(wait_s=0):
            pass
    except Q.QuestaBusy:
        pytest.skip("Questa 正忙")
    rc = rtl_sim.run_case(CASE, n=2000, seed=1, bp=50, wait_s=0)
    assert rc == 0
    return rc


def test_gbuf_pack_sim(gbuf_pack_run):
    assert gbuf_pack_run == 0
