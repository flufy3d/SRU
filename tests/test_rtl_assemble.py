"""微四边形组装单元（`sru_quad_assemble`）的对拍测试。

三部分：

1. 纯 Python：`u_q16` / `v_q16` 的移位公式（加 `2^(s+k-1)` 再右移 `s+k` 位）在全部
   合法 `su` / `ku`（以及全部 8 位 `iu`）与全部列号 `i` 上与 `sru/core/fill.py::prepare`
   的整除公式 `(num*65536 + den//2) // den` 逐个相同。同时记录一件事：因为
   `den = 2^(s+k)` 且 `s+k <= 8+4 = 12 < 16`，`den` 总能整除 `65536`，金模型里的
   `den//2` 舍入项在合法范围内是恒等的（去掉它结果不变）——所以「去掉舍入项」这种
   改坏在本单元上不可观测，RTL 对拍的改坏实验要用别的形式。
2. 纯 Python：小规模导出（3 个子片）的顶点数 = Σ(2^ku+1)(2^kv+1)、四边形数 =
   Σ 2^ku·2^kv；并且每条期望记录的 `keep` / 四个角点的 x、y、d、u、v 都能从**输入顶点流**
   按角点编号（0=(j,i)、1=(j,i+1)、2=(j+1,i+1)、3=(j+1,i)）重算出来。
3. 需要 Questa：跑一次 `quad_assemble_teapot` 仿真（没有设置 `SRU_RTL_SIM=all`、
   没有仿真器或仿真器正忙就跳过）。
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

CASE_NAMES = ("quad_assemble_teapot", "quad_assemble_torus",
              "quad_assemble_teapot_close", "quad_assemble_torus_inside")
CASE = "quad_assemble_teapot"
SMALL_N = 3                     # 纯 Python 用小规模导出（子片数上限）

M32 = (1 << 32) - 1


# --------------------------------------------------------------------------- 参考公式

def _u_q16_shift(iu: int, i: int, su: int, ku: int) -> int:
    """RTL 的算法：u_num = iu*2^ku + i，加 den/2 后右移 su+ku 位。"""
    den = 1 << (su + ku)
    num = (iu * (1 << ku) + i) * 65536 + (den >> 1)
    return num >> (su + ku)


def _u_q16_golden(iu: int, i: int, su: int, ku: int) -> int:
    """`sru/core/fill.py::prepare` 的整除公式（第 958-960 行）。"""
    num = iu * (1 << ku) + i
    den = (1 << su) * (1 << ku)
    return (num * (1 << 16) + den // 2) // den


def _wrap32(v: int) -> int:
    """按 2^32 回绕成有符号整数（硬件的 u / v 是 32 位有符号）。"""
    v &= M32
    return v - (1 << 32) if v >= (1 << 31) else v


# --------------------------------------------------------------------------- 用例登记

def test_quad_assemble_cases_declared():
    for name in CASE_NAMES:
        case = CASES[name]
        assert case.top == "tb_quad_assemble"
        assert case.default_n == 0
        assert case.export is not None
        for src in case.sources:
            assert (REPO / src).is_file(), f"{name} 缺少源文件 {src}"
    assert (REPO / "rtl/src/dice/sru_quad_assemble.sv").is_file()
    assert (REPO / "rtl/tb/dice/tb_quad_assemble.sv").is_file()

    ins, exps = CASES[CASE].export({"n": SMALL_N, "seed": 1})
    assert [s.arg for s in ins] == ["in"]
    assert [s.arg for s in exps] == ["out"]
    in_fields = [(f.name, f.bits, f.signed) for f in ins[0].fields]
    assert in_fields == [
        ("sub", 20, False), ("ku", 3, False), ("kv", 3, False),
        ("su", 4, False), ("sv", 4, False),
        ("iu", 8, False), ("iv", 8, False),
        ("ju", 5, False), ("jv", 5, False), ("dvalid", 1, False),
        ("px_sub", 64, True), ("py_sub", 64, True), ("d_q", 40, True),
    ]
    out_fields = [(f.name, f.bits, f.signed) for f in exps[0].fields]
    assert out_fields == [
        ("sub", 20, False), ("local", 12, False), ("keep", 1, False),
    ] + [(f"x{k}", 20, True) for k in range(4)] \
        + [(f"y{k}", 20, True) for k in range(4)] \
        + [(f"d{k}", 32, True) for k in range(4)] \
        + [(f"u{k}", 32, True) for k in range(4)] \
        + [(f"v{k}", 32, True) for k in range(4)]
    assert exps[0].mode == "ordered"
    assert exps[0].source == "sru.core.fill.prepare（q0..q3 / vu / vv）"


# --------------------------------------------------------------------------- 纯 Python：Q16 换算

def test_u_v_q16_shift_equals_prepare_division():
    """全部 su / ku / iu（8 位全范围）/ i 的组合：移位公式与金模型的整除公式相同。"""
    for axis in ("u", "v"):
        for s in range(0, 9):                    # su / sv：0..8
            for k in range(1, 5):                # ku / kv：1..4
                for idx in range(256):           # iu / iv：8 位全范围
                    for i in range((1 << k) + 1):  # 列号 / 行号 0..2^k
                        a = _u_q16_shift(idx, i, s, k)
                        b = _u_q16_golden(idx, i, s, k)
                        assert a == b, (
                            f"{axis}_q16：s={s} k={k} idx={idx} i={i}："
                            f"移位 {a}，整除 {b}")
                        # den = 2^(s+k) 整除 65536：舍入项是恒等的（见文件头）。
                        assert b == (idx * (1 << k) + i) * 65536 // (1 << (s + k))


def test_u_v_q16_shift_range():
    """结果的物理范围：iu / iv 在合法范围内时 u / v ∈ [0, 65536]，32 位有符号装得下。"""
    for s in range(0, 9):
        for k in range(1, 5):
            for idx in sorted({0, 1, max((1 << s) - 1, 0)} & set(range(1 << s))):
                for i in (0, (1 << k) // 2, 1 << k):
                    v = _u_q16_shift(idx, i, s, k)
                    assert 0 <= v <= 65536, f"s={s} k={k} idx={idx} i={i}：{v}"
                    assert _wrap32(v) == v


# --------------------------------------------------------------------------- 纯 Python：小规模导出

@pytest.fixture(scope="module")
def small_export():
    """茶壶前 3 个子片的输入 / 期望流（导出一次，两个测试共用）。"""
    return CASES[CASE].export({"n": SMALL_N, "seed": 1})


def test_export_counts_match_powers(small_export):
    """顶点数 = Σ(2^ku+1)(2^kv+1)，四边形数 = Σ 2^ku·2^kv（逐子片求和）。"""
    ins, exps = small_export
    cols = {k: np.asarray(v) for k, v in ins[0].columns.items()}
    outc = {k: np.asarray(v) for k, v in exps[0].columns.items()}
    sub = cols["sub"]
    assert np.array_equal(np.unique(sub), np.arange(SMALL_N)), "子片号应当是 0..n-1"

    n_vert = 0
    n_quad = 0
    for s in range(SMALL_N):
        m = sub == s
        ku = set(cols["ku"][m].tolist())
        kv = set(cols["kv"][m].tolist())
        assert len(ku) == 1 and len(kv) == 1, "同一子片的 ku / kv 必须相同"
        nu, nv = 1 << ku.pop(), 1 << kv.pop()
        n_vert += (nu + 1) * (nv + 1)
        n_quad += nu * nv
        # 顶点按行 j 外层、列 i 内层到达
        ju = cols["ju"][m]
        jv = cols["jv"][m]
        want_ju = np.tile(np.arange(nu + 1), nv + 1)
        want_jv = np.repeat(np.arange(nv + 1), nu + 1)
        assert np.array_equal(ju, want_ju)
        assert np.array_equal(jv, want_jv)

    assert sub.size == n_vert
    assert outc["sub"].size == n_quad
    # 四边形按 (sub, local) 递增：同一子片里 local = j*2^ku + i 从 0 连续递增。
    for s in range(SMALL_N):
        m = outc["sub"] == s
        loc = outc["local"][m]
        assert np.array_equal(loc, np.arange(loc.size)), \
            f"子片 {s} 的 local 不是 0..{loc.size - 1}"


def test_export_matches_vertex_stream(small_export):
    """每条期望记录的 keep 与四个角点属性都能从输入顶点流重算出来。"""
    ins, exps = small_export
    cols = {k: np.asarray(v) for k, v in ins[0].columns.items()}
    outc = {k: np.asarray(v) for k, v in exps[0].columns.items()}

    # 子片参数（任取该子片的一条输入）
    info = {}
    for s in np.unique(cols["sub"]).tolist():
        m = cols["sub"] == s
        info[int(s)] = {name: int(cols[name][m][0])
                        for name in ("ku", "kv", "su", "sv", "iu", "iv")}

    # (sub, jv, ju) -> 输入记录下标
    vidx = {(int(a), int(b), int(c)): i for i, (a, b, c) in
            enumerate(zip(cols["sub"], cols["jv"], cols["ju"]))}
    assert len(vidx) == cols["sub"].size, "同一子片内 (j, i) 不应重复"

    lo20, hi20 = -(1 << 19), (1 << 19) - 1
    for q in range(outc["sub"].size):
        s = int(outc["sub"][q])
        local = int(outc["local"][q])
        p = info[s]
        nu, nv = 1 << p["ku"], 1 << p["kv"]
        j, i = divmod(local, nu)
        assert 0 <= j < nv and 0 <= i < nu, f"第 {q} 条的 local 越界"
        corners = ((j, i), (j, i + 1), (j + 1, i + 1), (j + 1, i))
        rows = [vidx[(s, jj, ii)] for jj, ii in corners]

        keep = all(int(cols["dvalid"][r]) == 1 for r in rows)
        assert int(outc["keep"][q]) == int(keep), f"第 {q} 条的 keep 不符"
        if not keep:
            for name in [f"x{k}" for k in range(4)] + [f"y{k}" for k in range(4)] \
                    + [f"d{k}" for k in range(4)] + [f"u{k}" for k in range(4)] \
                    + [f"v{k}" for k in range(4)]:
                assert int(outc[name][q]) == 0, f"第 {q} 条 keep=0 但 {name} 非 0"
            continue

        for k, (jj, ii) in enumerate(corners):
            r = rows[k]
            x = int(cols["px_sub"][r])
            y = int(cols["py_sub"][r])
            assert lo20 <= x <= hi20 and lo20 <= y <= hi20
            assert int(outc[f"x{k}"][q]) == x, f"第 {q} 条角点 {k} 的 x 不符"
            assert int(outc[f"y{k}"][q]) == y, f"第 {q} 条角点 {k} 的 y 不符"
            d = int(cols["d_q"][r])
            assert _wrap32(d) == d
            assert int(outc[f"d{k}"][q]) == d, f"第 {q} 条角点 {k} 的 d 不符"
            uu = _u_q16_shift(p["iu"], ii, p["su"], p["ku"])
            vv = _u_q16_shift(p["iv"], jj, p["sv"], p["kv"])
            assert int(outc[f"u{k}"][q]) == uu, f"第 {q} 条角点 {k} 的 u 不符"
            assert int(outc[f"v{k}"][q]) == vv, f"第 {q} 条角点 {k} 的 v 不符"


# --------------------------------------------------------------------------- 需要 Questa

@pytest.fixture(scope="module")
def quad_assemble_run(rtl_sim_level):
    if rtl_sim_level != "all":
        pytest.skip("仿真只在 SRU_RTL_SIM=all 时跑")
    if QUESTA is None:
        pytest.skip("没有 Questa")
    try:
        with Q.questa_session(wait_s=0):
            pass
    except Q.QuestaBusy:
        pytest.skip("Questa 正忙")
    return rtl_sim.run_case(CASE, n=40, seed=1, bp=50, wait_s=0)


def test_quad_assemble_sim(quad_assemble_run):
    assert quad_assemble_run == 0
