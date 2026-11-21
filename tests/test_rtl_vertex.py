"""采样点截短单元（`sru_vertex_q16`）对金模型的对拍测试。

三部分：

1. 纯 Python：照 RTL 的「不用除法器」做法重算一遍（64 位有符号 h 取绝对值做长除法、
   4 位一步、半到偶舍入），与 `fill._round_div_half_even` 逐位比较——两万组随机
   `(n, ku, kv, sc)` 加全部舍入边界。
2. 纯 Python：茶壶用例第 1 部分（真实采样点）的期望 `d_q` 按 `prep.subs[k]["vbase"]`
   与 `fill.prepare` 的 `prep.vd` 逐位比较，确认导出的就是 `prepare` 里那个量。
3. 需要 Questa：`vertex_q16_teapot` 跑一次仿真（没有仿真器或正忙就跳过）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sru.core import fill, patch, quantize
from sru.scene.raster import Camera, look_at
from sru.scene.scenes import teapot
from tools import rtl_sim
from tools.rtl import questa as Q
from tools.rtl.cases import CASES
from tools.rtl.cases_vertex import G_Q4, _rounding_records

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()

M64 = (1 << 64) - 1
RANDOM_CASES = 20000


# --------------------------------------------------------------------------- 纯 Python：算法

def _wrap64(x: int) -> int:
    """按 2^64 回绕成有符号 64 位（与金模型的 int64 相同）。"""
    x &= M64
    return x - (1 << 64) if x >> 63 else x


def _div4(rem: int, nib: int, m: int) -> tuple[int, int]:
    """4 位一步：rem*16 + nib 除以常数 m，返回 (4 位商, 新余数)。rem < m <= 81。"""
    q = 0
    for b in range(3, -1, -1):
        t = (rem << 1) | ((nib >> b) & 1)
        if t >= m:
            t -= m
            q |= 1 << b
        rem = t
    return q, rem


def _div_m(mag: int, m: int) -> tuple[int, int]:
    """64 位无符号 mag 除以常数 m：从高位到低位，4 位一步共 16 步。"""
    rem = 0
    q = 0
    for k in range(15, -1, -1):
        q4, rem = _div4(rem, (mag >> (4 * k)) & 0xF, m)
        q = ((q << 4) | q4) & M64
    return q, rem


def _rdiv_he(n: int, ku: int, kv: int, sc: int) -> int:
    """照 RTL 的算法算 rdiv_he(n, fs_q)，返回有符号 64 位。

    fs_q = m * 2^E（sc = 1 时 m = 9、E = e；sc = 36 时 m = 81、E = e + 2，e = 3*(ku+kv)-2）。
    h = n >>> E，l = n 的低 E 位；|h| 做长除法得到 qabs、rabs；h < 0 时
    floor 的商是 -(qabs + (rabs != 0))、余数是 m - rabs；最后按半到偶加一。
    """
    n = _wrap64(n)
    e = 3 * (ku + kv) - 2
    m, shift = (81, e + 2) if sc == 36 else (9, e)
    h = n >> shift                              # Python 的 >> 是算术右移（向下取整）
    neg = 1 if h < 0 else 0
    mag = (-h) & M64 if neg else h
    qabs, rabs = _div_m(mag, m)
    if neg:
        q = (-(qabs + (1 if rabs else 0))) & M64
        rh = 0 if rabs == 0 else m - rabs
    else:
        q = qabs
        rh = rabs
    half_m = (m - 1) // 2
    bit_half = (n >> (shift - 1)) & 1            # l 的第 E-1 位
    low_nz = (n & ((1 << (shift - 1)) - 1)) != 0   # l 的低 E-1 位有非零
    inc = rh > half_m or (rh == half_m and bit_half and (low_nz or (q & 1)))
    q = (q + (1 if inc else 0)) & M64
    return q - (1 << 64) if q >> 63 else q


def _cases() -> tuple[list, int]:
    """随机 (n, ku, kv, sc) 加舍入边界；返回 (用例列表, 边界条数)。"""
    rng = np.random.default_rng(1)
    cases: list = []

    u = rng.integers(0, 1 << 63, RANDOM_CASES, dtype=np.int64)
    v = rng.integers(0, 1 << 63, RANDOM_CASES, dtype=np.int64)
    n_rand = np.where(rng.integers(0, 2, RANDOM_CASES, dtype=np.int64) == 1,
                      -u - 1, v).astype(np.int64)       # 一半负数（含 int64 min 附近）
    ku = rng.integers(1, 5, RANDOM_CASES, dtype=np.int64)
    kv = rng.integers(1, 5, RANDOM_CASES, dtype=np.int64)
    sc = np.where(rng.integers(0, 2, RANDOM_CASES, dtype=np.int64) == 1, 36, 1)
    # 极值也各来一条
    edge = (0, 1, -1, (1 << 63) - 1, -(1 << 63), 1 << 62, -(1 << 62))
    for i, val in enumerate(edge):
        n_rand[i] = val
    for i in range(RANDOM_CASES):
        cases.append((int(n_rand[i]), int(ku[i]), int(kv[i]), int(sc[i])))

    # 舍入边界：与用例共用 _rounding_records（raw = q*D + r，origin = 0 → n = raw），
    # 再补上两种 sc 下 e 的最小 / 最大值（ku+kv = 2 与 8）。
    b_ku, b_kv, _, b_pos = _rounding_records()
    n_before = len(cases)
    for k in range(len(b_ku)):
        # pos = (raw, -raw, raw)，取 x 分量；y 分量的 -raw 也一并覆盖
        for val in (int(b_pos[k, 0]), int(b_pos[k, 1])):
            cases.append((_wrap64(val), int(b_ku[k]), int(b_kv[k]), 36))
    return cases, len(cases) - n_before


def test_algorithm_matches_golden():
    """RTL 的算法（含负数处理与 4 位一步长除法）与 `_round_div_half_even` 逐位相同。"""
    cases, n_boundary = _cases()
    assert len(cases) >= RANDOM_CASES
    assert n_boundary > 0

    got = np.array([_rdiv_he(n, ku, kv, sc) for n, ku, kv, sc in cases], dtype=np.int64)
    got = got.reshape(-1)

    ku_a = np.array([c[1] for c in cases], dtype=np.int64)
    kv_a = np.array([c[2] for c in cases], dtype=np.int64)
    sc_a = np.array([c[3] for c in cases], dtype=np.int64)
    n_a = np.array([c[0] for c in cases], dtype=object)

    checked = 0
    for ku in range(1, 5):
        for kv in range(1, 5):
            for sc in (1, 36):
                sel = np.flatnonzero((ku_a == ku) & (kv_a == kv) & (sc_a == sc))
                if sel.size == 0:
                    continue
                fs_q = (patch.fd_scale(ku, kv) >> 4) * sc
                nums = np.array([_wrap64(int(n_a[i])) for i in sel], dtype=np.int64)
                want = np.asarray(fill._round_div_half_even(nums, fs_q), dtype=np.int64)
                bad = np.flatnonzero(want != got[sel])
                assert bad.size == 0, (
                    f"ku={ku} kv={kv} sc={sc}：{bad.size} 条不一致，"
                    f"第一处 n={int(nums[bad[0]])} 期望 {int(want[bad[0]])} "
                    f"实际 {int(got[sel][bad[0]])}")
                checked += int(sel.size)
    assert checked == len(cases)


def test_algorithm_covers_rounding_and_extremes():
    """舍入边界与极值都真的出现了：半到偶的两个方向、D/2±1、负数、两种 sc 的 e 两端。"""
    cases, _ = _cases()
    half_up = half_down = 0
    for n, ku, kv, sc in cases:
        fs_q = (patch.fd_scale(ku, kv) >> 4) * sc
        q = n // fs_q
        r = n - q * fs_q
        if 2 * r == fs_q:
            if q & 1:
                half_up += 1
            else:
                half_down += 1
    assert half_up > 0 and half_down > 0
    used = {(c[1] + c[2], c[3]) for c in cases}
    assert (2, 1) in used and (8, 1) in used
    assert (2, 36) in used and (8, 36) in used


# --------------------------------------------------------------------------- 用例登记与导出

def test_vertex_case_registration():
    for name, bspline in (("vertex_q16_torus", 1), ("vertex_q16_teapot", 0)):
        assert name in CASES
        case = CASES[name]
        assert case.top == "tb_vertex_q16"
        assert case.default_n == 20000
        for src in case.sources:
            assert (REPO / src).is_file(), f"缺少源文件 {src}"
        assert (REPO / "rtl/src/dice/sru_vertex_q16.sv").is_file()
        assert (REPO / "rtl/tb/dice/tb_vertex_q16.sv").is_file()

        ins, exps = case.export({"n": 50, "seed": 1})
        assert [s.arg for s in ins] == ["cfg", "in"]
        assert [s.arg for s in exps] == ["out"]
        cfg, stream_in = ins
        stream_out = exps[0]
        assert [f.name for f in cfg.fields] == ["bspline"]
        assert int(cfg.columns["bspline"][0]) == bspline
        assert [f.name for f in stream_in.fields] == [
            "tag", "ku", "kv", "ox", "oy", "oz", "px", "py", "pz"]
        assert [f.name for f in stream_out.fields] == ["tag", "x_q", "y_q", "d_q"]
        assert stream_out.mode == "ordered"
        assert stream_out.source == "sru.core.fill.prepare（x_q / y_q / d_q）"
        n = len(stream_in.columns["tag"])
        assert n == len(stream_out.columns["tag"])
        assert n > 50                       # 真实采样点总在前面
        assert np.array_equal(np.asarray(stream_in.columns["tag"]), np.arange(n))
        assert np.array_equal(np.asarray(stream_out.columns["tag"]), np.arange(n))
        ku = np.asarray(stream_in.columns["ku"])
        kv = np.asarray(stream_in.columns["kv"])
        assert ku.min() >= 1 and ku.max() <= 4
        assert kv.min() >= 1 and kv.max() <= 4


@pytest.fixture(scope="module")
def teapot_prep():
    """茶壶的全量 `fill.prepare` 结果（与用例导出用的参数相同）。"""
    cam = Camera(width=800, height=600, view=look_at((0.0, 2.2, 4.0), (0, 0, 0)))
    ctrl_q, index, basis = quantize.quantize_scene(teapot())
    assert basis == "bezier"
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    prep = fill.prepare(ctrl_q, index, basis, cam_q, fill.density_from_g(G_Q4))
    return prep


def test_teapot_real_samples_match_prepare_vd(teapot_prep):
    """茶壶用例第 1 部分的 d_q 按 `vbase` 与 `prep.vd` 逐位相同。"""
    prep = teapot_prep
    ins, exps = CASES["vertex_q16_teapot"].export({"n": 0, "seed": 1})
    assert len(exps) == 1
    dq = np.asarray(exps[0].columns["d_q"], dtype=np.int64)

    n_real = int(sum(((1 << int(s["kv"])) + 1) * ((1 << int(s["ku"])) + 1)
                     for s in prep.subs))
    assert n_real == int(prep.vd.size)
    assert dq.size > n_real, "n = 0 时还应包含舍入边界的记录"
    dq_real = dq[:n_real]

    # prep.vd 是按 (ku, kv) 分组拼起来的，每个子片在里面的位置是 `sub["vbase"]`；
    # 导出的是严格按子片顺序（`prep.subs`），所以两边各用自己的偏移量。
    vd = np.asarray(prep.vd, dtype=np.int64)
    off = 0
    for k, sub in enumerate(prep.subs):
        base = int(sub["vbase"])
        spp = ((1 << int(sub["kv"])) + 1) * ((1 << int(sub["ku"])) + 1)
        assert np.array_equal(dq_real[off:off + spp], vd[base:base + spp]), \
            f"子片 {k} 的 d_q 与 prep.vd 不同"
        off += spp
    assert off == n_real


# --------------------------------------------------------------------------- 需要 Questa

@pytest.fixture(scope="module")
def vertex_q16_run(rtl_sim_level):
    if rtl_sim_level != "all":
        pytest.skip("RTL 全量仿真：设置 SRU_RTL_SIM=all")
    if QUESTA is None:
        pytest.skip("没有 Questa")
    try:
        with Q.questa_session(wait_s=0):
            pass
    except Q.QuestaBusy:
        pytest.skip("Questa 正忙")
    rc = rtl_sim.run_case("vertex_q16_teapot", n=2000, seed=1, bp=50, wait_s=0)
    assert rc == 0
    return rc


def test_vertex_q16_sim(vertex_q16_run):
    assert vertex_q16_run == 0
