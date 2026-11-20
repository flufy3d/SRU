"""微四边形覆盖单元（`sru_quad_raster`）与属性插值单元（`sru_quad_interp`）的对拍测试。

纯 Python 部分用 Python 整数按金模型的算法逐四边形、逐像素重算覆盖结果与深度 / u / v
插值，与用例的期望流逐条比较（茶壶前 300 个四边形 + 全部缝合扇形里的前 100 个）；它确认
算法描述（尤其 `inside` 的边界规则、`pad` 外扩和重心权重的 64 位回绕）抄对了。需要 Questa
的部分只在 `SRU_RTL_SIM=all` 时跑：覆盖单元茶壶前 1500 个四边形、填充单元茶壶前 1500 个
四边形，各自随机反压 50%。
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

CASE = "quad_raster_teapot"
CASE_NAMES = ("quad_raster_teapot", "quad_raster_torus", "quad_raster_teapot_close")
FILL_CASE = "quad_fill_teapot"
FILL_CASE_NAMES = ("quad_fill_teapot", "quad_fill_torus", "quad_fill_teapot_close")


# --------------------------------------------------------------------------- 参考实现

_MASK64 = (1 << 64) - 1
_MASK32 = (1 << 32) - 1


def _wrap64(v: int) -> int:
    """按 2^64 回绕成有符号整数（硬件的乘积与和只保留低 64 位）。"""
    v &= _MASK64
    return v - (1 << 64) if v >= (1 << 63) else v


def _wrap32(v: int) -> int:
    """取低 32 位并按有符号解释（硬件结果取商的低 32 位）。"""
    v &= _MASK32
    return v - (1 << 32) if v >= (1 << 31) else v


def _sign(v: int) -> int:
    return 1 if v > 0 else (-1 if v < 0 else 0)


def _edge(ax, ay, bx, by, xc, yc) -> int:
    return (bx - ax) * (yc - ay) - (by - ay) * (xc - ax)


def _inside(e, s, ax, ay, bx, by, pad: int) -> bool:
    v = s * e
    dx = bx - ax
    dy = by - ay
    inc = (dy > 0) or (dy == 0 and dx < 0)
    r = (v > 0) or (v == 0 and inc)
    if pad > 0:
        r = r or (v >= -pad * (abs(dx) + abs(dy)))
    return r


def _interp_channel(attr, t1: bool, s1: int, s2: int, e01: int, e12: int,
                    e23: int, e30: int, ed: int) -> int:
    """一个通道的插值（`_fill_quads` 的 exact_interp 属性段，逐位对齐硬件）。

    attr 是四个角点的属性；每一步按 2^64 回绕，结果取低 32 位。
    """
    w01 = max(s1 * e12, 0)
    w11 = max(s1 * -ed, 0)
    w21 = max(s1 * e01, 0)
    w02 = max(s2 * e23, 0)
    w22 = max(s2 * e30, 0)
    w32 = max(s2 * ed, 0)
    if t1:
        ws = (w01, w11, w21)
        aa = (attr[0], attr[1], attr[2])
    else:
        ws = (w02, w22, w32)
        aa = (attr[0], attr[2], attr[3])
    den = max(ws[0] + ws[1] + ws[2], 1)
    num = _wrap64(_wrap64(_wrap64(ws[0] * aa[0]) + _wrap64(ws[1] * aa[1]))
                  + _wrap64(ws[2] * aa[2]))
    num = _wrap64(num + den // 2)
    return _wrap32(num // den)


def _reference_pixels(x, y, pad: int, keep: bool, width: int, height: int,
                      attr=None):
    """一个四边形覆盖的像素，顺序与金模型相同（先 py 后 px）。

    attr 为 None 时返回 [(py, px)]；给了四个角点的属性（d0..d3、u0..u3、v0..v3，共 12 个
    整数）时返回 [(py, px, depth, u, v)]。
    """
    if not keep:
        return []
    x0, x1, x2, x3 = x
    y0, y1, y2, y3 = y
    s1 = _sign((x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0))
    s2 = _sign((x2 - x0) * (y3 - y0) - (y2 - y0) * (x3 - x0))
    if s1 == 0 and s2 == 0:
        return []

    padpx = (pad + 8) // 16 + 1 if pad > 0 else 0
    minx = min(x0, x1, x2, x3)
    maxx = max(x0, x1, x2, x3)
    miny = min(y0, y1, y2, y3)
    maxy = max(y0, y1, y2, y3)

    def ceil16(a: int) -> int:
        return -((-a) // 16)

    pxlo = max(ceil16(minx - 8) - padpx, 0)
    pxhi = min((maxx - 8) // 16 + padpx, width - 1)
    pylo = max(ceil16(miny - 8) - padpx, 0)
    pyhi = min((maxy - 8) // 16 + padpx, height - 1)
    if pxlo > pxhi or pylo > pyhi:
        return []

    out = []
    for py in range(pylo, pyhi + 1):
        yc = py * 16 + 8
        for px in range(pxlo, pxhi + 1):
            xc = px * 16 + 8
            e01 = _edge(x0, y0, x1, y1, xc, yc)
            e12 = _edge(x1, y1, x2, y2, xc, yc)
            e23 = _edge(x2, y2, x3, y3, xc, yc)
            e30 = _edge(x3, y3, x0, y0, xc, yc)
            ed = _edge(x0, y0, x2, y2, xc, yc)
            t1 = (_inside(e01, s1, x0, y0, x1, y1, pad)
                  and _inside(e12, s1, x1, y1, x2, y2, pad)
                  and _inside(-ed, s1, x2, y2, x0, y0, pad)
                  and s1 != 0)
            t2 = (_inside(ed, s2, x0, y0, x2, y2, pad)
                  and _inside(e23, s2, x2, y2, x3, y3, pad)
                  and _inside(e30, s2, x3, y3, x0, y0, pad)
                  and s2 != 0)
            if t1 or t2:
                if attr is None:
                    out.append((py, px))
                else:
                    vals = tuple(
                        _interp_channel(attr[c * 4:(c + 1) * 4], t1, s1, s2,
                                        e01, e12, e23, e30, ed)
                        for c in range(3))
                    out.append((py, px) + vals)
    return out


@pytest.fixture(scope="module")
def teapot_quads():
    """整帧茶壶的输入 / 期望流（导出一次，参考实现与用例检查共用）。"""
    return CASES[CASE].export({"n": 0, "seed": 1})


# --------------------------------------------------------------------------- 纯 Python

def test_quad_raster_cases_declared():
    for name in CASE_NAMES:
        case = CASES[name]
        assert case.top == "tb_quad_raster"
        assert case.default_n == 0
        assert case.export is not None
        for src in case.sources:
            assert (REPO / src).is_file(), f"{name} 缺少源文件 {src}"

    ins, exps = CASES[CASE].export({"n": 200, "seed": 1})
    assert [s.arg for s in ins] == ["cam", "in"]
    assert [s.arg for s in exps] == ["out"]

    cam_fields = [(f.name, f.bits, f.signed) for f in ins[0].fields]
    assert cam_fields == [("width", 12, False), ("height", 12, False)]
    in_fields = [(f.name, f.bits, f.signed) for f in ins[1].fields]
    assert in_fields == [
        ("seam", 1, False), ("sub", 20, False), ("local", 12, False),
        ("keep", 1, False), ("pad", 4, False),
    ] + [(f"x{i}", 20, True) for i in range(4)] + \
        [(f"y{i}", 20, True) for i in range(4)]
    out_fields = [(f.name, f.bits, f.signed) for f in exps[0].fields]
    assert out_fields == [
        ("seam", 1, False), ("sub", 20, False), ("local", 12, False),
        ("py", 12, False), ("px", 12, False),
    ]
    assert exps[0].mode == "ordered"
    assert exps[0].source == "sru.core.fill._fill_quads（覆盖）"

    # n 是四边形条数上限：前 200 个四边形
    assert len(ins[1].columns["x0"]) == 200
    assert len(exps[0].columns["px"]) > 0


def test_reference_matches_expected(teapot_quads):
    ins, exps = teapot_quads
    cam = {k: np.asarray(v) for k, v in ins[0].columns.items()}
    cols = {k: np.asarray(v) for k, v in ins[1].columns.items()}
    out = {k: np.asarray(v) for k, v in exps[0].columns.items()}
    width = int(cam["width"][0])
    height = int(cam["height"][0])
    n = len(cols["x0"])
    seam = cols["seam"].astype(bool)
    out_seam = out["seam"].astype(bool)
    assert len(out["px"]) == len(out_seam)

    def ref_quad(qi: int):
        return _reference_pixels(
            [int(cols[f"x{i}"][qi]) for i in range(4)],
            [int(cols[f"y{i}"][qi]) for i in range(4)],
            int(cols["pad"][qi]), bool(cols["keep"][qi]), width, height)

    # 1) 前 300 个四边形：它们排在整个发射流的最前面
    head = min(300, n)
    ref = []
    for qi in range(head):
        for py, px in ref_quad(qi):
            ref.append((int(cols["sub"][qi]), int(cols["local"][qi]), py, px))
    assert len(ref) > 0
    assert not out_seam[:len(ref)].any(), "前 300 个四边形里不应有缝合扇形"
    got = list(zip(out["sub"][:len(ref)].tolist(),
                   out["local"][:len(ref)].tolist(),
                   out["py"][:len(ref)].tolist(),
                   out["px"][:len(ref)].tolist()))
    for i, (e, a) in enumerate(zip(ref, got)):
        assert e == a, f"四边形前缀第 {i} 条不一致：参考 {e}，期望流 {a}"
    assert len(got) == len(ref)

    # 2) 缝合扇形：它们全部排在普通四边形之后，从第一条 seam=1 的写入开始
    sidx = np.flatnonzero(seam)[:100]
    if sidx.size:
        assert out_seam.any(), "期望流里没有缝合写入"
        off = int(np.argmax(out_seam))
        ref = []
        for qi in sidx:
            for py, px in ref_quad(qi):
                ref.append((1, int(cols["sub"][qi]), int(cols["local"][qi]), py, px))
        assert len(ref) > 0
        got = list(zip(out_seam[off:off + len(ref)].astype(np.int64).tolist(),
                       out["sub"][off:off + len(ref)].tolist(),
                       out["local"][off:off + len(ref)].tolist(),
                       out["py"][off:off + len(ref)].tolist(),
                       out["px"][off:off + len(ref)].tolist()))
        for i, (e, a) in enumerate(zip(ref, got)):
            assert e == a, f"缝合段第 {i} 条不一致：参考 {e}，期望流 {a}"
        assert len(got) == len(ref)


# --------------------------------------------------------------------------- 纯 Python：填充 + 插值

@pytest.fixture(scope="module")
def teapot_fill_quads():
    """整帧茶壶的输入 / 期望流（覆盖 + 深度 / u / v 插值，导出一次）。"""
    return CASES[FILL_CASE].export({"n": 0, "seed": 1})


def test_quad_fill_cases_declared():
    for name in FILL_CASE_NAMES:
        case = CASES[name]
        assert case.top == "tb_quad_fill"
        assert case.default_n == 0
        assert case.export is not None
        for src in case.sources:
            assert (REPO / src).is_file(), f"{name} 缺少源文件 {src}"

    ins, exps = CASES[FILL_CASE].export({"n": 200, "seed": 1})
    assert [s.arg for s in ins] == ["cam", "in"]
    assert [s.arg for s in exps] == ["out"]

    cam_fields = [(f.name, f.bits, f.signed) for f in ins[0].fields]
    assert cam_fields == [("width", 12, False), ("height", 12, False)]
    in_fields = [(f.name, f.bits, f.signed) for f in ins[1].fields]
    assert in_fields == [
        ("seam", 1, False), ("sub", 20, False), ("local", 12, False),
        ("keep", 1, False), ("pad", 4, False),
    ] + [(f"x{i}", 20, True) for i in range(4)] + \
        [(f"y{i}", 20, True) for i in range(4)] + \
        [(f"d{i}", 32, True) for i in range(4)] + \
        [(f"u{i}", 32, True) for i in range(4)] + \
        [(f"v{i}", 32, True) for i in range(4)]
    out_fields = [(f.name, f.bits, f.signed) for f in exps[0].fields]
    assert out_fields == [
        ("seam", 1, False), ("sub", 20, False), ("local", 12, False),
        ("py", 12, False), ("px", 12, False),
        ("depth", 32, True), ("u", 32, True), ("v", 32, True),
    ]
    assert exps[0].mode == "ordered"
    assert exps[0].source == "sru.core.fill._fill_quads（覆盖 + 深度 / u / v 插值）"

    # n 是四边形条数上限：前 200 个四边形
    assert len(ins[1].columns["x0"]) == 200
    assert len(exps[0].columns["px"]) > 0


def test_quad_fill_reference_matches_expected(teapot_fill_quads):
    ins, exps = teapot_fill_quads
    cam = {k: np.asarray(v) for k, v in ins[0].columns.items()}
    cols = {k: np.asarray(v) for k, v in ins[1].columns.items()}
    out = {k: np.asarray(v) for k, v in exps[0].columns.items()}
    width = int(cam["width"][0])
    height = int(cam["height"][0])
    n = len(cols["x0"])
    seam = cols["seam"].astype(bool)
    out_seam = out["seam"].astype(bool)
    assert len(out["px"]) == len(out_seam)

    def ref_quad(qi: int):
        attr = tuple(int(cols[f"{ch}{i}"][qi])
                     for ch in ("d", "u", "v") for i in range(4))
        return _reference_pixels(
            [int(cols[f"x{i}"][qi]) for i in range(4)],
            [int(cols[f"y{i}"][qi]) for i in range(4)],
            int(cols["pad"][qi]), bool(cols["keep"][qi]), width, height, attr)

    # 1) 前 300 个四边形：它们排在整个发射流的最前面
    head = min(300, n)
    ref = []
    for qi in range(head):
        for py, px, dep, uu, vv in ref_quad(qi):
            ref.append((int(cols["sub"][qi]), int(cols["local"][qi]), py, px,
                        dep, uu, vv))
    assert len(ref) > 0
    assert not out_seam[:len(ref)].any(), "前 300 个四边形里不应有缝合扇形"
    got = list(zip(out["sub"][:len(ref)].tolist(),
                   out["local"][:len(ref)].tolist(),
                   out["py"][:len(ref)].tolist(),
                   out["px"][:len(ref)].tolist(),
                   out["depth"][:len(ref)].tolist(),
                   out["u"][:len(ref)].tolist(),
                   out["v"][:len(ref)].tolist()))
    for i, (e, a) in enumerate(zip(ref, got)):
        assert e == a, f"四边形前缀第 {i} 条不一致：参考 {e}，期望流 {a}"
    assert len(got) == len(ref)

    # 2) 缝合扇形：它们全部排在普通四边形之后，从第一条 seam=1 的写入开始
    sidx = np.flatnonzero(seam)[:100]
    if sidx.size:
        assert out_seam.any(), "期望流里没有缝合写入"
        off = int(np.argmax(out_seam))
        ref = []
        for qi in sidx:
            for py, px, dep, uu, vv in ref_quad(qi):
                ref.append((1, int(cols["sub"][qi]), int(cols["local"][qi]),
                            py, px, dep, uu, vv))
        assert len(ref) > 0
        got = list(zip(out_seam[off:off + len(ref)].astype(np.int64).tolist(),
                       out["sub"][off:off + len(ref)].tolist(),
                       out["local"][off:off + len(ref)].tolist(),
                       out["py"][off:off + len(ref)].tolist(),
                       out["px"][off:off + len(ref)].tolist(),
                       out["depth"][off:off + len(ref)].tolist(),
                       out["u"][off:off + len(ref)].tolist(),
                       out["v"][off:off + len(ref)].tolist()))
        for i, (e, a) in enumerate(zip(ref, got)):
            assert e == a, f"缝合段第 {i} 条不一致：参考 {e}，期望流 {a}"
        assert len(got) == len(ref)


# --------------------------------------------------------------------------- 需要 Questa

@pytest.fixture(scope="module")
def quad_raster_run(rtl_sim_level):
    if rtl_sim_level != "all":
        pytest.skip("仿真只在 SRU_RTL_SIM=all 时跑")
    if QUESTA is None:
        pytest.skip("没有 Questa")
    try:
        with Q.questa_session(wait_s=0):
            pass
    except Q.QuestaBusy:
        pytest.skip("Questa 正忙")
    return rtl_sim.run_case(CASE, n=1500, seed=1, bp=50, wait_s=0)


def test_quad_raster_sim(quad_raster_run):
    assert quad_raster_run == 0


@pytest.fixture(scope="module")
def quad_fill_run(rtl_sim_level):
    if rtl_sim_level != "all":
        pytest.skip("仿真只在 SRU_RTL_SIM=all 时跑")
    if QUESTA is None:
        pytest.skip("没有 Questa")
    try:
        with Q.questa_session(wait_s=0):
            pass
    except Q.QuestaBusy:
        pytest.skip("Questa 正忙")
    return rtl_sim.run_case(FILL_CASE, n=1500, seed=1, bp=50, wait_s=0)


def test_quad_fill_sim(quad_fill_run):
    assert quad_fill_run == 0
