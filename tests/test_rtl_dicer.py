"""面片设置与双层前向差分切分器：金模型与 RTL（`sru_patch_setup`、`sru_fd_dicer`）的测试。

纯 Python 部分始终跑；需要 Questa 的部分在没有仿真器或仿真器正忙时跳过，
整个文件只在 module 级夹具里启动一次仿真（串联用例 `dicer_chain` 的前 24 片）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sru.core import golden, patch, quantize
from sru.scene.raster import Camera, look_at
from sru.scene.scenes import teapot
from tools import rtl_sim
from tools.rtl import questa as Q
from tools.rtl.cases import CASES, _fd_dicer_pieces

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()

FD_DICER_CAM = Camera(width=800, height=600, view=look_at((0.0, 2.2, 4.0), (0, 0, 0)))


# --------------------------------------------------------------------------- 纯 Python

def _teapot_bezier(n: int) -> np.ndarray:
    """茶壶前 n 片的整数 Bézier 控制点（视图变换后），与面片设置里的取法一致。"""
    ctrl_q, index, basis = quantize.quantize_scene(teapot())
    cam_q = quantize.quantize_camera(FD_DICER_CAM, rate=1.0)
    ctrl_view = golden.view_transform(ctrl_q, np.asarray(cam_q.view))
    if basis == "bspline":
        pc = patch.bspline_to_bezier_int(ctrl_view[index] * golden.BSPLINE_SCALE)
    else:
        pc = np.ascontiguousarray(ctrl_view[index], dtype=np.int64)
    return pc[:n]


def _t1(p: np.ndarray, k: int) -> np.ndarray:
    """一维变换 T_k：沿最后一轴把 p0..p3 变成 (f, d1, d2, d3)，只用移位和加减。"""
    p0, p1, p2, p3 = p[..., 0], p[..., 1], p[..., 2], p[..., 3]
    a0 = 6 * p0
    a1 = 18 * (p1 - p0)
    a2 = 18 * (p0 - 2 * p1 + p2)
    a3 = 6 * (p3 - 3 * p2 + 3 * p1 - p0)
    return np.stack([a0 << (3 * k),
                     (a1 << (2 * k)) + (a2 << k) + a3,
                     (a2 << (k + 1)) + 6 * a3,
                     6 * a3], axis=-1)


def _t2(ctrl: np.ndarray, ku: int, kv: int) -> np.ndarray:
    """二维组合：先沿 a（轴 1）做 T_ku，再沿 b（轴 2）做 T_kv，即 RTL 的四级流水线。"""
    e = np.moveaxis(_t1(np.moveaxis(ctrl, 1, -1), ku), -1, 1)   # E[i][b][c]
    return np.moveaxis(_t1(np.moveaxis(e, 2, -1), kv), -1, 2)   # d[i][j][c]


def test_fd_init_state_matches_definition():
    """fd_init_state 与定义式 einsum 的 object 结果逐位相同（茶壶前 4 片，(2,3)）。"""
    ctrl = _teapot_bezier(4)
    ku, kv = 2, 3
    m = patch._basis_matrix("bezier").astype(object)
    want = np.einsum("ia,nabc,jb->nijc",
                     patch.fd_init_matrix(ku) @ m, ctrl.astype(object),
                     patch.fd_init_matrix(kv) @ m)
    got = patch.fd_init_state(ctrl, ku, kv, basis="bezier")
    assert got.shape == (4, 4, 4, 3)
    assert np.array_equal(np.asarray(got, dtype=object), np.asarray(want, dtype=object))
    # 每片的 d[0][0] 就是该片在 t=0 处的函数值（Bézier 的 P00），放大 fd_scale 倍
    assert np.array_equal(got[:, 0, 0, :],
                          ctrl[:, 0, 0, :] * patch.fd_scale(ku, kv))


def test_fd_init_state_matches_tk():
    """一维变换 T_k 的二维组合与 fd_init_state 逐位相同。

    茶壶全部 32 片、圆环前 64 片（`_fd_dicer_pieces` 的前 32 / 后 64 片），各 16 种 (ku, kv)。
    """
    rel, _ = _fd_dicer_pieces()
    for ctrl, label in ((np.asarray(rel[:32], dtype=object), "茶壶"),
                        (np.asarray(rel[32:32 + 64], dtype=object), "圆环")):
        for ku in range(1, 5):
            for kv in range(1, 5):
                want = np.asarray(patch.fd_init_state(ctrl, ku, kv, basis="bezier"),
                                  dtype=object)
                got = np.asarray(_t2(ctrl, ku, kv), dtype=object)
                assert got.shape == want.shape == (ctrl.shape[0], 4, 4, 3)
                assert np.array_equal(got, want), f"{label} (ku, kv) = ({ku}, {kv})"


def test_fd_dicer_case_sources():
    case = CASES["fd_dicer"]
    assert case.top == "tb_fd_dicer"
    assert case.default_n == 0
    assert case.sources[0] == "rtl/src/common/sru_pkg.sv"
    for src in case.sources:
        assert (REPO / src).is_file(), f"缺少源文件 {src}"


@pytest.mark.parametrize("name, top", [
    ("patch_setup", "tb_patch_setup"),
    ("dicer_chain", "tb_dicer_chain"),
])
def test_patch_setup_case_sources(name, top):
    case = CASES[name]
    assert case.name == name
    assert case.top == top
    assert case.default_n == 0
    assert case.sources[0] == "rtl/src/common/sru_pkg.sv"
    for src in case.sources:
        assert (REPO / src).is_file(), f"缺少源文件 {src}"


def test_fd_dicer_export():
    """n = 8：输入 8 条，期望条数 = Σ (2^ku+1)(2^kv+1)，每片最后一条 last = 1。"""
    ins, exps = CASES["fd_dicer"].export({"n": 8, "seed": 1})
    assert len(ins) == 1 and len(exps) == 1
    stream_in, stream_out = ins[0], exps[0]
    assert stream_in.arg == "in" and stream_out.arg == "out"

    tags = stream_in.columns["tag"]
    ku = stream_in.columns["ku"]
    kv = stream_in.columns["kv"]
    assert len(tags) == 8
    assert np.array_equal(tags, np.arange(8))
    assert ku.min() >= 1 and ku.max() <= 4 and kv.min() >= 1 and kv.max() <= 4

    spp = (1 << ku) + 1
    spp = spp * ((1 << kv) + 1)
    n_out = len(stream_out.columns["iu"])
    assert n_out == int(spp.sum())

    # 每个采样点的 iu 在行内递增、iv 行号在外层
    out_tag = stream_out.columns["tag"]
    iu = stream_out.columns["iu"]
    iv = stream_out.columns["iv"]
    last = stream_out.columns["last"]
    starts = np.concatenate(([0], np.cumsum(spp)[:-1]))
    for pos, ku_n, kv_n in zip(starts, ku, kv):
        nu, nv = 1 << int(ku_n), 1 << int(kv_n)
        assert np.array_equal(iu[pos:pos + (nu + 1) * (nv + 1)],
                              np.tile(np.arange(nu + 1), nv + 1))
        assert np.array_equal(iv[pos:pos + (nu + 1) * (nv + 1)],
                              np.repeat(np.arange(nv + 1), nu + 1))
    assert np.array_equal(out_tag, np.repeat(tags, spp))
    ends = np.cumsum(spp) - 1
    assert bool(last[ends].all())
    assert int(np.asarray(last).sum()) == 8


def test_patch_setup_export_matches_fd_dicer_input():
    """patch_setup 的期望输出流与 fd_dicer 的输入流字段、内容完全相同（n = 8）。"""
    ins_p, exps_p = CASES["patch_setup"].export({"n": 8, "seed": 1})
    ins_d, _ = CASES["fd_dicer"].export({"n": 8, "seed": 1})
    assert len(ins_p) == 1 and len(exps_p) == 1
    stream_in, stream_out = ins_p[0], exps_p[0]
    stream_d = ins_d[0]

    # 输入：tag/ku/kv + 48 个控制点（a 外层、b 中层、c 内层）
    names_in = [f.name for f in stream_in.fields]
    assert names_in[:3] == ["tag", "ku", "kv"]
    assert names_in[3:] == [f"p_{a}_{b}_{c}"
                            for a in range(4) for b in range(4) for c in range(3)]
    assert len(stream_in.columns["tag"]) == 8

    # 期望输出 = fd_dicer 的输入流
    assert [f.name for f in stream_out.fields] == [f.name for f in stream_d.fields]
    for name in stream_d.columns:
        assert np.array_equal(np.asarray(stream_out.columns[name]),
                              np.asarray(stream_d.columns[name])), name
    assert stream_out.mode == "ordered"
    assert stream_out.source == stream_d.source


# --------------------------------------------------------------------------- 需要 Questa

@pytest.fixture(scope="module")
def dicer_chain_run(rtl_sim_level):
    if rtl_sim_level != "all":
        pytest.skip("RTL 全量仿真：设置 SRU_RTL_SIM=all")
    if QUESTA is None:
        pytest.skip("没有 Questa")
    try:
        with Q.questa_session(wait_s=0):
            pass
    except Q.QuestaBusy:
        pytest.skip("Questa 正忙")
    rc = rtl_sim.run_case("dicer_chain", n=24, seed=1, bp=50, wait_s=0)
    assert rc == 0
    return rc


def test_dicer_chain_sim(dicer_chain_run):
    assert dicer_chain_run == 0
