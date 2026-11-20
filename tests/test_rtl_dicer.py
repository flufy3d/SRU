"""双层前向差分切分器：金模型 `fd_init_state` 与 RTL `sru_fd_dicer` 的测试。

纯 Python 部分始终跑；需要 Questa 的部分在没有仿真器或仿真器正忙时跳过，
整个文件只在 module 级夹具里启动一次仿真（前 24 片，覆盖 16 种 (ku,kv) 组合的前 8 个）。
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
from tools.rtl.cases import CASES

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


def test_fd_dicer_case_sources():
    case = CASES["fd_dicer"]
    assert case.top == "tb_fd_dicer"
    assert case.default_n == 0
    assert case.sources[0] == "rtl/src/sru_pkg.sv"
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


# --------------------------------------------------------------------------- 需要 Questa

@pytest.fixture(scope="module")
def fd_dicer_run():
    if QUESTA is None:
        pytest.skip("没有 Questa")
    try:
        with Q.questa_session(wait_s=0):
            pass
    except Q.QuestaBusy:
        pytest.skip("Questa 正忙")
    rc = rtl_sim.run_case("fd_dicer", n=24, seed=1, bp=50, wait_s=0)
    assert rc == 0
    return rc


def test_fd_dicer_sim(fd_dicer_run):
    assert fd_dicer_run == 0
