"""四边形级 Hi-Z 剔除单元（`sru_hiz`）的测试。

四部分：

1. 用例登记：三个用例的顶层、默认条数、源文件都在。
2. 判据与金模型相同：随机深度图（含空像素、写满与没写满的块）逐像素喂给
   `HizModel`（每像素一条 `first = 1` 的更新），此时 `mx` 就是真实最大值，
   用 `fill._block_max_depth(full_only=True)` 建表、`fill._quad_cull_mask` 判据，
   两者对同一批四边形（> 2000 个）逐个相同。
3. 保守性：随机的真实写入序列（像素会被更近的写入多次覆盖）下，`HizModel.query`
   为真的四边形，用当时真实深度图算的 `_quad_cull_mask` 也为真（模型剔的 ⊆ 金
   模型剔的），并报两者剔除数之比。
4. 小规模导出的记录数、字段范围（`hiz_edges`、`hiz_small`），以及需要 Questa
   的仿真（没有设置 `SRU_RTL_SIM=all`、没有仿真器或仿真器正忙就跳过）。
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tools import rtl_sim
from tools.rtl import questa as Q
from tools.rtl.cases import CASES
from tools.rtl.cases_hiz import (DEPTH_MAX, HIZ_OP_FIELDS, HizModel,
                                 KIND_CLR, KIND_QRY, KIND_UPD, _replay)

REPO = Path(__file__).resolve().parents[1]
QUESTA = Q.find_questa()
RTL_SIM_LEVEL = os.environ.get("SRU_RTL_SIM", "")

Q4 = 16
BLOCK = 8


def _export(name: str, n: int = 0, seed: int = 1):
    ins, exps = CASES[name].export({"n": n, "seed": seed})
    assert [s.arg for s in ins] == ["op"]
    assert [s.arg for s in exps] == ["out"]
    return ins[0], exps[0]


def _prep_from_quads(vx: np.ndarray, vy: np.ndarray, vd: np.ndarray):
    """最小的假 prep：`_quad_cull_mask` 只用得到 vx / vy / vd / q0..q3。"""
    nq = vx.shape[0]
    q0 = np.arange(nq, dtype=np.int64) * 4
    return SimpleNamespace(vx=vx.reshape(-1), vy=vy.reshape(-1), vd=vd.reshape(-1),
                           q0=q0, q1=q0 + 1, q2=q0 + 2, q3=q0 + 3)


# --------------------------------------------------------------------------- 用例与金模型

def test_hiz_case_registration():
    assert {"hiz_random", "hiz_edges", "hiz_small"} <= set(CASES)
    assert CASES["hiz_random"].top == "tb_hiz"
    assert CASES["hiz_random"].default_n == 20000
    assert CASES["hiz_edges"].top == "tb_hiz"
    assert CASES["hiz_edges"].default_n == 0
    assert CASES["hiz_small"].top == "tb_hiz_small"
    assert CASES["hiz_small"].default_n == 5000
    for name in ("hiz_random", "hiz_edges", "hiz_small"):
        for src in CASES[name].sources:
            assert (REPO / src).is_file(), f"{name} 缺少源文件 {src}"
    assert (REPO / "rtl/src/fill/sru_hiz.sv").is_file()
    assert (REPO / "rtl/tb/fill/tb_hiz.sv").is_file()


def _depth_maps(rng):
    """三张深度图（-1 = 空像素），块的覆盖情况各不相同。"""
    maps = []

    # A（96x96）：左上 64x80 的矩形里深度随机，其余空；块有写满的也有没写满的
    w = h = 96
    d = np.full((h, w), -1, dtype=np.int64)
    d[:80, :64] = rng.integers(1, 1 << 20, (80, 64), dtype=np.int64)
    maps.append(d)

    # B（128x80）：50% 随机覆盖，深度分三层（块里深度跨度大）
    w, h = 128, 80
    d = np.full((h, w), -1, dtype=np.int64)
    cover = rng.random((h, w)) < 0.5
    layer = rng.integers(0, 3, (h, w))
    d[cover] = (1 << (4 + 6 * layer))[cover] + rng.integers(0, 64, int(cover.sum()))
    maps.append(d)

    # C（80x64）：几乎整幅覆盖，但每个 8x8 块少一两个像素（块全部无效）
    w, h = 80, 64
    d = np.full((h, w), -1, dtype=np.int64)
    d[:] = rng.integers(1, 1 << 24, (h, w), dtype=np.int64)
    for by in range((h + 7) // 8):
        for bx in range((w + 7) // 8):
            d[by * 8 + 3, bx * 8 + 5] = -1
    maps.append(d)
    return maps


def dmax_here(depth: np.ndarray) -> int:
    """深度图里已覆盖像素的最大深度（没覆盖返回 1）。"""
    c = depth[depth != -1]
    return int(c.max()) if c.size else 1


def _quads(rng, mx, depth, nq: int):
    """nq 个四边形：角点像素坐标（Q4）+ 角点深度。dmin 大量落在块最大深度的
    相等 / 差 1 上。"""
    h, w = depth.shape
    dmax = dmax_here(depth)
    lo, hi = -40, max(w, h) + 40
    vx = np.empty((nq, 4), dtype=np.int64)
    vy = np.empty((nq, 4), dtype=np.int64)
    vd = np.empty((nq, 4), dtype=np.int64)
    covered = np.flatnonzero(depth.reshape(-1) != -1)
    for i in range(nq):
        # 角点像素坐标：一半挤在一小块（可能落在同一个块里、也可能跨块），
        # 一半在画面四周随机撒（含负数与超出画面）
        if rng.random() < 0.5:
            x = int(rng.integers(lo, hi))
            y = int(rng.integers(lo, hi))
            span = int(rng.integers(0, 6))
            x = (x + rng.integers(0, span + 1, 4)).astype(np.int64)
            y = (y + rng.integers(0, span + 1, 4)).astype(np.int64)
        else:
            x = rng.integers(lo, hi, 4).astype(np.int64)
            y = rng.integers(lo, hi, 4).astype(np.int64)
        # 一部分保持单调（xmin <= xmax），一部分故意乱序
        if rng.random() < 0.7:
            x = np.sort(x)
            y = np.sort(y)
        vx[i] = x * Q4 + rng.integers(0, Q4, 4)
        vy[i] = y * Q4 + rng.integers(0, Q4, 4)

        # dmin：取附近块的 mx（有效块）或某个像素深度，再加 -2..+3
        if covered.size and rng.random() < 0.75:
            k = int(covered[int(rng.integers(0, covered.size))])
            py, px = k // w, k % w
            by, bx = py >> 3, px >> 3
            base = int(mx[by, bx])
            if base >= (1 << 60):
                base = int(depth[py, px])
            dmin = base + int(rng.integers(-2, 4))
        elif rng.random() < 0.5:
            dmin = int(rng.integers(0, 1 << 12))
        else:
            dmin = int(rng.integers(1, 1 << 24))
        if rng.random() < 0.75:
            vd[i] = min(max(dmin, 0), DEPTH_MAX)          # 四个角点同深度 → dmin 就是它
        else:
            vd[i] = rng.integers(0, min(dmax + 2, DEPTH_MAX + 1), 4)
    return vx, vy, vd


def test_hiz_query_matches_golden_cull():
    """每像素写一次时（mx 就是真实最大值），判据与 `_quad_cull_mask` 逐个相同。"""
    from sru.core import fill

    rng = np.random.default_rng(20261120)
    nq_total = 0
    n_cull = 0
    for mi, depth in enumerate(_depth_maps(rng)):
        h, w = depth.shape
        mx, bh, bw = fill._block_max_depth(depth, BLOCK, full_only=True)
        assert mx is not None

        model = HizModel(w, h)
        ys, xs = np.nonzero(depth != -1)
        for x, y in zip(xs.tolist(), ys.tolist()):
            model.update(x, y, int(depth[y, x]), 1)

        vx, vy, vd = _quads(rng, mx, depth, 800)
        prep = _prep_from_quads(vx, vy, vd)
        golden = np.asarray(fill._quad_cull_mask(prep, mx, bh, bw, BLOCK), dtype=bool)

        for i in range(vx.shape[0]):
            xp = vx[i] // Q4                    # Q4 → 像素：与金模型同一次 floor 除法
            yp = vy[i] // Q4
            ok, blk = model.valid_max(int(xp.min()), int(xp.max()),
                                      int(yp.min()), int(yp.max()))
            got = bool(ok and blk < int(vd[i].min()))
            if got != bool(golden[i]):
                raise AssertionError(
                    f"第 {mi} 张图第 {i} 个四边形：模型 {int(got)}，金模型 "
                    f"{int(golden[i])}（x={xp.tolist()} y={yp.tolist()} "
                    f"vd={vd[i].tolist()}）")
        nq_total += int(vx.shape[0])
        n_cull += int(golden.sum())

    assert nq_total >= 2000
    assert 0 < n_cull < nq_total          # 两种结果都要有
    print(f"\nhiz 判据：{nq_total} 个四边形逐个相同，其中剔除 {n_cull} 个")


def test_hiz_cull_is_conservative():
    """模型剔的 ⊆ 用当时真实深度图算的金模型剔除。"""
    from sru.core import fill

    rng = np.random.default_rng(7)
    w, h = 96, 64
    model = HizModel(w, h)
    depth = np.full((h, w), -1, dtype=np.int64)
    n_model = 0
    n_golden = 0
    n_query = 0
    zone = (w // 2, h // 2)
    base = 1 << 20

    def write(x: int, y: int, d: int) -> None:
        """真实 z-buffer：只有更近（或空）的写入才成为更新事件。"""
        d = min(max(int(d), 0), DEPTH_MAX)
        old = int(depth[y, x])
        if old == -1 or d < old:
            first = 1 if old == -1 else 0
            depth[y, x] = d
            model.update(x, y, d, first)

    for batch in range(16):
        base = max(1, base - int(rng.integers(1, base // 3 + 2)))
        # 这一批写满 4 个整块（有的块会重复写、被更近的写入覆盖）
        for _ in range(4):
            if rng.random() < 0.5:
                zone = (int(np.clip(zone[0] + int(rng.integers(-8, 9)), 0, w - 1)),
                        int(np.clip(zone[1] + int(rng.integers(-8, 9)), 0, h - 1)))
            bx = int(np.clip((zone[0] >> 3) + int(rng.integers(0, 2)), 0, (w >> 3) - 1))
            by = int(np.clip((zone[1] >> 3) + int(rng.integers(0, 2)), 0, (h >> 3) - 1))
            for j in range(8):
                for i in range(8):
                    x, y = min(bx * 8 + i, w - 1), min(by * 8 + j, h - 1)
                    write(x, y, base + int(rng.integers(0, 8)))
        # 再撒一些更近的随机写入（同一像素被多次覆盖）
        for _ in range(120):
            x = int(np.clip(zone[0] + int(rng.integers(-12, 13)), 0, w - 1))
            y = int(np.clip(zone[1] + int(rng.integers(-12, 13)), 0, h - 1))
            write(x, y, base + int(rng.integers(-32, 32)))

        mx, bh, bw = fill._block_max_depth(depth, BLOCK, full_only=True)
        vx = np.empty((130, 4), dtype=np.int64)
        vy = np.empty((130, 4), dtype=np.int64)
        vd = np.empty((130, 4), dtype=np.int64)
        for i in range(130):
            if rng.random() < 0.6:
                x = int(np.clip(zone[0] + int(rng.integers(-10, 11)), -10, w + 10))
                y = int(np.clip(zone[1] + int(rng.integers(-10, 11)), -10, h + 10))
            else:
                x = int(rng.integers(-10, w + 10))
                y = int(rng.integers(-10, h + 10))
            span = int(rng.integers(0, 10))
            qx = np.sort(x + rng.integers(0, span + 1, 4)).astype(np.int64)
            qy = np.sort(y + rng.integers(0, span + 1, 4)).astype(np.int64)
            vx[i] = qx * Q4
            vy[i] = qy * Q4
            cov = depth[depth != -1]
            base_d = int(cov[int(rng.integers(0, cov.size))]) if cov.size else 1
            vd[i] = min(max(base_d + int(rng.integers(-2, 4)), 0), DEPTH_MAX)
        prep = _prep_from_quads(vx, vy, vd)
        golden = np.asarray(fill._quad_cull_mask(prep, mx, bh, bw, BLOCK), dtype=bool)

        for i in range(130):
            xp = vx[i] // Q4
            yp = vy[i] // Q4
            got = model.query(int(xp.min()), int(xp.max()),
                              int(yp.min()), int(yp.max()), int(vd[i].min()))
            if got and not bool(golden[i]):
                raise AssertionError(
                    f"第 {n_query} 个查询剔错了（x={xp.tolist()} y={yp.tolist()} "
                    f"vd={vd[i].tolist()}）：模型 1，金模型 0")
            n_model += int(got)
            n_golden += int(golden[i])
            n_query += 1

    assert n_query >= 2000
    assert 0 < n_model <= n_golden
    print(f"\nhiz 保守性：{n_query} 个查询，模型剔 {n_model}，金模型剔 {n_golden}，"
          f"比 {n_model / max(1, n_golden):.3f}")


# --------------------------------------------------------------------------- 导出

def test_hiz_edges_export():
    stream_in, stream_out = _export("hiz_edges")
    assert [f.name for f in stream_in.fields] == [f.name for f in HIZ_OP_FIELDS]
    assert [f.name for f in stream_out.fields] == ["tag", "cull"]
    assert stream_out.mode == "ordered"
    assert stream_out.source.startswith("tools.rtl.cases_hiz.HizModel")

    kind = stream_in.columns["kind"].astype(np.int64)
    depth = stream_in.columns["depth"].astype(np.int64)
    first = stream_in.columns["first"].astype(np.int64)
    tag = stream_in.columns["tag"].astype(np.int64)
    cull = stream_out.columns["cull"].astype(np.int64)
    out_tag = stream_out.columns["tag"].astype(np.int64)

    assert kind.size == tag.size
    assert set(np.unique(kind).tolist()) <= {KIND_UPD, KIND_QRY, KIND_CLR}
    assert int((kind == KIND_CLR).sum()) == 1
    assert int((kind == KIND_QRY).sum()) == cull.size
    assert np.array_equal(out_tag, tag[kind == KIND_QRY])       # 顺序与 tag 一致
    assert set(np.unique(cull).tolist()) <= {0, 1}
    assert 0 < int(cull.sum()) < cull.size                     # 两种结果都有
    assert depth.min() >= 0 and depth.max() <= DEPTH_MAX
    assert set(np.unique(first).tolist()) <= {0, 1}
    for name in ("a", "b", "c", "d"):
        col = stream_in.columns[name].astype(np.int64)
        assert col.min() >= -(1 << 31) and col.max() < (1 << 31)
    q = kind == KIND_QRY
    for name in ("a", "b", "c", "d"):
        col = stream_in.columns[name].astype(np.int64)
        assert col[q].min() >= -(1 << 19) and col[q].max() < (1 << 19)
    # 更新坐标都在画面内
    ys = stream_in.columns["b"].astype(np.int64)[kind == KIND_UPD]
    xs = stream_in.columns["a"].astype(np.int64)[kind == KIND_UPD]
    assert xs.min() >= 0 and xs.max() < 800
    assert ys.min() >= 0 and ys.max() < 600


def test_hiz_small_export():
    stream_in, stream_out = _export("hiz_small", n=2000, seed=1)
    kind = stream_in.columns["kind"].astype(np.int64)
    assert 2000 <= kind.size <= 2100
    assert int((kind == KIND_CLR).sum()) == 2
    cull = stream_out.columns["cull"].astype(np.int64)
    assert int((kind == KIND_QRY).sum()) == cull.size
    assert 0 < int(cull.sum()) < cull.size

    # 更新坐标在 20x12 的画面里
    xs = stream_in.columns["a"].astype(np.int64)[kind == KIND_UPD]
    ys = stream_in.columns["b"].astype(np.int64)[kind == KIND_UPD]
    assert xs.min() >= 0 and xs.max() < 20
    assert ys.min() >= 0 and ys.max() < 12

    # 顺序重放必须与导出的期望逐条相同（导出路径自检）
    recs = [(int(k), int(t), int(a), int(b), int(c), int(d), int(p), int(f))
            for k, t, a, b, c, d, p, f in zip(
                kind, stream_in.columns["tag"], stream_in.columns["a"],
                stream_in.columns["b"], stream_in.columns["c"],
                stream_in.columns["d"], stream_in.columns["depth"],
                stream_in.columns["first"])]
    assert np.array_equal(_replay(recs, 20, 12), cull)

    # 边缘块：每个块的画面内像素数（3x2 块：右边一列 4 像素宽、下边一行 4 像素高）
    model = HizModel(20, 12)
    assert model.bw == 3 and model.bh == 2
    assert [int(v) for v in model.full.reshape(-1)] == [64, 64, 32, 32, 32, 16]


# --------------------------------------------------------------------------- 需要 Questa

@pytest.fixture(scope="module")
def hiz_runs():
    if RTL_SIM_LEVEL != "all":
        pytest.skip("RTL 全量仿真：设置 SRU_RTL_SIM=all")
    if QUESTA is None:
        pytest.skip("没有 Questa")
    try:
        with Q.questa_session(wait_s=0):
            pass
    except Q.QuestaBusy:
        pytest.skip("Questa 正忙")
    results = {
        "hiz_random": rtl_sim.run_case("hiz_random", n=3000, seed=1, bp=50, wait_s=0),
        "hiz_edges": rtl_sim.run_case("hiz_edges", n=0, seed=1, bp=50, wait_s=0),
        "hiz_small": rtl_sim.run_case("hiz_small", n=3000, seed=1, bp=50, wait_s=0),
    }
    return results


def test_hiz_sim(hiz_runs):
    assert hiz_runs == {"hiz_random": 0, "hiz_edges": 0, "hiz_small": 0}
