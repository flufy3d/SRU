#!/usr/bin/env python
"""位移来源选择单元 `sru_disp_select` 的仿真用例。

两个用例：

- `disp_select_random`：默认 300 条随机边界记录，每条 100 个顶点。记录覆盖
  5 种边列长度（1/2/4/8/16）、方向位、有效位的全部组合；顶点覆盖四个角
  （含 65535 / 65536 两种 1 端写法）、四条边上的随机点与两端附近的点
  （t = 0 / 1 / 65534 / 65535 / 65536 一类）、内部点。期望整批调
  `sru.core.dispedge.select`。
- `disp_select_asset`：正式资产 `tmp/m41_shade.sru` 存在时才能导出。均匀抽
  400 片，每片的边界记录用 `dispedge.boundary_record` 生成；顶点取该片
  17x17 参数网格上的全部点（边界点 + 内部点）。期望用**金模型**
  `fill._shared_edge_samples`（并按其要求给出同一批子片参数），不用
  `dispedge.select`。

输入向量是一条混合流：`kind = 0` 是记录装载（低 64 字节 / 高 64 字节各一条），
`kind = 1` 是顶点。测试平台遇到装载记录会先等流水排空再拉 `rec_we`。

跑法：

    python -m tools.rtl_sim disp_select_random
    python -m tools.rtl_sim disp_select_random --seed 7 --bp 60
    python -m tools.rtl_sim disp_select_random --corrupt --no-sim
    python -m tools.rtl_sim disp_select_asset
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sru.core import dispedge
from tools.rtl.cases import CASES, Case, Stream
from tools.rtl.vec import Field

REPO = Path(__file__).resolve().parents[2]
ASSET = REPO / "tmp" / "m41_shade.sru"

SW = 8
UW = 8

IN_FIELDS = [
    Field("kind", 1, False),        # 1 = 顶点，0 = 记录字
    Field("rec_half", 1, False),    # 0 = 低 64 字节，1 = 高 64 字节
    Field("rec_data", 512, False),
    Field("vu", 17, False),
    Field("vv", 17, False),
    Field("code", 8, False),
    Field("step", SW, True),
    Field("user", UW, False),
]

OUT_FIELDS = [
    Field("code", 8, False),
    Field("step", SW, True),
    Field("user", UW, False),
]

RANDOM_SOURCE_IN = ("tools.rtl.cases_disp_select._random_records（随机记录 + 5 种边列长度"
                    " + 方向位 / 有效位组合 + 角点 / 边 / 内部顶点）")
RANDOM_SOURCE_OUT = "sru.core.dispedge.select"
ASSET_SOURCE_IN = ("tools.rtl.cases_disp_select._asset_records（正式资产均匀抽 400 片，"
                   "17x17 参数网格）")
ASSET_SOURCE_OUT = "sru.core.fill._shared_edge_samples"

_SOURCES = [
    "rtl/src/tex/sru_disp_select.sv",
    "rtl/tb/common/tb_clkrst.sv",
    "rtl/tb/common/vec_source.sv",
    "rtl/tb/common/vec_sink.sv",
    "rtl/tb/tex/tb_disp_select.sv",
]

GRID = 17                       # 每片 17x17 参数网格
GRID_STEP = 65536 // (GRID - 1)  # 4096，整除


# --------------------------------------------------------------------------- 公共打包

def _records_stream(recs: np.ndarray, vu, vv, code_in, step_in,
                    out_code, out_step, user, nv: int) -> tuple[list[Stream], list[Stream], dict]:
    """把每片的记录（两个字）与该片的顶点交替成一条输入流。

    `code_in / step_in` 是顶点流里的输入；`out_code / out_step` 是期望输出。
    """
    n = int(recs.shape[0])
    total = n * (2 + nv)
    kind = np.zeros(total, dtype=np.int64)
    half = np.zeros(total, dtype=np.int64)
    rec_data = np.zeros(total, dtype=object)
    cols = {name: np.zeros(total, dtype=np.int64)
            for name in ("vu", "vv", "code", "step", "user")}
    for i in range(n):
        base = i * (2 + nv)
        code = recs[i].tobytes()
        kind[base] = 0
        half[base] = 0
        rec_data[base] = int.from_bytes(code[:64], "little")
        kind[base + 1] = 0
        half[base + 1] = 1
        rec_data[base + 1] = int.from_bytes(code[64:], "little")
        sl = slice(base + 2, base + 2 + nv)
        kind[sl] = 1
        cols["vu"][sl] = vu[i * nv:(i + 1) * nv]
        cols["vv"][sl] = vv[i * nv:(i + 1) * nv]
        cols["code"][sl] = code_in[i * nv:(i + 1) * nv]
        cols["step"][sl] = step_in[i * nv:(i + 1) * nv]
        cols["user"][sl] = user[i * nv:(i + 1) * nv]
    in_cols = {"kind": kind, "rec_half": half, "rec_data": rec_data, **cols}
    out_cols = {"code": np.asarray(out_code, dtype=np.int64),
                "step": np.asarray(out_step, dtype=np.int64),
                "user": np.asarray(user, dtype=np.int64)}
    stream_in = Stream(arg="in", fields=list(IN_FIELDS), columns=in_cols,
                       source=RANDOM_SOURCE_IN)
    stream_out = Stream(arg="out", fields=list(OUT_FIELDS), columns=out_cols,
                        source=RANDOM_SOURCE_OUT, mode="ordered")
    return [stream_in], [stream_out], {"n": n, "vertices": n * nv}


# --------------------------------------------------------------------------- 随机

def _random_vertex_pattern() -> np.ndarray:
    """每条记录固定 100 个顶点：角点、四条边（含 1 端附近）、内部。"""
    pts = []
    # 角点：0 / 65535 / 65536 三种 1 端写法都出现。
    for u in (0, 65535, 65536):
        for v in (0, 65535, 65536):
            pts.append((u, v))
    near = (0, 1, 2, 65534, 65535, 65536, 12345, 40000, 60000)
    # u 边界（u 固定，v 变化）
    for u in (0, 65535, 65536):
        for v in near:
            pts.append((u, v))
    # v 边界（v 固定，u 变化）
    for v in (0, 65535, 65536):
        for u in near:
            pts.append((u, v))
    # 内部点，凑到 100 个（确定性散布，避开边界与 1 端）。
    k = 0
    while len(pts) < 100:
        pts.append((1 + (k * 7919 + 123) % 65534,
                    1 + (k * 104729 + 456) % 65534))
        k += 1
    pts = pts[:100]
    if len(pts) < 100:
        raise AssertionError(f"顶点图案只有 {len(pts)} 个")
    return np.asarray(pts, dtype=np.int64)


def _random_records(n: int, seed: int):
    if n < 0:
        raise ValueError(f"n 不能为负：{n}")
    if n == 0:
        recs = np.zeros((0, 128), dtype=np.uint8)
        empty = np.zeros(0, dtype=np.int64)
        ins, exps, _info = _records_stream(recs, empty, empty, empty, empty,
                                           empty, empty, empty, 0)
        return ins, exps

    rng = np.random.default_rng(seed)
    recs = np.zeros((n, 128), dtype=np.uint8)
    lens = np.zeros((n, 4), dtype=np.int64)
    flip = rng.integers(0, 2, (n, 4), dtype=np.int64)
    valid = rng.random((n, 4)) < 0.72
    for side in range(4):
        lens[:, side] = np.left_shift(1, (np.arange(n) + side) % 5)

    # 有效性的边界组合：全有效、全无效、混合各若干条。
    if n >= 1:
        valid[0] = True
    if n >= 2:
        valid[1] = False
    if n >= 3:
        valid[2] = np.array([True, False, True, False])
    if n >= 4:
        valid[3] = np.array([False, True, False, True])
    # 方向位：全部翻转、全部不翻转、混合各若干条。
    if n >= 1:
        flip[0] = 0
    if n >= 2:
        flip[1] = 1
    if n >= 3:
        flip[2] = np.array([0, 1, 0, 1])

    for side in range(4):
        ln = lens[:, side]
        llog = np.zeros(n, dtype=np.int64)
        for k in range(5):
            llog[ln == (1 << k)] = k
        samples = rng.integers(40, 220, (n, 16), dtype=np.int64)
        samples[samples == 128] = 129
        inside = np.arange(16, dtype=np.int64)[None, :] < ln[:, None]
        rec = np.where(inside, samples, 0).astype(np.uint8)
        # 无效边的样本仍然写成非 128，专门抓「无效边输出边列值」。
        bad = ~valid[:, side]
        rec[bad] = np.where(rec[bad] == 128, 129, rec[bad])
        recs[:, 16 * side:16 * side + 16] = rec

        estep = rng.integers(1, 101, n, dtype=np.int64)
        estep[bad] = 1
        recs[:, 64 + side] = (llog
                              | (flip[:, side] << 3)
                              | (valid[:, side].astype(np.int64) << 4))
        recs[:, 68 + side] = estep

    # 角点：码值四个互不相同，步长都在 101..127，与边步长（1..100）分开。
    ci = np.arange(4, dtype=np.int64)[None, :]
    ccode = (np.arange(n, dtype=np.int64)[:, None] * 53 + ci * 61 + 13) % 256
    cstep = 101 + ((np.arange(n, dtype=np.int64)[:, None] + ci * 7) % 27)
    recs[:, 72:76] = ccode.astype(np.uint8)
    recs[:, 76:80] = cstep.astype(np.uint8)

    pat = _random_vertex_pattern()
    nv = int(pat.shape[0])
    vu = np.tile(pat[:, 0], n)
    vv = np.tile(pat[:, 1], n)
    rec_index = np.repeat(np.arange(n, dtype=np.int64), nv)
    code_in = rng.integers(0, 256, n * nv, dtype=np.int64)
    step_in = rng.integers(1, 101, n * nv, dtype=np.int64)
    user = np.arange(n * nv, dtype=np.int64) & ((1 << UW) - 1)

    exp_code, exp_step = dispedge.select(recs, code_in, step_in, vu, vv,
                                         rec_index=rec_index)

    # 覆盖检查：5 种长度、方向位与有效位的各种组合、无效边的样本非 128。
    all_len = lens.reshape(-1)
    assert set(np.unique(all_len).tolist()) == {1, 2, 4, 8, 16}
    assert np.any(flip == 0) and np.any(flip == 1)
    assert np.any(valid) and np.any(~valid)
    assert np.any(valid.all(axis=1)) and np.any((~valid).all(axis=1))
    assert np.any(valid.any(axis=1) & (~valid).any(axis=1))
    for side in range(4):
        for i in range(n):
            if not valid[i, side]:
                ln = int(lens[i, side])
                assert np.all(recs[i, 16 * side:16 * side + ln] != 128)

    ins, exps, info = _records_stream(
        recs, vu, vv, code_in, step_in, exp_code, exp_step, user, nv)
    exps[0].source = RANDOM_SOURCE_OUT
    print(f"disp_select_random 向量：{n} 条记录 / {info['vertices']} 个顶点"
          f"（边列长度 1/2/4/8/16 全覆盖，方向位 / 有效位组合齐全，seed={seed}）",
          flush=True)
    return ins, exps


def _random_export(params: dict):
    ins, exps = _random_records(int(params["n"]), int(params["seed"]))
    return ins, exps


# --------------------------------------------------------------------------- 正式资产

def _asset_records(n: int, seed: int):
    if n < 1:
        raise ValueError(f"n 必须 >= 1：{n}")
    if not ASSET.is_file():
        raise ValueError(
            f"disp_select_asset 需要正式资产 {ASSET.as_posix()}（仓库根的 tmp/m41_shade.sru）；"
            "没有这个文件就无法导出该用例")

    from sru.asset.format import read_sru
    from sru.asset.textures import dense_disp
    from sru.core import fill

    asset = read_sru(ASSET)
    de = asset.disp_edge
    if de is None:
        raise ValueError("正式资产没有共享边位移块（DISP_EDGE）")
    P = int(np.asarray(de["patch_edge_id"]).shape[0])
    if n > P:
        raise ValueError(f"n = {n} 超过面片数 {P}")

    rng = np.random.default_rng(seed)
    patches = rng.choice(P, n, replace=False)
    recs = dispedge.boundary_records(de, patches)

    nv = GRID * GRID
    g = np.arange(GRID, dtype=np.int64) * GRID_STEP
    vu_pat = np.tile(g, GRID)          # u 快变，与 fill.prepare 的 (iv, iu) 展平顺序一致
    vv_pat = np.repeat(g, GRID)        # v 慢变
    vu = np.tile(vu_pat, n)
    vv = np.tile(vv_pat, n)
    pv = np.repeat(np.asarray(patches, dtype=np.int64), nv)

    disp = dense_disp(asset)
    code_in = fill._sample_attr_q16(disp, pv, vu, vv)
    step_in = np.asarray(asset.bake_disp_step_q16, dtype=np.int64)[pv]
    user = np.arange(n * nv, dtype=np.int64) & ((1 << UW) - 1)

    # 金模型：同一片按 ku = kv = 4、su = sv = 0、iu = iv = 0、nu1 = nv1 = 17
    # 给出 17x17 网格；它内部重算的 t_u / t_v 就是 4096 的整数倍。
    zeros = np.zeros(n, dtype=np.int64)
    k4 = np.full(n, 4, dtype=np.int64)
    exp_code, exp_step = fill._shared_edge_samples(
        code_in, step_in, pv, vu, vv, np.asarray(patches, dtype=np.int64),
        zeros, zeros, zeros, zeros, k4, k4, GRID, GRID, de)

    ins, exps, info = _records_stream(
        recs, vu, vv, code_in, step_in, exp_code, exp_step, user, nv)
    exps[0].source = ASSET_SOURCE_OUT
    print(f"disp_select_asset 向量：{n} 片 / {info['vertices']} 个顶点"
          f"（17x17 网格，期望来自金模型 _shared_edge_samples，seed={seed}）",
          flush=True)
    return ins, exps


def _asset_export(params: dict):
    ins, exps = _asset_records(int(params["n"]), int(params["seed"]))
    return ins, exps


# --------------------------------------------------------------------------- 登记

CASES["disp_select_random"] = Case(
    name="disp_select_random",
    top="tb_disp_select",
    sources=list(_SOURCES),
    export=_random_export,
    default_n=300,
)

CASES["disp_select_asset"] = Case(
    name="disp_select_asset",
    top="tb_disp_select",
    sources=list(_SOURCES),
    export=_asset_export,
    default_n=400,
)
