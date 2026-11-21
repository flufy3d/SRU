#!/usr/bin/env python
"""缝合单元的「按边查询已缓冲顶点」口（位移后公共边属主复制用）的仿真用例。

被测的是 `sru_stitch` 的 `oq_* / or_*` 查询口，期望值来自
`sru/core/owner_stream.py::edge_lookups`（那里是硬件定义）：

- 一个子片落在面片边界上、且这条边被两个及以上面片用到的每条边，在发它的**第一个
  顶点之前**向缝合单元发一条查询（描述符就是 `stitch_stream._sub_edge_piece` 给的
  `edge_id / E / num0 / flip / n`）。
- 应答是 n + 1 条，第 t 条对应规范参数 `num = n0 + t`（`n0` 由 flip 换算）。
  `num == 0` 或 `num == 2^E` 是笼顶点，不查，`hit = 0`；否则按到达顺序扫这条边上
  已缓冲的接口片，命中就读回那个顶点的 x / y / d / dvalid，都不命中 `hit = 0`、
  x / y / d / dvalid 全 0。

输入：
- `pi` / `in` 两路与 `stitch_top_*` 完全相同（直接复用 `cases_stitch_top.build_streams`
  的导出，顶点位置不改）。
- `q` 一路：每条查询一条记录。
    before 32  在第几条 `in` 记录**之前**发这条查询（= 这个子片第一个顶点的下标）
    eid    16  边号（15 位地址的上限见 sru_stitch_dir）
    e      5   幂次 E
    num0   13
    flip   1
    n      6
- 期望输出 `or` 一路（逐条按顺序比较）：
    t 5、hit 1、x 20 有符号、y 20 有符号、d 28、dvalid 1、last 1

测试平台 `tb_stitch_owner` 在每个子片的第一个顶点之前停住顶点流，等 DUT 的 busy
连续 4 拍为低，把这个子片的查询一条接一条发出去（上一条的 or_last 收到后再发下一条），
全部应答收完再放这个子片的顶点。面片信息流按「刚好在这个面片的顶点之前」推，
这样查询时面片信息 FIFO 是空的（DUT 的 busy 包含它）。

三个用例：茶壶、圆环、近景茶壶（`teapot_close`，同一面片拆成多个子片、一条边上
同时挂到 11 片的那个机位）。

跑法：

    python -m tools.rtl_sim stitch_owner_teapot
    python -m tools.rtl_sim stitch_owner_split --bp 80 --seed 3
    python -m tools.rtl_sim stitch_owner_torus --corrupt --no-sim
"""

from __future__ import annotations

import copy

import numpy as np

from tools.rtl import cases_edge_capture as _ec
from tools.rtl import cases_stitch_top as _st
from tools.rtl.cases import CASES, Case, Stream
from tools.rtl.vec import Field

WIDTH, HEIGHT = 800, 600

_SOURCE_Q = ("sru.core.owner_stream.edge_lookups 的查询列表（每个子片、每条面片边界边一条）")
_SOURCE_OR = ("sru.core.owner_stream.edge_lookups 的 hit：命中取 prep 里那个顶点的 "
              "x / y / d / dvalid")

# 查询记录
Q_FIELDS = [
    Field("before", 32, False),     # 在第几条 in 记录之前发（in 流的下标）
    Field("eid", 16, False),
    Field("e", 5, False),
    Field("num0", 13, False),
    Field("flip", 1, False),
    Field("n", 6, False),
]

# 应答记录
OR_FIELDS = [
    Field("t", 5, False),           # 规范方向上的序号 0..n
    Field("hit", 1, False),
    Field("x", 20, True),
    Field("y", 20, True),
    Field("d", 28, False),
    Field("dvalid", 1, False),
    Field("last", 1, False),
]

_SOURCES = [
    "rtl/tb/tb_clkrst.sv",
    "rtl/tb/vec_source.sv",
    "rtl/tb/vec_sink.sv",
    "rtl/src/sru_edge_capture.sv",
    "rtl/src/sru_stitch_dir.sv",
    "rtl/src/sru_stitch_pair.sv",
    "rtl/src/sru_stitch.sv",
    "rtl/tb/tb_stitch_owner.sv",
]

_SCENES = [
    ("teapot", "teapot", (0.0, 2.2, 4.0), (0.0, 0.0, 0.0)),
    ("torus", "torus", (0.0, 2.2, 4.0), (0.0, 0.0, 0.0)),
    ("split", "teapot_close", (0.0, 1.2, 2.0), (0.0, 0.0, 0.0)),
]


def _vert_count(sub) -> int:
    """一个子片的顶点数：(2^ku + 1) * (2^kv + 1)。"""
    return ((1 << int(sub["ku"])) + 1) * ((1 << int(sub["kv"])) + 1)


def _query_tables(prep, table):
    """`edge_lookups` 的结果 → (查询列, 应答列, 统计)。

    查询按 `prep.subs` 的顺序、子片内按边 0..3；`before` 是这个子片第一个顶点在
    `in` 流里的下标。
    """
    from sru.core import golden, owner_stream

    subs = prep.subs
    before = []
    acc = 0
    for s in subs:
        before.append(acc)
        acc += _vert_count(s)

    q_stats: dict = {}
    lookups = owner_stream.edge_lookups(prep, table, q_stats)

    vx = np.asarray(prep.vx, dtype=np.int64)
    vy = np.asarray(prep.vy, dtype=np.int64)
    vd = np.asarray(prep.vd, dtype=np.int64)
    dnear = int(prep.cam.near) << 4
    dmax = 1 << golden.RECIP_INPUT_MAX_BITS
    dvalid = (vd > dnear) & (vd < dmax)

    q_cols = {f.name: [] for f in Q_FIELDS}
    or_cols = {f.name: [] for f in OR_FIELDS}
    n_lookups = 0
    n_hits = 0
    for rank, qs in enumerate(lookups):
        b = before[rank]
        for q in qs:
            e = int(q["E"])
            n = int(q["n"])
            n0 = int(q["n0"])
            q_cols["before"].append(b)
            q_cols["eid"].append(int(q["edge_id"]))
            q_cols["e"].append(e)
            q_cols["num0"].append(int(q["num0"]))
            q_cols["flip"].append(int(bool(q["flip"])))
            q_cols["n"].append(n)
            for t in range(n + 1):
                num = n0 + t
                cage = (num == 0) or (num == (1 << e))
                vi = int(q["hit"][t])
                or_cols["t"].append(t)
                or_cols["last"].append(1 if t == n else 0)
                if not cage:
                    n_lookups += 1
                if vi >= 0:
                    n_hits += 1
                    or_cols["hit"].append(1)
                    or_cols["x"].append(int(vx[vi]))
                    or_cols["y"].append(int(vy[vi]))
                    or_cols["d"].append(int(vd[vi]))
                    or_cols["dvalid"].append(int(dvalid[vi]))
                else:
                    or_cols["hit"].append(0)
                    or_cols["x"].append(0)
                    or_cols["y"].append(0)
                    or_cols["d"].append(0)
                    or_cols["dvalid"].append(0)

    if n_lookups != int(q_stats.get("edge_lookups", 0)):
        raise AssertionError(f"非笼顶点查询 {n_lookups} 与 edge_lookups 的 "
                             f"{q_stats.get('edge_lookups')} 不一致")
    if n_hits != int(q_stats.get("edge_hits", 0)):
        raise AssertionError(f"命中 {n_hits} 与 edge_hits 的 {q_stats.get('edge_hits')} 不一致")

    q_cols = {k: np.asarray(v, dtype=np.int64) for k, v in q_cols.items()}
    or_cols = {k: np.asarray(v, dtype=np.int64) for k, v in or_cols.items()}
    stats = {
        "verts": acc,
        "queries": int(q_cols["before"].size),
        "responses": int(or_cols["t"].size),
        "lookups": n_lookups,
        "hits": n_hits,
        "max_pieces": int(q_stats.get("max_pieces_on_edge", 0)),
        "pieces_scanned": int(q_stats.get("pieces_scanned", 0)),
    }
    return q_cols, or_cols, stats


def build_streams(scene_name: str, eye, target, width: int = WIDTH,
                  height: int = HEIGHT, limit: int = 0, label: str = ""):
    """一个机位的 (输入流列表, 期望输出流列表, 统计)。

    `limit` 与 `cases_stitch_top.build_streams` 相同：按提交顺序整面片地取前若干个子片。
    """
    if limit < 0:
        raise ValueError(f"limit 不能为负：{limit}")
    scene_fn = _st._scene_fn(scene_name)

    # 顶点流 / 面片信息流 / 三角形期望与 stitch_top_* 完全一致
    in_streams, out_streams, stats = _st.build_streams(
        scene_name, eye, target, width, height, limit, label)

    # 查询的期望值：同一份 prep + 边表；prep.subs 截到同样的前缀
    prep, order, table = _ec._scene_prep(scene_fn, eye, target, width, height)
    _chosen, n_subs = _ec._chosen_patches(prep, order, limit)
    p2 = copy.copy(prep)
    p2.subs = prep.subs[:n_subs]
    q_cols, or_cols, q_stats = _query_tables(p2, table)

    n_in = int(in_streams[1].columns["pid"].size)
    if q_stats["verts"] != n_in:
        raise AssertionError(f"子片前缀的顶点数 {q_stats['verts']} 与 in 流的 {n_in} 不一致")
    if int(or_cols["t"].size) == 0:
        raise ValueError("这个机位一个查询应答都没有")

    tag = label or scene_name
    print(f"{tag} 查询向量：子片 {n_subs}，查询 {q_stats['queries']}，"
          f"应答 {q_stats['responses']}（非笼顶点 {q_stats['lookups']}，命中 "
          f"{q_stats['hits']}），扫过接口片 {q_stats['pieces_scanned']}，"
          f"一条边上最多 {q_stats['max_pieces']} 片；"
          f"缝合三角形 {stats['triangles']}，输入顶点 {n_in}", flush=True)

    q_stream = Stream(arg="q", fields=list(Q_FIELDS), columns=q_cols,
                      source=_SOURCE_Q)
    or_stream = Stream(arg="or", fields=list(OR_FIELDS), columns=or_cols,
                       source=_SOURCE_OR, mode="ordered")

    out_stats = dict(stats)
    out_stats.update(q_stats)
    out_stats["subs"] = n_subs
    return in_streams + [q_stream], out_streams + [or_stream], out_stats


def _export_for(scene_name: str, eye, target, label: str):
    def _run(params: dict):
        n = int(params["n"])
        if n < 0:
            raise ValueError(f"n 不能为负：{n}")
        ins, outs, _stats = build_streams(scene_name, eye, target,
                                          WIDTH, HEIGHT, n, label)
        return ins, outs
    return _run


for _name, _scene, _eye, _target in _SCENES:
    CASES[f"stitch_owner_{_name}"] = Case(
        name=f"stitch_owner_{_name}",
        top="tb_stitch_owner",
        sources=list(_SOURCES),
        export=_export_for(_scene, _eye, _target, f"stitch_owner_{_name}"),
        default_n=0,
    )
