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
- `pi` / `in` 两路与 `stitch_top_*` 相同（直接复用 `cases_stitch_top.build_streams`
  的导出，顶点位置不改）。`pi` 末尾多一位 `culled`（`prep.accepted` 取反），测试平台
  把它接到 DUT 的 `pi_culled`，覆盖「面片信息流里夹着被剔除的面片」。
- `q` 一路：每条查询一条记录。
    before 32  在第几条 `in` 记录**之前**发这条查询（= 这个子片第一个顶点的下标）
    eid    16  边号（15 位地址的上限见 sru_stitch_dir）
    e      5   幂次 E
    num0   13
    flip   1
    n      6
- 期望输出 `or` 一路（逐条按顺序比较）：
    t 5、hit 1、x 20 有符号、y 20 有符号、d 28、dvalid 1、last 1

测试平台 `tb_stitch_owner` 在每个子片的第一个顶点之前停住顶点流，等 DUT 的
`oq_ready` 连续 3 拍为高（此时这个子片的第一个顶点还没发出去），把这个子片的查询
一条接一条发出去（上一条的 or_last 收到后再发下一条），全部应答收完再放这个子片的
顶点。`oq_ready` 不看截取单元的 busy，所以同一个面片的第二个及以后的子片也能查询；
`stitch_owner_split` 里这样的查询有 188 条（见运行时的打印）。

三个用例：茶壶、圆环、近景茶壶（`teapot_close`，同一面片拆成多个子片、一条边上
同时挂到 11 片、还有两个被剔除的面片夹在提交顺序中间的那个机位）。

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

# pi 流：与 cases_edge_capture 相同，末尾多一位 culled（被剔除的面片置 1）。
PI_FIELDS = list(_ec.PI_FIELDS) + [Field("culled", 1, False)]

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
    "rtl/tb/common/tb_clkrst.sv",
    "rtl/tb/common/vec_source.sv",
    "rtl/tb/common/vec_sink.sv",
    "rtl/src/stitch/sru_edge_capture.sv",
    "rtl/src/stitch/sru_stitch_dir.sv",
    "rtl/src/stitch/sru_stitch_pair.sv",
    "rtl/src/stitch/sru_stitch.sv",
    "rtl/tb/stitch/tb_stitch_owner.sv",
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
    first_rank = {}
    acc = 0
    for r, s in enumerate(subs):
        o = int(s["orig"])
        if o not in first_rank:
            first_rank[o] = r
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
    n_second = 0
    n_second_patch = set()
    for rank, qs in enumerate(lookups):
        b = before[rank]
        o = int(subs[rank]["orig"])
        if rank != first_rank[o]:
            n_second += len(qs)
            if qs:
                n_second_patch.add(o)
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
        "second_sub_queries": n_second,
        "second_sub_patches": len(n_second_patch),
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
    chosen, n_subs = _ec._chosen_patches(prep, order, limit)
    p2 = copy.copy(prep)
    p2.subs = prep.subs[:n_subs]
    q_cols, or_cols, q_stats = _query_tables(p2, table)

    # pi 流末尾加 culled（被剔除的面片置 1），测试平台接到 DUT 的 pi_culled
    acc = np.asarray(prep.accepted, dtype=bool)
    chosen = [int(o) for o in chosen]
    pi_in = in_streams[0]
    pi_cols = {k: np.asarray(v) for k, v in pi_in.columns.items()}
    if pi_cols["pid"].tolist() != chosen:
        raise AssertionError("pi 流的 pid 与 _chosen_patches 不一致")
    pi_cols["culled"] = np.asarray([0 if acc[o] else 1 for o in chosen],
                                   dtype=np.int64)
    in_streams = [Stream(arg="pi", fields=list(PI_FIELDS), columns=pi_cols,
                         source=pi_in.source)] + list(in_streams[1:])
    n_culled = int(sum(1 for o in chosen if not acc[o]))
    culled_mid = int(sum(1 for k, o in enumerate(chosen)
                         if not acc[o] and k + 1 < len(chosen)))

    n_in = int(in_streams[1].columns["pid"].size)
    if q_stats["verts"] != n_in:
        raise AssertionError(f"子片前缀的顶点数 {q_stats['verts']} 与 in 流的 {n_in} 不一致")
    if int(or_cols["t"].size) == 0:
        raise ValueError("这个机位一个查询应答都没有")

    tag = label or scene_name
    print(f"{tag} 查询向量：子片 {n_subs}，查询 {q_stats['queries']}，"
          f"应答 {q_stats['responses']}（非笼顶点 {q_stats['lookups']}，命中 "
          f"{q_stats['hits']}），扫过接口片 {q_stats['pieces_scanned']}，"
          f"一条边上最多 {q_stats['max_pieces']} 片；同一面片第二个及以后子片的查询 "
          f"{q_stats['second_sub_queries']} 条（{q_stats['second_sub_patches']} 个面片）；"
          f"被剔除面片 {n_culled}（夹在中间 {culled_mid}）；"
          f"缝合三角形 {stats['triangles']}，输入顶点 {n_in}", flush=True)

    q_stream = Stream(arg="q", fields=list(Q_FIELDS), columns=q_cols,
                      source=_SOURCE_Q)
    or_stream = Stream(arg="or", fields=list(OR_FIELDS), columns=or_cols,
                       source=_SOURCE_OR, mode="ordered")

    out_stats = dict(stats)
    out_stats.update(q_stats)
    out_stats["subs"] = n_subs
    out_stats["culled"] = n_culled
    out_stats["culled_mid"] = culled_mid
    return in_streams + [q_stream], out_streams + [or_stream], out_stats


def _export_for(scene_name: str, eye, target, label: str):
    def _run(params: dict):
        n = int(params["n"])
        if n < 0:
            raise ValueError(f"n 不能为负：{n}")
        ins, outs, stats = build_streams(scene_name, eye, target,
                                         WIDTH, HEIGHT, n, label)
        if scene_name == "teapot_close" and n == 0:
            # 这个机位必须覆盖两种死锁/时序情况，否则用例失去意义
            if stats["second_sub_queries"] == 0:
                raise ValueError("近景茶壶用例里没有第二个及以后子片的查询")
            if stats["culled_mid"] == 0:
                raise ValueError("近景茶壶用例里没有被剔除面片夹在提交顺序中间")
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

# 借位保护（槽重用）的专门用例：同一个圆环机位，槽数 120（峰值 94 的 1.27 倍）、
# 门限 REUSE_GUARD = 8。三角形与查询应答都必须与 stitch_owner_torus 逐位相同。
CASES["stitch_owner_torus_tight"] = Case(
    name="stitch_owner_torus_tight",
    top="tb_stitch_owner_tight",
    sources=list(_SOURCES),
    export=_export_for("torus", (0.0, 2.2, 4.0), (0.0, 0.0, 0.0),
                       "stitch_owner_torus_tight"),
    default_n=0,
)
