#!/usr/bin/env python
"""缝合的边截取单元 `sru_edge_capture` 的仿真用例与期望值。

输入两路：

- `pi`（面片信息）：按提交顺序（`golden.depth_bucket_order`）每个原始面片一条，
  包括之后被剔除的面片。字段 = `schema.edge_table(prep.pc_all)` 的边号 / 方向位 /
  使用计数（计数饱和到 7）。
- `in`（顶点流）：与 `sru_quad_assemble` 的输入同一批顶点（`prep` 的每个被接受子片按
  行 j 外层、列 i 内层展开），另外带 pid 与法线。`dvalid` 照
  `tools.rtl.cases_assemble._vertex_stream` 的 vertex 级判据
  （`dnear < d_q < 2^28`）。

期望输出：`cases_stitch_dir.events_from_prep` 去掉 FRAME_START；每个 PIECE 事件后面
插入它的 `n + 1` 条顶点记录（`t = 0..n`，顶点号 `V[t] = Vs + t * Vstep`，方向位已经
折进 Vs / Vstep），`x / y / d / u / v / 法线 / dvalid` 取 `prep` 里该顶点的值，
`ix / iy` 取 `V[t] + inward` 的坐标。`mode="ordered"`。

`n` 是**子片数上限**（<= 0 为全部）：按提交顺序整面片地取，累计子片数达到 n 就停；
面片信息与顶点流都只导出这一段前缀。小规模测试用它把仿真压到几拍。

四个 800x600 机位的用例登记在文件末尾；`python -m tools.rtl_sim --list` 能看到。
"""

from __future__ import annotations

import numpy as np

from tools.rtl import cases_stitch_dir as _sd
from tools.rtl.cases import CASES, Case, Stream
from tools.rtl.vec import Field

WIDTH, HEIGHT = 800, 600
G_Q4 = 64

_SOURCE_PI = ("tools.rtl.cases_edge_capture（stitch_stream.edge_table 的边号 / 方向位 / "
              "使用计数，按 depth_bucket_order 提交）")
_SOURCE_IN = ("tools.rtl.cases_assemble._vertex_stream（prep 的顶点 + prep.vnx / vny / vnz）")
_SOURCE_OUT = ("tools.rtl.cases_stitch_dir.events_from_prep 的 PIECE / PATCH_DONE + "
               "stitch_stream._sub_edge_piece 的 V[t] / inward")

PI_FIELDS = [
    Field("pid", 14, False),
    Field("eid0", 16, False),
    Field("eid1", 16, False),
    Field("eid2", 16, False),
    Field("eid3", 16, False),
    Field("flip", 4, False),
    Field("count0", 3, False),
    Field("count1", 3, False),
    Field("count2", 3, False),
    Field("count3", 3, False),
]

IN_FIELDS = [
    Field("pid", 14, False),
    Field("ku", 3, False), Field("kv", 3, False),
    Field("su", 4, False), Field("sv", 4, False),
    Field("iu", 8, False), Field("iv", 8, False),
    Field("ju", 5, False), Field("jv", 5, False),
    Field("x", 20, True), Field("y", 20, True),
    Field("d", 28, False),
    Field("dvalid", 1, False),
    Field("n", 48, False),
]

# 一条输出记录：rec 2 + 事件字段（与 sru_stitch_dir 的输入事件同序）+ t 5 + 顶点字段。
# 一种记录里用不到的字段 DUT 输出 0。
OUT_FIELDS = [
    Field("rec", 2, False),
    # PIECE / PATCH_DONE 事件
    Field("ev", 2, False),
    Field("kind", 1, False),
    Field("key", 21, False),
    Field("orig", 14, False),
    Field("hi", 1, False),
    Field("count", 3, False),
    Field("n", 6, False),
    Field("num0", 13, False),
    Field("e", 14, False),
    Field("flip", 1, False),
    Field("key0", 16, False),
    Field("key1", 16, False),
    Field("key2", 16, False),
    Field("key3", 16, False),
    Field("count0", 3, False),
    Field("count1", 3, False),
    Field("count2", 3, False),
    Field("count3", 3, False),
    # 顶点记录
    Field("t", 5, False),
    Field("dvalid", 1, False),
    Field("nz", 16, True), Field("ny", 16, True), Field("nx", 16, True),
    Field("v", 32, True), Field("u", 32, True),
    Field("d", 28, False),
    Field("iy", 20, True), Field("ix", 20, True),
    Field("y", 20, True), Field("x", 20, True),
]

_OUT_COLS = [f.name for f in OUT_FIELDS]
_PI_COLS = [f.name for f in PI_FIELDS]
_IN_COLS = [f.name for f in IN_FIELDS]

_SOURCES = [
    "rtl/tb/common/tb_clkrst.sv",
    "rtl/tb/common/vec_source.sv",
    "rtl/tb/common/vec_sink.sv",
    "rtl/src/stitch/sru_edge_capture.sv",
    "rtl/tb/stitch/tb_edge_capture.sv",
]

EV_PIECE = _sd.EV_PIECE
EV_PATCH_DONE = _sd.EV_PATCH_DONE

_SLOT = 4


# --------------------------------------------------------------------------- 场景


def _scenes():
    from sru.scene.scenes import teapot, torus

    return [
        ("teapot", teapot, (0.0, 2.2, 4.0), (0.0, 0.0, 0.0)),
        ("torus", torus, (0.0, 2.2, 4.0), (0.0, 0.0, 0.0)),
        ("teapot_close", teapot, (0.0, 1.2, 2.0), (0.0, 0.0, 0.0)),
        ("torus_inside", torus, (1.0, 0.15, 0.0), (0.0, 0.0, 1.0)),
    ]


def _scene_prep(scene_fn, eye, target, width, height):
    """一个机位的 `prep`、提交顺序、邻接表。"""
    from sru.core import fill, golden, quantize, stitch_stream
    from sru.scene.raster import Camera, look_at

    cam = Camera(width=width, height=height, view=look_at(eye, target))
    ctrl_q, index, basis = quantize.quantize_scene(scene_fn())
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    order = golden.depth_bucket_order(ctrl_q, index, cam_q)
    prep = fill.prepare(ctrl_q, index, basis, cam_q,
                        fill.density_from_g(G_Q4), order=order)
    table = stitch_stream.edge_table(prep.pc_all)
    return prep, order, table


def _chosen_patches(prep, order, limit: int):
    """按提交顺序整面片地取前缀；limit <= 0 取全部。返回 (patch 列表, 子片数)。"""
    subs_per = {}
    for s in prep.subs:
        o = int(s["orig"])
        subs_per[o] = subs_per.get(o, 0) + 1
    total_patches = len(order)
    chosen = []
    total = 0
    for k, o in enumerate(order):
        chosen.append(int(o))
        total += subs_per.get(int(o), 0)
        if limit > 0 and total >= limit:
            break
    if len(chosen) > total_patches:
        chosen = chosen[:total_patches]
    return chosen, total


# --------------------------------------------------------------------------- 导出


def build_streams(scene_name: str, eye, target, width: int = WIDTH,
                  height: int = HEIGHT, limit: int = 0, label: str = ""):
    """一个机位的 (输入流列表, 期望输出流, 统计)。测试也直接调用它。"""
    from sru.core import golden, stitch_stream

    scene_fn = {name: fn for name, fn, _e, _t in _scenes()}[scene_name]
    prep, order, table = _scene_prep(scene_fn, eye, target, width, height)
    chosen, n_subs = _chosen_patches(prep, order, limit)
    subs = prep.subs[:n_subs]

    # 子片前缀必须正好是这些面片的全部子片（prepare(order=...) 把同一面片的子片排在一起）
    expect_orig = {o for o in chosen if bool(prep.accepted[o])}
    got_orig = {int(s["orig"]) for s in subs}
    if got_orig != expect_orig:
        raise ValueError("prep.subs 的前缀与所选面片不一致："
                         f"多 {sorted(got_orig - expect_orig)[:5]}，"
                         f"少 {sorted(expect_orig - got_orig)[:5]}")

    # ---- 事件前缀：events_from_prep 的前 len(chosen) 个面片 ----
    events, ranks = _sd.events_from_prep(prep, table, order)
    k = len(chosen)
    n_pd_seen = 0
    cut = len(events)
    for i, ev in enumerate(events):
        if ev.ev == EV_PATCH_DONE:
            n_pd_seen += 1
            if n_pd_seen == k:
                cut = i + 1
                break
    if n_pd_seen != k:
        raise ValueError(f"events_from_prep 里只有 {n_pd_seen} 个 PATCH_DONE，"
                         f"要 {k} 个")
    events = events[:cut]
    ranks = ranks[:cut]
    for ev, r in zip(events, ranks):
        if ev.ev == EV_PIECE and not (0 <= int(r) < n_subs):
            raise ValueError(f"事件前缀里的子片下标 {r} 不在前 {n_subs} 个子片里")

    # ---- 输入：pi ----
    ecnt = np.asarray(table["edge_count"], dtype=np.int64)
    pi_cols = {name: [] for name in _PI_COLS}
    for o in chosen:
        pi_cols["pid"].append(o)
        for s in range(_SLOT):
            pi_cols[f"eid{s}"].append(int(table["edge_id"][o, s]))
            pi_cols[f"count{s}"].append(min(int(ecnt[int(table["edge_id"][o, s])]), 7))
        pi_cols["flip"].append(int(sum(int(bool(table["edge_flip"][o, s])) << s
                                    for s in range(_SLOT))))

    # ---- 输入：顶点流 ----
    vx = np.asarray(prep.vx, dtype=np.int64)
    vy = np.asarray(prep.vy, dtype=np.int64)
    vd = np.asarray(prep.vd, dtype=np.int64)
    vu = np.asarray(prep.vu, dtype=np.int64)
    vv = np.asarray(prep.vv, dtype=np.int64)
    vnx = np.asarray(prep.vnx, dtype=np.int64)
    vny = np.asarray(prep.vny, dtype=np.int64)
    vnz = np.asarray(prep.vnz, dtype=np.int64)

    if vd.size:
        lo_d, hi_d = int(vd.min()), int(vd.max())
        if lo_d < 0 or hi_d >= (1 << 28):
            raise ValueError(f"顶点深度超出 28 位无符号 [{lo_d}, {hi_d}]")
    for name, col in (("x", vx), ("y", vy), ("nx", vnx), ("ny", vny), ("nz", vnz)):
        bits = 20 if name in ("x", "y") else 16
        if col.size:
            lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
            if int(col.min()) < lo or int(col.max()) > hi:
                raise ValueError(f"顶点 {name} 超出 {bits} 位有符号范围")

    dnear = int(prep.cam.near) << 4
    dmax = 1 << golden.RECIP_INPUT_MAX_BITS
    dvalid = ((vd > dnear) & (vd < dmax)).astype(np.int64)

    in_cols = {name: [] for name in _IN_COLS}
    for s in subs:
        nu, nv = 1 << int(s["ku"]), 1 << int(s["kv"])
        nu1 = int(s["nu1"])
        jj = np.repeat(np.arange(nv + 1, dtype=np.int64), nu + 1)
        ii = np.tile(np.arange(nu + 1, dtype=np.int64), nv + 1)
        vidx = int(s["vbase"]) + jj * nu1 + ii
        n48 = ((vnz[vidx] & 0xFFFF) << 32) | ((vny[vidx] & 0xFFFF) << 16) \
            | (vnx[vidx] & 0xFFFF)
        in_cols["pid"].append(np.full(vidx.size, int(s["orig"]), dtype=np.int64))
        for name, val in (("ku", s["ku"]), ("kv", s["kv"]), ("su", s["su"]),
                          ("sv", s["sv"]), ("iu", s["iu"]), ("iv", s["iv"])):
            in_cols[name].append(np.full(vidx.size, int(val), dtype=np.int64))
        in_cols["ju"].append(ii)
        in_cols["jv"].append(jj)
        in_cols["x"].append(vx[vidx])
        in_cols["y"].append(vy[vidx])
        in_cols["d"].append(vd[vidx])
        in_cols["dvalid"].append(dvalid[vidx])
        in_cols["n"].append(n48)
    in_cols = {name: (np.concatenate(v) if v else np.zeros(0, dtype=np.int64))
               for name, v in in_cols.items()}

    # ---- 期望输出 ----
    out = {name: [] for name in _OUT_COLS}

    def emit_event(ev):
        out["rec"].append(2 if ev.ev == EV_PATCH_DONE else 0)
        out["ev"].append(int(ev.ev))
        out["kind"].append(int(ev.kind))
        out["key"].append(int(ev.key))
        out["orig"].append(int(ev.orig))
        out["hi"].append(int(ev.hi))
        out["count"].append(int(ev.count))
        out["n"].append(int(ev.n))
        out["num0"].append(int(ev.num0))
        out["e"].append(int(ev.e))
        out["flip"].append(int(ev.flip))
        out["key0"].append(int(ev.key0))
        out["key1"].append(int(ev.key1))
        out["key2"].append(int(ev.key2))
        out["key3"].append(int(ev.key3))
        out["count0"].append(int(ev.count0))
        out["count1"].append(int(ev.count1))
        out["count2"].append(int(ev.count2))
        out["count3"].append(int(ev.count3))
        out["t"].append(0)
        for name in ("dvalid", "nz", "ny", "nx", "v", "u", "d",
                     "iy", "ix", "y", "x"):
            out[name].append(0)

    side_of: dict[int, int] = {}
    n_piece = 0
    n_vert = 0
    n_pd = 0
    n_flip = 0
    n_line = 0
    for ev, rank in zip(events, ranks):
        if ev.ev == EV_PATCH_DONE:
            emit_event(ev)
            n_pd += 1
            continue
        rank = int(rank)
        side = side_of.get(rank, 0)
        side_of[rank] = side + 1
        if side >= _SLOT:
            raise ValueError(f"子片 {rank} 的接口片超过 4 个")
        p = stitch_stream._sub_edge_piece(prep.subs[rank], rank, side, table)
        if int(p["n"]) != int(ev.n) or int(p["num0"]) != int(ev.num0) \
                or int(p["E"]) != int(ev.e) or int(p["kind"]) != int(ev.kind) \
                or int(p["flip"]) != int(ev.flip) or int(p["hi"]) != int(ev.hi):
            raise ValueError(f"子片 {rank} 边 {side}：events_from_prep 与 "
                             f"_sub_edge_piece 不一致")
        emit_event(ev)
        n_piece += 1
        n_flip += int(ev.flip)
        n_line += int(ev.kind)
        for t in range(int(p["n"]) + 1):
            V = int(p["Vs"]) + t * int(p["Vstep"])
            I = V + int(p["inward"])
            out["rec"].append(1)
            for name in ("ev", "kind", "key", "orig", "hi", "count", "n",
                         "num0", "e", "flip", "key0", "key1", "key2", "key3",
                         "count0", "count1", "count2", "count3"):
                out[name].append(0)
            out["t"].append(t)
            out["dvalid"].append(int(dvalid[V]))
            out["nz"].append(int(vnz[V]))
            out["ny"].append(int(vny[V]))
            out["nx"].append(int(vnx[V]))
            out["v"].append(int(vv[V]))
            out["u"].append(int(vu[V]))
            out["d"].append(int(vd[V]))
            out["iy"].append(int(vy[I]))
            out["ix"].append(int(vx[I]))
            out["y"].append(int(vy[V]))
            out["x"].append(int(vx[V]))
            n_vert += 1

    out = {name: np.asarray(v, dtype=np.int64) for name, v in out.items()}
    pi_cols = {name: np.asarray(v, dtype=np.int64) for name, v in pi_cols.items()}

    n_cull = sum(1 for o in chosen if not bool(prep.accepted[o]))
    stats = {
        "scene": scene_name,
        "patches": len(chosen),
        "patches_total": len(order),
        "subs": len(subs),
        "pieces": n_piece,
        "verts": n_vert,
        "pds": n_pd,
        "culled_pds": n_cull,
        "flip_edges": n_flip,
        "lines": n_line,
        "records": int(out["rec"].size),
        "verts_in": int(in_cols["pid"].size),
    }
    tag = label or scene_name
    print(f"{tag} 向量：面片 {len(chosen)}/{len(order)}（被剔除 {n_cull}），"
          f"子片 {len(subs)}，输入顶点 {stats['verts_in']}；"
          f"接口片 {n_piece}（方向位 1 的面片边界 {n_flip}、片内线 {n_line}），"
          f"顶点记录 {n_vert}，PATCH_DONE {n_pd}（其中被剔除面片 {n_cull}），"
          f"输出记录 {stats['records']}", flush=True)

    in_streams = [
        Stream(arg="pi", fields=list(PI_FIELDS), columns=pi_cols, source=_SOURCE_PI),
        Stream(arg="in", fields=list(IN_FIELDS), columns=in_cols, source=_SOURCE_IN),
    ]
    out_stream = Stream(arg="out", fields=list(OUT_FIELDS), columns=out,
                        source=_SOURCE_OUT, mode="ordered")
    return in_streams, [out_stream], stats


def _export_for(scene_name: str, eye, target, label: str):
    def _run(params: dict):
        n = int(params["n"])
        if n < 0:
            raise ValueError(f"n 不能为负：{n}")
        return build_streams(scene_name, eye, target, WIDTH, HEIGHT, n, label)[:2]
    return _run


for _name, _scene, _eye, _target in _scenes():
    CASES[f"edge_capture_{_name}"] = Case(
        name=f"edge_capture_{_name}",
        top="tb_edge_capture",
        sources=list(_SOURCES),
        export=_export_for(_name, _eye, _target, f"edge_capture_{_name}"),
        default_n=0,
    )
