#!/usr/bin/env python
"""缝合单元顶层 `sru_stitch`（顶点流 → 缝合三角形流）的仿真用例。

输入与 `sru_edge_capture` 完全相同（面片信息 `pi` + 顶点流 `in`），直接复用
`tools.rtl.cases_edge_capture.build_streams` 的导出；输出是这一帧的全部缝合三角形，
每个一条，格式与微四边形的 `sru_quad_front` 输出相同（角点 k 在 `[k*W +: W]`，
角点顺序 `{apex, a, b, apex}`）。

期望值的来源：

- 同一份 `prep` 与边表调 `sru.core.stitch_stream.build_stream(prep, table)`，它追加到
  `prep.q0/q1/q2/qpatch/qlocal` 的就是要输出的三角形集合（`q0 = q3 = apex`、
  `q1 = a`、`q2 = b`、`qpad = 1`）。
- 每个三角形的 `corner` 由金模型的发射记录给出：`_pair_stats` 返回的四个数组是
  「全部扇形在前、全部角落在后」，每个配对的最后 `corner_triangles` 条是角落三角形
  （与 `tools/rtl/cases_stitch.py` 的取法相同）。这里给 `_pair_stats` 包一层截获
  每一对，再按 `build_stream` 的追加顺序展开；展开结果与 `prep` 追加的数组逐位对账。
- 顶点数据取 `prep.vx / vy / vd / vu / vv / vnx / vny / vnz`，`dvalid` 照
  `tools.rtl.cases_edge_capture` 的 vertex 级判据（`dnear < d_q < 2^28`）。
- `pid` = 细侧接口片的原始面片号、`local` = `qlocal`、`pad` = 1。

三角形的提交顺序与整帧算法不同（流式模型按接口片到达顺序出），所以期望流用
`mode="sorted"`：整条记录排序后比较。

四个 800x600 机位（按 `depth_bucket_order` 提交）的三角形数：茶壶 415、圆环 332、
近景茶壶 981、圆环内部 415。

跑法：

    python -m tools.rtl_sim stitch_top_teapot
    python -m tools.rtl_sim stitch_top_torus --bp 80 --seed 3
    python -m tools.rtl_sim stitch_top_teapot --corrupt --no-sim
"""

from __future__ import annotations

import copy

import numpy as np

from tools.rtl import cases_edge_capture as _ec
from tools.rtl.cases import CASES, Case, Stream
from tools.rtl.vec import Field

WIDTH, HEIGHT = 800, 600

_SOURCE_IN = ("tools.rtl.cases_edge_capture.build_streams（sru_edge_capture 的 pi / in 两路，"
              "按 depth_bucket_order 提交）")
_SOURCE_OUT = ("sru.core.stitch_stream.build_stream 追加的三角形 + _pair_stats 的角落记录"
               "+ prep 的顶点数据")

# 一条输出记录：keep、四个角点的 x / y / d / u / v / 法线、pid、local、corner、pad。
OUT_FIELDS = [
    Field("keep", 1, False),
    Field("x0", 20, True), Field("x1", 20, True), Field("x2", 20, True), Field("x3", 20, True),
    Field("y0", 20, True), Field("y1", 20, True), Field("y2", 20, True), Field("y3", 20, True),
    Field("d0", 28, False), Field("d1", 28, False), Field("d2", 28, False), Field("d3", 28, False),
    Field("u0", 32, False), Field("u1", 32, False), Field("u2", 32, False), Field("u3", 32, False),
    Field("v0", 32, False), Field("v1", 32, False), Field("v2", 32, False), Field("v3", 32, False),
    Field("n0", 48, False), Field("n1", 48, False), Field("n2", 48, False), Field("n3", 48, False),
    Field("pid", 14, False),
    Field("local", 8, False),
    Field("corner", 1, False),
    Field("pad", 1, False),
]

_OUT_COLS = [f.name for f in OUT_FIELDS]

_SOURCES = [
    "rtl/tb/tb_clkrst.sv",
    "rtl/tb/vec_source.sv",
    "rtl/tb/vec_sink.sv",
    "rtl/src/sru_edge_capture.sv",
    "rtl/src/sru_stitch_dir.sv",
    "rtl/src/sru_stitch_pair.sv",
    "rtl/src/sru_stitch.sv",
    "rtl/tb/tb_stitch_top.sv",
]


# --------------------------------------------------------------------------- 场景


def _scenes():
    """四个 800x600 机位（与 cases_edge_capture 的取法相同）。"""
    return [(name, eye, target) for name, _fn, eye, target in _ec._scenes()]


def _scene_fn(scene_name: str):
    for name, fn, _eye, _target in _ec._scenes():
        if name == scene_name:
            return fn
    raise ValueError(f"没有这个场景：{scene_name}")


# --------------------------------------------------------------------------- 期望值


def _golden(prep, table):
    """跑一遍 `build_stream`，返回 (三角形行, 统计)。

    三角形行：(apex, a, b, patch, local, corner)，顺序 = `build_stream` 追加的顺序。
    """
    from sru.core import stitch_stream

    pairs: list = []
    orig = stitch_stream._pair_stats

    def hook(pa, pb, vx, vy):
        res = orig(pa, pb, vx, vy)
        pairs.append((pa, pb, res))
        return res

    stitch_stream._pair_stats = hook
    try:
        gstats = stitch_stream.build_stream(prep, table)
    finally:
        stitch_stream._pair_stats = orig

    rows: list = []
    for pa, pb, res in pairs:
        ap, aa, ab, loc, st = res
        if ap is None or int(np.asarray(ap).size) == 0:
            continue
        ap = np.asarray(ap, dtype=np.int64)
        aa = np.asarray(aa, dtype=np.int64)
        ab = np.asarray(ab, dtype=np.int64)
        loc = np.asarray(loc, dtype=np.int64)
        n_corner = int(st.get("corner_triangles", 0))
        fine_is_a = ((int(pa["E"]) > int(pb["E"])) or
                     ((int(pa["E"]) == int(pb["E"])) and
                      int(pa["rank"]) < int(pb["rank"])))
        fine = pa if fine_is_a else pb
        n = int(ap.size)
        for i in range(n):
            rows.append((int(ap[i]), int(aa[i]), int(ab[i]), int(fine["orig"]),
                         int(loc[i]), 1 if i >= n - n_corner else 0))

    n_tri = int(gstats["triangles"])
    if n_tri:
        want = {
            "q0": prep.q0[-n_tri:], "q1": prep.q1[-n_tri:],
            "q2": prep.q2[-n_tri:], "qlocal": prep.qlocal[-n_tri:],
            "qpatch": prep.qpatch[-n_tri:],
        }
        got = {
            "q0": np.array([r[0] for r in rows], dtype=np.int64),
            "q1": np.array([r[1] for r in rows], dtype=np.int64),
            "q2": np.array([r[2] for r in rows], dtype=np.int64),
            "qlocal": np.array([r[4] for r in rows], dtype=np.int64),
            "qpatch": np.array([r[3] for r in rows], dtype=np.int64),
        }
        for key in want:
            if not np.array_equal(want[key], got[key]):
                raise AssertionError(f"截获的三角形与 build_stream 追加的 {key} 不一致")
    elif rows:
        raise AssertionError("build_stream 没出三角形，但截到了记录")
    return rows, gstats, len(pairs)


def _rows_to_columns(rows, prep):
    """三角形行 → 输出记录的各列（整批向量化）。"""
    from sru.core import golden

    n = len(rows)
    cols = {name: np.zeros(n, dtype=np.int64) for name in _OUT_COLS}
    if n == 0:
        return cols

    arr = np.array(rows, dtype=np.int64)
    apex, a, b, patch, loc, corner = (arr[:, i] for i in range(6))

    vx = np.asarray(prep.vx, dtype=np.int64)
    vy = np.asarray(prep.vy, dtype=np.int64)
    vd = np.asarray(prep.vd, dtype=np.int64)
    vu = np.asarray(prep.vu, dtype=np.int64)
    vv = np.asarray(prep.vv, dtype=np.int64)
    vnx = np.asarray(prep.vnx, dtype=np.int64)
    vny = np.asarray(prep.vny, dtype=np.int64)
    vnz = np.asarray(prep.vnz, dtype=np.int64)

    n48 = (((vnz & 0xFFFF) << 32) | ((vny & 0xFFFF) << 16) | (vnx & 0xFFFF))
    dnear = int(prep.cam.near) << 4
    dmax = 1 << golden.RECIP_INPUT_MAX_BITS
    dvalid = (vd > dnear) & (vd < dmax)

    for k, vi in enumerate((apex, a, b, apex)):
        cols[f"x{k}"] = vx[vi]
        cols[f"y{k}"] = vy[vi]
        cols[f"d{k}"] = vd[vi]
        cols[f"u{k}"] = vu[vi]
        cols[f"v{k}"] = vv[vi]
        cols[f"n{k}"] = n48[vi]

    cols["keep"] = (dvalid[apex] & dvalid[a] & dvalid[b]).astype(np.int64)
    cols["pid"] = patch
    cols["local"] = loc
    cols["corner"] = corner
    cols["pad"] = np.ones(n, dtype=np.int64)
    return cols


# --------------------------------------------------------------------------- 导出


def build_streams(scene_name: str, eye, target, width: int = WIDTH,
                  height: int = HEIGHT, limit: int = 0, label: str = ""):
    """一个机位的 (输入流列表, 期望输出流, 统计)。测试也直接调用它。

    `limit` 与 `cases_edge_capture.build_streams` 相同：按提交顺序整面片地取前若干
    个子片（<= 0 取全部），输入与期望都只导出这一段前缀。
    """
    if limit < 0:
        raise ValueError(f"limit 不能为负：{limit}")
    scene_fn = _scene_fn(scene_name)

    # 输入两路直接复用边截取单元的导出函数（同一份 pi / in）
    in_streams, _ec_outs, ec_stats = _ec.build_streams(
        scene_name, eye, target, width, height, limit, label)

    # 期望：同一份 prep + 边表，按同样的子片前缀跑流式缝合
    prep, order, table = _ec._scene_prep(scene_fn, eye, target, width, height)
    chosen, n_subs = _ec._chosen_patches(prep, order, limit)
    if n_subs != ec_stats["subs"]:
        raise AssertionError(f"子片前缀 {n_subs} 与边截取用例的 {ec_stats['subs']} 不一致")

    p2 = copy.copy(prep)
    p2.subs = prep.subs[:n_subs]
    rows, gstats, n_pairs = _golden(p2, table)
    cols = _rows_to_columns(rows, prep)

    n_tri = int(gstats["triangles"])
    if len(rows) != n_tri:
        raise AssertionError(f"截获 {len(rows)} 个三角形，build_stream 说 {n_tri} 个")

    n_corner = int(cols["corner"].sum()) if n_tri else 0
    n_keep0 = int((cols["keep"] == 0).sum()) if n_tri else 0

    tag = label or scene_name
    print(f"{tag} 向量：面片 {len(chosen)}（子片 {n_subs}），配对 {n_pairs}，"
          f"缝合三角形 {n_tri}（角落 {n_corner}，keep = 0 的 {n_keep0}），"
          f"输入顶点 {ec_stats['verts_in']}，接口片 {ec_stats['pieces']}，"
          f"输出记录 {n_tri}", flush=True)

    out_stream = Stream(arg="out", fields=list(OUT_FIELDS), columns=cols,
                        source=_SOURCE_OUT, mode="sorted")
    stats = {
        "scene": scene_name,
        "patches": len(chosen),
        "subs": n_subs,
        "pieces": ec_stats["pieces"],
        "verts_in": ec_stats["verts_in"],
        "pairs": n_pairs,
        "triangles": n_tri,
        "corners": n_corner,
        "keep0": n_keep0,
        "records": n_tri,
    }
    return in_streams, [out_stream], stats


def _export_for(scene_name: str, eye, target, label: str):
    def _run(params: dict):
        n = int(params["n"])
        if n < 0:
            raise ValueError(f"n 不能为负：{n}")
        ins, outs, _stats = build_streams(scene_name, eye, target,
                                          WIDTH, HEIGHT, n, label)
        return ins, outs
    return _run


# --------------------------------------------------------------------------- 登记

for _name, _eye, _target in _scenes():
    CASES[f"stitch_top_{_name}"] = Case(
        name=f"stitch_top_{_name}",
        top="tb_stitch_top",
        sources=list(_SOURCES),
        export=_export_for(_name, _eye, _target, f"stitch_top_{_name}"),
        default_n=0,
    )
