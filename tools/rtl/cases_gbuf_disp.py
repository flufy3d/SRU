#!/usr/bin/env python
"""正式资产带顶点位移的整帧用例：`sru_gbuf_pipe` 的 cfg_disp_en = 1。

根面片是资产的模板控制点经 `golden.apply_stencils` 算出的每片 16 个 Bézier 控制点
（cfg_bspline = 0），视图变换后按 `golden.depth_bucket_order` 提交；邻接表字段来自
`stitch_stream.edge_table`，与带缝合的用例相同。测试平台 `tb_gbuf_pipe_disp`
（STITCH_EN = 1、DISP_EN = 1）内带 DDR 读口模型，映像与三个地址由 cfg / img 两条
流给出。

期望帧：参数模式（不传 `color_map`）、带缝合、**不做属主复制**的金模型：

    fill._shared_edge_stitch_positions 临时换成返回 {} 的函数
    prep = fill.prepare(..., order=order, **render_kwargs(asset, disp_map=dm))
    fill.stitch_prepared(prep)
    frame = fill.render_prepared(prep, "exact_interp", "interp")

的 `depth + gbuffer`。`gbuf_owner_*` 三个用例打开属主复制（cfg 流的 owner_en = 1），期望就是金模型的正式帧，
不替换任何函数；`gbuf_disp_*` 保留「关掉属主复制」的对照，临时替换只在导出函数里做，用完换回。

`n` 是面片数上限（取面片号 0 .. n-1，<= 0 为全部 16 128 片），默认 0。金模型与向量
用同一批面片；映像始终是整份资产的。三个机位：

    gbuf_disp_upper   upper  机位（半身）
    gbuf_disp_face    face   机位（脸）
    gbuf_disp_full    full   机位（全身）

需要 `tmp/m41_shade.sru`；没有就报错，不导出。

跑法：

    python -m tools.rtl_sim gbuf_disp_face --n 300
    python -m tools.rtl_sim gbuf_disp_upper --n 600
    python -m tools.rtl_sim gbuf_disp_face
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tools.rtl.cases import CASES, Case, Stream
from tools.rtl.cases_depth import G_Q4, HEIGHT, NPIX, WIDTH
from tools.rtl.cases_gbuf_pipe import (GBUF_IN_FIELDS_STITCH, _frame_columns,
                                       _gbuf_streams, _SOURCES)
from tools.rtl.cases_vertex_disp import ASSET_BASE, _image_words
from tools.rtl.vec import Field

REPO = Path(__file__).resolve().parents[2]
ASSET = REPO / "tmp" / "m41_shade.sru"

CFG_FIELDS = [
    Field("disp_en", 1, False),
    Field("tex_base", 25, False),
    Field("dir_words", 25, False),
    Field("bnd_base", 25, False),
    Field("owner_en", 1, False),
    Field("color_en", 1, False),
]

IMG_FIELDS = [
    Field("data", 512, False),
]

# 配置记录的布局写死在 rtl/tb/top/tb_gbuf_pipe.sv 里（测试平台不 include 这两个生成的头，
# 别的 gbuf 用例没有它们）；tests/test_rtl_gbuf_disp.py 核对这里的 LSB 常数。
CFG_RECORD_BYTES = 16
CFG_LSB = {"disp_en": 120, "tex_base": 88, "dir_words": 56, "bnd_base": 24,
           "owner_en": 16, "color_en": 8}

_SOURCE_CFG = ("sru.asset.ddrimage.build_image(...)[1] 的 base / dir_words / "
               "base + bnd_word0")
_SOURCE_IMG = "sru.asset.ddrimage.build_image 的映像按 512 位字拆开"
_SOURCE_IN = ("tools.rtl.cases_gbuf_disp（golden.apply_stencils 的每片 16 个 Bézier "
              "控制点，视图变换，按 depth_bucket_order 提交，邻接表来自 "
              "stitch_stream.edge_table）")
_SOURCE_OUT = ("sru.core.fill.prepare（关掉属主复制）+ stitch_prepared + "
               "render_prepared（位移后的 depth + gbuffer）")


def _gbuf_disp_scene(params: dict, label: str, camera_name: str, owner: bool = False,
                     color: bool = False) -> dict:
    """一个机位的金模型帧与导出要用的中间量（`_gbuf_disp_export` 与端到端用例共用）。

    只算金模型：根面片、提交顺序、带缝合 / 属主复制 / 颜色模式的帧，以及每像素的
    (filled, depth, word)。不构造数据流，也不打印。
    """
    from sru.asset.format import read_sru
    from sru.asset.textures import dense_disp, render_kwargs
    from sru.core import fill, golden, quantize, xp
    from tools import evaluate_bake as E

    n = int(params["n"])
    seed = int(params["seed"])
    if n < 0:
        raise ValueError(f"n 不能为负：{n}")
    if not ASSET.is_file():
        raise ValueError(
            f"{label} 需要正式资产 {ASSET.relative_to(REPO).as_posix()}"
            f"（仓库根的 tmp/m41_shade.sru）；没有这个文件就无法导出该用例")

    xp.set_backend("cpu")
    asset = read_sru(ASSET)

    # 根面片：模板控制点 → 每片 16 个 Q12 Bézier 控制点。
    ti, tw, _k = golden.build_stencil_terms(
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights)
    ctrl = np.asarray(xp.asnumpy(golden.apply_stencils(
        np.asarray(asset.control_points, dtype=np.int64), ti, tw,
        frac_bits=int(asset.stencil_frac_bits))), dtype=np.int64).reshape(-1, 3)
    if ctrl.shape[0] % 16 != 0:
        raise ValueError(f"控制点行数 {ctrl.shape[0]} 不是 16 的倍数")
    total_roots = ctrl.shape[0] // 16
    index = np.arange(ctrl.shape[0], dtype=np.int64).reshape(total_roots, 4, 4)

    cam = E.make_camera(camera_name, WIDTH, HEIGHT)
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    ctrl_view = golden.view_transform(ctrl, np.asarray(cam_q.view))
    if ctrl_view.min() < -(1 << 31) or ctrl_view.max() > (1 << 31) - 1:
        raise ValueError(f"{label}：视图空间控制点超出 32 位有符号范围")

    count = total_roots if n <= 0 else min(n, total_roots)
    if count <= 0:
        raise ValueError(f"{label}：面片数 {count} 必须 >= 1")
    patch_index = index[:count]

    # 提交顺序：与金模型 `golden.depth_bucket_order` 逐位相同（同桶按面片号升序）。
    order = np.asarray(golden.depth_bucket_order(ctrl, patch_index, cam_q),
                       dtype=np.int64)
    if order.size != count or np.unique(order).size != count:
        raise ValueError(f"{label}：depth_bucket_order 不是 {count} 个面片的排列")
    pids_in = order.copy()
    pcs_in = np.ascontiguousarray(ctrl_view[patch_index[order]], dtype=np.int64)

    # 期望帧：参数模式、带缝合、不做属主复制（RTL 还没做，见文件头）。
    dm = dense_disp(asset)
    kw = render_kwargs(asset, disp_map=dm)
    if color:
        # 颜色模式：G-buffer 低 16 位是 RGB565（与 lighting.render_lit 的传法相同）
        from sru.asset.textures import dense_maps
        kw["color_map"] = dense_maps(asset)[1]
    orig_owner = fill._shared_edge_stitch_positions
    if not owner:
        fill._shared_edge_stitch_positions = lambda prep, de: {}
    try:
        prep = fill.prepare(ctrl, patch_index, "bezier", cam_q,
                            fill.density_from_g(G_Q4), order=order, **kw)
        st = fill.stitch_prepared(prep)
        frame = fill.render_prepared(prep, "exact_interp", "interp")
    finally:
        fill._shared_edge_stitch_positions = orig_owner

    where = f"{label}（{camera_name} 机位）"
    filled, depth, word = _frame_columns(where, frame, allow_empty=True)

    return {
        "asset": asset, "cam": cam, "cam_q": cam_q, "ctrl": ctrl,
        "ctrl_view": ctrl_view, "total_roots": total_roots, "count": count,
        "order": order, "pids_in": pids_in, "pcs_in": pcs_in,
        "prep": prep, "st": st, "frame": frame, "kw": kw, "dm": dm,
        "filled": filled, "depth": depth, "word": word,
        "where": where, "camera_name": camera_name, "seed": seed,
        "label": label,
    }


def _gbuf_disp_streams(sc: dict, owner: bool = False, color: bool = False,
                       lanes: int = 0):
    """一个机位的输入流（cfg / img / lut / rlut / cam / in）与期望输出流（out）。

    `sc` 来自 `_gbuf_disp_scene`；同一份 `sc` 也给端到端用例复用，保证期望帧与
    这片 G-buffer 是同一个。
    """
    from sru.asset.ddrimage import build_image
    from sru.core import golden, stitch_stream

    label = sc["label"]
    asset, cam_q, prep, st, frame = (sc["asset"], sc["cam_q"], sc["prep"],
                                     sc["st"], sc["frame"])
    pids_in, pcs_in = sc["pids_in"], sc["pcs_in"]
    filled, depth, word, where = (sc["filled"], sc["depth"], sc["word"],
                                  sc["where"])
    count, seed = sc["count"], sc["seed"]

    writes = int(frame.stats.get("writes", 0))
    cycles = golden.frame_cycles({"samples": prep.n_vertices,
                                  "quads": prep.n_quads,
                                  "seam_quads": int(st["triangles"]),
                                  "writes": writes,
                                  "lanes": int(lanes)})
    lane_note = f"，{lanes} 路（周期模型与路数无关）" if lanes else ""
    print(f"{label} 向量：{sc['camera_name']} 机位 {WIDTH}x{HEIGHT}，"
          f"根面片 {count} / {sc['total_roots']}，被接受 {int(prep.accepted.sum())}，"
          f"子片 {len(prep.subs)}，顶点 {prep.n_vertices}，四边形 {prep.n_quads}，"
          f"缝合三角形 {int(st['triangles'])}，覆盖像素 {int(filled.sum())} / {NPIX}，"
          f"写入 {writes}，金模型周期 {cycles}{lane_note}（seed={seed}）", flush=True)
    if int(filled.sum()) == 0:
        print(f"  注意：前 {count} 片面片号 0..{count - 1} 在 {sc['camera_name']} 机位"
              f"全部被剔除，期望帧是空的", flush=True)

    # 邻接表：与带缝合的用例相同（按提交后的顺序取）。
    table = stitch_stream.edge_table(prep.pc_all)
    ecnt = np.asarray(table["edge_count"], dtype=np.int64)
    eids = np.asarray(table["edge_id"], dtype=np.int64)
    eflip = np.asarray(table["edge_flip"], dtype=bool)
    in_extra = {}
    for s in range(4):
        e = eids[pids_in, s]
        in_extra[f"eid{s}"] = e
        in_extra[f"count{s}"] = np.minimum(ecnt[e], 7)
    in_extra["flip"] = np.sum(eflip[pids_in].astype(np.int64)
                              << np.arange(4, dtype=np.int64), axis=1)

    # 映像：整份资产，按 512 位字拆成 img 流；cfg 流给三个地址与 disp_en。
    image, meta = build_image(asset, base=ASSET_BASE)
    cfg_stream = Stream(
        arg="cfg",
        fields=list(CFG_FIELDS),
        columns={
            "disp_en": np.array([1], dtype=np.int64),
            "tex_base": np.array([int(meta["base"])], dtype=np.int64),
            "dir_words": np.array([int(meta["dir_words"])], dtype=np.int64),
            "bnd_base": np.array([int(meta["base"]) + int(meta["bnd_word0"])],
                                 dtype=np.int64),
            "owner_en": np.array([1 if owner else 0], dtype=np.int64),
            "color_en": np.array([1 if color else 0], dtype=np.int64),
        },
        source=_SOURCE_CFG,
    )
    img_stream = Stream(
        arg="img",
        fields=list(IMG_FIELDS),
        columns={"data": _image_words(image)},
        source=_SOURCE_IMG,
    )

    ins, exps = _gbuf_streams(where, cam_q, "bezier", pids_in, pcs_in, in_extra,
                              GBUF_IN_FIELDS_STITCH, _SOURCE_IN, filled, depth,
                              word, _SOURCE_OUT)
    return [cfg_stream, img_stream] + ins, exps


def _gbuf_disp_export(params: dict, label: str, camera_name: str, owner: bool = False,
                      color: bool = False, lanes: int = 0):
    """一个机位的向量：in = 前 n 片的根面片，out = 每像素的 (filled, depth, word)。"""
    sc = _gbuf_disp_scene(params, label, camera_name, owner, color)
    return _gbuf_disp_streams(sc, owner, color, lanes)


# (用例名, 机位)：机位名同 tools/evaluate_bake.make_camera。
_CAMERAS = [
    ("gbuf_disp_upper", "upper"),
    ("gbuf_disp_face", "face"),
    ("gbuf_disp_full", "full"),
]


def _export_for(label: str, camera_name: str, owner: bool = False, color: bool = False):
    def _run(params: dict):
        return _gbuf_disp_export(params, label, camera_name, owner, color)
    return _run


for _name, _camera in _CAMERAS:
    CASES[_name] = Case(
        name=_name,
        top="tb_gbuf_pipe_disp",
        sources=list(_SOURCES),
        export=_export_for(_name, _camera),
        default_n=0,
    )
    # 属主复制打开：期望就是金模型的正式帧（不替换任何函数）
    _oname = _name.replace("gbuf_disp_", "gbuf_owner_")
    CASES[_oname] = Case(
        name=_oname,
        top="tb_gbuf_pipe_disp",
        sources=list(_SOURCES),
        export=_export_for(_oname, _camera, True),
        default_n=0,
    )
    # 再打开片段颜色：金模型的颜色模式（color_map），正式渲染用的就是这一种
    _cname = _name.replace("gbuf_disp_", "gbuf_color_")
    CASES[_cname] = Case(
        name=_cname,
        top="tb_gbuf_pipe_disp",
        sources=list(_SOURCES),
        export=_export_for(_cname, _camera, True, True),
        default_n=0,
    )
