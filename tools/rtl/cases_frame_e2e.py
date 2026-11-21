#!/usr/bin/env python
"""端到端整帧用例：RTL 填充 → RTL 着色 → 成品帧写出，三个机位逐位对拍。

测试平台 `tb_frame_e2e`（`rtl/tb/top/tb_frame_e2e.sv`）把三段连起来：

    sru_gbuf_pipe 的读出流（按地址顺序，行优先）
        → sru_shade（材质表、灯光照 tb_shade）
        → sru_frame_writer
        → DDR 写口模型（照 tb_frame_writer，命令 / 数据两路随机反压）

三段之间 valid/ready 直连，下游反压一直传回 z-buffer 的读出。三路输出流：

    gb ：DUT 读出的每个像素 (addr, filled, depth, word)，期望与 `gbuf_color_*` 相同；
    rgb：sru_shade 输出的每个像素 (addr, R, G, B)；
    fb ：写进帧缓冲的每个 512 位字 (addr, data)，布局同 `sru.core.framebuf`。

**期望值用同一个 G-buffer 算。** `gbuf_color_<机位>` 的期望帧按
`golden.depth_bucket_order` 提交（带缝合与属主复制，帧与提交顺序有关），而
`shade_asset_<机位>` 的期望颜色来自 `lighting.render_lit` 的默认顺序。这里的期望颜色
是对 `_gbuf_disp_scene` 给出的那个 frame（与 `gbuf_color_*` 的期望帧是同一份）直接调
`shade.shade`（`render_lit` 内部就是这样调用的）得到的：`shadow=None`、不描边、
`unlit_eyes=False`、背景 235、颜色模式。导出时另把默认顺序的 `shade_asset_<机位>`
颜色图取来报一个「两种提交顺序差多少个像素」，只报数、不参与对拍。

`n` 同 `gbuf_color_*`：只取面片号 0..n-1，默认 0 = 全部 16 128 片。需要
`tmp/m41_shade.sru`。

跑法：

    python -m tools.rtl_sim frame_e2e_upper --n 600
    python -m tools.rtl_sim frame_e2e_face
    python -m tools.rtl_sim frame_e2e_full
"""

from __future__ import annotations

import numpy as np

from tools.rtl.cases import CASES, Case, Stream
from tools.rtl.cases_frame_writer import _pack_words
from tools.rtl.cases_gbuf_disp import _gbuf_disp_scene, _gbuf_disp_streams
from tools.rtl.cases_gbuf_pipe import OUT_FIELDS, _SOURCES as _GBUF_SOURCES
from tools.rtl.cases_shade import (ASSET_BG, _asset_shot, _cfg_stream as _shade_cfg,
                                   _lut_streams, _mat_stream, _pm_stream)
from tools.rtl.vec import Field

WIDTH, HEIGHT = 800, 600
ROW_WORDS = WIDTH // 16
FRAME_WORDS = ROW_WORDS * HEIGHT
FB_BASE = 0x000_0000            # 规范第 5 节的第一个帧缓冲槽

# rgb 输出：着色结果的每个像素（地址 + 三个 8 位通道）。
RGB_FIELDS = [
    Field("addr", 32, False),
    Field("r", 8, False),
    Field("g", 8, False),
    Field("b", 8, False),
]

# fb 输出：写进帧缓冲的每个 512 位字（字地址 + 数据）。
FB_FIELDS = [
    Field("addr", 25, False),
    Field("data", 512, False),
]

_SOURCE_GB = ("sru.core.fill.prepare（属主复制）+ stitch_prepared + render_prepared"
              "（颜色模式；与 gbuf_color_* 的期望帧同一份）")
_SOURCE_RGB = ("sru.shading.shade.shade（对 gbuf_color_* 的期望帧，shadow=None、"
               "不描边、颜色模式）")
_SOURCE_FB = "sru.core.framebuf.pack_frame（每 64 字节一个 512 位字，小端）"

_SOURCES = ([s for s in _GBUF_SOURCES if s != "rtl/tb/top/tb_gbuf_pipe.sv"]
            + [
                "rtl/src/shade/sru_shade.sv",
                "rtl/src/tex/sru_frame_writer.sv",
                "rtl/tb/top/tb_frame_e2e.sv",
            ])


def _frame_e2e_export(params: dict, label: str, camera_name: str):
    """一个机位的端到端向量：G-buffer 通路 + 着色表 + 三路期望输出。"""
    from sru.shading import shade

    sc = _gbuf_disp_scene(params, label, camera_name, owner=True, color=True)
    frame = sc["frame"]

    # 着色用的配置取 `shade_asset_<机位>` 实际用的那一份（与提交顺序无关）：
    # 材质表、面片表、灯光、相机。断言相机与灯光确实一致，免得两边各算一份。
    ref = _asset_shot(camera_name)
    cam_q = sc["cam_q"]
    view = np.asarray(cam_q.view, dtype=np.int64)
    if not np.array_equal(view, np.asarray(ref["camq"].view, dtype=np.int64)):
        raise ValueError(f"{label}：相机视图矩阵与 shade_asset_{camera_name} 不一致")
    if int(cam_q.focal) != int(ref["camq"].focal):
        raise ValueError(f"{label}：focal 与 shade_asset_{camera_name} 不一致")
    lights = ref["lights"]
    for name in ("dirs_q14", "weights_q12", "hemi_dir_q14", "hemi_sky_q12",
                 "hemi_ground_q12"):
        if not np.array_equal(np.asarray(getattr(lights, name)),
                              np.asarray(getattr(ref["lights"], name))):
            raise ValueError(f"{label}：灯光 {name} 不一致")

    # 期望颜色：直接对这个 frame 调 shade（`render_lit` 内部就是这么调的）。
    rgb = np.asarray(shade.shade(
        frame, ref["cm"], ref["table"], ref["pmat_full"], lights, cam_q,
        unlit_eyes=False, outline=False, background=ASSET_BG, shadow=None),
        dtype=np.uint8)
    if rgb.shape != (HEIGHT, WIDTH, 3):
        raise ValueError(f"{label}：着色结果形状 {rgb.shape} 不是 "
                         f"({HEIGHT}, {WIDTH}, 3)")

    # 与默认提交顺序的颜色图对比（只报数）。
    other = np.asarray(ref["rgb"], dtype=np.uint8)
    covered_mask = np.asarray(sc["filled"], dtype=bool).reshape(HEIGHT, WIDTH)
    covered = int(covered_mask.sum())
    differing = np.any(rgb != other, axis=-1)
    diff = int(np.count_nonzero(differing))
    diff_cov = int(np.count_nonzero(differing & covered_mask))
    print(f"{label} 端到端向量：{camera_name} 机位，覆盖像素 {covered} / "
          f"{WIDTH * HEIGHT}；与 shade_asset_{camera_name}（默认提交顺序）"
          f"颜色不同的像素 {diff} / {WIDTH * HEIGHT}"
          f"（其中在这个截取帧覆盖的 {covered} 个像素里 {diff_cov} 个）", flush=True)

    # G-buffer 通路的输入流与 `gb` 期望（与 gbuf_color_* 同一份）。
    gbuf_ins, gbuf_exps = _gbuf_disp_streams(sc, owner=True, color=True)
    gb = Stream(
        arg="gb",
        fields=list(OUT_FIELDS),
        columns={key: np.array(col, copy=True)
                 for key, col in gbuf_exps[0].columns.items()},
        source=_SOURCE_GB,
        mode="ordered",
    )

    # 着色输入：材质表、面片表、三张查找表、帧配置（灯光 / 相机）。
    shade_ins = [
        _pm_stream(ref["pmat_full"]),
        _mat_stream(ref["arr"], ref["nmat"]),
        *_lut_streams(),
        _shade_cfg(lights, int(cam_q.focal), WIDTH, HEIGHT, ASSET_BG, False),
    ]
    for stream in shade_ins:
        if stream.arg == "cfg":
            stream.arg = "scfg"          # 与位移配置的 cfg 区分
    names = [s.arg for s in shade_ins]
    if names != ["pm", "mat", "s2l", "l2s", "rsq", "scfg"]:
        raise ValueError(f"{label}：着色输入流名 {names} 不对")

    # 期望颜色流（地址 = 行优先的像素号）。
    rgb_flat = rgb.reshape(-1, 3).astype(np.int64)
    rgb_stream = Stream(
        arg="rgb",
        fields=list(RGB_FIELDS),
        columns={"addr": np.arange(WIDTH * HEIGHT, dtype=np.int64),
                 "r": rgb_flat[:, 0], "g": rgb_flat[:, 1], "b": rgb_flat[:, 2]},
        source=_SOURCE_RGB,
        mode="ordered",
    )

    # 帧缓冲的期望字：每 16 个像素一个字，地址 = 基址 + 行号 * 一行字数 + 字列
    # （行优先，所以就是基址 + 字序号）。
    words = _pack_words(rgb)
    if words.shape[0] != FRAME_WORDS:
        raise ValueError(f"{label}：帧缓冲字数 {words.shape[0]} != {FRAME_WORDS}")
    fb_addr = FB_BASE + np.arange(FRAME_WORDS, dtype=np.int64)
    fb_stream = Stream(
        arg="fb",
        fields=list(FB_FIELDS),
        columns={"addr": fb_addr, "data": words},
        source=_SOURCE_FB,
        mode="ordered",
    )

    return (gbuf_ins + shade_ins), [gb, rgb_stream, fb_stream]


def _export_for(label: str, camera_name: str):
    def _run(params: dict):
        return _frame_e2e_export(params, label, camera_name)
    return _run


# (用例名, 机位)：机位名同 tools/evaluate_bake.make_camera。
_CAMERAS = [
    ("frame_e2e_upper", "upper"),
    ("frame_e2e_face", "face"),
    ("frame_e2e_full", "full"),
]

for _name, _camera in _CAMERAS:
    CASES[_name] = Case(
        name=_name,
        top="tb_frame_e2e",
        sources=list(_SOURCES),
        export=_export_for(_name, _camera),
        default_n=0,
    )
