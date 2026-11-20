"""统一的「带着色和阴影出图」入口（2026-11-19，M4.3 默认化）。

在 M4.3 之前，各脚本自己拼 `golden.render_stencil` + `shade.shade` + 阴影查询；
默认阴影换成深度阴影后，光是「先渲相机、再按 key 光渲光源通道、压缩、查询、
着色」这一段就有四种组合（无阴影 / M4.2 单层 / M4.3 深度阴影 / 之后 M4.4 的
alpha），每个脚本抄一遍必然会漏参数。本模块把它们收成一个函数：

    lit = render_lit(asset, ctrl, camera)        # 默认：深度阴影、N=8、1024²、颜色模式
    lit.rgb                                      # 8 位 RGB
    lit.vis, lit.frame, lit.camq, lit.timings    # 中间量

默认值与 2026-11-19 用户确定的事项一致（计划书已定事项第 25 条）：

- `shadow="dsm"`：M4.3 深度阴影，每纹素 `nodes=8` 个 (深度 16 位, 透光率 8 位)
  节点；`res=1024`、`subsample=4`（4×4 子样本）、每子样本 `layers=4` 层、
  光源通道切分间距 `g_px=16`（物理间距与 M4.2 相同）。
- `refine_q4=80`（2026-11-20 起默认）：光源通道按接收面分块，只建相机读到的 16×16 纹素块，
  1 个纹素盖 ≥5 个相机像素的块用 4×4，其余用 1×1（深度按相邻纹素外推）；`refine_q4=None`
  回到整图 4×4（M4.3 的旧默认）。
- 偏移 4 LSB、2×2 双线性足迹：直接沿用 `sru/shadow.py` 的默认常数，不在这里
  另写一份。
- `shadow="single"` 是 M4.2 单层深度图，`shadow=None` 是不投影，两条都保留。
- 相机通道默认在填充阶段绑定颜色贴图（`bind_color=True`，2026-11-20 起）；参数模式
  （G-buffer 低 16 位存 u8/v8，RTL 对拍用）仍可显式传 `bind_color=False`。

光源方向默认取查看器的 key 光（`sru.shading.shade.VIEWER_LIGHT_POS[0]`），可用
`light_yaw` / `light_pitch` 绕世界 Y / X 旋转，与查看器 `?lightyaw=` /
`?lightpitch=` 和 M4.2/M4.3 的扫描同一套公式（`sru.shading.shade.key_direction`）。

## 时间拆分

`timings` 的键：`camera_s`（相机通道）、`lights_s`（灯光参数）、
`light_build_s`（光源通道：填充 + 分桶/分层）、`compress_s`（节点压缩）、
`query_s`（相机 G-buffer 上的可见性查询）、`shade_s`、`total_s`。
CUDA 后端下每次计时前后都 `xp.sync()`，否则量到的是提交时间。

## 光源通道复用（只量化，不改语义）

`light_cache` 给一个 dict 时，本函数用「控制点内容 + 光向 + 光源通道参数」做键
缓存 `DeepShadowMap`。键一样就直接查表，省掉填充、分桶和压缩；键不一样就重建。
这就是「只在光向或骨骼变化时重建」的软件模型。缓存是调用方持有的，默认关闭。
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from . import dsm as _dsm
from ..core import golden, quantize
from . import shade
from . import shadow as _shadow
from ..core import xp as _xp
from ..asset.textures import dense_maps

DEFAULT_RES = 1024
DEFAULT_SHADOW = "dsm"
# 2026-11-20 用户定：光源通道按接收面分块，≥5 相机像素/纹素的块用 4×4，其余 1×1（深度外推），
# 没有接收像素的块不建（docs/shading-shadow.md 第 9 节）。None = 旧的整图 4×4。
DEFAULT_REFINE_Q4 = 80


def key_direction(yaw_deg: float = 0.0, pitch_deg: float = 0.0) -> np.ndarray:
    """世界空间 key 光方向（从表面指向光源），与查看器的旋转同一套。"""
    return shade.key_direction(yaw_deg, pitch_deg)


def _ctrl_key(ctrl) -> str:
    a = np.ascontiguousarray(ctrl, dtype=np.int64)
    h = hashlib.blake2b(a.tobytes(), digest_size=16)
    return h.hexdigest()


def _sync() -> None:
    if _xp.is_gpu():
        _xp.sync()


@dataclass
class LitFrame:
    """`render_lit` 的结果：图像 + 需要的中间量。"""

    rgb: np.ndarray
    frame: object
    camq: object
    lights: shade.Lights
    shadow: Optional[str]
    vis: Optional[np.ndarray] = None
    dsm: Optional[_dsm.DeepShadowMap] = None
    light: Optional[object] = None
    samples: Optional[_dsm.LightSamples] = None
    timings: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)
    cache_hit: bool = False


def alpha_patch_arrays(asset, table: Optional[shade.ShadeTable] = None):
    """每个面片的 (alphaMode, alphaCutoff Q8)，从材质表按 `patch_material` 展开。

    旧资产没有 `alpha_mode` 时按 OPAQUE（0）回退，与 M4.1 的默认路径一致。
    """
    rows = list(table.rows) if table is not None else list(
        getattr(asset, "materials", []) or [])
    if not rows:
        n = int(getattr(asset, "num_patches", 0))
        return (np.zeros(n, dtype=np.int64), np.full(n, 128, dtype=np.int64))
    mode = np.zeros(len(rows), dtype=np.int64)
    cutoff = np.full(len(rows), 128, dtype=np.int64)
    for i, row in enumerate(rows):
        rt = (row or {}).get("runtime") or {}
        mode[i] = int(rt.get("alpha_mode", 0))
        cutoff[i] = int(rt.get("alpha_cutoff_q8", 128))
    pm = np.asarray(getattr(asset, "patch_material", np.zeros(0)), dtype=np.int64)
    if pm.size == 0:
        n = int(getattr(asset, "num_patches", 0))
        return (np.zeros(n, dtype=np.int64), np.full(n, 128, dtype=np.int64))
    pm = np.clip(pm, 0, len(rows) - 1)
    return mode[pm], cutoff[pm]


def _key_only(lights: shade.Lights) -> shade.Lights:
    """只留 key 光（把 fill / rim / 半球清零）。M4.2 的 `F.key_only` 同一做法。"""
    w = np.asarray(lights.weights_q12, dtype=np.int64).copy()
    w[1:] = 0
    return shade.Lights(dirs_q14=np.asarray(lights.dirs_q14, dtype=np.int64),
                        weights_q12=w,
                        hemi_dir_q14=np.asarray(lights.hemi_dir_q14, dtype=np.int64),
                        hemi_sky_q12=np.zeros(3, dtype=np.int64),
                        hemi_ground_q12=np.zeros(3, dtype=np.int64))


def render_lit(asset, ctrl, camera, lights: Optional[shade.Lights] = None, *,
               shadow: Optional[str] = DEFAULT_SHADOW,
               nodes: int = _dsm.DEFAULT_NODES,
               res: int = DEFAULT_RES,
               subsample: int = _dsm.DEFAULT_SUBSAMPLE,
               layers: int = 4,
               g_px: int = 16,
               opaque_subsample: Optional[int] = None,
               refine_q4: Optional[int] = DEFAULT_REFINE_Q4,
               refine_coarse: int = 1,
               coarse_slope: bool = True,
               bias_lsb: int = _shadow.DEFAULT_CONST_BIAS_LSB,
               slope: bool = True,
               bilinear: bool = _shadow.DEFAULT_BILINEAR,
               light_yaw: float = 0.0,
               light_pitch: float = 0.0,
               key_only: bool = False,
               disp_map=None,
               color_map=None,
               alpha_map=None,
               alpha: bool = True,
               alpha_dither: str = "screen",
               table: Optional[shade.ShadeTable] = None,
               patch_material=None,
               unlit_eyes: bool = False,
               outline: bool = False,
               background: int = 235,
               bind_color: bool = True,
               light_cache: Optional[dict] = None) -> LitFrame:
    """渲一帧：相机通道 -> 光源通道 -> 查询 -> MToon 着色。

    `shadow`：`"dsm"`（默认，M4.3）、`"single"`（M4.2 单层）或 `None`（不投影）。
    `bind_color`：True（默认）时相机通道以**颜色模式**渲染——填充阶段就把颜色贴图采样成
    RGB565 写进 G-buffer 的低 16 位，着色时直接用；False 是原来的参数模式
    （G-buffer 存 u8/v8，着色时再采样）。两种模式只差深度并列时的裁决键低 16 位；
    实测脸部机位有 1 个并列像素因此换了赢家（颜色差 1 个 5/6 位级），
    2026-11-20 用户看过这个结果后决定默认启用颜色模式（见 docs/golden-model.md 第 12 节）。
    `bind_color=False` 保留给参数模式的 RTL 对拍。光源通道从不绑颜色。

    光源通道降成本开关（2026-11-20，实测见 docs/shading-shadow.md 第 9 节；
    默认只开 `refine_q4=80`，`refine_q4=None` 是 M4.3 的整图 4×4）：

    - `opaque_subsample`：不透明面片在这个子样本数上渲（例如 1），头发/睫毛仍按
      `subsample`；`coarse_slope=True` 时复制到细网格的深度按相邻纹素外推。
    - `refine_q4`：按接收面分块（16×16 纹素），只建有接收像素的块；需求密度
      ≥ `refine_q4/16` 相机像素/纹素的块用 `subsample`，其余用 `refine_coarse`。
      0 表示所有建了的块都用细网格。
    `disp_map` / `color_map` 为 `None` 且两个都没给时，从资产展开烘焙贴图
    （`asset.render.dense_maps`，很占内存，逐帧调用时应由调用方传入）。
    只给 `color_map`、不给 `disp_map` 表示这一帧不做位移。
    """
    t_all = time.perf_counter()
    timings: dict = {}
    ctrl = np.asarray(ctrl, dtype=np.int64)
    if disp_map is None and color_map is None:
        t0 = time.perf_counter()
        disp_map, color_map, asset_alpha = dense_maps(asset)
        if alpha_map is None:
            alpha_map = asset_alpha
        timings["maps_s"] = time.perf_counter() - t0
    if color_map is None:
        raise ValueError("render_lit 需要 color_map（或让两个都为空以从资产展开）")
    if table is None:
        table = shade.table_from_asset(asset)
    if patch_material is None:
        patch_material = np.asarray(getattr(asset, "patch_material", np.zeros(0)),
                                    dtype=np.int64)

    # ---- M4.4 alpha：按材质表展开到面片 ----
    alpha_test = None
    alpha_modes = np.zeros(0, dtype=np.int64)
    if alpha and alpha_map is not None:
        alpha_modes, alpha_cut = alpha_patch_arrays(asset, table)
        if np.any(alpha_modes != 0):
            alpha_test = {"map": np.asarray(alpha_map, dtype=np.int64),
                          "mode": alpha_modes, "cutoff": alpha_cut,
                          "space": str(alpha_dither)}

    # ---- 相机通道 ----
    _sync()
    t0 = time.perf_counter()
    camq = quantize.quantize_camera(camera, rate=1.0)
    kw = {}
    if disp_map is not None:
        from ..asset.textures import render_kwargs
        kw = render_kwargs(asset, disp_map=disp_map)
    if alpha_test is not None:
        kw["alpha_test"] = alpha_test
    if bind_color and color_map is not None:
        # 只有相机通道绑颜色；光源通道（单层 / DSM）不绑，G-buffer 仍是参数模式。
        kw["color_map"] = color_map
    frame = golden.render_stencil(
        ctrl, asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights, camq, stencil_frac_bits=int(asset.stencil_frac_bits),
        double_sided=np.asarray(asset.patch_double_sided),
        flip=np.asarray(asset.patch_flip), visibility="microquad", **kw)
    _sync()
    timings["camera_s"] = time.perf_counter() - t0

    # ---- 灯光 ----
    _sync()
    t0 = time.perf_counter()
    if lights is None:
        lights = shade.viewer_lights(camq.view, light_yaw, light_pitch)
    if key_only:
        lights = _key_only(lights)
    _sync()
    timings["lights_s"] = time.perf_counter() - t0

    vis = None
    deep = None
    light = None
    samples = None
    cache_hit = False
    stats: dict = {}
    if shadow is None:
        pass
    elif shadow == "single":
        t0 = time.perf_counter()
        frustum = _shadow.fit_light_camera(ctrl, key_direction(light_yaw, light_pitch),
                                           int(res))
        light = _shadow.render_light_depth(asset, ctrl, frustum,
                                           disp_map=disp_map, g_px=int(g_px))
        _sync()
        timings["light_build_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        params = _shadow.ShadowParams(const_bias_lsb=int(bias_lsb),
                                      slope=bool(slope), bilinear=bool(bilinear))
        vis, _hit = _shadow.query(frame, camq, light, params)
        _sync()
        timings["query_s"] = time.perf_counter() - t0
        stats["light_samples"] = int(light.stats.get("samples", 0))
        stats["shadow_covered"] = int(light.stats.get("shadow_covered", 0))
    elif shadow == "dsm":
        key = None
        if light_cache is not None:
            key = (_ctrl_key(ctrl), float(light_yaw), float(light_pitch),
                   int(res), int(subsample), int(layers), int(g_px),
                   int(nodes), disp_map is not None, alpha_map is not None,
                   opaque_subsample, refine_q4, int(refine_coarse),
                   bool(coarse_slope))
            if refine_q4 is not None:
                # 分块计划跟着相机走，缓存键要带上相机
                key = key + (hashlib.blake2b(np.ascontiguousarray(
                    np.asarray(camq.view, dtype=np.int64)).tobytes(),
                    digest_size=8).hexdigest(), int(camq.focal))
            hit = light_cache.get(key)
            if hit is not None:
                deep = hit["dsm"]
                samples = hit.get("samples")
                cache_hit = True
        if deep is None:
            t0 = time.perf_counter()
            frustum = _shadow.fit_light_camera(
                ctrl, key_direction(light_yaw, light_pitch), int(res))
            plan = None
            if refine_q4 is not None:
                plan = _dsm.plan_blocks(frame, camq, frustum,
                                        threshold_q4=int(refine_q4),
                                        coarse_subsample=int(refine_coarse))
            samples = _dsm.build_light_samples(
                asset, ctrl, frustum, disp_map=disp_map, subsample=int(subsample),
                layers=int(layers), g_px=int(g_px),
                alpha_map=(alpha_map if (alpha and alpha_test is not None) else None),
                patch_alpha=_dsm.patch_shadow_alpha(asset, table),
                opaque_subsample=opaque_subsample, plan=plan,
                coarse_slope=bool(coarse_slope))
            _sync()
            timings["light_build_s"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            deep = _dsm.compress(samples, int(nodes))
            _sync()
            timings["compress_s"] = time.perf_counter() - t0
            if light_cache is not None:
                light_cache[key] = {"dsm": deep, "samples": samples}
        else:
            timings["light_build_s"] = 0.0
            timings["compress_s"] = 0.0
        t0 = time.perf_counter()
        params = _dsm.DSMParams(nodes=int(nodes), const_bias_lsb=int(bias_lsb),
                                slope=bool(slope), bilinear=bool(bilinear))
        vis, _hit = _dsm.query(frame, camq, deep, params)
        _sync()
        timings["query_s"] = time.perf_counter() - t0
        s = deep.stats
        stats.update({
            "light_samples": int(s.get("samples", 0)),
            "writes": int(s.get("writes", 0)),
            "light_texels_covered": int(s.get("light_texels_covered", 0)),
            "nodes": int(deep.nodes),
            "bytes_per_texel": int(deep.bytes_per_texel),
            "storage_bits": int(deep.bits),
        })
        for k in ("groups", "plan"):
            if s.get(k) is not None:
                stats["light_" + k] = s[k]
    else:
        raise ValueError(f"未知 shadow={shadow!r}（可选 'dsm' / 'single' / None）")

    # ---- 着色 ----
    _sync()
    t0 = time.perf_counter()
    rgb = shade.shade(frame, color_map, table, patch_material, lights, camq,
                      unlit_eyes=bool(unlit_eyes), outline=bool(outline),
                      background=int(background), shadow=vis)
    _sync()
    timings["shade_s"] = time.perf_counter() - t0
    timings["total_s"] = time.perf_counter() - t_all
    stats["camera_samples"] = int(frame.stats.get("samples", 0))
    stats["shadow_mode"] = str(shadow)
    stats["color_bound"] = bool(getattr(frame, "color_bound", False))
    stats["light_yaw"] = float(light_yaw)
    stats["light_pitch"] = float(light_pitch)
    if alpha_modes.size:
        stats["alpha_patches"] = [int((alpha_modes == i).sum()) for i in range(3)]
    return LitFrame(rgb=np.asarray(rgb, dtype=np.uint8), frame=frame, camq=camq,
                    lights=lights, shadow=shadow, vis=vis, dsm=deep, light=light,
                    samples=samples, timings=timings, stats=stats,
                    cache_hit=cache_hit)
