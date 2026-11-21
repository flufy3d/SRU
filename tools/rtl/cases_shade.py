#!/usr/bin/env python
"""延迟着色电路 `sru_shade` 的仿真用例。

四个用例：

- `shade_asset_upper` / `shade_asset_face` / `shade_asset_full`：`tmp/m41_shade.sru` 的三个
  机位（与 `tmp/color_default/measure.py`、`tmp/color_at_fill/after.py` 相同的
  `evaluate_bake.make_camera` 与 `lighting.render_lit(..., shadow=None)`，默认颜色模式、
  默认不描边、`unlit_eyes=False`）。输入 `word / covered` 取 `lit.frame`，期望取 `lit.rgb`；
  面片材质表与材质参数取 `render_lit` 实际用的那一份。`n = 0` 是整帧 480000 像素，
  `n > 0` 取画面中间的 `n` 行（测试用）。
  导出时断言：把导出的输入（材质表、面片表、灯光、配置）重新拼成 `ShadeTable` 与
  16384 项面片表，直接调 `shade.shade(...)` 得到的图与 `lit.rgb` 逐位相同。
- `shade_random`：随机 G-buffer 字（法线 18 位全范围、深度 0/1/65535、随机面片号）、
  随机但合法的材质表（toony 接近 1、rim_power 越界夹取、unlit、rim_mix 0/满值、
  emissive 溢出夹取、六个标志位）、随机灯光（全 0、方向反向）、`unlit_eyes` 两种。
  期望用最小的假帧对象调 `shade.shade(...)`；导出时另跑一份带计数的逐式复制品，
  断言两者逐位相同并打印分支覆盖计数（每个 clip 的上下界、每个 rim_power、每个标志位）。

跑法：

    python -m tools.rtl_sim shade_random
    python -m tools.rtl_sim shade_random --bp 0 --seed 2
    python -m tools.rtl_sim shade_asset_face --n 40
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tools.rtl.cases import CASES, Case, Stream
from tools.rtl.vec import Field

REPO = Path(__file__).resolve().parents[2]
ASSET = REPO / "tmp" / "m41_shade.sru"

WIDTH, HEIGHT = 800, 600
NMAT_ROWS = 64                 # 材质表行数上限（正式资产 24 个材质）
NPM = 16384                    # 面片号 -> 材质号表项数（G-buffer 的 14 位面片号）
ASSET_BG = 235
SHOTS = ("upper", "face", "full")

# 材质表行布局（与 rtl/src/shade/sru_shade.sv 的 MAT_*_LSB 一致）：(名字, LSB, 位宽)
MAT_LAYOUT = (
    ("flags", 0, 6),
    ("class_id", 6, 3),
    ("alpha_mode", 9, 2),
    ("alpha_cutoff", 11, 9),
    ("shadow_alpha", 20, 8),
    ("shade_mul_r", 28, 9),
    ("shade_mul_g", 37, 9),
    ("shade_mul_b", 46, 9),
    ("a_q16", 55, 18),
    ("inv", 73, 25),
    ("rim_r", 98, 13),
    ("rim_g", 111, 13),
    ("rim_b", 124, 13),
    ("rim_power", 137, 4),
    ("rim_lift", 141, 10),
    ("rim_mix", 151, 9),
    ("outline_r", 160, 13),
    ("outline_g", 173, 13),
    ("outline_b", 186, 13),
    ("outline_mix", 199, 9),
    ("emissive_r", 208, 13),
    ("emissive_g", 221, 13),
    ("emissive_b", 234, 13),
)
MAT_ROW_BITS = 256


# --------------------------------------------------------------------------- 字段定义

PM_FIELDS = [Field("addr", 14, False), Field("data", 8, False)]
MAT_FIELDS = [Field("addr", 6, False), Field("data", 256, False)]
S2L_FIELDS = [Field("addr", 8, False), Field("data", 16, False)]
L2S_FIELDS = [Field("addr", 9, False), Field("data", 8, False)]
RSQ_FIELDS = [Field("addr", 8, False), Field("data", 20, False)]

CFG_FIELDS = (
    [Field(f"l{i}{a}", 16, True) for i in range(3) for a in ("x", "y", "z")]
    + [Field(f"w_{i}_{c}", 21, False) for i in range(3) for c in range(3)]
    + [Field("hx", 16, True), Field("hy", 16, True), Field("hz", 16, True)]
    + [Field("sky_r", 21, False), Field("sky_g", 21, False), Field("sky_b", 21, False)]
    + [Field("gnd_r", 21, False), Field("gnd_g", 21, False), Field("gnd_b", 21, False)]
    + [Field("inv2f", 16, False), Field("width", 10, False), Field("height", 10, False),
       Field("bg", 8, False), Field("unlit_eyes", 1, False)]
)

IN_FIELDS = [
    Field("covered", 1, False),
    Field("word", 64, False),
    Field("px", 10, False),
    Field("py", 10, False),
    Field("last", 1, False),
]

OUT_FIELDS = [Field("r", 8, False), Field("g", 8, False), Field("b", 8, False)]

PM_SOURCE = ("tools.rtl.cases_shade（patch_material 按金模型的 clip 展开到 16384 项）")
MAT_SOURCE = "sru.shading.shade.ShadeTable.arrays（按 MAT_LAYOUT 打包成 256 位）"
S2L_SOURCE = "sru.shading.shade._SRGB_TO_LIN"
L2S_SOURCE = "sru.shading.shade._LIN_TO_SRGB"
RSQ_SOURCE = "sru.core.normal._RSQRT_LUT"
CFG_SOURCE = "sru.shading.shade.viewer_lights + evaluate_bake.make_camera（inv2f）"
IN_SOURCE = "frame.gbuffer / frame.depth 的 covered、^px、^py（颜色模式）"
OUT_SOURCE = "sru.shading.shade.shade（shadow=None、outline=False、颜色模式）"


# --------------------------------------------------------------------------- 打包

def _pack_mat_row(arr: dict, i: int) -> int:
    """把 `ShadeTable.arrays()` 的第 i 行按 MAT_LAYOUT 拼成 256 位整数。"""
    def scalar(key, default=0):
        v = arr.get(key)
        if v is None:
            return int(default)
        return int(v[i]) if np.ndim(v) else int(v)

    def comp(key, c, default=0):
        v = arr.get(key)
        if v is None:
            return int(default)
        a = np.asarray(v)
        return int(a[i][c]) if a.ndim > 1 else int(a[i])

    exact = {
        "flags": lambda: scalar("flags"),
        "class_id": lambda: scalar("class_id"),
        "alpha_mode": lambda: scalar("alpha_mode"),
        "alpha_cutoff": lambda: scalar("alpha_cutoff", 128),
        "shadow_alpha": lambda: scalar("shadow_alpha", 255),
        "a_q16": lambda: scalar("a_q16"),
        "inv": lambda: scalar("inv"),
        "rim_power": lambda: scalar("rim_power", 1),
        "rim_lift": lambda: scalar("rim_lift"),
        "rim_mix": lambda: scalar("rim_mix"),
        "outline_mix": lambda: scalar("outline_mix", 256),
    }
    comps = {
        "shade_mul_r": ("shade_mul", 0), "shade_mul_g": ("shade_mul", 1),
        "shade_mul_b": ("shade_mul", 2),
        "rim_r": ("rim_color", 0), "rim_g": ("rim_color", 1), "rim_b": ("rim_color", 2),
        "outline_r": ("outline_color", 0), "outline_g": ("outline_color", 1),
        "outline_b": ("outline_color", 2),
        "emissive_r": ("emissive", 0), "emissive_g": ("emissive", 1),
        "emissive_b": ("emissive", 2),
    }
    row = 0
    for name, lsb, w in MAT_LAYOUT:
        if name in exact:
            v = exact[name]()
        elif name in comps:
            key, c = comps[name]
            v = comp(key, c)
        else:                          # pragma: no cover - 布局写错时立刻报
            raise KeyError(name)
        v &= (1 << w) - 1
        row |= v << lsb
    return row


def _mat_stream(arr: dict, nmat: int) -> Stream:
    rows = [_pack_mat_row(arr, i) for i in range(min(nmat, NMAT_ROWS))]
    rows += [0] * (NMAT_ROWS - len(rows))
    return Stream(
        arg="mat",
        fields=list(MAT_FIELDS),
        columns={"addr": np.arange(NMAT_ROWS, dtype=np.int64),
                 "data": np.array(rows, dtype=object)},
        source=MAT_SOURCE,
    )


def _pm_stream(patch_material) -> Stream:
    pm = np.asarray(patch_material, dtype=np.int64).reshape(-1)
    idx = np.minimum(np.arange(NPM, dtype=np.int64), max(pm.shape[0] - 1, 0))
    return Stream(
        arg="pm",
        fields=list(PM_FIELDS),
        columns={"addr": np.arange(NPM, dtype=np.int64), "data": pm[idx]},
        source=PM_SOURCE,
    )


def _lut_streams() -> list:
    from sru.core.normal import _RSQRT_LUT
    from sru.shading import shade

    s2l = np.asarray(shade._SRGB_TO_LIN, dtype=np.int64)
    l2s = np.asarray(shade._LIN_TO_SRGB, dtype=np.int64)
    rsq = np.asarray(_RSQRT_LUT, dtype=np.int64)
    if s2l.shape != (256,) or l2s.shape != (257,) or rsq.shape != (256,):
        raise ValueError(f"查找表尺寸不对：{s2l.shape}/{l2s.shape}/{rsq.shape}")
    return [
        Stream(arg="s2l", fields=list(S2L_FIELDS),
               columns={"addr": np.arange(256, dtype=np.int64), "data": s2l},
               source=S2L_SOURCE),
        Stream(arg="l2s", fields=list(L2S_FIELDS),
               columns={"addr": np.arange(257, dtype=np.int64), "data": l2s},
               source=L2S_SOURCE),
        Stream(arg="rsq", fields=list(RSQ_FIELDS),
               columns={"addr": np.arange(256, dtype=np.int64), "data": rsq},
               source=RSQ_SOURCE),
    ]


def _cfg_stream(lights, focal: int, w: int, h: int, background: int,
                unlit_eyes: bool) -> Stream:
    inv2f = int(round((1 << 16) / (2.0 * max(int(focal), 1))))
    if inv2f > 256:
        raise ValueError(
            f"inv2f_q16 = {inv2f}（focal={focal}）超过 256：金模型 _normalize_comp 的 "
            f"int64 会溢出，RTL 位宽按 <= 256 定的")
    dirs = np.asarray(lights.dirs_q14, dtype=np.int64)
    wts = np.asarray(lights.weights_q12, dtype=np.int64)
    hd = np.asarray(lights.hemi_dir_q14, dtype=np.int64)
    sky = np.asarray(lights.hemi_sky_q12, dtype=np.int64)
    gnd = np.asarray(lights.hemi_ground_q12, dtype=np.int64)
    cols = {}
    for i in range(3):
        for a, name in enumerate(("x", "y", "z")):
            cols[f"l{i}{name}"] = np.array([dirs[i][a]], dtype=np.int64)
    for i in range(3):
        for c in range(3):
            cols[f"w_{i}_{c}"] = np.array([wts[i][c]], dtype=np.int64)
    for a, name in enumerate(("hx", "hy", "hz")):
        cols[name] = np.array([hd[a]], dtype=np.int64)
    for c, name in enumerate(("sky_r", "sky_g", "sky_b")):
        cols[name] = np.array([sky[c]], dtype=np.int64)
    for c, name in enumerate(("gnd_r", "gnd_g", "gnd_b")):
        cols[name] = np.array([gnd[c]], dtype=np.int64)
    cols["inv2f"] = np.array([inv2f], dtype=np.int64)
    cols["width"] = np.array([w], dtype=np.int64)
    cols["height"] = np.array([h], dtype=np.int64)
    cols["bg"] = np.array([background], dtype=np.int64)
    cols["unlit_eyes"] = np.array([1 if unlit_eyes else 0], dtype=np.int64)
    return Stream(arg="cfg", fields=list(CFG_FIELDS), columns=cols,
                  source=CFG_SOURCE)


def _in_stream(covered, word, px, py) -> Stream:
    covered = np.asarray(covered, dtype=np.int64).reshape(-1)
    n = covered.shape[0]
    last = np.zeros(n, dtype=np.int64)
    if n:
        last[-1] = 1
    return Stream(
        arg="in",
        fields=list(IN_FIELDS),
        columns={"covered": covered,
                 "word": np.asarray(word, dtype=np.uint64).reshape(-1),
                 "px": np.asarray(px, dtype=np.int64).reshape(-1),
                 "py": np.asarray(py, dtype=np.int64).reshape(-1),
                 "last": last},
        source=IN_SOURCE,
    )


def _out_stream(rgb) -> Stream:
    rgb = np.asarray(rgb, dtype=np.int64).reshape(-1, 3)
    return Stream(arg="out", fields=list(OUT_FIELDS),
                  columns={"r": rgb[:, 0], "g": rgb[:, 1], "b": rgb[:, 2]},
                  source=OUT_SOURCE, mode="ordered")


# --------------------------------------------------------------------------- 资产机位

# 纯 Python 测试读它做覆盖检查（最近一次 shade_random 导出的分支计数）。
LAST_COUNTS: dict = {}

_ASSET_CACHE: dict = {}


def _rebuild_table(arr: dict, nmat: int):
    """由导出的 `arrays()` 重新拼一张 ShadeTable（导出断言用，不参与期望值）。"""
    from sru.shading.shade import ShadeTable
    rows = []
    for i in range(nmat):
        rt = {
            "class_id": int(arr["class_id"][i]),
            "alpha_mode": int(arr["alpha_mode"][i]),
            "alpha_cutoff_q8": int(arr["alpha_cutoff"][i]),
            "shadow_alpha_q8": int(arr["shadow_alpha"][i]),
            "flags": int(arr["flags"][i]),
            "shade_mul_q8": [int(v) for v in arr["shade_mul"][i]],
            "shading_a_q16": int(arr["a_q16"][i]),
            "shading_inv": int(arr["inv"][i]),
            "rim_color_q12": [int(v) for v in arr["rim_color"][i]],
            "rim_power": int(arr["rim_power"][i]),
            "rim_lift_q8": int(arr["rim_lift"][i]),
            "rim_mix_q8": int(arr["rim_mix"][i]),
            "outline_color_q12": [int(v) for v in arr["outline_color"][i]],
            "outline_mix_q8": int(arr["outline_mix"][i]),
            "emissive_q12": [int(v) for v in arr["emissive"][i]],
        }
        rows.append({"runtime": rt})
    return ShadeTable(rows=rows)


def _asset_shot(shot: str) -> dict:
    """渲染一个机位（每个进程一次，缓存）：帧、灯光、材质表、期望颜色。"""
    if shot in _ASSET_CACHE:
        return _ASSET_CACHE[shot]
    if not ASSET.is_file():
        raise ValueError(
            f"缺少资产 {ASSET.relative_to(REPO).as_posix()}：着色对拍要它。"
            f"按 docs/setup.md 第 3 节把它拷到 tmp/ 再跑")
    from sru.asset.format import read_sru
    from sru.asset.textures import dense_maps
    from sru.shading import lighting, shade

    from tools import evaluate_bake as E

    asset = read_sru(ASSET)
    table = shade.table_from_asset(asset)
    if table is None:
        raise ValueError("资产没有 MToon 材质表，shade 会走平光路径")
    dm, cm, am = dense_maps(asset)
    cam = E.make_camera(shot, WIDTH, HEIGHT)
    lit = lighting.render_lit(asset, asset.control_points, cam,
                              disp_map=dm, color_map=cm, alpha_map=am,
                              table=table, shadow=None)
    arr = table.arrays()
    nmat = len(table)
    pmat = np.asarray(asset.patch_material, dtype=np.int64).reshape(-1)
    pmat_full = pmat[np.minimum(np.arange(NPM, dtype=np.int64), pmat.shape[0] - 1)]

    # 断言：导出的输入（表 + 灯光 + 配置）重放金模型，整帧颜色与 render_lit 逐位相同。
    table2 = _rebuild_table(arr, nmat)
    rgb2 = shade.shade(lit.frame, cm, table2, pmat_full, lit.lights, lit.camq,
                       unlit_eyes=False, outline=False, background=ASSET_BG,
                       shadow=None)
    if not np.array_equal(np.asarray(rgb2, dtype=np.uint8), np.asarray(lit.rgb, dtype=np.uint8)):
        bad = int(np.count_nonzero(np.any(np.asarray(rgb2) != np.asarray(lit.rgb), axis=-1)))
        raise ValueError(f"{shot}：导出的表重放金模型与 render_lit 有 {bad} 个像素不同")

    # 分支统计（导出时打印）
    from sru.core import golden
    cov = np.asarray(lit.frame.depth) != -1
    pid = (np.asarray(lit.frame.gbuffer, dtype=np.uint64) >> 16) & 0x3FFF
    mat = np.where(cov, pmat_full[pid], 0)
    flags = np.asarray(arr["flags"], dtype=np.int64)[mat]
    cls = np.asarray(arr["class_id"], dtype=np.int64)[mat]
    unlit_flag = ((flags & 1) != 0) & cov
    unlit = unlit_flag & (cls != 2)          # unlit_eyes = False（render_lit 默认）
    rim_on = ((flags & 2) != 0) & cov
    emis = np.any(np.asarray(arr["emissive"], dtype=np.int64)[mat] > 0, axis=-1) & cov
    nz = np.asarray(golden.unpack_gbuffer(np.asarray(lit.frame.gbuffer,
                                                    dtype=np.uint64))["normal"])[..., 2]
    stats = {
        "covered": int(cov.sum()),
        "rim": int(rim_on.sum()),
        "unlit": int(unlit.sum()),
        "unlit_flag": int(unlit_flag.sum()),
        "emis": int(emis.sum()),
        "flip": int(((nz < 0) & cov).sum()),
    }
    out = {"name": shot, "frame": lit.frame, "rgb": np.asarray(lit.rgb, dtype=np.uint8),
           "lights": lit.lights, "camq": lit.camq, "arr": arr, "nmat": nmat,
           "pmat_full": pmat_full, "computed": np.asarray(lit.frame.depth) != -1,
           "stats": stats, "table": table, "cm": cm}
    _ASSET_CACHE[shot] = out
    return out


def _asset_export(shot: str):
    def export(params: dict):
        n_rows = int(params["n"])
        shot_data = _asset_shot(shot)
        rgb = shot_data["rgb"]
        gbuf = np.asarray(shot_data["frame"].gbuffer, dtype=np.uint64)
        depth = np.asarray(shot_data["frame"].depth, dtype=np.int64)
        if n_rows <= 0:
            r0, r1 = 0, HEIGHT
        else:
            if n_rows > HEIGHT:
                raise ValueError(f"n = {n_rows} 超过画面高度 {HEIGHT}")
            r0 = (HEIGHT - n_rows) // 2
            r1 = r0 + n_rows
        cov = (depth[r0:r1] != -1)
        word = gbuf[r0:r1]
        py, px = np.mgrid[r0:r1, 0:WIDTH]
        ins = [
            _pm_stream(shot_data["pmat_full"]),
            _mat_stream(shot_data["arr"], shot_data["nmat"]),
            *_lut_streams(),
            _cfg_stream(shot_data["lights"], int(shot_data["camq"].focal),
                        WIDTH, HEIGHT, ASSET_BG, False),
            _in_stream(cov, word, px, py),
        ]
        exps = [_out_stream(rgb[r0:r1])]
        st = shot_data["stats"]
        n_pix = int(cov.sum())
        print(f"shade_asset_{shot} 向量：{n_pix} 像素（行 {r0}..{r1 - 1}，"
              f"整帧 covered {st['covered']}、rim {st['rim']}、unlit {st['unlit']}"
              f"（UNLIT 标志 {st['unlit_flag']}，unlit_eyes=False）、"
              f"emissive {st['emis']}、nz<0 {st['flip']}；材质 {shot_data['nmat']} 个，"
              f"focal {int(shot_data['camq'].focal)}）", flush=True)
        return ins, exps

    return export


for _shot in SHOTS:
    CASES[f"shade_asset_{_shot}"] = Case(
        name=f"shade_asset_{_shot}",
        top="tb_shade",
        sources=[
            "rtl/tb/common/tb_clkrst.sv",
            "rtl/tb/common/vec_source.sv",
            "rtl/tb/common/vec_sink.sv",
            "rtl/src/common/sru_normalize_core.sv",
            "rtl/src/common/sru_rsqrt.sv",
            "rtl/src/shade/sru_shade.sv",
            "rtl/tb/shade/tb_shade.sv",
        ],
        export=_asset_export(_shot),
        default_n=0,
    )


# --------------------------------------------------------------------------- 随机

def _rand_materials(rng) -> list:
    """随机但合法的材质表：极值行 + 覆盖所有 rim_power 的行 + 随机行。"""
    def mk(mtoon, cls="other"):
        return {"mtoon": mtoon, "shade_class": cls}

    mats = []
    # 0：sh 的 0/256 两端（a_q16 = 0、span = 65536）
    mats.append(mk({"shading_toony": 0.5, "shading_shift": -0.5,
                    "shade_over_base_linear": [0.5, 0.5, 0.5],
                    "rim_color": [0.0, 0.0, 0.0], "emissive_factor": [0.0, 0.0, 0.0]}))
    # 1：不受光照 + 自发光溢出夹取 + 六个标志位全开
    mats.append(mk({"shading_toony": 0.9, "shading_shift": 0.0,
                    "shade_over_base_linear": [0.25, 0.5, 0.75],
                    "rim_color": [1.0, 0.5, 0.25], "rim_fresnel_power": 3.0,
                    "rim_lift": 0.25, "rim_lighting_mix": 0.5,
                    "emissive_factor": [1.0, 1.0, 1.0], "emissive_strength": 8.0,
                    "outline_width": 1.0, "outline_width_mode": "world",
                    "outline_color": [0.1, 0.2, 0.3], "outline_lighting_mix": 0.25,
                    "shade_is_base_texture": False,
                    "uv_animation": {"scroll_u": 0.125, "scroll_v": -0.25},
                    "alpha_mode": "BLEND", "alpha_cutoff": 0.75}))
    # 2：边缘光 power 1、lift 0、mix 0（tt 下界用）
    mats.append(mk({"shading_toony": 0.8, "shading_shift": -0.25,
                    "shade_over_base_linear": [0.5, 0.25, 0.125],
                    "rim_color": [1.0, 1.0, 1.0], "rim_fresnel_power": 1.0,
                    "rim_lift": 0.0, "rim_lighting_mix": 0.0}))
    # 3：边缘光 power 8、lift 2.0（夹到 512）、mix 满值
    mats.append(mk({"shading_toony": 0.999, "shading_shift": 1.0,
                    "shade_over_base_linear": [0.0, 0.0, 0.0],
                    "rim_color": [1.0, 1.0, 1.0], "rim_fresnel_power": 8.0,
                    "rim_lift": 2.0, "rim_lighting_mix": 1.0}))
    # 4：眼睛类（unlit_eyes 两种取值都走到）
    mats.append(mk({"shading_toony": 0.7, "shade_over_base_linear": [0.3, 0.3, 0.3],
                    "emissive_factor": [0.05, 0.1, 0.15]}, "eye"))
    # 5：rim_power 0（夹到 1）、rim_mix 0.5、toony 0.999
    mats.append(mk({"shading_toony": 0.999, "shading_shift": 0.25,
                    "shade_over_base_linear": [0.9, 0.9, 0.9],
                    "rim_color": [0.5, 0.25, 0.75], "rim_fresnel_power": 0.0,
                    "rim_lift": 0.5, "rim_lighting_mix": 0.5}))
    # 6..11：power 2..7；12：power 9（夹到 8）
    for p in list(range(2, 8)) + [9]:
        mats.append(mk({"shading_toony": float(rng.uniform(0.0, 0.999)),
                        "shading_shift": float(rng.uniform(-1.0, 1.0)),
                        "shade_over_base_linear": [float(v) for v in rng.uniform(0, 1, 3)],
                        "rim_color": [float(v) for v in rng.uniform(0, 1, 3)],
                        "rim_fresnel_power": float(p),
                        "rim_lift": float(rng.uniform(0.0, 0.5)),
                        "rim_lighting_mix": float(rng.uniform(0.0, 1.0)),
                        "emissive_factor": [0.0, 0.0, 0.0]}))
    # 13..：随机
    while len(mats) < 24:
        mats.append(mk({
            "shading_toony": float(rng.uniform(0.0, 0.999)),
            "shading_shift": float(rng.uniform(-1.0, 1.0)),
            "shade_over_base_linear": [float(v) for v in rng.uniform(0, 1, 3)],
            "rim_color": [float(v) for v in rng.uniform(0, 1, 3)],
            "rim_fresnel_power": float(rng.uniform(-2.0, 12.0)),
            "rim_lift": float(rng.uniform(0.0, 0.8)),
            "rim_lighting_mix": float(rng.uniform(0.0, 1.0)),
            "emissive_factor": [float(v) for v in rng.uniform(0, 0.4, 3)],
            "alpha_mode": "OPAQUE" if rng.random() < 0.5 else "MASK",
        }, "hair" if rng.random() < 0.5 else "other"))
    return mats


def _rand_lights(rng):
    """随机灯光：light0 权重全 0、light1 与 light2 方向相反、半球光随机。"""
    from sru.shading.shade import Lights

    def unit(d):
        d = np.asarray(d, dtype=np.float64)
        n = float(np.linalg.norm(d))
        return np.rint(d / (n if n > 0 else 1.0) * (1 << 14)).astype(np.int64)

    d2 = unit(rng.normal(size=3))
    d1 = -d2
    d0 = np.array([0, 0, 1 << 14], dtype=np.int64)      # 光轴方向，配 sh 上下界
    dirs = np.stack([d0, d1, d2])
    weights = np.stack([np.zeros(3, dtype=np.int64),
                        rng.integers(0, 1 << 20, 3, dtype=np.int64),
                        rng.integers(0, 1 << 20, 3, dtype=np.int64)])
    hemi_dir = np.array([1 << 14, 0, 0], dtype=np.int64)  # 法线 ±x 配 t 的 0/256
    sky = rng.integers(0, 1 << 20, 3, dtype=np.int64)
    gnd = rng.integers(0, 1 << 20, 3, dtype=np.int64)
    return Lights(dirs_q14=dirs, weights_q12=weights, hemi_dir_q14=hemi_dir,
                  hemi_sky_q12=sky, hemi_ground_q12=gnd)


def _word(depth16: int, tx: int, ty: int, patch: int, rgb565: int) -> int:
    nf = (int(tx) & 0x1FF) | ((int(ty) & 0x1FF) << 9)
    return ((int(depth16) & 0xFFFF) << 48) | (nf << 30) \
        | ((int(patch) & 0x3FFF) << 16) | (int(rgb565) & 0xFFFF)


def _probe(gbuf, depth, camera, table, patch_material, lights, unlit_eyes,
           background):
    """`_shade_core`（颜色模式、无阴影、无描边）的逐式复制品 + 分支计数。

    只用于导出时的自洽检查与覆盖统计；期望值仍来自 `shade.shade`。
    """
    from sru.core import golden
    from sru.shading import shade as S

    xp = np
    pmat = np.asarray(patch_material, dtype=np.int64).reshape(-1)
    h, w = np.asarray(depth).shape
    d = golden.unpack_gbuffer(gbuf)
    depth16 = np.asarray(d["depth"], dtype=np.int64)
    depth_q12 = depth16 << 4
    covered = np.asarray(depth) != -1
    pid = np.asarray(d["patch_id"], dtype=np.int64)
    n9 = np.asarray(d["normal"], dtype=np.int64)
    mat = pmat[np.clip(pid, 0, pmat.shape[0] - 1)]
    mat = np.where(covered, mat, np.int64(0))

    rgb565 = np.asarray(d["rgb565"], dtype=np.int64)
    r5, g6, b5 = (rgb565 >> 11) & 31, (rgb565 >> 5) & 63, rgb565 & 31
    r8 = (r5 << 3) | (r5 >> 2)
    g8 = (g6 << 2) | (g6 >> 4)
    b8 = (b5 << 3) | (b5 >> 2)
    lut_in = np.asarray(S._SRGB_TO_LIN, dtype=np.int64)
    alb = np.stack([lut_in[r8], lut_in[g8], lut_in[b8]], axis=-1)

    flip = n9[..., 2] < 0
    n9 = np.where(flip[..., None], -n9, n9)
    n_q14 = S._normalize_comp((n9[..., 0], n9[..., 1], n9[..., 2]), xp)

    arr = table.arrays(xp)
    flags = arr["flags"][mat]
    cls = arr["class_id"][mat]
    unlit = (flags & S.FLAG_UNLIT) != 0
    if not unlit_eyes:
        unlit = unlit & (cls != S.CLASS_EYE)

    light_dir = np.asarray(lights.dirs_q14, dtype=np.int64)
    light_w = np.asarray(lights.weights_q12, dtype=np.int64)
    shade_mul = arr["shade_mul"][mat]
    a_q16 = arr["a_q16"][mat]
    inv = arr["inv"][mat]

    sh_all = np.zeros((h, w, 3), dtype=np.int64)
    direct = np.zeros_like(alb)
    for li in range(light_dir.shape[0]):
        dl = light_dir[li]
        dot_q16 = np.right_shift(n_q14[..., 0] * dl[0] + n_q14[..., 1] * dl[1]
                                 + n_q14[..., 2] * dl[2], 12)
        sh = S._shading_q8(dot_q16, a_q16, inv, xp)
        sh_all[..., li] = sh
        k = shade_mul + np.right_shift((256 - shade_mul) * sh[..., None], 8)
        direct = direct + np.right_shift(k * light_w[li], 8)

    hd = np.asarray(lights.hemi_dir_q14, dtype=np.int64)
    hemi_dot = np.right_shift(n_q14[..., 0] * hd[0] + n_q14[..., 1] * hd[1]
                              + n_q14[..., 2] * hd[2], 12)
    t = np.clip(128 + np.right_shift(hemi_dot, 9), 0, 256)
    sky = np.asarray(lights.hemi_sky_q12, dtype=np.int64)
    ground = np.asarray(lights.hemi_ground_q12, dtype=np.int64)
    hemi = ground + np.right_shift((sky - ground) * t[..., None], 8)
    total = direct + hemi
    lit = np.right_shift(alb * total, 12)
    lin = np.where(unlit[..., None], alb, lit)
    emis = arr["emissive"][mat]
    lin = lin + (emis << 4)

    rim_on = (flags & S.FLAG_RIM) != 0
    px = np.broadcast_to(np.arange(w, dtype=np.int64)[None, :], (h, w))
    py = np.broadcast_to(np.arange(h, dtype=np.int64)[:, None], (h, w))
    focal = max(int(camera.focal), 1)
    inv2f_q16 = int(round((1 << 16) / (2.0 * focal)))
    dx = (2 * px + 1 - w) * depth_q12
    dy = -(2 * py + 1 - h) * depth_q12
    pos = np.stack([np.right_shift(dx * inv2f_q16, 16),
                    np.right_shift(dy * inv2f_q16, 16), -depth_q12], axis=-1)
    v_q14 = S._normalize_comp([-pos[..., 0], -pos[..., 1], -pos[..., 2]], xp)
    dotnv = np.right_shift(n_q14[..., 0] * v_q14[..., 0]
                           + n_q14[..., 1] * v_q14[..., 1]
                           + n_q14[..., 2] * v_q14[..., 2], 20)
    lift = arr["rim_lift"][mat]
    tt = np.clip(256 - dotnv + lift, 0, 256)
    p = arr["rim_power"][mat]
    tpow = tt
    for k in range(S.RIM_POWER_MAX - 1):
        tpow = np.where(p > (k + 1), np.right_shift(tpow * tt, 8), tpow)
    rim_col = arr["rim_color"][mat]
    rim_lin = np.right_shift(rim_col * tpow[..., None], 8) << 4
    rim_mix = 256 + np.right_shift(arr["rim_mix"][mat][..., None]
                                   * (total - S.COL_ONE), 12)
    lin = lin + np.where(rim_on[..., None],
                         np.right_shift(rim_lin * rim_mix, 8), np.int64(0))
    out = S._linear_to_srgb(lin, xp, np.asarray(S._LIN_TO_SRGB, dtype=np.int64))
    out = np.where(covered[..., None], out, np.int64(background))

    sel = covered
    counts = {
        "covered": int(covered.sum()),
        "uncovered": int((~covered).sum()),
        "flags_bit": [int((((flags >> b) & 1).astype(bool) & sel).sum()) for b in range(6)],
        "unlit": int((unlit & sel).sum()),
        "lit": int(((~unlit) & sel).sum()),
        "rim_on": int((rim_on & sel).sum()),
        "rim_off": int(((~rim_on) & sel).sum()),
        "emis_on": int((np.any(emis > 0, axis=-1) & sel).sum()),
        "emis_off": int((np.all(emis == 0, axis=-1) & sel).sum()),
        "sh_lo": int(((sh_all == 0).any(axis=-1) & sel).sum()),
        "sh_hi": int(((sh_all == 256).any(axis=-1) & sel).sum()),
        "sh_mid": int((((sh_all > 0) & (sh_all < 256)).any(axis=-1) & sel).sum()),
        "ht_lo": int(((t == 0) & sel).sum()),
        "ht_hi": int(((t == 256) & sel).sum()),
        "ht_mid": int((((t > 0) & (t < 256)) & sel).sum()),
        "tt_lo": int(((tt == 0) & sel).sum()),
        "tt_hi": int(((tt == 256) & sel).sum()),
        "tt_mid": int((((tt > 0) & (tt < 256)) & sel).sum()),
        "pow": [int(((p == k) & sel & rim_on).sum()) for k in range(9)],
        "clamp_lo": int(((lin < 0).any(axis=-1) & sel).sum()),
        "clamp_hi": int(((lin > 65535).any(axis=-1) & sel).sum()),
        "clamp_mid": int((((lin >= 0) & (lin <= 65535)).all(axis=-1) & sel).sum()),
    }
    return np.asarray(out, dtype=np.uint8), counts


def _random_export(params: dict):
    from sru.shading import shade as S

    n = int(params["n"])
    seed = int(params["seed"])
    if n < 0:
        raise ValueError(f"n 不能为负：{n}")
    rng = np.random.default_rng(seed)
    unlit_eyes = (seed % 2) == 1          # seed 奇偶各走一种；导出时打印
    background = int(rng.integers(0, 256))
    focal = int(rng.integers(300, 2000))
    w = 256
    h = max(4, (n + w - 1) // w + 1)
    npix = w * h
    if n > npix:
        raise ValueError(f"n = {n} 超过随机帧 {w}x{h}")

    mats = _rand_materials(rng)
    table = S.ShadeTable.from_materials(mats)
    arr = table.arrays()
    nmat = len(table)
    pmat_full = (np.arange(NPM, dtype=np.int64) % nmat)
    lights = _rand_lights(rng)

    # ---- 固定记录：每个材质行一条 + 各个 clip 的上下界 ----
    def corner_positions():
        return [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]

    forced = []          # (px, py, word, covered)

    def add(px, py, word, covered=True):
        forced.append((int(px), int(py), int(word), bool(covered)))

    for i in range(nmat):                       # 每个材质至少一个像素
        add(i + 2, 1, _word(4000 + i * 17, 0, 0, i, 0x1234 ^ (i * 7919)))
    # sh 的上下界（row 0：a_q16 = 0、span = 65536；light0 = +z）
    add(0, 0, _word(4000, 0, 0, 0, 0x7BDE))       # n = +z -> sh = 256
    add(1, 0, _word(4000, 255, 0, 0, 0x7BDE))     # n = +x -> sh = 0
    # 半球光 t 的上界 / 下界（法线 ±x，半球光 +x）
    add(2, 0, _word(4000, 255, 0, 5, 0x0000))     # t = 256
    add(3, 0, _word(4000, -255, 0, 5, 0xFFFF))    # t = 0
    # tt 的下界（depth16 = 1、画面中心 -> pos = 0、v = +z、lift = 0 -> dotnv = 256）
    add(w // 2, h // 2, _word(1, 0, 0, 2, 0x7BDE))
    # tt 的上界（lift 夹到 512）
    add(4, 0, _word(4000, 0, 0, 3, 0x7BDE))
    # 线性色上界（不受光照 + 自发光满值 + albedo 满值）
    add(5, 0, _word(4000, 0, 0, 1, 0xFFFF))
    # 未覆盖像素（含深度 65535 的字）
    add(6, 0, 0, False)
    add(7, 0, _word(0xFFFF, 0, 0, 0, 0xFFFF), False)
    # 深度 0 / 1 / 65535
    add(8, 0, _word(0, 0, 0, 0, 0x0000))
    add(9, 0, _word(0xFFFF, 0, 0, 0, 0xFFFF))
    # 零法线字段（tx = ty = 0）
    add(10, 0, _word(4000, 0, 0, 0, 0x0001))
    # 四角
    for px, py in corner_positions():
        add(px, py, _word(1000, 0, 0, int(rng.integers(0, nmat)), 0xABCD))

    # 位置补重：同坐标往后挪（四角与上面的固定点可能撞）
    used = set()
    fixed = []
    for px, py, word, cov in forced:
        px %= w
        py %= h
        while (px, py) in used:
            px = (px + 1) % w
            if px == 0:
                py = (py + 1) % h
        used.add((px, py))
        fixed.append((px, py, word, cov))
    n_fixed = len(fixed)
    if n_fixed > n:
        raise ValueError(f"n = {n} 小于固定记录数 {n_fixed}")

    pool = np.array([i for i in range(npix) if (i % w, i // w) not in used],
                    dtype=np.int64)
    take = rng.choice(pool, n - n_fixed, replace=False)
    rest_py = (take // w).astype(np.int64)
    rest_px = (take % w).astype(np.int64)
    rest_word = np.array([_word(int(rng.integers(0, 1 << 16)),
                                int(rng.integers(-256, 256)),
                                int(rng.integers(-256, 256)),
                                int(rng.integers(0, nmat)),
                                int(rng.integers(0, 1 << 16)))
                          for _ in range(n - n_fixed)], dtype=np.uint64)

    px_all = np.array([f[0] for f in fixed] + rest_px.tolist(), dtype=np.int64)
    py_all = np.array([f[1] for f in fixed] + rest_py.tolist(), dtype=np.int64)
    word_all = np.array([f[2] for f in fixed] + rest_word.tolist(), dtype=np.uint64)
    cov_all = np.array([f[3] for f in fixed] + [True] * (n - n_fixed), dtype=bool)

    # ---- 假帧 + 金模型 ----
    gbuf = np.zeros((h, w), dtype=np.uint64)
    depth = np.full((h, w), -1, dtype=np.int64)
    for i in range(n):
        gbuf[py_all[i], px_all[i]] = word_all[i]
        if cov_all[i]:
            depth[py_all[i], px_all[i]] = 0

    class _F:
        pass

    frame = _F()
    frame.gbuffer = gbuf
    frame.depth = depth
    frame.color_bound = True

    cam = _F()
    cam.focal = focal
    rgb = np.asarray(S.shade(frame, None, table, pmat_full, lights, cam,
                             unlit_eyes=unlit_eyes, outline=False,
                             background=background, shadow=None), dtype=np.uint8)
    rgb_probe, counts = _probe(gbuf, depth, cam, table, pmat_full, lights,
                               unlit_eyes, background)
    bad = int(np.count_nonzero(np.any(rgb_probe != rgb, axis=-1)))
    if bad:
        raise ValueError(f"随机向量：带计数复制品与金模型 shade.shade 有 {bad} 像素不同")

    want = rgb[py_all, px_all]
    inv2f = int(round((1 << 16) / (2.0 * focal)))
    print(f"shade_random 向量：{n} 条（帧 {w}x{h}，固定 {n_fixed} 条；"
          f"seed={seed}，focal={focal}，inv2f={inv2f}，背景 {background}，"
          f"unlit_eyes={unlit_eyes}，材质 {nmat} 个）", flush=True)
    print("  分支覆盖：" + " ".join(
        f"{k}={v}" for k, v in counts.items()
        if k not in ("flags_bit", "pow")), flush=True)
    print("  标志位：" + " ".join(f"bit{b}={v}"
                                  for b, v in enumerate(counts["flags_bit"])), flush=True)
    print("  rim_power 1..8：" + " ".join(f"{k + 1}={v}"
                                          for k, v in enumerate(counts["pow"][1:])),
          flush=True)
    LAST_COUNTS.clear()
    LAST_COUNTS.update(counts)

    # 必须走到的分支（固定记录保证）。线性色的下界 0 不可达：灯光权重、albedo、
    # emissive、rim 都非负，rim_mix 最小为 0，所以只有上界 65535 会走到。
    need = (["flags_bit"] + ["unlit", "lit", "rim_on", "rim_off", "emis_on", "emis_off",
                             "sh_lo", "sh_hi", "sh_mid", "ht_lo", "ht_hi", "ht_mid",
                             "tt_lo", "tt_hi", "tt_mid", "clamp_hi", "clamp_mid",
                             "covered", "uncovered"])
    missing = [k for k in need if (counts[k] == 0)]
    if any(v == 0 for v in counts["flags_bit"]):
        missing.append("flags_bit")
    if any(counts["pow"][k] == 0 for k in range(1, 9)):
        missing.append("pow1..8")
    if missing:
        raise ValueError(f"随机向量没有走到这些分支：{missing}（n={n} 太小？）")

    ins = [
        _pm_stream(pmat_full),
        _mat_stream(arr, nmat),
        *_lut_streams(),
        _cfg_stream(lights, focal, w, h, background, unlit_eyes),
        _in_stream(cov_all, word_all, px_all, py_all),
    ]
    exps = [_out_stream(want)]
    return ins, exps


CASES["shade_random"] = Case(
    name="shade_random",
    top="tb_shade",
    sources=[
        "rtl/tb/common/tb_clkrst.sv",
        "rtl/tb/common/vec_source.sv",
        "rtl/tb/common/vec_sink.sv",
        "rtl/src/common/sru_normalize_core.sv",
        "rtl/src/common/sru_rsqrt.sv",
        "rtl/src/shade/sru_shade.sv",
        "rtl/tb/shade/tb_shade.sv",
    ],
    export=_random_export,
    default_n=50000,
)
