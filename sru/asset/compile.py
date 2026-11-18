"""M2.5/M2.6 资产编译：拟合后的纯四边控制笼 -> .sru（0.2.1 模板面片 + 绑定）。

  python -m sru.asset.compile --budget 5000
  python -m sru.asset.compile --budget 5000 --no-fit
  python -m sru.asset.compile --budget 5000 --no-rig   # 只写静态面片
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .cage import load_units
from .format import SruAsset, read_sru, write_sru
from .stencil import (build_stencils, check_patch_geometry, describe_patch_problem)

REPO = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"

# 烘焙等级下限（按材质类别）。compile_asset 与离线实验工具共用同一张表，
# 改这里就是改生产规则；scripts/m2_42_rd.py 只读它，不自带例外表。
BAKE_LEVEL_FLOORS = {
    "头发-主发块": 32, "头发-摇摆束": 32, "衣服-上身": 32, "衣服-下身": 32,
    "衣服-裙摆": 32, "配饰": 32, "配饰-丝带": 32, "配饰-鲸尾": 32,
    "眼睛-眼白": 32, "眼睛-虹膜": 32, "眼睛-高光": 32,
    "眉毛": 32, "睫毛": 32, "脸皮": 16, "口内-牙": 16, "口内-唇": 32,
    # 舌头表面是逐片常数色时近景有斜向色带（M2.36 第 4 节），和嘴唇一样给 32 级
    "口内-舌": 32,
}
BAKE_LEVEL_MAX = 32

CATEGORY_COLOR = {
    "脸皮": (224, 170, 150),
    "脸部-额头": (224, 180, 160),
    "脸部-鼻子": (220, 160, 145),
    "脸部-耳朵": (220, 170, 155),
    "脸部-未识别": (210, 160, 150),
    "眼睛": (80, 150, 210),
    "眼睛-眼白": (242, 242, 248),
    "眼睛-虹膜": (62, 120, 196),
    "眼睛-高光": (255, 255, 255),
    "眉毛": (110, 80, 140),
    "睫毛": (130, 100, 160),
    "口内-内壁": (150, 70, 70),
    "口内-牙": (240, 235, 220),
    "口内-舌": (210, 100, 110),
    "口内-唇": (190, 100, 120),
    "头发-主发块": (190, 140, 80),
    "头发-摇摆束": (205, 160, 95),
    "衣服-上身": (100, 130, 200),
    "衣服-下身": (100, 160, 120),
    "衣服-裙摆": (90, 150, 110),
    "身体皮肤": (230, 200, 175),
    "头部-后脑皮肤": (210, 185, 165),
    "配饰": (140, 140, 140),
    "配饰-鲸尾": (90, 170, 170),
    "配饰-丝带": (200, 100, 170),
    "其它": (120, 120, 120),
}


def visible_levels(asset, margin: int = 2, min_level: int = 1):
    """按胸像与脸部两个镜头的 G-buffer 可见像素包围盒定每片贴图等级。

    边长上限 = 该片在两镜头里可见像素包围盒的最大边长 x margin，向上取 2 的幂，
    夹在 [1, 64]。完全不可见的片给 1（常数色/零位移）。
    """
    import numpy as np
    from .. import golden, quantize
    from ..raster import Camera, look_at
    from .bake import PRESETS

    P = int(asset.num_patches)
    ctrl = np.asarray(asset.control_points, dtype=np.int64)
    hi = np.zeros(P, dtype=np.int64)
    for preset in ("upper", "face", "full"):
        eye, target, fov = PRESETS[preset]
        cam = Camera(width=800, height=600, fov_y_deg=fov, view=look_at(eye, target))
        cam_q = quantize.quantize_camera(cam, rate=1.0)
        f = golden.render_stencil(
            ctrl, asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
            asset.stencil_weights, cam_q, stencil_frac_bits=int(asset.stencil_frac_bits),
            double_sided=np.asarray(asset.patch_double_sided),
            flip=np.asarray(asset.patch_flip), visibility="microquad")
        pid = np.asarray(f.patch_id, dtype=np.int64)
        cov = np.asarray(f.depth) != -1
        ys, xs = np.nonzero(cov)
        ids = pid[ys, xs]
        minx = np.full(P, 1 << 30, dtype=np.int64)
        maxx = np.full(P, -1, dtype=np.int64)
        miny = np.full(P, 1 << 30, dtype=np.int64)
        maxy = np.full(P, -1, dtype=np.int64)
        np.minimum.at(minx, ids, xs)
        np.maximum.at(maxx, ids, xs)
        np.minimum.at(miny, ids, ys)
        np.maximum.at(maxy, ids, ys)
        edge = np.maximum(maxx - minx + 1, maxy - miny + 1)
        edge = np.where(maxx >= 0, edge, 0)
        hi = np.maximum(hi, edge)
    asset._vis_edge = hi
    need = np.maximum(hi * int(margin), 1)
    log2 = np.zeros(P, dtype=np.int64)
    for b in range(6):
        log2 = np.where(need > (1 << log2), log2 + 1, log2)
    return (1 << np.clip(log2, 0, 6)).astype(np.int64)


def load_fitted_units(budget: int, fit: bool = True, cage_dir: Path | None = None,
                      fit_dir: Path | None = None):
    """读控制笼与拟合结果。

    ``cage_dir`` / ``fit_dir`` 用于读「逐零件混合档位」装出来的笼（M2.48）：
    默认分别是 `tmp/cage_grid/<budget>` 与 `tmp/fit/<budget>`，默认行为逐位不变。
    """
    units = load_units(budget) if cage_dir is None else load_units(budget, root=cage_dir)
    if not fit:
        return units
    fit_root = Path(fit_dir) if fit_dir is not None else (REPO / "tmp" / "fit" / str(budget))
    for u in units:
        p = fit_root / f"{u.safe_name}.npz"
        if p.exists():
            d = np.load(p)
            u.vertices = np.asarray(d["vertices"], dtype=np.float64)
    return units


def apply_level_floors(levels, vis_edge, categories, floors, always_floor=()):
    """把类别烘焙等级下限乘到每片上，返回新等级（int64 数组）。

    - 只在三镜头里可见（可见包围盒边长 > 0）的片才提等级，免得给看不见的片白花存储；
    - ``always_floor`` 里的类别不受这条限制：它们在三个预设镜头里看不见（闭嘴时被嘴唇
      挡住），但近景表情里会露出，逐片常数色会变成色块。``口内-舌`` 就是这种（M2.36）。
    """
    levels = np.asarray(levels, dtype=np.int64).copy()
    vis_edge = np.asarray(vis_edge, dtype=np.int64)
    for p in range(len(levels)):
        cat = categories[p]
        fl = floors.get(cat, 1)
        if vis_edge[p] > 0 or cat in always_floor:
            levels[p] = max(int(levels[p]), int(fl))
    return levels


def compile_asset(budget: int, fit: bool = True, out: Path | None = None,
                  rig: bool = True, model_path: Path | None = None,
                  verbose: bool = False, bake: bool = True,
                  bake_units=None, disp_edge: str = "shared",
                  cage_dir: Path | None = None, fit_dir: Path | None = None,
                  color_mode: str = "nearest", color_sample: str = "base",
                  level_rule: str = "intrinsic", level_opts: dict | None = None,
                  edge_clamp_mm: float | None = None,
                  shade_mtoon: bool = False) -> SruAsset:
    """编译整套资产。

    ``disp_edge`` 选择烘焙的位移边界模式（写进资产的 DISP_EDGE 块）：
    - ``"shared"``（**默认，M2.63 起**）：公共边共用位移（M2.44/M2.45），产出与正式资产
      同一份（chunk 逐位相同，差别只有 META 里记录的源目录，见 M2.63 结果文档）；
    - ``"zero"``：0.4.0 的旧模式，面片四条边上的位移恒为 0（规范 14.8 的兼容路径），
      重编旧资产要显式传它，并配合 `--level-rule view` 与旧笼目录。

    ``cage_dir`` / ``fit_dir``：读哪个笼目录与拟合目录（M2.48 的逐零件混合档位）。
    默认 `tmp/cage_grid/<budget>` / `tmp/fit/<budget>`。

    ``color_sample``：颜色取在哪个位置上（M2.50）。``"base"``（默认）= 未位移的面片
    曲面点，输出逐位不变；``"displaced"`` = 位移后该 (u,v) 实际落到的点。

    ``level_rule``：每片贴图等级怎么定（M2.53/M2.63）。``"intrinsic"``（**默认**）=
    只由该片自己的几何与贴图/位移内容决定（`sru.asset.levels`），不使用任何零件名；
    ``"view"`` = 三个预设镜头的可见像素包围盒 + 类别下限表（旧规则，要复现旧资产时显式传）。
    """
    if disp_edge not in ("zero", "shared"):
        raise SystemExit(f"未知 --disp-edge {disp_edge!r}（只能是 zero 或 shared）")
    if color_sample not in ("base", "displaced"):
        raise SystemExit(f"未知 --color-sample {color_sample!r}（只能是 base 或 displaced）")
    if level_rule not in ("view", "intrinsic"):
        raise SystemExit(f"未知 --level-rule {level_rule!r}（只能是 view 或 intrinsic）")
    shared_edges = (disp_edge == "shared")
    units = load_fitted_units(budget, fit=fit, cage_dir=cage_dir, fit_dir=fit_dir)
    model = None
    if not units:
        raise SystemExit(f"没有找到 budget {budget} 的控制笼")
    vs, qs, patch_unit, crease = [], [], [], []
    off = 0
    for i, u in enumerate(units):
        vs.append(u.vertices)
        qs.append(u.quads + off)
        patch_unit.append(np.full(u.quads.shape[0], i, dtype=np.int64))
        ce = getattr(u, "crease_edges", None)
        if ce is not None and len(ce):
            crease.append(np.asarray(ce, np.int64) + off)
        off += u.vertices.shape[0]
    V = np.concatenate(vs, axis=0)
    Q = np.concatenate(qs, axis=0).astype(np.int64)
    patch_unit = np.concatenate(patch_unit)
    CR = np.concatenate(crease, axis=0) if crease else None

    st = build_stencils(V, Q, crease=CR)
    # 模板自检：塌陷的面片直接失败（打印单元名与面片号），避免静默产出。
    report = check_patch_geometry(V, Q, st, patch_unit=patch_unit,
                                  unit_names=[u.safe_name for u in units])
    if report["collapsed_count"]:
        raise SystemExit("[compile] " + describe_patch_problem(report["collapsed"], "collapsed")
                         + f"（共 {report['collapsed_count']} 片）")
    if report["corner_bad_count"]:
        raise SystemExit("[compile] " + describe_patch_problem(report["corner_bad"], "corner")
                         + f"（共 {report['corner_bad_count']} 片）")
    if report["inflated_count"]:
        print(f"[compile] 警告：{report['inflated_count']} 片面积比 > {report['area_high']}"
              f"（笼上四边面退化，面片本身未塌）："
              + describe_patch_problem(report["inflated"], "inflated"))
    if report["nonmanifold_count"]:
        raise SystemExit("[compile] " + describe_patch_problem(
            [(nm, pi, 0.0) for nm, pi in report["nonmanifold"]], "nonmanifold")
            + f"（共 {report['nonmanifold_count']} 片）；笼拓扑必须先在建笼阶段清理")
    ctrl_q = np.rint(V * (1 << 12)).astype(np.int64)

    # 每片材质：按单元类别合并成少量材质表。PATCH 的 material 号就是这张表
    # 的下标；M4.1 的 `--shade-mtoon` 只换表的内容，不改面片号和 PATCH 字节。
    cats = sorted({u.category for u in units})
    cat_id = {c: i for i, c in enumerate(cats)}
    mat_ids = np.array([cat_id[units[i].category] for i in patch_unit], dtype=np.int32)
    materials = []
    write_version = None
    if shade_mtoon:
        if model is None:
            from .vrm import load_vrm
            mp = Path(model_path) if model_path is not None else DEFAULT_MODEL
            if not mp.exists():
                raise SystemExit(f"找不到模型 {mp}；--shade-mtoon 需要读 MToon 参数")
            model = load_vrm(mp)
        from .shade_table import build_shade_materials
        from ..shade import runtime_params
        materials = build_shade_materials(model, units, cats)
        for row in materials:
            row["runtime"] = runtime_params(row)
        from .format import FORMAT_VERSION_MATERIAL
        write_version = FORMAT_VERSION_MATERIAL
        print(f"[compile] shade-mtoon: {len(materials)} 个材质行，"
              f"PATCH material 号不变，文件版本 0.5.1")
    else:
        for c in cats:
            r, g, b = CATEGORY_COLOR.get(c, (128, 128, 128))
            materials.append({"category": c, "color": [int(r), int(g), int(b)]})

    # M2.4e：裁剪距离场（离线烘焙；不增加控制点）
    from .trim import TRIM_N_DEFAULT, TRIM_RANGE_MM, TRIM_TAU_MM, bake_unit

    trim_blocks = []
    trim_keep = []
    trim_used = 0
    trim_total = 0
    trim_crop = 0.0
    for u in units:
        tb = bake_unit(u.vertices, u.quads, u.orig_vertices, u.orig_tris,
                       u.orig_comp, u.cage_comp, N=TRIM_N_DEFAULT,
                       tau_mm=TRIM_TAU_MM, range_mm=TRIM_RANGE_MM)
        trim_blocks.append(tb.data)
        trim_keep.append(tb.all_keep)
        trim_used += int(tb.stats.get("trim_patches", 0))
        trim_total += int(tb.stats.get("patches", 0))
        trim_crop += tb.cropped_fraction * tb.stats.get("patches", 0)
    trim_data = (np.concatenate(trim_blocks, axis=0) if trim_blocks
                 else np.zeros((0, TRIM_N_DEFAULT, TRIM_N_DEFAULT), dtype=np.uint8))
    trim_all_keep = (np.concatenate(trim_keep, axis=0) if trim_keep
                     else np.zeros(0, dtype=np.uint8))
    trim_crop = float(trim_crop / max(trim_total, 1))
    print(f"[compile] trim: {trim_used}/{trim_total} 片需要裁剪，"
          f"全保留 {trim_total - trim_used} 片，平均裁掉面积 {trim_crop:.3f}")

    # M2.6：蒙皮 + 表情增量 + 骨骼表 + 摇摆骨骼
    rig_obj = None
    rig_meta = {}
    if rig:
        from .rig import build_rig
        from .vrm import load_vrm

        if model is None:
            mp = Path(model_path) if model_path is not None else DEFAULT_MODEL
            if not mp.exists():
                raise SystemExit(f"找不到模型 {mp}；可用 --no-rig 只编译静态面片")
            model = load_vrm(mp)
        rig_obj = build_rig(model, units, verbose=verbose)
        rig_meta = dict(rig_obj.metadata)
        if rig_obj.cp_bone_indices.shape[0] != V.shape[0]:
            raise RuntimeError("绑定转移的控制点数与笼顶点数不一致")

    bake_res = None
    bake_meta = {}
    if bake and model is None:
        from .vrm import load_vrm
        mp = Path(model_path) if model_path is not None else DEFAULT_MODEL
        if not mp.exists():
            raise SystemExit(f"找不到模型 {mp}；可用 --no-bake 只编译几何")
        model = load_vrm(mp)

    P = st.num_patches
    asset = SruAsset(
        ctrl_frac_bits=12,
        control_points=ctrl_q,
        patch_indices=np.zeros((0, 4, 4), dtype=np.int64),
        patch_basis=np.zeros(P, dtype=np.int8),
        patch_material=mat_ids,
        patch_double_sided=np.array([1 if units[int(patch_unit[i])].double_sided else 0
                                     for i in range(P)], dtype=np.uint8),
        patch_flip=np.zeros(P, dtype=np.uint8),
        patch_texture_slot=np.full(P, -1, dtype=np.int32),
        patch_max_displacement=np.zeros(P, dtype=np.int32),
        materials=materials,
        metadata={
            "source": "DeepSeek-chan.vrm",
            "license": "CC BY-NC-SA 4.0",
            "credit": "required",
            "generator": "sru.asset.compile 0.2.2",
            "budget": int(budget),
            "num_units": len(units),
            "control_points": int(ctrl_q.shape[0]),
            "patches": int(P),
            "patch_check": {
                "area_ratio_min": round(float(report["area_ratio_min"]), 4),
                "area_ratio_median": round(float(report["area_ratio_median"]), 4),
                "area_ratio_max": round(float(report["area_ratio_max"]), 4),
                "corner_err_max_mm": round(float(report["corner_err_max_mm"]), 6),
                "collapsed": 0,
                "inflated": int(report["inflated_count"]),
                "nonmanifold": 0,
            },
            "trim": {
                "N": int(TRIM_N_DEFAULT),
                "range_mm": float(TRIM_RANGE_MM),
                "tau_mm": float(TRIM_TAU_MM),
                "patches_present": int(trim_used),
                "patches_all_keep": int(trim_total - trim_used),
                "cropped_fraction_mean": round(trim_crop, 4),
            },
            "rig": rig_meta,
            "bake": bake_meta,
            "disp_edge": disp_edge,
            **({"level_rule": level_rule} if level_rule != "view" else {}),
            **({"cage_dir": str(cage_dir)} if cage_dir is not None else {}),
            **({"fit_dir": str(fit_dir)} if fit_dir is not None else {}),
        },
        stencil_mode=True,
        patch_neighbors=st.patch_neighbors,
        patch_row_template=st.patch_row_template.astype(np.int64),
        patch_row_local=st.patch_row_local,
        stencil_weights=[np.asarray(w, dtype=np.int64) for w in st.row_template_weights],
        stencil_slots=[np.asarray(x, dtype=np.int64) for x in (st.row_template_slots or [])],
        stencil_frac_bits=14,
        trim_N=TRIM_N_DEFAULT,
        trim_range_mm=TRIM_RANGE_MM,
        trim_tau_mm=TRIM_TAU_MM,
        trim_all_keep=trim_all_keep,
        trim_data=trim_data,
    )
    if bake:
        from .bake import bake_asset
        from .stencil import patch_control_points
        C_all = patch_control_points(V, st)
        in_level_opts = None
        if level_rule == "intrinsic":
            # M2.55：等级完全由该片自己的内容决定（颜色参考 = 贴图纹素数上限，
            # 位移 = 试点场内容自适应），这里只给占位值；内容自适应在 `bake_asset` 里做。
            from .levels import DEFAULTS
            in_level_opts = dict(DEFAULTS)
            in_level_opts.update(level_opts or {})
            levels = np.ones(int(asset.num_patches), dtype=np.int64)
        else:
            levels = visible_levels(asset)
            # 类别下限（只对可见片）与等级上限，控制存储
            floors = BAKE_LEVEL_FLOORS
            vis = np.asarray(getattr(asset, "_vis_edge", np.zeros(int(asset.num_patches))),
                             dtype=np.int64)
            cat_of_patch = [units[int(i)].category for i in patch_unit]
            # 三个预设镜头都看不到、但近景（张嘴表情）会看到的片：下限不受可见性限制。
            # 口内-舌在闭嘴的预设镜头里可见边长为 0（等级 1 = 整片一个常数色），
            # 张嘴近景上就成了逐片色块（M2.36 第 4 节的斜向色带）。
            levels = apply_level_floors(levels, vis, cat_of_patch, floors,
                                        always_floor=("口内-舌",))
            levels = np.minimum(levels, BAKE_LEVEL_MAX)
        bake_res = bake_asset(units, C_all, patch_unit, model, levels=levels,
                             budget=budget, verbose=verbose,
                             only_units=(set(bake_units) if bake_units else None),
                             shared_edges=shared_edges,
                             cap_mode=("patch" if shared_edges else None),
                             color_mode=color_mode, color_sample=color_sample,
                             level_rule=level_rule, level_opts=in_level_opts,
                             edge_clamp_mm=edge_clamp_mm)
        bake_meta = dict(bake_res.stats)
        asset.metadata["bake"] = bake_meta
        print(f"[compile] bake: {bake_res.total_bytes()} B（全 64×64 为 "
              f"{bake_res.bytes_full64()} B），等级 {bake_meta['level_hist']}，"
              f"位移等级 {bake_meta.get('disp_level_hist', bake_meta['level_hist'])}，"
              f"常数片 disp {bake_meta['disp_const_patches']} / "
              f"color {bake_meta['color_const_patches']}，"
              f"无交点 {bake_meta['nohit_frac_mean']:.3f}")
    if bake_res is not None:
        asset.bake_level_log2 = np.log2(bake_res.level_color()).astype(np.uint8)
        # M2.58：位移等级表与颜色表不同时写第二张；相同时保持 None（0.4.1 布局）。
        _ld = np.log2(bake_res.level_disp()).astype(np.uint8)
        asset.bake_disp_level_log2 = (
            None if np.array_equal(asset.bake_level_log2, _ld) else _ld)
        asset.bake_disp_step_q16 = np.asarray(bake_res.step_q16, dtype=np.int32)
        asset.bake_disp = list(bake_res.disp)
        asset.bake_color = list(bake_res.color)
        asset.bake_alpha = list(bake_res.alpha)
        flags = (np.asarray(bake_res.disp_const, dtype=np.uint8)
                 | (np.asarray(bake_res.color_const, dtype=np.uint8) << 1)
                 | (np.asarray(bake_res.alpha_const, dtype=np.uint8) << 2))
        asset.bake_flags = flags.astype(np.uint8)
        asset.bake_color_mode = 1
        asset.patch_max_displacement = np.rint(
            np.asarray(bake_res.max_disp_mm, dtype=np.float64) * 1e-3 * 4096).astype(np.int32)
        if shared_edges:
            from .bake import disp_edge_payload
            asset.disp_edge = disp_edge_payload(bake_res)
            asset.metadata["disp_edge_stats"] = {
                **dict(bake_res.stats.get("disp_edge_stats", {})),
                "edge_reason": dict(bake_res.stats.get("edge_reason", {})),
                "edge_maps_written": int(bake_res.stats.get("edge_maps_written", 0)),
            }
    if rig_obj is not None:
        asset.bone_names = list(rig_obj.bone_names)
        asset.bone_parents = np.asarray(rig_obj.bone_parents, dtype=np.int32)
        asset.bone_rest_matrices = np.asarray(rig_obj.bone_rest_matrices, dtype=np.float64)
        asset.bone_inverse_bind_matrices = np.asarray(rig_obj.bone_inverse_bind_matrices,
                                                      dtype=np.float64)
        asset.bone_nodes = [int(x) for x in rig_obj.bone_nodes]
        asset.humanoid = {str(k): int(v) for k, v in rig_obj.humanoid.items()}
        asset.cp_bone_indices = np.asarray(rig_obj.cp_bone_indices, dtype=np.int32)
        asset.cp_bone_weights = np.asarray(rig_obj.cp_bone_weights, dtype=np.int32)
        asset.skin_weight_frac = 12
        asset.expression_names = list(rig_obj.expression_names)
        asset.expression_increments = list(rig_obj.expression_increments)
        asset.expr_frac_bits = int(rig_obj.expr_frac_bits)
        asset.spring_data = rig_obj.spring_data
    if out is not None:
        write_sru(out, asset, version=write_version)
    return asset


def verify_roundtrip(path: Path, asset: SruAsset) -> dict:
    """写回后读，逐位核对绑定/表情/控制点数据。"""
    a2 = read_sru(path)
    checks = {
        "control_points": np.array_equal(np.asarray(asset.control_points), np.asarray(a2.control_points)),
    }
    if np.asarray(asset.bake_level_log2).size:
        # M2.58：两张等级表都要往返（0.4.1 布局读回来两张相同）
        lc, ld = asset.level_log2_tables()
        c2, d2 = a2.level_log2_tables()
        checks["bake_levels"] = (np.array_equal(lc, c2) and np.array_equal(ld, d2)
                                 and lc.size == a2.num_patches)
    if asset.cp_bone_indices is not None and np.asarray(asset.cp_bone_indices).size:
        checks.update({
            "cp_bone_indices": np.array_equal(np.asarray(asset.cp_bone_indices), np.asarray(a2.cp_bone_indices)),
            "cp_bone_weights": np.array_equal(np.asarray(asset.cp_bone_weights), np.asarray(a2.cp_bone_weights)),
            "bone_rest_matrices": np.array_equal(np.asarray(asset.bone_rest_matrices),
                                                 np.asarray(a2.bone_rest_matrices)),
            "bone_inverse_bind_matrices": np.array_equal(np.asarray(asset.bone_inverse_bind_matrices),
                                                         np.asarray(a2.bone_inverse_bind_matrices)),
            "expression_increments": asset.expression_increments == a2.expression_increments,
            "expression_names": list(asset.expression_names) == list(a2.expression_names),
            "bone_nodes": list(asset.bone_nodes) == list(a2.bone_nodes),
            "humanoid": dict(asset.humanoid) == dict(a2.humanoid),
            "spring_data": asset.spring_data == a2.spring_data,
        })
    if asset.disp_edge is not None:
        de2 = a2.disp_edge or {}
        checks["disp_edge"] = (de2 != {} and all(
            np.array_equal(np.asarray(asset.disp_edge[k]), np.asarray(de2[k]))
            for k in ("patch_edge_id", "patch_edge_flip", "patch_edge_pinned",
                      "patch_degenerate", "patch_corner_vid", "edge_cols",
                      "edge_len", "edge_step_q16", "vert_disp", "vert_step_q16")))
    elif a2.disp_edge is not None:
        checks["disp_edge_absent"] = False
    if not all(checks.values()):
        raise RuntimeError(f"资产往返不一致: {checks}")
    return checks


def main(argv=None):
    ap = argparse.ArgumentParser(description="编译 M2.4/M2.6 模板面片 + 绑定资产")
    ap.add_argument("--budget", type=int, default=5000)
    ap.add_argument("--no-fit", action="store_true", help="使用未拟合的控制笼")
    ap.add_argument("--no-rig", action="store_true", help="不写蒙皮/表情/摇摆骨骼块")
    ap.add_argument("--no-bake", action="store_true", help="不烘焙位移/颜色/alpha 贴图")
    ap.add_argument("--bake-units", nargs="*", default=None,
                    help="调试：只烘焙这些单元（其余存常数），用于快速迭代")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--color-mode", choices=("nearest", "region"), default="nearest",
                    help="取色候选范围：nearest（默认，逐位不变）/ region（M2.49 沿原网格连通区域）")
    ap.add_argument("--color-sample", choices=("base", "displaced"), default="base",
                    help="取色位置：base（默认，未位移曲面，逐位不变）/ "
                         "displaced（位移后该 (u,v) 实际落到的点，M2.50）")
    ap.add_argument("--disp-edge", choices=("zero", "shared"), default="shared",
                    help="位移边界模式：shared = 公共边共用位移（默认，M2.63 起的正式资产）；"
                         "zero = 0.4.0 旧规则（面片边界位移恒 0，复现旧资产时显式传）")
    ap.add_argument("--shade-mtoon", action="store_true",
                    help="MATERIAL 写 MToon 派生参数与运行时定点表（格式 0.5.1）；"
                         "默认不写，输出与之前逐字节相同")
    ap.add_argument("--edge-clamp-mm", type=float, default=None,
                    help="共享边模式下把每片最外一圈夹到里面一圈 ±该容差（mm）；"
                         "默认 None = 不做（输出逐位不变），M2.62")
    ap.add_argument("--level-rule", choices=("view", "intrinsic"), default="intrinsic",
                    help="每片贴图等级规则：intrinsic = 只由该片自己的几何与贴图/"
                         "位移内容决定（默认，M2.63 起，不使用零件名）；"
                         "view = 三个预设镜头的可见包围盒 + 类别下限（旧规则，"
                         "复现旧资产时显式传）")
    ap.add_argument("--density", type=float, default=None,
                    help="（已不使用，M2.55 起颜色参考 = 贴图纹素数上限）保留只为命令行兼容")
    ap.add_argument("--disp-density", type=float, default=None,
                    help="（已不使用，M2.55 起位移等级 = 试点场内容自适应）保留只为命令行兼容")
    ap.add_argument("--content-max", type=float, default=8.0,
                    help="intrinsic 颜色内容自适应：最大通道误差（灰度级，默认 8 ≈ RGB565 一步）")
    ap.add_argument("--content-rms", type=float, default=4.0,
                    help="intrinsic 颜色内容自适应：三通道 RMS 误差（灰度级，默认 4）")
    ap.add_argument("--color-min-level", type=int, default=16,
                    help="intrinsic 颜色等级下限（只对非常数色片；默认 16，M2.58）")
    ap.add_argument("--disp-max-mm", type=float, default=0.02,
                    help="intrinsic 位移内容自适应：95 分位误差上限（mm，默认 0.02）")
    ap.add_argument("--disp-rms-mm", type=float, default=0.006,
                    help="intrinsic 位移内容自适应：RMS 误差上限（mm，默认 0.006）")
    ap.add_argument("--disp-quantile", type=float, default=95.0,
                    help="intrinsic 位移判据的分位数（默认 95）")
    ap.add_argument("--disp-max-factor", type=float, default=4.0,
                    help="intrinsic 位移判据：最大误差 ≤ 该系数 × 分位阈值（默认 4）")
    ap.add_argument("--level-max", type=int, default=32,
                    help="intrinsic 规则的等级上限（默认 32；格式最大 64）")
    ap.add_argument("--cage-dir", type=Path, default=None,
                    help="笼目录（默认 tmp/cage_grid/<budget>；M2.48 的混合档位用）")
    ap.add_argument("--fit-dir", type=Path, default=None,
                    help="拟合结果目录（默认 tmp/fit/<budget>）")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    out = a.out or (REPO / "tmp" / f"mingyue_{a.budget}.sru")
    level_opts = None
    if a.level_rule == "intrinsic":
        level_opts = {"content_max": a.content_max, "content_rms": a.content_rms,
                      "color_min_level": a.color_min_level,
                      "disp_max_mm": a.disp_max_mm, "disp_rms_mm": a.disp_rms_mm,
                      "disp_quantile": a.disp_quantile,
                      "disp_max_factor": a.disp_max_factor,
                      "max_level": a.level_max}
        if a.density is not None:
            level_opts["density"] = float(a.density)
        if a.disp_density is not None:
            level_opts["disp_density"] = float(a.disp_density)
    asset = compile_asset(a.budget, fit=not a.no_fit, out=out, rig=not a.no_rig,
                          model_path=a.model, verbose=a.verbose,
                          bake=not a.no_bake, bake_units=a.bake_units,
                          disp_edge=a.disp_edge, cage_dir=a.cage_dir,
                          fit_dir=a.fit_dir, color_mode=a.color_mode,
                          color_sample=a.color_sample, level_rule=a.level_rule,
                          level_opts=level_opts, edge_clamp_mm=a.edge_clamp_mm,
                          shade_mtoon=a.shade_mtoon)
    checks = verify_roundtrip(out, asset)
    meta = dict(asset.metadata)
    de = asset.disp_edge
    print(json.dumps({
        "out": str(out),
        "control_points": asset.num_control_points,
        "patches": asset.num_patches,
        "disp_edge": a.disp_edge,
        "disp_edge_bytes": (int(de["edge_len"].sum()) + 4 * int(de["edge_len"].size)
                            + int(de["vert_disp"].size) + 4 * int(de["vert_step_q16"].size)
                            + 4 * 4 * int(asset.num_patches) + 5 * int(asset.num_patches))
        if de is not None else 0,
        "row_templates": len(asset.stencil_weights),
        "bones": len(asset.bone_names),
        "expressions": len(asset.expression_names),
        "expr_increments": int(sum(len(e.get("cps", [])) for e in asset.expression_increments)),
        "cp_bones_max": int((np.asarray(asset.cp_bone_weights) > 0).sum(axis=1).max())
        if np.asarray(asset.cp_bone_weights).size else 0,
        "roundtrip": all(checks.values()),
        **{k: v for k, v in meta.items() if k in ("budget",)},
        "size_bytes": int(out.stat().st_size),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
