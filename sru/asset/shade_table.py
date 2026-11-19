"""M4.1：从 VRM 材质生成着色参数表（离线/资产编译侧，允许浮点）。

资产现有的 `patch_material` 是每个**单元类别**一个号（`compile_asset` 里按
`sorted({u.category})` 生成，溟月 26 类），每片只存这个号。M4.1 不改这个粒度：
给每类填一张 MToon 参数行。这样 PATCH 块逐字节不变，只有 MATERIAL 块变。

单元 → VRM 材质的映射只靠 `safe_name`（`parts.py` 的命名规则
`<类别>_<节点名>_p<primitive号>`）和 glTF 的 nodes/meshes/primitives，
不在这里写溟月的零件名。

归类（skin/hair/eye/cloth/other）用 `classify_text` 的关键词规则，先看单元类别
（VRM 里一个材质可能被多种几何共用，见溟月的眼睛与脸皮共用 `Material_head.001`），
再看 VRM 材质名。规则写在关键词表里，换模型同样走这套。
"""

from __future__ import annotations

import re
from typing import Iterable, List, Optional

import numpy as np

# 与 scripts/m4_1_mtoon_params.py 同一套规则（那边是给人看的调查脚本）。
CATEGORY_RULES = (
    ("eye", ("eye", "iris", "pupil", "sclera", "cornea",
             "眼白", "虹膜", "瞳孔", "眼睛")),
    ("hair", ("hair", "bang", "fringe", "strand", "brow", "lash",
              "头发", "刘海", "发束", "发块", "眉毛", "睫毛")),
    ("cloth", ("cloth", "outfit", "dress", "skirt", "shirt", "sleeve",
               "uniform", "ribbon", "accessor", "upper_body", "lower_body",
               "服", "衣", "裙", "丝带", "配饰", "袖", "领", "布")),
    ("skin", ("skin", "face", "head", "lip", "mouth", "tongue", "teeth",
              "皮肤", "脸", "面", "唇", "口内", "牙", "舌", "皮")),
)

_P_UNIT = re.compile(r"_p(\d+)(?:_x(?:pos|neg))?$")


def classify_text(text: str) -> Optional[str]:
    """名称字符串 → 类别；没有关键词返回 None。"""
    low = str(text).lower()
    for cat, words in CATEGORY_RULES:
        if any(w in low for w in words):
            return cat
    return None


def _sanitize(name: str) -> str:
    from .parts import sanitize_name
    return sanitize_name(name)


def unit_material_index(model, safe_name: str) -> Optional[int]:
    """资产单元名 → VRM 材质号。

    `safe_name` 末尾是 `_p<primitive号>`（可再跟 `_xpos` / `_xneg`）。节点名可能
    含下划线，所以取「净化后的节点名是前缀的结尾、且最长」的那个节点。
    """
    m = _P_UNIT.search(str(safe_name))
    if not m:
        return None
    prim = int(m.group(1))
    stem = str(safe_name)[:m.start()]
    best = None
    for node in getattr(model, "nodes", []):
        if node.mesh is None or not (0 <= int(node.mesh) < len(model.meshes)):
            continue
        nn = _sanitize(node.name)
        if stem.endswith("_" + nn):
            if best is None or len(nn) > len(best[0]):
                best = (nn, int(node.mesh))
    if best is None:
        return None
    mesh = model.meshes[best[1]]
    prims = mesh.primitives
    if not (0 <= prim < len(prims)):
        return None
    return prims[prim].material


def _material_row(model, mat_index: int, category: str, shade_class: str,
                  unit_names: List[str]) -> dict:
    mat = model.materials[int(mat_index)]
    mt = dict(mat.mtoon or {})
    bcf = [float(x) for x in (list(mat.base_color_factor or [1, 1, 1, 1])
                              + [1, 1, 1, 1])[:3]]
    scf = [float(x) for x in (list(mat.shade_color_factor or [0.5, 0.5, 0.5])
                              + [0.5, 0.5, 0.5])[:3]]
    # 线性空间的「阴影色 / 底色」。shadeMultiplyTexture 与底色贴图是同一张
    # （见 scripts/m4_1_mtoon_params.py 的 same_as_base 列）时这是精确的；
    # 不同时这里退化成系数近似，代价写进结果文档。
    base_tex = (int(mat.base_color_texture)
                if mat.base_color_texture is not None else None)
    shade_tex = (int(mat.shade_texture)
                 if mat.shade_texture is not None else None)
    if base_tex is None and shade_tex is None:
        shade_is_base = True       # 两张都没有：只乘系数，精确
    elif base_tex is not None and shade_tex is not None and base_tex == shade_tex:
        shade_is_base = True       # 同一张贴图：阴影色 = 底色 × 系数，精确
    else:
        shade_is_base = False
    ratio = [(scf[k] / bcf[k]) if bcf[k] > 1e-8 else 0.0 for k in range(3)]
    # KHR_materials_emissive_strength：vrm.MaterialInfo 没单独字段，从原始 glTF 读。
    gltf_mats = getattr(getattr(model, "gltf", {}), "get", lambda *a, **k: [])("materials", [])
    raw = gltf_mats[int(mat_index)] if 0 <= int(mat_index) < len(gltf_mats) else {}
    emis = [float(x) for x in (list(raw.get("emissiveFactor", [0, 0, 0]))
                              + [0, 0, 0])[:3]]
    emis_strength = float(((raw.get("extensions") or {})
                           .get("KHR_materials_emissive_strength") or {})
                          .get("emissiveStrength", 1.0))
    return {
        "index": int(mat_index),
        "category": str(category),
        "shade_class": str(shade_class),
        "name": str(getattr(mat, "name", f"material_{mat_index}")),
        "unit_names": list(unit_names),
        "mtoon": {
            "base_color_factor": bcf,
            "shade_color_factor": scf,
            "shade_multiply_texture": (int(mat.shade_texture)
                                       if mat.shade_texture is not None else None),
            "base_color_texture": (int(mat.base_color_texture)
                                   if mat.base_color_texture is not None else None),
            "shade_is_base_texture": bool(shade_is_base),
            "shade_over_base_linear": ratio,
            "shading_shift": float(mt.get("shadingShiftFactor", 0.0) or 0.0),
            "shading_toony": float(mt.get("shadingToonyFactor", 0.9) or 0.9),
            "gi_equalization": float(mt.get("giEqualizationFactor", 1.0) or 1.0),
            "rim_color": [float(x) for x in
                          (mt.get("parametricRimColorFactor") or [0, 0, 0])],
            "rim_fresnel_power": float(mt.get("parametricRimFresnelPowerFactor", 5.0)
                                       or 5.0),
            "rim_lift": float(mt.get("parametricRimLiftFactor", 0.0) or 0.0),
            "rim_lighting_mix": float(mt.get("rimLightingMixFactor", 1.0)
                                      if mt.get("rimLightingMixFactor") is not None else 1.0),
            "matcap_texture": (mt.get("matcapTexture") or {}).get("index"),
            "matcap_factor": [float(x) for x in
                              (mt.get("matcapFactor") or [1, 1, 1])],
            "outline_width_mode": str(mt.get("outlineWidthMode", "none")),
            "outline_width": float(mt.get("outlineWidthFactor", 0.0) or 0.0),
            "outline_color": [float(x) for x in
                              (mt.get("outlineColorFactor") or [0, 0, 0])],
            "outline_lighting_mix": float(mt.get("outlineLightingMixFactor", 1.0)
                                          if mt.get("outlineLightingMixFactor") is not None else 1.0),
            "emissive_factor": emis,
            "emissive_strength": emis_strength,
            "alpha_mode": str(getattr(mat, "alpha_mode", "OPAQUE")),
            "alpha_cutoff": (float(mat.alpha_cutoff)
                             if getattr(mat, "alpha_cutoff", None) is not None
                             else 0.5),
            "double_sided": bool(getattr(mat, "double_sided", False)),
            "uv_animation": {
                "scroll_x": float(mt.get("uvAnimationScrollXSpeedFactor", 0.0) or 0.0),
                "scroll_y": float(mt.get("uvAnimationScrollYSpeedFactor", 0.0) or 0.0),
                "rotation": float(mt.get("uvAnimationRotationSpeedFactor", 0.0) or 0.0),
            },
        },
        # 运行时定点参数（由 sru.shade.runtime_params 填充，资产里也存一份，
        # M5 的 RTL 表直接吃这些整数，不再做浮点转换）。
        "runtime": {},
        "model_index": int(mat_index),
    }


def build_shade_materials(model, units: Iterable, categories: List[str]) -> list[dict]:
    """按资产的材质号顺序（= compile 里的 sorted(categories)）生成材质表。

    `units` 是 `sru.asset.cage.CageUnit` 列表（有 `safe_name` / `category`）。
    每个类别必须只对应一个 VRM 材质；否则报错（宁可失败，不静默混材质）。
    """
    by_cat: dict[str, list] = {}
    for u in units:
        by_cat.setdefault(str(u.category), []).append(u)
    rows = []
    for cat in categories:
        us = by_cat.get(cat, [])
        mats = {}
        for u in us:
            mi = unit_material_index(model, u.safe_name)
            if mi is not None:
                mats.setdefault(int(mi), []).append(u.safe_name)
        if not mats:
            raise SystemExit(f"[shade] 类别 {cat!r} 找不到 VRM 材质")
        if len(mats) > 1:
            detail = {k: v[:3] for k, v in mats.items()}
            raise SystemExit(f"[shade] 类别 {cat!r} 对应多个 VRM 材质 {detail}；"
                             f"请先在编译阶段拆分该类别")
        mi = next(iter(mats))
        cls = classify_text(cat) or classify_text(model.materials[mi].name) or "other"
        rows.append(_material_row(model, mi, cat, cls, mats[mi]))
    return rows
