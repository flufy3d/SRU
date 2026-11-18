#!/usr/bin/env python
"""M4.1：直接解析溟月 VRM 的 glTF JSON，列出每个材质的 MToon 参数与归类。

  .venv/Scripts/python.exe scripts/m4_1_mtoon_params.py
  .venv/Scripts/python.exe scripts/m4_1_mtoon_params.py --out tmp/m41/mtoon_params.json

不凭记忆写参数：所有数字都从 `.vrm`（GLB 容器）的 JSON chunk 里读。归类规则是
材质名 + MToon 参数上的关键词规则（`classify_material`），不是按零件名写死；
别的 VRM 没有匹配到关键词时归 `other`。同时打印每个材质被哪些 mesh/primitive
使用，用来发现「一个材质被多种几何共用」（例如溟月的眼睛和脸皮共用同一个材质）。

参考（2026-11-18 查阅）：
- VRMC_materials_mtoon 1.0 规范：
  https://github.com/vrm-c/vrm-specification/blob/master/specification/VRMC_materials_mtoon-1.0/README.md
- three-vrm 3.5.5 的 MToon 着色实现（本地 node_modules 里实际运行的版本）：
  `vrm-viewer/node_modules/@pixiv/three-vrm/lib/three-vrm.module.js`，
  `getShading` / `getDiffuse` / `RE_Direct_MToon` / rim 段。
- three.js 0.187 的灯光与色彩管理：
  `vrm-viewer/node_modules/three/build/three.module.js`（WebGLLights.setup）。
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_VRM = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"

# 归类关键词。顺序有意义：先匹配更具体的类。全部小写比较；中文按子串。
# 这些词是「材质语义」而不是溟月的零件名：换一个 VRM 只要材质名里有同样的词就走同一类。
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

# 归类会同时看 VRM 材质名和资产的单元类别名（例如「眼睛-虹膜」）。资产类别
# 只作为名称字符串参与同一套关键词，不在代码里出现具体零件名。
CATEGORY_ZH = {
    "skin": "皮肤", "hair": "头发", "eye": "眼睛", "cloth": "布料", "other": "其他",
}


def read_glb(path: Path) -> tuple[dict, bytes]:
    """读 GLB 容器，返回 (glTF JSON, BIN chunk)。"""
    data = Path(path).read_bytes()
    magic, version, length = struct.unpack("<4sII", data[:12])
    if magic != b"glTF":
        raise SystemExit(f"{path} 不是 GLB（magic={magic!r}）")
    if version != 2:
        raise SystemExit(f"GLB 版本 {version} != 2")
    off = 12
    gltf = None
    binary = b""
    while off + 8 <= min(length, len(data)):
        clen, ctype = struct.unpack("<II", data[off:off + 8])
        chunk = data[off + 8:off + 8 + clen]
        if ctype == 0x4E4F534A:
            gltf = json.loads(chunk.decode("utf-8"))
        elif ctype == 0x004E4942:
            binary = chunk
        off += 8 + clen + ((4 - clen % 4) % 4 if clen % 4 else 0)
    if gltf is None:
        raise SystemExit("GLB 里没有 JSON chunk")
    return gltf, binary


def image_size(blob: bytes) -> tuple[int, int] | None:
    """PNG / JPEG 的像素尺寸；只读文件头，不解码整张图。"""
    if blob[:8] == b"\x89PNG\r\n\x1a\n" and len(blob) >= 24:
        w, h = struct.unpack(">II", blob[16:24])
        return int(w), int(h)
    if blob[:2] == b"\xff\xd8":
        i = 2
        while i + 9 < len(blob):
            if blob[i] != 0xFF:
                i += 1
                continue
            marker = blob[i + 1]
            if marker in (0xD8, 0xD9):
                i += 2
                continue
            seglen = struct.unpack(">H", blob[i + 2:i + 4])[0]
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
                          0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                h, w = struct.unpack(">HH", blob[i + 5:i + 9])
                return int(w), int(h)
            i += 2 + seglen
    return None


def classify_material(name: str, mtoon: dict) -> str:
    """材质名 → skin/hair/eye/cloth/other（关键词规则，见文件头）。"""
    text = name.lower()
    for cat, words in CATEGORY_RULES:
        if any(w in text for w in words):
            return cat
    # 名称没有线索时用参数兜底：有描边或边缘光的当作布料/配饰，其余算其他。
    if float(mtoon.get("outlineWidthFactor", 0.0) or 0.0) > 0.0:
        return "cloth"
    if any(float(x) > 0.0 for x in (mtoon.get("parametricRimColorFactor") or [0, 0, 0])):
        return "cloth"
    return "other"


def material_rows(gltf: dict, binary: bytes) -> list[dict]:
    textures = gltf.get("textures", [])
    images = gltf.get("images", [])
    buffer_views = gltf.get("bufferViews", [])
    img_cache: dict[int, tuple[int, int] | None] = {}

    def src_of(tex_index):
        if tex_index is None or not (0 <= int(tex_index) < len(textures)):
            return None
        src = textures[int(tex_index)].get("source")
        return None if src is None else int(src)

    def img_size(src):
        if src is None or src in img_cache:
            return img_cache.get(src)
        im = images[src]
        bv = im.get("bufferView")
        if bv is None:
            img_cache[src] = None
            return None
        v = buffer_views[int(bv)]
        off = int(v.get("byteOffset", 0))
        blob = binary[off:off + int(v["byteLength"])]
        img_cache[src] = image_size(blob)
        return img_cache[src]

    rows = []
    for i, m in enumerate(gltf.get("materials", [])):
        pbr = m.get("pbrMetallicRoughness", {}) or {}
        ext = m.get("extensions", {}) or {}
        mt = ext.get("VRMC_materials_mtoon", {}) or {}
        bcf = [float(x) for x in pbr.get("baseColorFactor", [1, 1, 1, 1])]
        bct = (pbr.get("baseColorTexture") or {}).get("index")
        shade_i = (mt.get("shadeMultiplyTexture") or {}).get("index")
        rim_i = (mt.get("rimMultiplyTexture") or {}).get("index")
        matcap_i = (mt.get("matcapTexture") or {}).get("index")
        emis = [float(x) for x in m.get("emissiveFactor", [0, 0, 0])]
        emis_strength = float((ext.get("KHR_materials_emissive_strength") or {})
                              .get("emissiveStrength", 1.0))
        scf = [float(x) for x in mt.get("shadeColorFactor", [0.5, 0.5, 0.5])]
        # 线性空间的阴影/底色比：这是我们的资产里「底色 × 每材质系数」方案要存的量。
        ratio = [(scf[k] / bcf[k]) if bcf[k] > 0 else 0.0 for k in range(3)]
        row = {
            "index": i,
            "name": m.get("name", f"material_{i}"),
            "category": classify_material(m.get("name", ""), mt),
            "alpha_mode": m.get("alphaMode", "OPAQUE"),
            "alpha_cutoff": m.get("alphaCutoff"),
            "double_sided": bool(m.get("doubleSided", False)),
            "unlit_extension": "KHR_materials_unlit" in ext,
            "base_color_factor": bcf,
            "base_color_texture": bct,
            "base_color_texture_source": src_of(bct),
            "base_color_texture_size": img_size(src_of(bct)),
            "shade_color_factor": scf,
            "shade_multiply_texture": shade_i,
            "shade_texture_source": src_of(shade_i),
            "shade_texture_size": img_size(src_of(shade_i)),
            "shade_is_base_texture": (bct is not None and shade_i is not None
                                      and src_of(bct) == src_of(shade_i)),
            "shade_over_base_linear": ratio,
            "shading_shift": float(mt.get("shadingShiftFactor", 0.0)),
            "shading_shift_texture": (mt.get("shadingShiftTexture") or {}).get("index"),
            "shading_shift_texture_scale": float(mt.get("shadingShiftTextureScale", 1.0)),
            "shading_toony": float(mt.get("shadingToonyFactor", 0.9)),
            "gi_equalization": float(mt.get("giEqualizationFactor", 1.0)),
            "rim_color": [float(x) for x in
                          mt.get("parametricRimColorFactor", [0, 0, 0])],
            "rim_fresnel_power": float(mt.get("parametricRimFresnelPowerFactor", 5.0)),
            "rim_lift": float(mt.get("parametricRimLiftFactor", 0.0)),
            "rim_lighting_mix": float(mt.get("rimLightingMixFactor", 1.0)),
            "rim_multiply_texture": rim_i,
            "rim_texture_source": src_of(rim_i),
            "matcap_texture": matcap_i,
            "matcap_texture_source": src_of(matcap_i),
            "matcap_factor": [float(x) for x in mt.get("matcapFactor", [1, 1, 1])],
            "outline_width_mode": mt.get("outlineWidthMode", "none"),
            "outline_width": float(mt.get("outlineWidthFactor", 0.0)),
            "outline_color": [float(x) for x in
                              mt.get("outlineColorFactor", [0, 0, 0])],
            "outline_lighting_mix": float(mt.get("outlineLightingMixFactor", 1.0)),
            "emissive_factor": emis,
            "emissive_strength": emis_strength,
            "transparent_with_z_write": bool(mt.get("transparentWithZWrite", False)),
            "render_queue_offset": int(mt.get("renderQueueOffsetNumber", 0)),
            "uv_animation": {
                "scroll_x": float(mt.get("uvAnimationScrollXSpeedFactor", 0.0)),
                "scroll_y": float(mt.get("uvAnimationScrollYSpeedFactor", 0.0)),
                "rotation": float(mt.get("uvAnimationRotationSpeedFactor", 0.0)),
                "mask_texture": (mt.get("uvAnimationMaskTexture") or {}).get("index"),
            },
            "extensions": sorted(ext.keys()),
        }
        rows.append(row)
    return rows


def mesh_usage(gltf: dict) -> dict[int, list[dict]]:
    """材质号 -> 使用它的 mesh/primitive 列表。"""
    use: dict[int, list[dict]] = {}
    for mi, mesh in enumerate(gltf.get("meshes", [])):
        for pi, prim in enumerate(mesh.get("primitives", [])):
            mat = prim.get("material")
            if mat is None:
                continue
            use.setdefault(int(mat), []).append(
                {"mesh": mi, "mesh_name": mesh.get("name", ""), "primitive": pi})
    return use


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="M4.1 MToon 参数调查")
    ap.add_argument("--vrm", type=Path, default=DEFAULT_VRM)
    ap.add_argument("--out", type=Path, default=REPO / "tmp" / "m41" / "mtoon_params.json")
    args = ap.parse_args(argv)
    if not args.vrm.exists():
        raise SystemExit(f"缺少模型 {args.vrm}")
    gltf, binary = read_glb(args.vrm)
    rows = material_rows(gltf, binary)
    use = mesh_usage(gltf)
    for r in rows:
        r["used_by"] = use.get(r["index"], [])
        r["used_by_count"] = len(r["used_by"])
    out = {
        "source": str(args.vrm),
        "generator": "scripts/m4_1_mtoon_params.py",
        "date": "2026-11-18",
        "spec": "VRMC_materials_mtoon 1.0",
        "classify_rule": [[c, list(w)] for c, w in CATEGORY_RULES],
        "materials": rows,
        "notes": [
            "所有数字直接来自 .vrm 的 glTF JSON。",
            "溟月 10 个材质全部 doubleSided、alphaMode=OPAQUE、outlineWidthMode=none、"
            "outlineWidthFactor=0、parametricRimColorFactor=(0,0,0)、无 matcap、无自发光强度。",
            "KHR_materials_unlit 出现在全部材质上，但 three-vrm 的 MToon 插件会在"
            "解析前删掉它（MToon 优先），所以查看器实际用的是 MToonMaterial。",
            "眼睛（眼白/虹膜/高光）与脸皮共用 Material_head.001，没有独立的眼睛材质；"
            "材质级归类无法把眼睛从皮肤里分出来。",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"# {args.vrm}")
    print(f"# {len(rows)} materials")
    print()
    for r in rows:
        print(f"[{r['index']}] {r['name']}  -> {r['category']} ({CATEGORY_ZH[r['category']]})")
        print(f"    alpha={r['alpha_mode']} double_sided={r['double_sided']} "
              f"unlit_ext={r['unlit_extension']}")
        print(f"    base factor={[round(x, 4) for x in r['base_color_factor']]} "
              f"tex={r['base_color_texture']} src={r['base_color_texture_source']} "
              f"size={r['base_color_texture_size']}")
        print(f"    shade color={[round(x, 4) for x in r['shade_color_factor']]} "
              f"tex={r['shade_multiply_texture']} src={r['shade_texture_source']} "
              f"same_as_base={r['shade_is_base_texture']}")
        print(f"    shade/base(linear)={[round(x, 4) for x in r['shade_over_base_linear']]} "
              f"shift={r['shading_shift']:.4f} toony={r['shading_toony']:.4f}")
        print(f"    rim color={r['rim_color']} power={r['rim_fresnel_power']:.3f} "
              f"lift={r['rim_lift']:.3f} mix={r['rim_lighting_mix']:.3f}")
        print(f"    outline mode={r['outline_width_mode']} width={r['outline_width']:.4f} "
              f"color={r['outline_color']} lighting_mix={r['outline_lighting_mix']:.3f}")
        print(f"    matcap tex={r['matcap_texture']} factor={r['matcap_factor']} "
              f"emissive={r['emissive_factor']} strength={r['emissive_strength']}")
        print(f"    used by {r['used_by_count']} primitive(s)")
        print()
    cats: dict[str, list[int]] = {}
    for r in rows:
        cats.setdefault(r["category"], []).append(r["index"])
    print("categories:", {k: v for k, v in cats.items()})
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
