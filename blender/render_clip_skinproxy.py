"""Render a grey-model clip with a flat skin-tone proxy material (B2 test c).

The material change is runtime-only: the .blend on disk is untouched.  Only
NRU_Skin (the face/body surface) is recoloured.  Eyes (Human.low-poly), brows
(NRU_Brow), teeth (NRU_Teeth), tongue and mouth interior keep their original
materials.  No hair, no clothing: the mannequin is a bare bust by design.

Usage is identical to blender/render_clip.py, for example:

    blender -b assets/grey_model_fast.blend \
        -P blender/render_clip_skinproxy.py -- \
        --motion-npz data/teacher/b2/drivers/x/motion.npz \
        --out-dir tmp/proxy --resolution 512 --framing b1_closeup \
        --start 0 --end 119
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

import bpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import nru_blender as nb  # noqa: E402

SKIN_LINEAR = (0.72, 0.46, 0.36, 1.0)  # warm light skin, linear RGB


def apply_skin_proxy() -> dict:
    """Recolour only NRU_Skin; return the material names that were left alone."""
    mat = bpy.data.materials.get("NRU_Skin")
    if mat is None:
        raise RuntimeError("NRU_Skin material not found")
    mat.use_nodes = True
    mat.diffuse_color = SKIN_LINEAR
    nodes = mat.node_tree.nodes
    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        bsdf = nodes.new("ShaderNodeBsdfPrincipled")
        out = next((n for n in nodes if n.type == "OUTPUT_MATERIAL"), None)
        if out is None:
            out = nodes.new("ShaderNodeOutputMaterial")
        mat.node_tree.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    bsdf.inputs["Base Color"].default_value = SKIN_LINEAR
    bsdf.inputs["Roughness"].default_value = 0.55
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.25
    kept = []
    for name in ("NRU_Brow", "NRU_Teeth", "NRU_Tongue", "NRU_MouthInterior", "Human.low-poly"):
        m = bpy.data.materials.get(name)
        if m is not None:
            kept.append(name)
    print(f"nru skin proxy: NRU_Skin -> {SKIN_LINEAR[:3]}; kept {kept}")
    return {"skin": "NRU_Skin", "kept": kept}


if __name__ == "__main__":
    apply_skin_proxy()
    nb.canonicalize_png = lambda path: None  # type: ignore[assignment]
    runpy.run_path(str(HERE / "render_clip.py"), run_name="__main__")
