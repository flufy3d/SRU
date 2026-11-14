"""M2.4 资产编译：拟合后的纯四边控制笼 -> .sru（0.2.0 模板面片）。

  python -m sru.asset.compile --budget 5000
  python -m sru.asset.compile --budget 5000 --no-fit
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .cage import load_units
from .format import SruAsset, write_sru
from .stencil import build_stencils

REPO = Path(__file__).resolve().parents[2]

CATEGORY_COLOR = {
    "脸皮": (224, 170, 150),
    "脸部-额头": (224, 180, 160),
    "脸部-鼻子": (220, 160, 145),
    "脸部-耳朵": (220, 170, 155),
    "脸部-未识别": (210, 160, 150),
    "眼睛": (80, 150, 210),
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


def load_fitted_units(budget: int, fit: bool = True):
    units = load_units(budget)
    if not fit:
        return units
    fit_root = REPO / "tmp" / "fit" / str(budget)
    for u in units:
        p = fit_root / f"{u.safe_name}.npz"
        if p.exists():
            d = np.load(p)
            u.vertices = np.asarray(d["vertices"], dtype=np.float64)
    return units


def compile_asset(budget: int, fit: bool = True, out: Path | None = None) -> SruAsset:
    units = load_fitted_units(budget, fit=fit)
    if not units:
        raise SystemExit(f"没有找到 budget {budget} 的控制笼")
    vs, qs, patch_unit = [], [], []
    off = 0
    for i, u in enumerate(units):
        vs.append(u.vertices)
        qs.append(u.quads + off)
        patch_unit.append(np.full(u.quads.shape[0], i, dtype=np.int64))
        off += u.vertices.shape[0]
    V = np.concatenate(vs, axis=0)
    Q = np.concatenate(qs, axis=0).astype(np.int64)
    patch_unit = np.concatenate(patch_unit)

    st = build_stencils(V, Q)
    ctrl_q = np.rint(V * (1 << 12)).astype(np.int64)

    # 每片材质：按单元类别合并成少量材质表
    cats = sorted({u.category for u in units})
    cat_id = {c: i for i, c in enumerate(cats)}
    mat_ids = np.array([cat_id[units[i].category] for i in patch_unit], dtype=np.int32)
    materials = []
    for c in cats:
        r, g, b = CATEGORY_COLOR.get(c, (128, 128, 128))
        materials.append({"category": c, "color": [int(r), int(g), int(b)]})

    P = st.num_patches
    asset = SruAsset(
        ctrl_frac_bits=12,
        control_points=ctrl_q,
        patch_indices=np.zeros((0, 4, 4), dtype=np.int64),
        patch_basis=np.zeros(P, dtype=np.int8),
        patch_material=mat_ids,
        patch_double_sided=np.ones(P, dtype=np.uint8),
        patch_flip=np.zeros(P, dtype=np.uint8),
        patch_texture_slot=np.full(P, -1, dtype=np.int32),
        patch_max_displacement=np.zeros(P, dtype=np.int32),
        materials=materials,
        metadata={
            "source": "DeepSeek-chan.vrm",
            "license": "CC BY-NC-SA 4.0",
            "credit": "required",
            "generator": "sru.asset.compile 0.2.0",
            "budget": int(budget),
            "num_units": len(units),
            "control_points": int(ctrl_q.shape[0]),
            "patches": int(P),
        },
        stencil_mode=True,
        patch_neighbors=st.patch_neighbors,
        patch_row_template=st.patch_row_template.astype(np.int64),
        patch_row_local=st.patch_row_local,
        stencil_weights=[np.asarray(w, dtype=np.int64) for w in st.row_template_weights],
        stencil_frac_bits=14,
    )
    if out is not None:
        write_sru(out, asset)
    return asset


def main(argv=None):
    ap = argparse.ArgumentParser(description="编译 M2.4 模板面片资产")
    ap.add_argument("--budget", type=int, default=5000)
    ap.add_argument("--no-fit", action="store_true", help="使用未拟合的控制笼")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    out = a.out or (REPO / "tmp" / f"mingyue_{a.budget}.sru")
    asset = compile_asset(a.budget, fit=not a.no_fit, out=out)
    print(json.dumps({
        "out": str(out),
        "control_points": asset.num_control_points,
        "patches": asset.num_patches,
        "row_templates": len(asset.stencil_weights),
        **{k: v for k, v in asset.metadata.items() if k in ("budget",)},
        "size_bytes": int(out.stat().st_size),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
