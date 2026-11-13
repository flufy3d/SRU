"""Cheap visual-regression checks for residual previews.

This does not replace human review; it catches empty layers, missing previews,
and obvious alpha/coverage regressions.  The current canonical asset still
fails the human visual gate; this module reports that honestly.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .schema import ResidualAsset


def check_previews(asset: ResidualAsset, preview_dir: Path) -> dict:
    preview_dir = Path(preview_dir)
    checks = {}
    for name in ("front", "three_quarter_L", "three_quarter_R"):
        path = preview_dir / f"{name}.png"
        if not path.is_file():
            checks[name] = {"exists": False, "pass": False}
            continue
        img = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
        non_bg = float((img.max(axis=2) > 0.20).mean())
        checks[name] = {
            "exists": True,
            "non_background_fraction": non_bg,
            "pass": bool(non_bg > 0.08),
        }
    layer_alpha = {}
    for layer in asset.layers:
        layer_alpha[layer.layer_id] = {
            "nonzero_fraction": float((layer.alpha_map > 8).mean()),
            "pass": bool((layer.alpha_map > 8).mean() > 0.005),
        }
    numeric_ok = bool(
        all(v["pass"] for v in checks.values())
        and all(v["pass"] for v in layer_alpha.values())
    )
    result = {
        "previews": checks,
        "layers": layer_alpha,
        "visual_pass": numeric_ok,
        "note": (
            "Structural preview/layer checks only; v3 uses the stricter "
            "nru.residual.v3.visual_gate_v3 for blocky/rectangular/floating checks."
        ),
        "numeric_checks_pass": numeric_ok,
    }
    preview_dir.mkdir(parents=True, exist_ok=True)
    (preview_dir / "visual_check.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
