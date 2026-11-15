"""M2.4 控制笼与拟合结果的读取（离线工具）。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import numpy as np

REPO = Path(__file__).resolve().parents[2]
CAGE_ROOT = REPO / "tmp" / "cage_quad"
CAGE_ROOT_GRID = REPO / "tmp" / "cage_grid"
ORIG_ROOT = REPO / "tmp" / "m2_3_work" / "input"


@dataclass
class CageUnit:
    safe_name: str
    category: str
    group: str
    vertices: np.ndarray
    quads: np.ndarray
    orig_vertices: np.ndarray
    orig_tris: np.ndarray
    target: int = 0
    source_units: List[str] = field(default_factory=list)
    cage_comp: np.ndarray | None = None   # 每个笼顶点来自哪个原分量
    orig_comp: np.ndarray | None = None   # 每个原顶点属于哪个分量
    pin_boundary: bool = False
    no_fit: bool = False
    double_sided: bool = True
    crease_edges: np.ndarray | None = None


def resolve_root(budget: int, root: Path | None = None) -> Path:
    """优先用 M2.4b 的规则网格笼；没有时退回 M2.3 的 cage_quad。"""
    if root is not None:
        return Path(root)
    p = CAGE_ROOT_GRID / str(budget)
    if (p / "_manifest.json").exists():
        return p
    return CAGE_ROOT / str(budget)


def load_units(budget: int, root: Path | None = None) -> List[CageUnit]:
    root = resolve_root(budget, root)
    manifest = json.loads((root / "_manifest.json").read_text(encoding="utf-8"))
    out = []
    for row in manifest["units"]:
        name = row["safe_name"]
        p = root / f"{name}.npz"
        if not p.exists():
            continue
        d = np.load(p)
        v = np.asarray(d["vertices"], dtype=np.float64)
        q = np.asarray(d["quads"], dtype=np.int64)
        if "source_units" in d.files:
            src = [str(x) for x in np.atleast_1d(d["source_units"])]
        else:
            src = [name]
        cage_comp = np.asarray(d["cage_comp"], dtype=np.int64) if "cage_comp" in d.files else None
        orig_comp = np.asarray(d["orig_comp"], dtype=np.int64) if "orig_comp" in d.files else None
        pin_boundary = bool(int(d["pin_boundary"])) if "pin_boundary" in d.files else False
        no_fit = bool(int(d["no_fit"])) if "no_fit" in d.files else False
        # 原网格：优先用笼目录里记录的分量标记，否则退回 M2.3 的 input
        op = root / "orig" / f"{name}.npz"
        if op.exists():
            o = np.load(op)
            ov = np.asarray(o["vertices"], dtype=np.float64)
            ot = np.asarray(o["triangles"], dtype=np.int64)
            if "orig_comp" in o.files:
                orig_comp = np.asarray(o["orig_comp"], dtype=np.int64)
        else:
            op = ORIG_ROOT / f"{name}.npz"
            if op.exists():
                o = np.load(op)
                ov = np.asarray(o["vertices"], dtype=np.float64)
                ot = np.asarray(o["triangles"], dtype=np.int64)
            else:
                ov = np.zeros((0, 3), dtype=np.float64)
                ot = np.zeros((0, 3), dtype=np.int64)
        ds = (bool(int(d["double_sided"])) if "double_sided" in d.files
              else bool(row.get("double_sided", 1)))
        ce = (np.asarray(d["crease_edges"], np.int64).reshape(-1, 2)
              if "crease_edges" in d.files else None)
        out.append(CageUnit(name, row.get("category", ""), row.get("group", ""),
                            v, q, ov, ot, int(row.get("target", 0)), src,
                            cage_comp, orig_comp, pin_boundary, no_fit, ds,
                            ce))
    return out


def merge_units(units: List[CageUnit]):
    vs, qs, patch_unit = [], [], []
    off = 0
    for i, u in enumerate(units):
        vs.append(u.vertices)
        qs.append(u.quads + off)
        patch_unit.append(np.full(u.quads.shape[0], i, dtype=np.int64))
        off += u.vertices.shape[0]
    if not vs:
        return np.zeros((0, 3)), np.zeros((0, 4), dtype=np.int64), np.zeros(0, dtype=np.int64)
    return (np.concatenate(vs, axis=0),
            np.concatenate(qs, axis=0).astype(np.int64),
            np.concatenate(patch_unit, axis=0))
