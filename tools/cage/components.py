#!/usr/bin/env python
"""按连通分量切开 / 拼回控制笼。

一个单元（VRM primitive）里有若干连通分量。现有笼是逐分量、逐流形片建的：
每个分量可能被拆成多段，各段按几何性质走不同路线。本文件提供：

  - `unit_layout` / `vertex_comps`：按四边形段把现有笼切开，给出每段属于哪个分量；
  - `assemble_unit`：把某些分量换成新笼、其余原样保留，按原段顺序拼回；
  - `comp_current` / `comp_existing_geometry`：现有笼里某个分量的点数 / 几何；
  - `UnitView`：给 `build_quadsimp_cage` 用的单分量视图。

全部分量选 existing 时，拼出来的单元与原 npz 逐位相同
（`tests/test_cage_components.py` 里逐位核对）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO,):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"


# --------------------------------------------------------------------------- #
# 分量键
# --------------------------------------------------------------------------- #

def parse_key(key: str):
    """`"upper_body_Body_p0#0"` -> ("upper_body_Body_p0", 0)；没有 `#` 返回 (key, None)。"""
    s = str(key).strip()
    if "#" not in s:
        return s, None
    unit, _, comp = s.rpartition("#")
    if not unit:
        raise ValueError(f"分量键缺少单元名：{key!r}")
    try:
        return unit, int(comp)
    except ValueError as exc:
        raise ValueError(f"分量键的编号不是整数：{key!r}") from exc


def make_key(unit: str, comp: int) -> str:
    return f"{unit}#{int(comp)}"


# --------------------------------------------------------------------------- #
# 现有笼按分量切开 / 拼回
# --------------------------------------------------------------------------- #

def unit_layout(npz_path: Path):
    """把现有笼按分量的**四边形段**切开。

    现有笼的四边形是按建笼时的每一段顺序拼起来的，段内 cage_comp 恒定；但顶点
    数组末尾会有几枚「单元边界钉住点」之类的顶点（它们的 cage_comp 与它们参与的
    四边形一致，只是不在同一段顶点区间里），所以按顶点连续段切会误判。这里按
    四边形段切，顶点按「是否被该分量的四边形用到」归属。

    返回 (fields, quads, comp_of_quad, runs)；run = {"comp", "quads": 下标数组}，
    按四边形原顺序。
    """
    d = np.load(npz_path)
    fields = {k: np.asarray(d[k]) for k in d.files}
    v = np.asarray(fields["vertices"], np.float64)
    q = np.asarray(fields["quads"], np.int64).reshape(-1, 4)
    cc = (np.asarray(fields["cage_comp"], np.int64) if "cage_comp" in fields
          else np.zeros(len(v), np.int64))
    cq = cc[q[:, 0]] if len(q) else np.zeros(0, np.int64)
    if len(q) and not np.all(cc[q] == cq[:, None]):
        raise SystemExit(f"{npz_path.name}: 有四边形的四角 cage_comp 不一致")
    cuts = np.nonzero(np.diff(cq) != 0)[0] + 1 if len(q) else np.zeros(0, np.int64)
    bounds = np.concatenate([[0], cuts, [len(q)]])
    runs = [{"comp": int(cq[bounds[k]]), "quads": np.arange(bounds[k], bounds[k + 1])}
            for k in range(len(bounds) - 1)]
    return fields, q, cq, runs


def vertex_comps(npz_path: Path):
    """逐顶点的分量编号：被四边形用到的按四边形，其余按 cage_comp。"""
    fields, q, cq, _runs = unit_layout(npz_path)
    v = np.asarray(fields["vertices"], np.float64)
    cc = (np.asarray(fields["cage_comp"], np.int64) if "cage_comp" in fields
          else np.zeros(len(v), np.int64))
    vc = cc.copy()
    if len(q):
        for k in range(4):
            vc[q[:, k]] = cq
    return fields, q, vc


def assemble_unit(npz_path: Path, built: dict | None = None, repack: bool = False):
    """按分量拼回一个单元。

    `built` = {comp: (vertices, quads, cage_comp, crease_edges)}：该分量用新笼替换
    它在现有笼里的全部段（新笼放在该分量**第一段**的位置）。顶点按原顺序保留
    （`np.nonzero`），所以全部分量都选 existing 时（或 `repack=True` 走通用路径）
    拼出来的 vertices / quads / cage_comp / crease_edges 与原 npz 逐位相同。
    """
    fields, q_all, cq, runs = unit_layout(npz_path)
    v_all = np.asarray(fields["vertices"], np.float64)
    cc_all = (np.asarray(fields["cage_comp"], np.int64) if "cage_comp" in fields
              else np.zeros(len(v_all), np.int64))
    ce_all = (np.asarray(fields["crease_edges"], np.int64).reshape(-1, 2)
              if "crease_edges" in fields else np.zeros((0, 2), np.int64))
    built = dict(built or {})
    if not built and not repack:
        return (v_all.copy(), q_all.copy().astype(np.int32), cc_all.copy(),
                ce_all.copy().astype(np.int32),
                {"segments": len(runs), "replaced": [], "vertices": int(len(v_all)),
                 "quads": int(len(q_all)), "crease_edges": int(len(ce_all)),
                 "bitwise": True})
    # 分量 -> 是否保留
    comps_all = [r["comp"] for r in runs] + [int(x) for x in np.unique(cc_all)]
    keep_comps = set(int(c) for c in comps_all) - set(int(c) for c in built)
    # 顶点保留掩码：从四边形反推，未用到的按 cage_comp
    vc = cc_all.copy()
    if len(q_all):
        for k in range(4):
            vc[q_all[:, k]] = cq
    keep_v = np.isin(vc, sorted(keep_comps))
    order = np.nonzero(keep_v)[0]
    remap = -np.ones(len(v_all), np.int64)
    remap[order] = np.arange(len(order))
    keep_q = np.nonzero(np.isin(cq, sorted(keep_comps)))[0]
    # 折痕边：两端都在保留顶点里的才留（与顶点数组同顺序）
    keep_ce = np.nonzero(np.all(keep_v[ce_all], axis=1))[0] if len(ce_all) else np.zeros(0, np.int64)
    placed = set(int(c) for c in built)
    missing = placed - set(int(r["comp"]) for r in runs)
    if missing:
        raise SystemExit(f"{npz_path.name}: 分量 {sorted(missing)} 在现有笼里没有段")
    first_run = {}
    for i, r in enumerate(runs):
        first_run.setdefault(int(r["comp"]), i)
    new_blocks = []
    for c, i in sorted(first_run.items(), key=lambda kv: kv[1]):
        if c not in built:
            continue
        bv, bq, bc, be = built[c]
        new_blocks.append((i, np.asarray(bv, np.float64),
                           np.asarray(bq, np.int64).reshape(-1, 4),
                           np.asarray(bc, np.int64),
                           np.asarray(be, np.int64).reshape(-1, 2)))
    # 保留块在前（顶点按原顺序），新块按「该分量第一段」的位置排在其后。
    # 全 existing 时新块为空，结果就是原数组（顶点顺序 = np.nonzero，四边形顺序 = 原顺序）。
    parts_v, parts_q, parts_c, parts_e = [v_all[order]], [remap[q_all[keep_q]]], \
        [cc_all[order]], ([remap[ce_all[keep_ce]]] if len(keep_ce) else [])
    off = len(order)
    for _i, bv, bq, bc, be in new_blocks:
        parts_v.append(bv)
        parts_q.append(bq + off)
        parts_c.append(bc)
        if len(be):
            parts_e.append(be + off)
        off += len(bv)
    v = np.concatenate(parts_v, axis=0)
    q = np.concatenate(parts_q, axis=0).astype(np.int32)
    c = np.concatenate(parts_c)
    ce = (np.concatenate(parts_e, axis=0).astype(np.int32) if parts_e
          else np.zeros((0, 2), np.int32))
    info = {"segments": len(runs), "replaced": sorted(int(x) for x in built),
            "vertices": int(len(v)), "quads": int(len(q)),
            "crease_edges": int(len(ce)), "bitwise": False}
    return v, q, c, ce, info


def comp_current(npz_path: Path):
    """每个分量现有点数 / 面片数 / 折痕数 / 段数（从现有笼读）。"""
    fields, q, cq, runs = unit_layout(npz_path)
    _f, _q, vc = vertex_comps(npz_path)
    ce = (np.asarray(fields["crease_edges"], np.int64).reshape(-1, 2)
          if "crease_edges" in fields else np.zeros((0, 2), np.int64))
    out = {}
    for r in runs:
        comp = r["comp"]
        rec = out.setdefault(comp, {"points": 0, "quads": 0, "segments": 0, "creases": 0})
        rec["segments"] += 1
        rec["quads"] += int(len(r["quads"]))
    for comp, rec in out.items():
        rec["points"] = int((vc == comp).sum())
    if len(ce):
        cce = vc[ce[:, 0]]
        for comp, n in zip(*np.unique(cce, return_counts=True)):
            out.setdefault(int(comp), {"points": 0, "quads": 0, "segments": 0,
                                       "creases": 0})["creases"] = int(n)
    return out


class UnitView:
    """只含一个分量的「单元视图」，让 m2_42_rd.build_quadsimp_cage / 烘焙只看这一片。

    `safe_name` 保持原单元名（`_current_component_points` 要用它读现有笼的 cage_comp
    计数，作为比例的分母；分量号也保持原编号）。
    """

    def __init__(self, unit, comp):
        self.safe_name = unit.safe_name
        self.category = unit.category
        self.group = unit.group
        self.mesh_name = unit.mesh_name
        self.node_name = unit.node_name
        self.prim_index = unit.prim_index
        self.components = [comp]
        self.positions = np.asarray(comp.positions, np.float64)
        self.triangles = np.asarray(comp.triangles, np.int64)
        self.stats = comp.stats
        self.double_sided = True
        self.comp_index = int(comp.index)


def comp_existing_geometry(npz_path: Path, comp: int):
    """取出一个分量在现有笼里的那一部分（顶点 / 四边形 / cage_comp / 折痕边）。"""
    fields, q_all, cq, runs = unit_layout(npz_path)
    v = np.asarray(fields["vertices"], np.float64)
    cc = (np.asarray(fields["cage_comp"], np.int64) if "cage_comp" in fields
          else np.zeros(len(v), np.int64))
    ce = (np.asarray(fields["crease_edges"], np.int64).reshape(-1, 2)
          if "crease_edges" in fields else np.zeros((0, 2), np.int64))
    vc = cc.copy()
    for k in range(4):
        vc[q_all[:, k]] = cq
    order = np.nonzero(vc == int(comp))[0]
    remap = -np.ones(len(v), np.int64)
    remap[order] = np.arange(len(order))
    sel = np.concatenate([r["quads"] for r in runs if r["comp"] == int(comp)]) \
        if any(r["comp"] == int(comp) for r in runs) else np.zeros(0, np.int64)
    q = remap[q_all[sel]] if len(sel) else np.zeros((0, 4), np.int64)
    keep_ce = np.nonzero(np.all(vc[ce] == int(comp), axis=1))[0] if len(ce) else np.zeros(0, np.int64)
    cee = remap[ce[keep_ce]] if len(keep_ce) else np.zeros((0, 2), np.int64)
    return (v[order], q, cc[order], cee)
