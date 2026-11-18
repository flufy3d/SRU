"""M2.54 B：按误差自动分配控制点的规则（纯合成网格，不依赖资产）。"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import m2_42_rd as RD  # noqa: E402
import m2_52_comp as C  # noqa: E402
import m2_54_alloc as AL  # noqa: E402


# --------------------------------------------------------------------------- #
# 合成网格：一块平板 + 一块强弯曲的壳
# --------------------------------------------------------------------------- #

def _grid(n, zfun=None, extent=0.2):
    """n×n 顶点的四边网格（三角化），z 由 zfun(x,y) 给出。"""
    xs = np.linspace(-extent, extent, n)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    Z = np.zeros_like(X) if zfun is None else zfun(X, Y)
    v = np.stack([X, Y, Z], -1).reshape(-1, 3)
    t = []
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j
            t.append([a, a + 1, a + n + 1])
            t.append([a, a + n + 1, a + n])
    return v, np.asarray(t, np.int64)


def _comp(index, v, t):
    area = 0.5 * np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]],
                                         v[t[:, 2]] - v[t[:, 0]]), axis=1).sum()
    return types.SimpleNamespace(
        index=int(index), positions=v, triangles=t, prim_index=0, source_mesh=None,
        stats=types.SimpleNamespace(surface_area=float(area),
                                    bbox_diag=float(np.linalg.norm(v.max(0) - v.min(0)))))


def _unit(comps, name="synthetic_unit"):
    u = types.SimpleNamespace(safe_name=name, category="synthetic", group="",
                              mesh_name="", node_name="", prim_index=0,
                              double_sided=True)
    u.components = comps
    return u


def _write_base_cage(tmp: Path, unit):
    """写一份「现有笼」：每个分量一块 4×4 的四边面（16 点 / 9 片）。"""
    vs, qs, cc = [], [], []
    off = 0
    for c in unit.components:
        v = np.asarray(c.positions)
        lo, hi = v.min(0), v.max(0)
        g = np.linspace(0.0, 1.0, 4)
        pts = []
        for a in g:
            for b in g:
                p = lo + (hi - lo) * np.array([a, b, 0.0])
                # 落在原表面上（只取最近顶点），别让「现有笼」本身是个坏笼
                pts.append(v[((v - p) ** 2).sum(1).argmin()])
        pts = np.asarray(pts)
        q = []
        for i in range(3):
            for j in range(3):
                a = i * 4 + j
                q.append([a, a + 1, a + 5, a + 4])
        vs.append(pts)
        qs.append(np.asarray(q, np.int64) + off)
        cc.append(np.full(len(pts), int(c.index), np.int64))
        off += len(pts)
    np.savez(tmp / f"{unit.safe_name}.npz",
             vertices=np.concatenate(vs), quads=np.concatenate(qs),
             cage_comp=np.concatenate(cc),
             crease_edges=np.zeros((0, 2), np.int64),
             double_sided=np.array(1, np.int8), no_fit=np.array(1, np.int8),
             pin_boundary=np.array(0, np.int8))
    (tmp / "_manifest.json").write_text('{"units":[{"safe_name":"%s"}]}'
                                        % unit.safe_name, encoding="utf-8")
    return sum(len(x) for x in qs)


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    """建一次曲线，所有测试共用（建笼是真代码，别每个测试重来）。"""
    mp = pytest.MonkeyPatch()
    tmp = tmp_path_factory.mktemp("m254syn")
    flat_v, flat_t = _grid(16)
    bump_v, bump_t = _grid(16, lambda X, Y:          # 6 cm 高的鼓包
        0.06 * np.cos(0.5 * np.pi * X / 0.2) * np.cos(0.5 * np.pi * Y / 0.2))
    comps = [_comp(0, flat_v, flat_t), _comp(1, bump_v, bump_t)]
    unit = _unit(comps)
    base_q = _write_base_cage(tmp, unit)
    mp.setattr(AL, "CAGE_DIR", tmp)
    mp.setattr(C, "CAGE_DIR", tmp)
    mp.setattr(RD, "CAGE_DIR", tmp)
    # M2.58：候选档位从 10 档缩到 7 档（保留 1.0 附近的三档，ε 二分的单调性与
    # 守恒断言才成立）。曲线的几何含义不变，setup 从 2.3 s 降到 ~1.4 s。
    mp.setattr(AL, "LADDER", (0.4, 0.6, 0.8, 1.0, 1.3, 1.8, 2.6))
    curves = {}
    for c in comps:
        rec, _ok = AL.curve_for(unit, c, None, {})
        curves[(unit.safe_name, int(c.index))] = rec
    yield {"unit": unit, "base_q": base_q, "curves": curves}
    mp.undo()


def test_error_curve_curved_component_costs_more(synth):
    """弯的那个分量在同一点数下误差更大（误差只由几何决定）。"""
    cl = synth["curves"]
    flat, bump = cl[(synth["unit"].safe_name, 0)], cl[(synth["unit"].safe_name, 1)]
    common = max(9, min(x["points"] for x in flat["levels"]
                        if any(y["points"] == x["points"] for y in bump["levels"])))
    f = min(flat["levels"], key=lambda x: abs(x["points"] - common))
    b = min(bump["levels"], key=lambda x: abs(x["points"] - common))
    # 同样点数下，弯的那块误差更大（弦跨过了曲面，位移补不回来）
    assert b["err95"] > f["err95"] + 2.0


def test_allocation_sends_points_to_curved(synth):
    """同样的总面片预算：弯的分量拿到更多点（相对现有），平板被抽。"""
    curves, base_q, un = synth["curves"], synth["base_q"], synth["unit"].safe_name
    budget = base_q               # 与现有笼相同的总面片数
    res = AL.solve(curves, fixed_quads=0, patch_budget=budget, floors={})
    res["chosen"], _tot = AL.refine(res["chosen"], res["levels"], budget)
    flat = res["chosen"][(un, 0)]
    bump = res["chosen"][(un, 1)]
    cur_flat = curves[(un, 0)]["current_points"]
    cur_bump = curves[(un, 1)]["current_points"]
    assert flat["points"] < cur_flat          # 平板被抽
    assert bump["points"] > cur_bump          # 弯的那块拿到更多点
    assert bump["points"] > flat["points"]
    cur_err = min(curves[(un, 1)]["levels"],
                  key=lambda x: abs(x["points"] - cur_bump))["err95"]
    assert bump["err95"] < cur_err
    assert _tot <= budget
    assert _tot >= budget - 8                    # 总数守恒（离散档位的余量）


def test_eps_is_monotone_in_budget(synth):
    """ε 二分的单调性：预算越大，ε 越小（或相等），总点数不减。"""
    curves, base_q = synth["curves"], synth["base_q"]
    r1 = AL.solve(curves, 0, base_q, {})
    r2 = AL.solve(curves, 0, base_q + 20, {})
    assert r2["eps"] <= r1["eps"] + 1e-9
    assert r2["total_quads"] >= r1["total_quads"]


def test_pareto_drops_dominated_and_pick_is_minimal():
    lv = [{"points": 10, "err95": 5.0, "quads": 8},
          {"points": 20, "err95": 5.0, "quads": 16},      # 被 10 点支配
          {"points": 30, "err95": 2.0, "quads": 24},
          {"points": 40, "err95": 1.0, "quads": 32}]
    keep = AL.pareto_levels(lv, min_points=8)
    assert [x["points"] for x in keep] == [10, 30, 40]
    assert AL.pick(keep, 5.0)["points"] == 10
    assert AL.pick(keep, 2.5)["points"] == 30
    assert AL.pick(keep, 0.1)["points"] == 40     # 达不到就取误差最小的一档


def test_floor_is_caller_supplied(synth):
    """每分量下限由调用方传入；代码里没有按名字写死的下限。"""
    curves, base_q, un = synth["curves"], synth["base_q"], synth["unit"].safe_name
    key = (un, 1)
    before = curves[key]["current_points"]
    res = AL.solve(curves, 0, base_q, {key: 1.0})
    assert res["chosen"][key]["points"] >= before
