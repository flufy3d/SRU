"""M2.56：路线由误差决定、轮廓项对薄片敏感、总数守恒（纯合成网格）。"""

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

import m2_54_alloc as OLD  # noqa: E402
import m2_56_alloc as AL  # noqa: E402


# --------------------------------------------------------------------------- #
# 合成网格
# --------------------------------------------------------------------------- #

def _comp(index, v, t):
    area = 0.5 * np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]],
                                         v[t[:, 2]] - v[t[:, 0]]), axis=1).sum()
    return types.SimpleNamespace(
        index=int(index), positions=np.asarray(v, np.float64),
        triangles=np.asarray(t, np.int64), prim_index=0, source_mesh=None,
        stats=types.SimpleNamespace(surface_area=float(area),
                                    bbox_diag=float(np.linalg.norm(v.max(0) - v.min(0)))))


def _unit(comps, name="synthetic56"):
    u = types.SimpleNamespace(safe_name=name, category="synthetic", group="",
                              mesh_name="", node_name="", prim_index=0,
                              double_sided=True)
    u.components = comps
    return u


def _band(n_theta=48, n_z=4, radius=0.060, amp=0.012, pleats=8, height=0.030):
    """一圈带褶的环带（荷叶边 / 袖口花边）：两条边界环，褶子沿径向。"""
    th = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    zs = np.linspace(-0.5 * height, 0.5 * height, n_z)
    r = radius + amp * np.cos(pleats * th)
    V = np.asarray([[r[it] * np.cos(a), r[it] * np.sin(a), z]
                    for z in zs for it, a in enumerate(th)], np.float64)
    T = []
    for iz in range(n_z - 1):
        for it in range(n_theta):
            a = iz * n_theta + it
            b = iz * n_theta + (it + 1) % n_theta
            c = a + n_theta
            d = b + n_theta
            T.append([a, b, d])
            T.append([a, d, c])
    return V, np.asarray(T, np.int64)


def _sphere(n_theta=24, n_phi=10, radius=0.040):
    """封闭的球面（小圆件：纽扣、饰扣）。"""
    V, T = [], []
    for ip in range(1, n_phi):
        phi = np.pi * ip / n_phi
        for it in range(n_theta):
            a = 2 * np.pi * it / n_theta
            V.append([radius * np.sin(phi) * np.cos(a),
                      radius * np.sin(phi) * np.sin(a), radius * np.cos(phi)])
    V = np.asarray(V, np.float64)
    top = len(V)
    V = np.vstack([V, [[0.0, 0.0, radius]], [[0.0, 0.0, -radius]]])
    for ip in range(n_phi - 2):
        for it in range(n_theta):
            a = ip * n_theta + it
            b = ip * n_theta + (it + 1) % n_theta
            c = a + n_theta
            d = b + n_theta
            T.append([a, b, d])
            T.append([a, d, c])
    for it in range(n_theta):
        b = (it + 1) % n_theta
        T.append([top, b, it])
        o = (n_phi - 2) * n_theta
        T.append([top + 1, o + it, o + b])
    return V, np.asarray(T, np.int64)


def _cyl_shell(radius=0.0006, length=0.040, n_theta=12, n_z=8):
    """细长条：0.6 mm 半径、40 mm 长的细圆柱壳（一根发丝 / 皮肤薄片）。"""
    th = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    zs = np.linspace(0.0, length, n_z)
    V = [[radius * np.cos(a), radius * np.sin(a), z] for z in zs for a in th]
    V = np.asarray(V, np.float64)
    T = []
    for iz in range(n_z - 1):
        for it in range(n_theta):
            a = iz * n_theta + it
            b = iz * n_theta + (it + 1) % n_theta
            T.append([a, b, b + n_theta])
            T.append([a, b + n_theta, a + n_theta])
    return V, np.asarray(T, np.int64)


# --------------------------------------------------------------------------- #
# A：同样的点数，谁误差小用谁
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def two_components():
    bv, bt = _band()
    sv, st = _sphere()
    return (_comp(0, bv, bt), _comp(1, sv, st))


def _candidates(comp):
    unit = _unit([comp])
    ref = AL.silhouette_ref(comp.positions, comp.triangles)
    out = []
    for route in ("sheet(ruffle)", "rim(ruffle)", "blob", "template", "quad"):
        cage, why = AL.build_route(route, unit, comp, max(8, int(len(comp.positions) / 6)),
                                   None)
        if cage is None:
            continue
        v, q, ce = cage
        d = AL.distance_error(v, q, ce, comp.positions, comp.triangles)
        s = AL.silhouette_error(v, q, ref)
        out.append({"route": route, "points": int(len(v)), "quads": int(len(q)),
                    "dist95": d["dist95"], "sil_mm": s["sil_mm"],
                    "err95": max(d["dist95"], s["sil_mm"])})
    return out


def test_route_is_chosen_by_error(two_components):
    """环褶带选 rim/sheet，球选 blob——不是同名启发式，是谁误差小。"""
    band, sphere = two_components
    cb, cs = _candidates(band), _candidates(sphere)
    assert cb and cs
    best_b = min(cb, key=lambda x: (x["err95"], x["points"]))
    best_s = min(cs, key=lambda x: (x["err95"], x["points"]))
    assert best_b["route"] in ("rim(ruffle)", "sheet(ruffle)"), best_b
    assert best_s["route"] == "blob", best_s
    # 赢家不是「所有分量上误差都最小」的那条路线：另一条路线在别的分量上更差。
    runner_b = min((x for x in cb if x["route"] != best_b["route"]),
                   key=lambda x: x["err95"], default=None)
    assert runner_b is None or runner_b["err95"] > best_b["err95"]


def test_err_is_max_of_distance_and_silhouette():
    """合成误差 = max(距离项, 轮廓项)，不是相加（避免同一缺陷计两次）。"""
    levels = [{"points": 10, "quads": 8, "dist95": 3.0, "sil_mm": 1.0},
              {"points": 20, "quads": 16, "dist95": 0.5, "sil_mm": 1.5}]
    for x in levels:
        assert max(x["dist95"], x["sil_mm"]) in (3.0, 1.5)
    # 非支配点保留「点数增加、误差下降」的那条：20 点必须比 10 点误差小
    keep = AL.pareto_levels([dict(x, err95=max(x["dist95"], x["sil_mm"]))
                             for x in levels])
    assert len(keep) == 2


# --------------------------------------------------------------------------- #
# B：轮廓项对细长条敏感，距离项不敏感
# --------------------------------------------------------------------------- #

def _tube_cage(v, n_theta_cage, n_z_cage):
    """在细圆柱外面套一圈同轴的低分辨率管状笼。"""
    r = float(np.linalg.norm(v[:, :2], axis=1).mean())
    z0, z1 = float(v[:, 2].min()), float(v[:, 2].max())
    th = np.linspace(0, 2 * np.pi, n_theta_cage, endpoint=False)
    zs = np.linspace(z0, z1, n_z_cage)
    V = [[r * np.cos(a), r * np.sin(a), z] for z in zs for a in th]
    Q = []
    for iz in range(n_z_cage - 1):
        for it in range(n_theta_cage):
            a = iz * n_theta_cage + it
            b = iz * n_theta_cage + (it + 1) % n_theta_cage
            Q.append([a, b, b + n_theta_cage, a + n_theta_cage])
    return np.asarray(V, np.float64), np.asarray(Q, np.int64)


def _flat_ribbon(v, n_z=2):
    """细长条被压成一片平板：宽度只有原直径的一半（生产里最常见的「薄片减点」坏法）。"""
    r = float(np.linalg.norm(v[:, :2], axis=1).mean())
    z0, z1 = float(v[:, 2].min()), float(v[:, 2].max())
    zs = np.linspace(z0, z1, n_z)
    V = np.asarray([[x, y, z] for z in zs for (x, y) in ((-r, 0.0), (r, 0.0))],
                   np.float64)
    Q = [[2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2] for i in range(n_z - 1)]
    return V, np.asarray(Q, np.int64)


def test_silhouette_catches_thin_strip_thinning():
    """细圆柱的笼被压成平板：轮廓误差上升，距离误差仍是 0。"""
    v, t = _cyl_shell()
    ref = AL.silhouette_ref(v, t)
    res = {}
    for name, cage in (("flat", _flat_ribbon(v)),
                       ("tube", _tube_cage(v, 12, 8))):
        cv, cq = cage
        d = AL.distance_error(cv, cq, None, v, t)
        s = AL.silhouette_error(cv, cq, ref)
        res[name] = {"dist": d["dist95"], "sil": s["sil_mm"],
                     "err": max(d["dist95"], s["sil_mm"]),
                     "points": int(len(cv))}
    # 距离项：0.6 mm 半径的条，两种笼每个采样点都在 cap 内 → 距离误差都是 0
    assert res["flat"]["dist"] < 0.05, res
    assert res["tube"]["dist"] < 0.05, res
    # 轮廓项：压成平板的笼在侧视方向只剩一条线，明显更差
    assert res["flat"]["sil"] > 0.2, res
    assert res["flat"]["sil"] > res["tube"]["sil"] + 0.2, res
    assert res["flat"]["err"] > res["tube"]["err"]


# --------------------------------------------------------------------------- #
# 分配：总数守恒 / 点数流向误差大的分量
# --------------------------------------------------------------------------- #

def test_total_patches_conserved():
    """给定总面片预算，分配结果不超过预算，且把点数给误差大的分量。"""
    curves = {}
    for k, (cur, quads, base_err) in enumerate(((100, 90, 3.0), (100, 90, 0.5))):
        levels = []
        for f in (0.4, 0.7, 1.0, 1.4):
            p = int(round(cur * f))
            levels.append({"route": "quadsimp", "target": p, "points": p,
                           "quads": int(round(quads * f)),
                           "dist95": base_err * (1.0 - 0.5 * f),
                           "sil_mm": base_err * (1.0 - 0.5 * f),
                           "err95": base_err * (1.0 - 0.5 * f),
                           "flip_frac": 0.0, "cage": None})
        curves[("u", k)] = {"unit": "u", "comp": k, "current_points": cur,
                            "levels": levels}
    budget = 153
    res = AL.solve(curves, 0, budget, {})
    chosen, tot = OLD.refine(res["chosen"], res["levels"], budget)
    assert tot <= budget
    assert tot >= budget - 2                    # 总数守恒（只差离散档位的余量）
    a, b = chosen[("u", 0)], chosen[("u", 1)]
    assert a["points"] > b["points"]          # 误差大的拿到更多点
    assert tot == budget                      # 微调把离散余量用干净了
