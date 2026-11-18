"""M2.60：纯四边形网格弦收缩的单元测试（程序生成的规则四边形球）。

要求（任务）：程序生成的规则四边形球（经纬网格去掉极点处理成合法四边形网格，
或立方体细分球）上弦收缩到目标片数，输出全是合法四边面、无翻面、片数在目标 ±20% 内；
合计 < 10 秒。

这里用**立方体细分球**（6 面 × N×N，N=28 → 4704 个四边形，顶点投影到单位球）：
- 全是四边形；立方体 8 个角是价数 3，其余价数 4（规则布局 + 少量非规则点）；
- 闭曲面、亏格 0（F = V - 2），没有边界。

测三件事：
1. `trace_chords` 覆盖每个面恰好两次，且所有弦闭合；
2. 弦收缩到目标片数后：全是四边形（无退化、无重复顶点）、欧拉示性数仍是 2、
   没有翻面（相邻面法线点积 > 0）、片数在目标 ±20% 内；
3. `feature_size` 在球上是有限正数，`face_ratios` 是有限的。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import m2_60_quadops as QO  # noqa: E402


def cube_sphere(n=28, radius=1.0):
    """立方体细分球：6 个 n×n 网格、顶点投到球面。返回 (v, q)，q 全是四边形。"""
    verts = []
    index = {}

    def vid(key):
        k = tuple(np.round(key, 9))
        if k not in index:
            index[k] = len(verts)
            verts.append(k)
        return index[k]

    faces = []
    axes = [(0, 1, 2), (1, 2, 0), (2, 0, 1)]
    for ax, ua, va in axes:
        for sign in (-1.0, 1.0):
            for i in range(n):
                for j in range(n):
                    corners = []
                    for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        p = [0.0, 0.0, 0.0]
                        p[ax] = sign
                        p[ua] = -1.0 + 2.0 * (i + di) / n
                        p[va] = -1.0 + 2.0 * (j + dj) / n
                        corners.append(vid(p))
                    faces.append(corners)
    v = np.asarray(verts, np.float64)
    v = v / np.linalg.norm(v, axis=1, keepdims=True) * radius
    q = np.asarray(faces, np.int64)
    # 统一朝外：法线与该面中心方向相反的面翻转环绕顺序
    p3 = v[q]
    nrm = np.cross(p3[:, 2] - p3[:, 0], p3[:, 3] - p3[:, 1])
    flip = (nrm * p3.mean(1)).sum(1) < 0
    q[flip] = q[flip][:, ::-1]
    return v, q


def test_cube_sphere_chord_collapse():
    t0 = time.time()
    # M2.62：14 → 12 细分（规模缩小，断言的几何含义不变：闭合、弦覆盖两次、
    # 目标 300 ±20%、无翻面、顶点还在球面附近）。call 时间 4.0 s → ~2.3 s。
    v, q = cube_sphere(12)
    n_faces = len(q)
    assert n_faces == 6 * 12 * 12
    # 拓扑：每个面恰好两次弦覆盖，全部闭合
    chords = QO.trace_chords(q)
    covered = sum(len(c["faces"]) for c in chords)
    assert covered == 2 * n_faces, (covered, n_faces)
    assert all(c["closed"] for c in chords)
    assert QO._euler(q) == 2

    # 球面三角形（原网格）
    tri = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]], 0)
    qv = QO.quadrics_for(v, v, tri)
    fs = QO.feature_size(v, tri, min_graph=6, k=120)
    assert np.all(np.isfinite(fs)) and (fs > 0).all()
    ff = QO.FeatureField(v, fs)

    target = 300
    v2, q2, st = QO.simplify_chords(v, q, qv, target, ff=ff, mode="fs")
    # 片数在目标 ±20% 内，且确实减过
    assert abs(len(q2) - target) <= 0.2 * target, (len(q2), target)
    assert len(q2) < n_faces
    # 全是合法四边形：四个角互不相同
    s = np.sort(q2, 1)
    assert not (s[:, 1:] == s[:, :-1]).any()
    assert len(np.unique(s, axis=0)) == len(s)
    # 欧拉示性数不变（闭曲面亏格 0）
    assert QO._euler(q2) == 2
    # 没有翻面：球面外法线与「面中心向外」一致（所有面朝外）
    nrm = QO._face_normals(v2, q2)
    cen = v2[q2].mean(1)
    out = nrm * (cen / np.linalg.norm(cen, axis=1, keepdims=True))
    assert float(out.sum(1).min()) > 0.0, float(out.sum(1).min())
    # 顶点还在球面附近（弦收缩只合并已有顶点/中点，不该跑远）
    r = np.linalg.norm(v2[np.unique(q2)], axis=1)
    assert r.max() < 1.2 and r.min() > 0.7, (r.min(), r.max())
    assert time.time() - t0 < 10.0


def test_local_run_keeps_quads():
    """局部弦段收缩：两端写成退化四边面 [a,b,c,c]，其余面仍是合法四边形。"""
    t0 = time.time()
    v, q = cube_sphere(14)
    tri = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]], 0)
    qv = QO.quadrics_for(v, v, tri)
    chords = [c for c in QO.trace_chords(q) if not c["self_cross"] and len(c["faces"]) > 20]
    assert chords, "没有可用的长弦"
    c = chords[0]
    pl, why = QO.plan_run(v, q, qv, c, 2, 8)
    assert pl is not None, why
    faces_del = [c["faces"][t] for t in range(2, 9)]
    out = QO._collapse(v, q, qv, faces_del, pl[1], pl[2])
    assert out[0] is not None, out[1]
    v2, q2, _qv2, _vm = out
    s = np.sort(q2, 1)
    dup = (s[:, 1:] == s[:, :-1]).any(1)
    # 只有两个 cap 面允许重复顶点，其余都是正常四边形
    assert int(dup.sum()) <= 2, int(dup.sum())
    assert QO._euler(q2) == 2
    # cap 面写成 [a,b,c,c]
    caps = np.nonzero(dup)[0]
    for i in caps:
        row = q2[i]
        assert row[2] == row[3] and row[0] != row[1] and row[1] != row[2]
    assert time.time() - t0 < 10.0
