"""M2.4h 四边网格弦收缩（polychord collapse，离线工具，允许浮点）。

输入 pair_quads 的四边形网格（+ 剩余三角形）。每条「弦」横穿一串四边面；把弦上
所有横档收缩成一个点，弦上的面消失，网格少一行/列，其余面仍是四边面。缺口、孔、
边界、分层由「禁止把两个边界粘到一起 / 禁止退化面」保护，不做任何最近点搜索。

输出纯四边控制笼；每个笼顶点带一组「代表的原顶点」，位置修正只用自己的对应关系。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import gridcage as gc
from .stencil import catmull_clark_limit_positions


def weld_quads(v, quads, tris=None):
    """按坐标焊接、去重复面。返回 (v, quads, tris, remap)。"""
    v = np.asarray(v, dtype=np.float64).reshape(-1, 3)
    q = np.asarray(quads, dtype=np.int64).reshape(-1, 4)
    t = np.asarray(tris, dtype=np.int64).reshape(-1, 3) if tris is not None else np.zeros((0, 3), np.int64)
    if v.shape[0] == 0:
        return v, q, t, np.zeros(0, np.int64)
    keys = np.round(v / 1e-6).astype(np.int64)
    uniq, first, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    v2 = v[first]
    q2 = inv[q]
    t2 = inv[t] if t.size else t
    # 去重复面（排序后唯一）
    if q2.shape[0]:
        s = np.sort(q2, axis=1)
        _, idx = np.unique(s, axis=0, return_index=True)
        q2 = q2[np.sort(idx)]
    if t2.shape[0]:
        s = np.sort(t2, axis=1)
        _, idx = np.unique(s, axis=0, return_index=True)
        t2 = t2[np.sort(idx)]
    return v2, q2, t2, inv


def _edge(a, b):
    return (a, b) if a < b else (b, a)


def _edge_face_maps(q):
    ef: Dict[Tuple[int, int], List[int]] = {}
    vf: Dict[int, List[int]] = {}
    for fi, f in enumerate(q):
        for k in range(4):
            a, b = int(f[k]), int(f[(k + 1) % 4])
            ef.setdefault(_edge(a, b), []).append(fi)
        for x in f:
            vf.setdefault(int(x), []).append(fi)
    return ef, vf


def _boundary_info(q):
    ef, _ = _edge_face_maps(q)
    bedges = {k for k, fl in ef.items() if len(fl) == 1}
    bverts = set()
    for a, b in bedges:
        bverts.add(a)
        bverts.add(b)
    # 边界顶点角度：相邻边界边夹角，<140° 视为角点
    corner = set()
    for v in bverts:
        nb = []
        for a, b in bedges:
            if a == v:
                nb.append(b)
            elif b == v:
                nb.append(a)
        if len(nb) < 2:
            corner.add(int(v))
            continue
        for i in range(len(nb)):
            for j in range(i + 1, len(nb)):
                ang = _corner_angle(v, nb[i], nb[j], q, ef)
                if ang < 140.0:
                    corner.add(int(v))
    return bedges, bverts, corner


def _corner_angle(v, a, b, q, ef):
    # 用与 v 相连的任意一条边方向估计；真实顶点坐标在调用处不可得，
    # 这里改为通过面顶点顺序算边界折线夹角，见 boundary_angles()。
    return 180.0


def boundary_angles(v, q):
    """边界折线在顶点处的夹角（度）。返回 {vid: angle}。"""
    ef, _ = _edge_face_maps(q)
    bedges = [k for k, fl in ef.items() if len(fl) == 1]
    adj: Dict[int, List[int]] = {}
    for a, b in bedges:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    out = {}
    for vid, nb in adj.items():
        if len(nb) != 2:
            out[int(vid)] = 0.0
            continue
        p = np.asarray(v)[vid]
        u = np.asarray(v)[nb[0]] - p
        w = np.asarray(v)[nb[1]] - p
        lu, lw = np.linalg.norm(u), np.linalg.norm(w)
        if lu < 1e-12 or lw < 1e-12:
            out[int(vid)] = 0.0
            continue
        c = np.clip(np.dot(u, w) / (lu * lw), -1, 1)
        out[int(vid)] = float(np.degrees(np.arccos(c)))
    return out


def find_chord(q, ef, start_face, entry):
    """从 start_face 的 entry 边出发，返回 (faces, rungs)。"""
    faces = []
    rungs = [entry]
    cur = start_face
    e = entry
    seen = set()
    for _ in range(len(q) + 2):
        if cur in seen:
            break
        seen.add(cur)
        f = q[cur]
        ks = [k for k in range(4) if _edge(int(f[k]), int(f[(k + 1) % 4])) == e]
        if not ks:
            break
        k = ks[0]
        out = _edge(int(f[(k + 2) % 4]), int(f[(k + 3) % 4]))
        faces.append(cur)
        rungs.append(out)
        fl = ef.get(out, [])
        if len(fl) != 2:
            break
        nxt = fl[0] if fl[1] == cur else fl[1]
        if nxt == cur:
            break
        cur = nxt
        e = out
    return faces, rungs


def full_chord(q, ef, fi, k):
    """从面 fi 的第 k 条边方向取完整弦（向两侧都追到边界）。"""
    f = q[fi]
    e1 = _edge(int(f[k]), int(f[(k + 1) % 4]))
    e2 = _edge(int(f[(k + 2) % 4]), int(f[(k + 3) % 4]))
    f1, r1 = find_chord(q, ef, fi, e1)
    f2, r2 = find_chord(q, ef, fi, e2)
    faces = list(reversed(f2)) + f1
    rungs = list(reversed(r2)) + r1
    # 去重相邻重复
    ff = []
    for x in faces:
        if not ff or ff[-1] != x:
            ff.append(x)
    rr = []
    for x in rungs:
        if not rr or rr[-1] != x:
            rr.append(x)
    return ff, rr


def all_chords(q):
    ef, _ = _edge_face_maps(q)
    seen = set()
    out = []
    for fi, f in enumerate(q):
        for k in (0, 1):
            faces, rungs = full_chord(q, ef, fi, k)
            if not faces:
                continue
            key = tuple(sorted(rungs))
            if key in seen:
                continue
            seen.add(key)
            out.append((faces, rungs))
    return out


def _group_rungs(rungs):
    """横档端点并查集。返回 root->[vid] 与 vid->root。"""
    parent: Dict[int, int] = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in rungs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    groups: Dict[int, List[int]] = {}
    for vid in list(parent):
        groups.setdefault(find(vid), []).append(int(vid))
    return groups, parent


def _face_normal(v, f):
    p = np.asarray(v)[list(f)]
    n = np.cross(p[2] - p[0], p[3] - p[1])
    ln = np.linalg.norm(n)
    return n / ln if ln > 1e-18 else n


def try_collapse(v, q, chord, reps, bedges, bangle, weight=1.0, debug=False, ignore_bad=None):
    """检查并返回收缩结果 (ok, v2, q2, reps2, cost)。"""
    faces, rungs = chord
    chord_faces = set(int(x) for x in faces)
    groups, parent = _group_rungs(rungs)
    if not groups:
        return False, None, None, None, None

    def root(x):
        while parent.get(x, x) != x:
            x = parent[x]
        return x

    # 边界粘连：横档两端都在边界、横档本身不是边界边 -> 会把缺口粘死
    for a, b in rungs:
        if a in bangle and b in bangle and _edge(a, b) not in bedges:
            if debug: print('reject glue', a, b)
            return False, None, None, None, None
    # 新位置
    newpos = {}
    for r, vids in groups.items():
        onb = [x for x in vids if x in bangle]
        if onb:
            corners = [x for x in onb if bangle.get(x, 180.0) < 140.0]
            if corners:
                newpos[r] = np.asarray(v)[corners[0]].copy()
            else:
                newpos[r] = np.asarray(v)[onb].mean(axis=0)
        else:
            newpos[r] = np.asarray(v)[vids].mean(axis=0)
    # 一个新顶点 / 合并组
    remap = -np.ones(len(v), dtype=np.int64)
    out_v = []
    out_reps = []
    root_of = {}
    for vid in range(len(v)):
        r = root(vid) if vid in parent else None
        if r is None:
            remap[vid] = len(out_v)
            out_v.append(np.asarray(v)[vid].copy())
            out_reps.append(set(reps[vid]))
            continue
        if r not in root_of:
            root_of[r] = len(out_v)
            out_v.append(newpos[r])
            s0 = set()
            for x in groups[r]:
                s0 |= reps[x]
            out_reps.append(s0)
        remap[vid] = root_of[r]
    out_v = np.asarray(out_v)
    q2 = remap[q]
    # 只允许弦上的面消失；其它面必须仍是四边
    alive = []
    for fi, row in enumerate(q2):
        uniq = len(set(map(int, row)))
        if uniq == 4:
            alive.append(row)
        elif fi not in chord_faces:
            if debug: print('reject tri', fi, row)
            return False, None, None, None, None
    q2 = np.asarray(alive, dtype=np.int64)
    if q2.shape[0] == 0:
        return False, None, None, None, None
    s = np.sort(q2, axis=1)
    if np.unique(s, axis=0).shape[0] != s.shape[0]:
        if debug: print('reject dup')
        return False, None, None, None, None
    ef2, _ = _edge_face_maps(q2)
    bad_new = [k for k, fl in ef2.items() if len(fl) > 2 and (ignore_bad is None or k not in ignore_bad)]
    if bad_new:
        if debug:
            bad = [(k, len(fl)) for k, fl in ef2.items() if len(fl) > 2]
            print('reject nonmanifold', bad_new[:3])
        return False, None, None, None, None
    # 法线翻转（用映射后的面键匹配旧面）
    old_n = {}
    for fi, f in enumerate(q):
        if fi in chord_faces:
            continue
        key = tuple(sorted(remap[f].tolist()))
        old_n[key] = _face_normal(v, f)
    for f2 in q2:
        key = tuple(sorted(f2.tolist()))
        n0 = old_n.get(key)
        if n0 is not None and float(np.dot(n0, _face_normal(out_v, f2))) < 0.0:
            if debug: print('reject flip', f2)
            return False, None, None, None, None
    cost = 0.0
    for r, vids in groups.items():
        p = newpos[r]
        for vid in vids:
            cost = max(cost, float(np.linalg.norm(np.asarray(v)[vid] - p)))
    return True, out_v, q2, out_reps, float(cost * weight)


def simplify(v, quads, tris, target: int, weight_fn=None, max_steps: int = 4000):
    """弦收缩到目标顶点数。返回 (v, quads, reps, stats)。"""
    v, q, t, inv = weld_quads(v, quads, tris)
    # 剩余三角形拆成 3 个四边面（保留面积，纯四边输出）
    tri_split = 0
    if t.shape[0]:
        add_v = []
        add_q = []
        nv = len(v)
        for tri in t:
            a, b, c = map(int, tri)
            pa, pb, pc = v[a], v[b], v[c]
            if tri_split >= 100000:
                break
            cen = nv
            nv += 1
            add_v.append((pa + pb + pc) / 3.0)
            mab = nv
            nv += 1
            add_v.append(0.5 * (pa + pb))
            mbc = nv
            nv += 1
            add_v.append(0.5 * (pb + pc))
            mac = nv
            nv += 1
            add_v.append(0.5 * (pa + pc))
            add_q.append([a, mab, cen, mac])
            add_q.append([mab, b, mbc, cen])
            add_q.append([mac, cen, mbc, c])
            tri_split += 1
        if add_v:
            v = np.vstack([v, np.asarray(add_v)])
            q = np.vstack([q, np.asarray(add_q, dtype=np.int64)])
    reps = [set([i]) for i in range(len(v))]
    ef0, _ = _edge_face_maps(q)
    bad0 = {k for k, fl in ef0.items() if len(fl) > 2}
    stats = {"start_verts": int(len(v)), "start_quads": int(q.shape[0]),
             "triangle_splits": int(tri_split), "collapses": 0, "blocked": 0}
    steps = 0
    while len(v) > target and steps < max_steps:
        steps += 1
        bedges, bverts, _ = _boundary_info(q)
        bangle = boundary_angles(v, q)
        chords = all_chords(q)
        if not chords:
            break
        best = None
        for ch in chords:
            w = 1.0
            if weight_fn is not None:
                # 用弦中心位置估可见性
                c = np.mean([np.asarray(v)[list(f)].mean(axis=0) for f in q[ch[0]]], axis=0)
                w = weight_fn(c)
            ok, nv, nq, nreps, cost = try_collapse(v, q, ch, reps, bedges, bangle, w, ignore_bad=bad0)
            if not ok:
                continue
            # 顶点数减少量
            red = len(v) - len(nv)
            score = cost / max(red, 1)
            if best is None or score < best[0]:
                best = (score, nv, nq, nreps)
        if best is None:
            stats["blocked"] += 1
            break
        v = best[1]
        q = best[2]
        reps = best[3]
        stats["collapses"] += 1
    stats["verts"] = int(len(v))
    stats["quads"] = int(q.shape[0])
    return v, q, reps, stats


def correct_positions(v, q, reps, orig_v, iterations: int = 8):
    """P += (target - 极限位置(P))，目标用代表集中离当前点最近的原顶点。"""
    P = np.asarray(v, dtype=np.float64).copy()
    targets = np.zeros_like(P)
    for i, s in enumerate(reps):
        ids = np.asarray(sorted(s), dtype=np.int64)
        ids = ids[ids < len(orig_v)]
        if ids.size == 0:
            targets[i] = P[i]
            continue
        d = np.linalg.norm(np.asarray(orig_v)[ids] - P[i], axis=1)
        targets[i] = np.asarray(orig_v)[ids[int(np.argmin(d))]]
    # 边界角点（缺口折角、发梢尖端）冻结，避免极限位置修正把它们拉走
    ang = boundary_angles(P, q)
    frozen = np.array([ang.get(i, 180.0) < 140.0 for i in range(len(P))])
    for _ in range(int(iterations)):
        lim = catmull_clark_limit_positions(P, q)
        step = targets - lim
        step[frozen] = 0.0
        P = P + step
    return P, targets


def residual(v, q, reps, orig_v):
    from .purequad import closest_points_and_normals

    tris = gc.quads_to_tris(q)
    allp, allr = [], []
    for i, s in enumerate(reps):
        ids = np.asarray(sorted(s), dtype=np.int64)
        allp.append(np.asarray(orig_v)[ids])
        allr.append(np.full(len(ids), i, dtype=np.int64))
    if not allp:
        return {"median_mm": 0.0, "p95_mm": 0.0, "max_mm": 0.0}
    pts = np.concatenate(allp)
    cp, _ = closest_points_and_normals(pts, v, tris, k=8)
    d = np.linalg.norm(pts - cp, axis=1) * 1000.0
    return {"median_mm": float(np.median(d)), "p95_mm": float(np.percentile(d, 95)),
            "max_mm": float(d.max()), "samples": int(d.size)}


# --------------------------------------------------------------------------- #
# 批量弦收缩（M2.4i）：便宜代价 + 局部验证
# --------------------------------------------------------------------------- #


def _forced_pair_tris(tris, v):
    """把剩余三角形按共享边强制配对成四边面；孤立三角形丢弃并统计面积。"""
    t = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    if t.shape[0] == 0:
        return np.zeros((0, 4), np.int64), 0, 0.0
    emap: Dict[Tuple[int, int], List[int]] = {}
    for ti, tri in enumerate(t):
        for k in range(3):
            a, b = int(tri[k]), int(tri[(k + 1) % 3])
            emap.setdefault(_edge(a, b), []).append(ti)
    used = np.zeros(t.shape[0], bool)
    quads = []
    for key, fl in sorted(emap.items(), key=lambda kv: -np.linalg.norm(v[kv[0][0]] - v[kv[0][1]])):
        if len(fl) != 2:
            continue
        t1, t2 = fl
        if used[t1] or used[t2]:
            continue
        u, w = key
        p = [int(x) for x in t[t1] if int(x) not in (u, w)]
        q = [int(x) for x in t[t2] if int(x) not in (u, w)]
        if not p or not q:
            continue
        used[t1] = used[t2] = True
        quads.append([p[0], u, q[0], w])
    area_drop = float(gc.face_areas(v, t[~used]).sum())
    return (np.asarray(quads, np.int64) if quads else np.zeros((0, 4), np.int64),
            int((~used).sum()), area_drop)


def _visibility_weight(p):
    x, y, z = p
    if y < 0.95 or y > 1.85 or abs(x) > 0.55 or z > 0.5 or z < -0.2:
        return 0.3
    return 1.0


def _round_tables(v, q):
    ef: Dict[Tuple[int, int], List[int]] = {}
    vf: Dict[int, List[int]] = {}
    for fi, f in enumerate(q):
        for k in range(4):
            a, b = int(f[k]), int(f[(k + 1) % 4])
            ef.setdefault(_edge(a, b), []).append(fi)
        for x in f:
            vf.setdefault(int(x), []).append(fi)
    normals = np.zeros((q.shape[0], 3))
    for fi, f in enumerate(q):
        normals[fi] = _face_normal(v, f)
    return ef, vf, normals


def _chord_cost(v, q, ch, ef, normals, rep_err):
    faces, rungs = ch
    bend = 1.0
    length = 0.0
    for a, b in rungs:
        length = max(length, float(np.linalg.norm(v[a] - v[b])))
        fl = ef.get(_edge(a, b), [])
        if len(fl) == 2:
            dot = float(np.dot(normals[fl[0]], normals[fl[1]]))
            bend = max(bend, 1.0 + 2.0 * (1.0 - min(1.0, max(-1.0, dot))))
    groups, _ = _group_rungs(rungs)
    rep = 0.0
    for r, vids in groups.items():
        onb = [x for x in vids if _is_boundary(x, ef)]
        if onb:
            p = np.asarray(v)[onb].mean(axis=0)
        else:
            p = np.asarray(v)[vids].mean(axis=0)
        for vid in vids:
            rep = max(rep, float(rep_err[vid]) + float(np.linalg.norm(np.asarray(v)[vid] - p)))
    c = np.mean([np.asarray(v)[q[f]].mean(axis=0) for f in faces], axis=0)
    return (length * bend + rep) * _visibility_weight(c)


def _is_boundary(vid, ef):
    # 只用与顶点相连的边判断（调用点传的是全局 ef，线性扫描太慢，改用缓存）
    return vid in _BOUNDARY_VERTS


_BOUNDARY_VERTS = set()
_REJ = {}


def _apply_fast(v, q, ch, rep_err, bangle, ignore_bad):
    """收缩一条弦（全网格验证版，仅对批内被选中的弦调用）。"""
    faces, rungs = ch
    chord_faces = set(int(x) for x in faces)
    ef, vf, _ = _round_tables(v, q)
    # 边界粘连
    for a, b in rungs:
        if a in _BOUNDARY_VERTS and b in _BOUNDARY_VERTS and _edge(a, b) not in _BOUNDARY_EDGES:
            return False, None, None, None
    groups, parent = _group_rungs(rungs)

    def root(x):
        while parent.get(x, x) != x:
            x = parent[x]
        return x

    newpos = {}
    newerr = {}
    for r, vids in groups.items():
        onb = [x for x in vids if x in _BOUNDARY_VERTS]
        if onb:
            corners = [x for x in onb if bangle.get(x, 180.0) < 140.0]
            p = np.asarray(v)[corners[0]] if corners else np.asarray(v)[onb].mean(axis=0)
        else:
            p = np.asarray(v)[vids].mean(axis=0)
        newpos[r] = p
        newerr[r] = max(rep_err[x] + float(np.linalg.norm(np.asarray(v)[x] - p)) for x in vids)
    remap = -np.ones(len(v), np.int64)
    out_v = []
    out_rep = []
    root_of = {}
    for vid in range(len(v)):
        r = root(vid) if vid in parent else None
        if r is None:
            remap[vid] = len(out_v)
            out_v.append(np.asarray(v)[vid].copy())
            out_rep.append(rep_err[vid])
        else:
            if r not in root_of:
                root_of[r] = len(out_v)
                out_v.append(newpos[r])
                out_rep.append(newerr[r])
            remap[vid] = root_of[r]
    out_v = np.asarray(out_v)
    q2 = remap[q]
    alive = []
    for fi, row in enumerate(q2):
        u = len(set(map(int, row)))
        if u == 4:
            alive.append(row)
        elif fi not in chord_faces:
            return False, None, None, None
    if not alive:
        return False, None, None, None
    q2 = np.asarray(alive, np.int64)
    s = np.sort(q2, axis=1)
    if np.unique(s, axis=0).shape[0] != s.shape[0]:
        return False, None, None, None
    ef2, _, _ = _round_tables(out_v, q2)
    if any(len(fl) > 2 and k not in ignore_bad for k, fl in ef2.items()):
        return False, None, None, None
    old_n = {}
    for fi, f in enumerate(q):
        if fi in chord_faces:
            continue
        old_n[tuple(sorted(remap[f].tolist()))] = _face_normal(v, f)
    for f2 in q2:
        n0 = old_n.get(tuple(sorted(f2.tolist())))
        if n0 is not None and float(np.dot(n0, _face_normal(out_v, f2))) < 0.0:
            return False, None, None, None
    return True, out_v, q2, np.asarray(out_rep)


def simplify_batched(v, quads, tris, target: int, max_rounds: int = 200, verbose=False):
    """分批弦收缩：每轮追一次弦、按便宜代价选互不冲突的一批，再逐条原地收缩。"""
    global _BOUNDARY_VERTS, _BOUNDARY_EDGES
    total_area = float(gc.face_areas(np.asarray(v), np.asarray(quads)).sum()
                      + gc.face_areas(np.asarray(v), np.asarray(tris)).sum())
    v, q, t, inv = weld_quads(v, quads, tris)
    rep_err = np.zeros(len(v))
    fq, drop_tris, drop_area = (_forced_pair_tris(t, v) if t.shape[0]
                                else (np.zeros((0, 4), np.int64), 0, 0.0))
    if fq.shape[0]:
        q = np.vstack([q, fq])
    ef0, _, _ = _round_tables(v, q)
    bad0 = {k for k, fl in ef0.items() if len(fl) > 2}
    stats = {"start_verts": int(len(v)), "start_quads": int(q.shape[0]),
             "triangle_splits": 0, "discarded_tris": int(drop_tris),
             "discarded_area_ratio": float(drop_area / max(total_area, 1e-30)),
             "collapses": 0, "rounds": 0, "blocked": 0}
    for rnd in range(max_rounds):
        if len(v) <= target:
            break
        ef, vf, normals = _round_tables(v, q)
        bedges = {k for k, fl in ef.items() if len(fl) == 1}
        bverts = set()
        for a, b in bedges:
            bverts.add(a)
            bverts.add(b)
        _BOUNDARY_VERTS = bverts
        _BOUNDARY_EDGES = bedges
        bangle = boundary_angles(v, q)
        chords = all_chords(q)
        if not chords:
            stats["blocked"] += 1
            break
        costs = np.asarray([_chord_cost(v, q, ch, ef, normals, rep_err) for ch in chords])
        order = np.argsort(costs)
        med = float(np.median(costs))
        remain = len(v) - target
        lim = max(1, int(0.13 * len(chords)))
        if remain < 4 * lim:
            lim = max(1, remain // 2)
        if remain <= 8:
            lim = 1
        occupied = set()
        picked = []
        for k in order:
            if len(picked) >= lim:
                break
            if float(costs[k]) > med * 1.001:
                break
            ch = chords[int(k)]
            fs = set(int(x) for x in ch[0])
            touch = set(fs)
            for f in ch[0]:
                for vid in q[f]:
                    touch |= set(vf.get(int(vid), []))
            if touch & occupied:
                continue
            picked.append(ch)
            occupied |= touch
        if not picked:
            stats["blocked"] += 1
            break
        vpos = np.asarray(v, np.float64).copy()
        vmap = np.arange(len(vpos), dtype=np.int64)
        alive = np.ones(len(q), dtype=bool)
        applied = 0
        for ch in picked:
            if _apply_inplace(vpos, vmap, q, alive, rep_err, ch, bangle, bad0):
                applied += 1
                if int(alive.sum()) * 4 and int(np.count_nonzero(vmap == np.arange(len(vmap)))) <= target:
                    pass
        # 压缩顶点与面
        roots = sorted({_find(vmap, int(x)) for x in q[alive].reshape(-1)})
        newidx = -np.ones(len(vpos), dtype=np.int64)
        newidx[roots] = np.arange(len(roots))
        v2 = vpos[roots]
        e2 = rep_err[roots]
        q2 = newidx[vmap[q[alive]]]
        v, q, rep_err = v2, q2, e2
        stats["rounds"] += 1
        stats["collapses"] += applied
        if verbose:
            print(f"  round {rnd}: picked {len(picked)} applied {applied} V {len(v)} Q {len(q)}", flush=True)
        if applied == 0:
            # 本批全被局部检查拒绝：按代价顺序全量兜底，找第一条能收缩的弦
            for k in order:
                if _apply_inplace(vpos, vmap, q, alive, rep_err, chords[int(k)], bangle, bad0):
                    applied = 1
                    break
            if applied:
                roots = sorted({_find(vmap, int(x)) for x in q[alive].reshape(-1)})
                newidx = -np.ones(len(vpos), dtype=np.int64)
                newidx[roots] = np.arange(len(roots))
                v = vpos[roots]
                rep_err = rep_err[roots]
                q = newidx[vmap[q[alive]]]
        if applied == 0:
            stats["blocked"] += 1
            break
    stats["verts"] = int(len(v))
    stats["quads"] = int(q.shape[0])
    reps = [{i} for i in range(len(v))]
    return v, q, reps, stats


def _find(vmap, x):
    while vmap[x] != x:
        vmap[x] = vmap[vmap[x]]
        x = vmap[x]
    return x


def _apply_inplace(vpos, vmap, q, alive, rep_err, ch, bangle, bad0):
    faces, rungs = ch
    if any(not alive[fi] for fi in faces):
        return False
    chord_faces = set(int(x) for x in faces)
    rungs2 = [(_find(vmap, a), _find(vmap, b)) for a, b in rungs]
    for a, b in rungs2:
        if a == b:
            continue
        if a in _BOUNDARY_VERTS and b in _BOUNDARY_VERTS and _edge(a, b) not in _BOUNDARY_EDGES:
            return False
    groups, parent = _group_rungs(rungs2)
    newpos, newerr = {}, {}
    for r, vids in groups.items():
        onb = [x for x in vids if x in _BOUNDARY_VERTS]
        if onb:
            corners = [x for x in onb if bangle.get(x, 180.0) < 140.0]
            p = vpos[corners[0]] if corners else vpos[onb].mean(axis=0)
        else:
            p = vpos[vids].mean(axis=0)
        newpos[r] = p
        newerr[r] = max(rep_err[x] + float(np.linalg.norm(vpos[x] - p)) for x in vids)

    def fail(reason):
        global _REJ
        _REJ[reason] = _REJ.get(reason, 0) + 1
        vmap[:] = old_map
        return False

    alive2 = alive.copy()
    for fi in chord_faces:
        alive2[fi] = False
    old_map = vmap.copy()
    for r, vids in groups.items():
        for x in vids:
            if x != r:
                vmap[x] = r
    q2 = vmap[q]
    for fi in range(len(q)):
        if alive2[fi] and len(set(map(int, q2[fi]))) != 4:
            return fail("tri")
    s = np.sort(q2[alive2], axis=1)
    if np.unique(s, axis=0).shape[0] != s.shape[0]:
        return fail("dup")
    touched = set()
    for vids in groups.values():
        touched.update(vids)
    ecount = {}
    for fi in np.nonzero(alive2)[0]:
        if not (set(map(int, q2[fi])) & touched):
            continue
        for k in range(4):
            e = _edge(int(q2[fi, k]), int(q2[fi, (k + 1) % 4]))
            ecount[e] = ecount.get(e, 0) + 1
    if any(c > 2 and e not in bad0 for e, c in ecount.items()):
        return fail("nm")
    for fi in range(len(q)):
        if not alive2[fi] or fi in chord_faces:
            continue
        if not (set(map(int, q2[fi])) & touched):
            continue
        if float(np.dot(_face_normal(vpos, q[fi]), _face_normal(vpos, q2[fi]))) < 0.0:
            return fail("flip")
    for r, p in newpos.items():
        vpos[r] = p
        rep_err[r] = newerr[r]
    alive[:] = alive2
    q[:] = q2
    return True
