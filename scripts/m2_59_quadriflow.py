#!/usr/bin/env python
"""M2.59 A：场对齐四边形重网格（Blender QuadriFlow）作为建笼路线。

为什么换路线：M2.57 的结论是「180 片的样子取决于四边形布局，不只是片数」——
弦收缩（`quadsimp`）在 Spot 上 393 点停住，往下只能逐对角线收缩，四边形被拉成
长条（180 片时 27.5% 相邻二面角 >90°）。Spot 自带的细分控制网格（244 片）在同一
套评估里就达到 600 档的质量。本模块用 Blender 4.5 自带的 QuadriFlow（场对齐、
整数网格求解）把三角网格重网格成纯四边形，再把结果当控制笼，走现有的
「极限曲面贴回原表面 → 组装 → 烘焙」。

核实过的操作符（`bpy.ops.object.quadriflow_remesh`，Blender 4.5.16 LTS 的 RNA）：

    use_mesh_symmetry    BOOL  "Generates a symmetrical mesh using the mesh symmetry configuration"
    use_preserve_sharp   BOOL  "Try to preserve sharp features on the mesh"
    use_preserve_boundary BOOL "Try to preserve mesh boundary on the mesh"
    preserve_attributes  BOOL  "Reproject attributes onto the new mesh"
    smooth_normals       BOOL  "Set the output mesh normals to smooth"
    mode                 ENUM  RATIO / EDGE / FACES
    target_ratio         FLOAT 默认 1.0
    target_edge_length   FLOAT 默认 0.1
    target_faces         INT   默认 4000，"Approximate number of faces (quads) in the new mesh"
    mesh_area            FLOAT （缓存用，不传）
    seed                 INT   默认 0，"Different seeds will cause the remesher to come up
                               with different quad layouts on the mesh"

本模块用 `mode="FACES"` + `target_faces=N`，其余默认关（对称/保锐边/保属性都不开；
保边界的开关由调用方给，默认开）。种子固定，结果可复现。

工具分成三层：

  1. `quadriflow_batch(jobs)`：把若干 (顶点, 三角形) 写到临时 OBJ，**一次** Blender
     子进程里逐个跑 QuadriFlow，再读回 OBJ。返回每个作业的状态与统计。
     失败情形（Blender 不在、超时、QuadriFlow 报错、输出空、输出含三角形/n 边形、
     面数偏离目标超过 `FACE_TOL`）都写进返回值，不抛异常。
  2. `cage_from_quads(...)`：纯四边形网格 -> 控制笼。顶点本来就在原曲面上，但控制笼的
     极限曲面会往里缩，所以沿用 `quadsimp.fit_limit_to_surface` 把笼顶点外推，
     再对开放边界用 `gridcage.fit_open_boundary` 把边界极限曲线贴回原边界折线。
  3. `compile_quad_cage(...)`：笼 -> `.sru`，其余步骤（模板、SruAsset、烘焙、位移
     上限、同向命中的运行期覆盖）与 `sru.asset.generic.compile_obj` 完全一致。

这里没有零件名、类别名、分量号；输入只是 (顶点, 三角形) 与目标面数。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

DEFAULT_BLENDER = Path("D:/Tools/blender-4.5.16-windows-x64/blender.exe")
# QuadriFlow 只给「近似」目标面数；偏离超过这个比例就当失败（任务要求 ±30%）
FACE_TOL = 0.30
# 四边形角点里最短边 / 最长边低于这个值算退化（只记录，不失败；退化四边面规范允许）
DEGENERATE_REL = 1e-6


# --------------------------------------------------------------------------- #
# OBJ 读写（只处理本工具自己写的 v / f）
# --------------------------------------------------------------------------- #

def write_obj(path: Path, vertices, faces, header: str = "m2_59 quadriflow"):
    v = np.asarray(vertices, np.float64)
    f = np.asarray(faces, np.int64)
    lines = [f"# {header}", "# 由 scripts/m2_59_quadriflow.py 生成（临时文件）"]
    lines += [f"v {x:.17g} {y:.17g} {z:.17g}" for x, y, z in v.tolist()]
    quad = f.shape[1] == 4
    lines += ["f " + " ".join(str(i + 1) for i in row) for row in f.tolist()]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return int(len(v)), int(len(f)), bool(quad)


def read_obj(path: Path):
    verts, faces = [], []
    with Path(path).open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line:
                continue
            p = line.split()
            if not p:
                continue
            if p[0] == "v":
                verts.append((float(p[1]), float(p[2]), float(p[3])))
            elif p[0] == "f":
                faces.append([int(tok.split("/")[0]) - 1 for tok in p[1:]])
    v = np.asarray(verts, np.float64)
    if not faces:
        return v, np.zeros((0, 4), np.int64)
    width = max(len(f) for f in faces)
    if width != 4:
        # 保留原样（宽度不同），让调用方判定失败
        return v, np.asarray(faces, np.int64)
    return v, np.asarray(faces, np.int64).reshape(-1, 4)


# --------------------------------------------------------------------------- #
# Blender 子进程
# --------------------------------------------------------------------------- #

WORKER = r'''
import bpy, json, os, sys

argv = sys.argv[sys.argv.index("--") + 1:]
spec = json.loads(open(argv[0], "r", encoding="utf-8").read())
results = []

for job in spec["jobs"]:
    rec = {"name": job["name"], "status": "failed", "reason": ""}
    try:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.wm.obj_import(filepath=job["in_obj"])
        objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
        if len(objs) != 1:
            rec["reason"] = "import produced %d mesh objects" % len(objs)
            results.append(rec); continue
        ob = objs[0]
        bpy.context.view_layer.objects.active = ob
        for o in bpy.context.scene.objects:
            o.select_set(o is ob)
        args = dict(mode="FACES", target_faces=int(job["target_faces"]),
                    seed=int(job.get("seed", 0)),
                    use_mesh_symmetry=bool(job.get("symmetry", False)),
                    use_preserve_sharp=bool(job.get("preserve_sharp", False)),
                    use_preserve_boundary=bool(job.get("preserve_boundary", True)),
                    preserve_attributes=False, smooth_normals=False)
        t0 = __import__("time").time()
        ok = bpy.ops.object.quadriflow_remesh(**args)
        rec["seconds"] = round(__import__("time").time() - t0, 3)
        if "FINISHED" not in ok:
            rec["reason"] = "operator returned %r" % (ok,)
            results.append(rec); continue
        me = ob.data
        with open(job["out_obj"], "w", encoding="utf-8") as fh:
            fh.write("# quadriflow %s\n" % job["name"])
            for v in me.vertices:
                fh.write("v %.17g %.17g %.17g\n" % (v.co.x, v.co.y, v.co.z))
            for p in me.polygons:
                fh.write("f " + " ".join(str(i + 1) for i in p.vertices) + "\n")
        rec["status"] = "ok"
        rec["out_vertices"] = len(me.vertices)
        rec["out_faces"] = len(me.polygons)
    except Exception as exc:
        rec["reason"] = "%s: %s" % (type(exc).__name__, exc)
    results.append(rec)

open(argv[1], "w", encoding="utf-8").write(json.dumps(results, ensure_ascii=False))
print("QUADRIFLOW_DONE " + json.dumps(results, ensure_ascii=False))
'''


def find_blender(path=None):
    if path:
        p = Path(path)
        return p if p.exists() else None
    env = os.environ.get("SRU_BLENDER")
    if env and Path(env).exists():
        return Path(env)
    return DEFAULT_BLENDER if DEFAULT_BLENDER.exists() else None


def quadriflow_batch(jobs, blender=None, workdir=None, timeout=900, verbose=False):
    """一批 QuadriFlow 作业，一次 Blender 子进程。

    jobs: [{"name", "vertices", "triangles", "target_faces", "seed", "symmetry",
            "preserve_sharp", "preserve_boundary"}]
    返回与 jobs 同长的列表，每项至少含 `status`（"ok" / "failed"）与 `reason`；
    成功项含 `vertices` (n,3)、`faces` (m,k)（k 不一定是 4）、`is_all_quads` 等。
    """
    jobs = list(jobs)
    out = [{"name": j.get("name", f"job{i}"), "status": "failed",
            "reason": "not started"} for i, j in enumerate(jobs)]
    if not jobs:
        return out
    bpath = find_blender(blender)
    if bpath is None:
        for r in out:
            r["reason"] = "blender not found"
        return out
    tmp_root = Path(workdir or (REPO / "tmp" / "m259_qf"))
    tmp_root.mkdir(parents=True, exist_ok=True)
    stamp = f"{os.getpid()}_{int(time.time() * 1000)}"
    work = tmp_root / f"run_{stamp}"
    work.mkdir(parents=True, exist_ok=True)
    spec_jobs = []
    for i, j in enumerate(jobs):
        name = str(j.get("name", f"job{i}")).replace("/", "_").replace("\\", "_")
        in_obj = work / f"{i:02d}_{name}_in.obj"
        out_obj = work / f"{i:02d}_{name}_out.obj"
        write_obj(in_obj, j["vertices"], j["triangles"])
        spec_jobs.append({"name": name, "in_obj": str(in_obj), "out_obj": str(out_obj),
                          "target_faces": int(j["target_faces"]),
                          "seed": int(j.get("seed", 0)),
                          "symmetry": bool(j.get("symmetry", False)),
                          "preserve_sharp": bool(j.get("preserve_sharp", False)),
                          "preserve_boundary": bool(j.get("preserve_boundary", True))})
    worker_py = work / "worker.py"
    worker_py.write_text(WORKER, encoding="utf-8")
    spec_json = work / "spec.json"
    res_json = work / "result.json"
    spec_json.write_text(json.dumps({"jobs": spec_jobs}, ensure_ascii=False), encoding="utf-8")
    cmd = [str(bpath), "--background", "--factory-startup", "--python", str(worker_py),
           "--", str(spec_json), str(res_json)]
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                              encoding="utf-8", errors="replace")
        stdout, stderr, code = proc.stdout or "", proc.stderr or "", proc.returncode
    except subprocess.TimeoutExpired as exc:
        stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        stderr = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
        code = -9
    elapsed = time.time() - t0
    recs = None
    if res_json.exists():
        try:
            recs = json.loads(res_json.read_text(encoding="utf-8"))
        except Exception:
            recs = None
    if recs is None:
        msg = (stderr.strip().splitlines() or stdout.strip().splitlines() or ["?"])[-1]
        for r in out:
            r["reason"] = f"blender failed (exit {code}) after {elapsed:.1f}s: {msg[:300]}"
            r["blender_seconds"] = round(elapsed, 2)
        return out
    for i, r in enumerate(recs):
        rec = dict(r)
        rec["blender_seconds"] = round(elapsed, 2)
        if rec.get("status") == "ok":
            p = Path(spec_jobs[i]["out_obj"])
            if not p.exists():
                rec["status"], rec["reason"] = "failed", "output OBJ missing"
            else:
                v, f = read_obj(p)
                target = int(spec_jobs[i]["target_faces"])
                rec["vertices"] = v
                rec["faces"] = f
                rec["is_all_quads"] = bool(f.ndim == 2 and f.shape[1] == 4 and f.size)
                rec["face_count"] = int(f.shape[0])
                rec["vertex_count"] = int(v.shape[0])
                rec["target_faces"] = target
                rec["face_deviation"] = (abs(f.shape[0] - target) / max(target, 1)
                                         if target else 0.0)
                if not rec["is_all_quads"]:
                    widths = np.array([len(x) for x in f], np.int64) if f.size else np.zeros(0)
                    ntri = int((widths == 3).sum())
                    nngon = int((widths > 4).sum())
                    rec["status"] = "failed"
                    rec["reason"] = (f"output has non-quad faces (tri={ntri}, "
                                     f"ngon={nngon}, total={len(widths)})")
                elif rec["face_deviation"] > FACE_TOL:
                    rec["status"] = "failed"
                    rec["reason"] = (f"face count {f.shape[0]} deviates "
                                     f"{100 * rec['face_deviation']:.1f}% from target {target}")
        out[i] = rec
    shutil.rmtree(work, ignore_errors=True)
    if verbose:
        for r in out:
            print(f"[quadriflow] {r.get('name')}: {r.get('status')} "
                  f"{r.get('face_count', '-')} faces {r.get('reason', '')}", flush=True)
    return out


def quadriflow(vertices, triangles, target_faces, **kw):
    """单个作业的便捷入口。"""
    job = dict(kw.pop("job", {}))
    job.update({"name": kw.pop("name", "job"), "vertices": vertices,
                "triangles": triangles, "target_faces": target_faces})
    job.update(kw)
    return quadriflow_batch([job])[0]


# --------------------------------------------------------------------------- #
# 纯四边形 -> 控制笼（极限位置贴回原曲面）
# --------------------------------------------------------------------------- #

def quad_mesh_stats(v, q, orig_v=None, orig_t=None):
    """四边形质量：价数、长宽比、相邻二面角、翻面、边界。只用几何/拓扑量。"""
    v = np.asarray(v, np.float64)
    q = np.asarray(q, np.int64).reshape(-1, 4)
    n = len(v)
    out = {"vertices": int(n), "quads": int(len(q))}
    if len(q) == 0:
        return out
    # 价数：按真实边（去掉退化边 a==b）
    e = np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]], 0)
    e = e[e[:, 0] != e[:, 1]]
    e = np.unique(np.sort(e, 1), axis=0)
    deg = np.bincount(e.ravel(), minlength=n)
    used = np.bincount(q.ravel(), minlength=n) > 0
    out["valence_hist"] = {int(k): int(vv) for k, vv in zip(*np.unique(deg[used], return_counts=True))}
    out["irregular"] = int(((deg != 4) & used).sum())
    out["irregular_ids"] = np.nonzero((deg != 4) & used)[0]
    # 边界边
    cnt = {}
    for a, b in e.tolist():
        cnt[(a, b)] = cnt.get((a, b), 0) + 1
    bedges = [(a, b) for (a, b), c in cnt.items() if c == 1]
    out["boundary_edges"] = len(bedges)
    nb = {}
    for a, b in bedges:
        nb.setdefault(a, []).append(b)
        nb.setdefault(b, []).append(a)
    out["boundary_vertices"] = int(sum(1 for k, x in nb.items() if len(x) == 2))
    out["nonmanifold_edges"] = int(sum(1 for c in cnt.values() if c > 2))
    # 长宽比：对边长度取平均后 长/短
    p = v[q]
    l01 = np.linalg.norm(p[:, 1] - p[:, 0], axis=1)
    l12 = np.linalg.norm(p[:, 2] - p[:, 1], axis=1)
    l23 = np.linalg.norm(p[:, 3] - p[:, 2], axis=1)
    l30 = np.linalg.norm(p[:, 0] - p[:, 3], axis=1)
    a = 0.5 * (l01 + l23)
    b = 0.5 * (l12 + l30)
    ratio = np.maximum(a, b) / np.maximum(np.minimum(a, b), 1e-30)
    out["aspect_p50"] = float(np.median(ratio))
    out["aspect_p95"] = float(np.percentile(ratio, 95))
    out["aspect_max"] = float(ratio.max())
    out["aspect_gt2"] = float(np.mean(ratio > 2.0))
    out["aspect_gt4"] = float(np.mean(ratio > 4.0))
    # 法线 / 二面角
    nrm = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
    ln = np.linalg.norm(nrm, axis=1, keepdims=True)
    qn = nrm / np.maximum(ln, 1e-30)
    f = np.tile(np.arange(len(q)), 4)
    ea = np.concatenate([q[:, 0], q[:, 1], q[:, 2], q[:, 3]])
    eb = np.concatenate([q[:, 1], q[:, 2], q[:, 3], q[:, 0]])
    ok = ea != eb
    ea, eb, f = ea[ok], eb[ok], f[ok]
    key = np.minimum(ea, eb).astype(np.int64) * (n + 1) + np.maximum(ea, eb)
    o = np.argsort(key, kind="stable")
    key, f = key[o], f[o]
    same = key[1:] == key[:-1]
    if same.any():
        a_i, b_i = f[:-1][same], f[1:][same]
        dd = np.sum(qn[a_i] * qn[b_i], axis=1)
        out["dihedral_p50_deg"] = float(np.degrees(np.arccos(np.clip(np.median(dd), -1, 1))))
        out["dihedral_gt90"] = float(np.mean(dd < 0.0))
        out["shared_edges"] = int(same.sum())
    else:
        out["dihedral_p50_deg"] = 0.0
        out["dihedral_gt90"] = 0.0
        out["shared_edges"] = 0
    if orig_v is not None and orig_t is not None and len(orig_t):
        from scipy.spatial import cKDTree
        from sru.asset.bake import _closest_bary
        ov = np.asarray(orig_v, np.float64)
        tri = ov[np.asarray(orig_t, np.int64)]
        tree = cKDTree(tri.mean(axis=1))
        kk = int(min(8, len(tri)))
        _d, idx = tree.query(v, k=kk)
        if kk == 1:
            idx = idx[:, None]
        tp = tri[idx]
        bary = _closest_bary(v[:, None, :], tp[:, :, 0, :], tp[:, :, 1, :], tp[:, :, 2, :])
        qq = (bary[..., 0:1] * tp[:, :, 0, :] + bary[..., 1:2] * tp[:, :, 1, :]
              + bary[..., 2:3] * tp[:, :, 2, :])
        d = np.linalg.norm(v[:, None, :] - qq, axis=2).min(1) * 1000.0
        out["vertex_to_surface_p50_mm"] = float(np.median(d))
        out["vertex_to_surface_p95_mm"] = float(np.percentile(d, 95))
        if len(out["irregular_ids"]):
            di = d[out["irregular_ids"]]
            out["irregular_to_surface_p50_mm"] = float(np.median(di))
            out["irregular_to_surface_p95_mm"] = float(np.percentile(di, 95))
            out["irregular_to_surface_max_mm"] = float(di.max())
    return out


def mesh_topology_stats(vertices, triangles):
    """输入三角网格的拓扑体检：边界/非流形边、退化三角形、连通分量数。"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    v = np.asarray(vertices, np.float64)
    t = np.asarray(triangles, np.int64)
    if t.ndim != 2 or t.shape[1] < 3:
        raise ValueError("faces must be (m,k>=3)")
    # 多边形按扇形三角化，只用于拓扑统计
    if t.shape[1] > 3:
        tris = [t[:, [0, k, k + 1]] for k in range(1, t.shape[1] - 1)]
        t = np.concatenate(tris, axis=0)
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]], 0)
    ue, cnt = np.unique(np.sort(e, 1), axis=0, return_counts=True)
    be = ue[cnt == 1]
    nm = ue[cnt > 2]
    # 边界顶点与边界环数
    nb = {}
    for a, b in be.tolist():
        nb.setdefault(a, []).append(b)
        nb.setdefault(b, []).append(a)
    loops = 0
    seen = set()
    for start in nb:
        if start in seen:
            continue
        loops += 1
        stack = [start]
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            stack.extend(nb.get(x, []))
    tri = v[t]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0],
                                         tri[:, 2] - tri[:, 0]), axis=1)
    rows = np.concatenate([t[:, 0], t[:, 1], t[:, 1], t[:, 2], t[:, 2], t[:, 0]])
    cols = np.concatenate([t[:, 1], t[:, 0], t[:, 2], t[:, 1], t[:, 0], t[:, 2]])
    g = coo_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(len(v), len(v)))
    ncomp, _ = connected_components(g, directed=False)
    return {"verts": int(len(v)), "tris": int(len(t)),
            "boundary_edges": int(len(be)), "boundary_vertices": int(len(nb)),
            "boundary_loops": int(loops), "nonmanifold_edges": int(len(nm)),
            "degenerate_tris": int((area < 1e-14).sum()),
            "components": int(ncomp)}


def boundary_deviation(v, q, orig_v, orig_t):
    """输出边界顶点到原网格边界的距离（mm）：接缝会不会张开。"""
    v = np.asarray(v, np.float64)
    q = np.asarray(q, np.int64).reshape(-1, 4)
    if len(q) == 0:
        return {}
    e = np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]], 0)
    e = e[e[:, 0] != e[:, 1]]
    ue, cnt = np.unique(np.sort(e, 1), axis=0, return_counts=True)
    be = ue[cnt == 1]
    ov = np.asarray(orig_v, np.float64)
    ot = np.asarray(orig_t, np.int64)
    oe = np.concatenate([ot[:, [0, 1]], ot[:, [1, 2]], ot[:, [2, 0]]], 0)
    uo, co = np.unique(np.sort(oe, 1), axis=0, return_counts=True)
    ob = uo[co == 1]
    if len(be) == 0 or len(ob) == 0:
        return {"boundary_vertices": 0, "boundary_vertices_orig": int(len(np.unique(ob))),
                "orig_boundary_chain": 0}
    bv = np.unique(be)
    A, B = ov[ob[:, 0]], ov[ob[:, 1]]
    AB = B - A
    den = np.maximum((AB * AB).sum(1), 1e-18)
    t = np.clip(((v[bv][:, None, :] - A[None]) * AB[None]).sum(2) / den[None], 0, 1)
    P = A[None] + t[..., None] * AB[None]
    d = np.sqrt(((P - v[bv][:, None, :]) ** 2).sum(2).min(1)) * 1000.0
    # 原边界链的边数（按邻接 2 的顶点算）
    deg = np.bincount(oe.ravel(), minlength=len(ov))
    ovb = np.unique(ob)
    bnv = np.bincount(ob.ravel(), minlength=len(ov))
    chain = int(((bnv[ovb] == 2) & (deg[ovb] > 0)).sum())
    return {"boundary_vertices": int(len(bv)),
            "boundary_vertices_orig": int(len(np.unique(ob))),
            "orig_boundary_chain_vertices": chain,
            "boundary_dev_p50_mm": float(np.median(d)),
            "boundary_dev_p95_mm": float(np.percentile(d, 95)),
            "boundary_dev_max_mm": float(d.max())}


def patch_check(V, Q):
    """笼能否通过模板构建的几何检查（与编译时同一口径）。"""
    from sru.asset.stencil import build_stencils, check_patch_geometry
    st = build_stencils(np.asarray(V, np.float64), np.asarray(Q, np.int64))
    rep = check_patch_geometry(np.asarray(V, np.float64), np.asarray(Q, np.int64), st,
                               patch_unit=np.zeros(len(Q), np.int64),
                               unit_names=["mesh_c0"])
    return {k: rep[k] for k in ("collapsed_count", "corner_bad_count",
                                "nonmanifold_count", "area_ratio_min",
                                "area_ratio_median", "area_ratio_max",
                                "corner_err_max_mm", "inflated_count")}


def cage_from_quads(vertices, quads, orig_v, orig_t, crease=None,
                    fit_iterations=10, boundary_iterations=24, reps_k=8):
    """纯四边形网格 -> 控制笼（极限曲面贴回原曲面、开放边界贴回原边界）。

    `vertices` 已经在原曲面上（QuadriFlow 的输出），但控制笼顶点的极限位置会往里缩
    （Catmull–Clark 的 (n²V + 4E + F)/(n(n+5))），所以沿用 `quadsimp.fit_limit_to_surface`
    把顶点外推。每个笼顶点的「代表原顶点」取最近的 `reps_k` 个原顶点（只允许在这些
    顶点的相邻原三角形里找目标，不跨层）。

    返回 (V, Q, stats)。stats 里有 `limit_residual_*`（极限位置到原曲面）与
    `boundary`（边界顶点到原边界的距离）。
    """
    from sru.asset import gridcage as gc
    from sru.asset import quadsimp
    from scipy.spatial import cKDTree

    v = np.asarray(vertices, np.float64)
    q = np.asarray(quads, np.int64).reshape(-1, 4)
    ov = np.asarray(orig_v, np.float64)
    ot = np.asarray(orig_t, np.int64).reshape(-1, 3)
    if len(q) == 0:
        raise ValueError("empty quad mesh")
    # 只保留被用到的顶点并重排
    used = np.unique(q)
    remap = -np.ones(len(v), np.int64)
    remap[used] = np.arange(len(used))
    v = v[used]
    q = remap[q]
    # 代表原顶点：最近 reps_k 个原网格顶点
    tree = cKDTree(ov)
    kk = int(min(reps_k, len(ov)))
    _d, idx = tree.query(v, k=kk)
    idx = np.asarray(idx, np.int64).reshape(len(v), kk)
    reps = [np.unique(row) for row in idx]
    fixed, soft, feature = quadsimp._corner_mask(v, q, np.zeros((0, 3), np.int64),
                                                 np.asarray(crease, np.int64).reshape(-1, 2)
                                                 if crease is not None and len(crease)
                                                 else None)
    Q = np.zeros((len(v), 4, 4), np.float64)
    mesh = quadsimp.Mesh(v=v.copy(), quads=q.copy(), tris=np.zeros((0, 3), np.int64),
                         quadric=Q, fixed=fixed, soft=soft, feature=feature, reps=reps,
                         orig_v=ov, orig_t=ot, weight=np.ones(len(v)),
                         crease=(np.asarray(crease, np.int64).reshape(-1, 2)
                                 if crease is not None and len(crease) else None))
    v_before = mesh.v.copy()
    quadsimp.fit_limit_to_surface(mesh, iterations=int(fit_iterations))
    v_after = mesh.v.copy()
    v_bnd = gc.fit_open_boundary(v_after, q, ov, ot, iters=int(boundary_iterations))
    q_or = gc.orient_quads_each(v_bnd, q, ov, ot)
    stats = quad_mesh_stats(v_bnd, q_or, ov, ot)
    stats["boundary"] = boundary_deviation(v_bnd, q_or, ov, ot)
    # 极限曲面上的边界才是接缝真正的位置（控制顶点在它外侧，`fit_open_boundary`
    # 是把**极限曲线**贴回原边界，不是把控制顶点摆上去）。
    try:
        lim0 = quadsimp.limit_positions(v_bnd, q_or, mesh.fixed | mesh.feature,
                                        mesh.crease)
        stats["boundary_limit"] = boundary_deviation(lim0, q_or, ov, ot)
    except Exception:
        stats["boundary_limit"] = {}
    # 极限位置残差（拟合后）
    try:
        lim = quadsimp.limit_positions(v_bnd, q_or, mesh.fixed | mesh.feature, mesh.crease)
        st2 = quad_mesh_stats(lim, q_or, ov, ot)
        stats["limit_residual_p50_mm"] = st2.get("vertex_to_surface_p50_mm")
        stats["limit_residual_p95_mm"] = st2.get("vertex_to_surface_p95_mm")
    except Exception:
        stats["limit_residual_p50_mm"] = None
        stats["limit_residual_p95_mm"] = None
    stats["fit_moved_p50_mm"] = float(np.median(np.linalg.norm(v_after - v_before, axis=1)) * 1000)
    stats["fit_moved_p95_mm"] = float(np.percentile(np.linalg.norm(v_after - v_before, axis=1), 95) * 1000)
    return v_bnd, q_or, stats


# --------------------------------------------------------------------------- #
# 笼 -> .sru（与 sru.asset.generic.compile_obj 相同，只是笼由调用方给）
# --------------------------------------------------------------------------- #

def compile_quad_cage(obj_path, V, Q, texture_path=None, out=None,
                      target_extent=None, disp_edge="shared", level=32,
                      cap_max_mm=48.0, same_face_hits=False, verbose=False,
                      comp=None, source_note=None, generator="scripts/m2_59_quadriflow"):
    """把给定四边形笼编译成 `.sru`。

    `comp` 给出时只使用这些顶点的分量（与 `generic.build_cage` 的分量编号一致）；
    默认全用（单分量模型）。拟合不再跑：调用方应当已经用 `cage_from_quads` 把
    笼顶点摆好（与生产里 `no_fit=1` 的 quadsimp 单元同语义）。
    """
    from sru.asset import bake as bakemod
    from sru.asset import generic
    from sru.asset.cage import CageUnit
    from sru.asset.format import SruAsset, write_sru
    from sru.asset.stencil import (build_stencils, check_patch_geometry,
                                   patch_control_points)

    V = np.asarray(V, np.float64)
    Q = np.asarray(Q, np.int64).reshape(-1, 4)
    extent = generic.DEFAULT_EXTENT_M if target_extent is None else float(target_extent)
    obj = generic.load_obj(obj_path, texture_path, target_extent=extent)
    model = generic.make_model(obj, texture_path)
    if comp is None:
        comp = np.zeros(len(V), np.int64)
    comp = np.asarray(comp, np.int64).reshape(-1)
    units = []
    rows = []
    for ci in range(int(comp.max()) + 1 if comp.size else 0):
        sel = comp == ci
        if not sel.any():
            continue
        idx = -np.ones(len(V), np.int64)
        idx[sel] = np.arange(int(sel.sum()))
        q = Q[np.all(sel[Q], axis=1)]
        if len(q) == 0:
            continue
        q = idx[q]
        v = V[sel]
        name = f"{obj.name}_c{ci}"
        units.append(CageUnit(name, "mesh", "mesh", v, q, obj.positions, obj.triangles,
                              int(len(v)), [name], np.zeros(len(v), np.int64),
                              np.zeros(obj.positions.shape[0], np.int64),
                              False, True, True, np.zeros((0, 2), np.int64)))
        rows.append({"comp": int(ci), "points": int(len(v)), "quads": int(len(q))})
    if not units:
        raise SystemExit("没有可编译的单元")
    vs, qs, patch_unit = [], [], []
    off = 0
    for i, u in enumerate(units):
        vs.append(u.vertices)
        qs.append(u.quads + off)
        patch_unit.append(np.full(u.quads.shape[0], i, dtype=np.int64))
        off += u.vertices.shape[0]
    Vall = np.concatenate(vs, axis=0)
    Qall = np.concatenate(qs, axis=0).astype(np.int64)
    patch_unit = np.concatenate(patch_unit)
    st = build_stencils(Vall, Qall)
    report = check_patch_geometry(Vall, Qall, st, patch_unit=patch_unit,
                                  unit_names=[u.safe_name for u in units])
    bad = {k: int(report[k]) for k in ("collapsed_count", "corner_bad_count",
                                       "nonmanifold_count")}
    if any(bad.values()):
        raise SystemExit(f"[m2_59] 笼拓扑不合格：{bad}")
    ctrl_q = np.rint(Vall * (1 << 12)).astype(np.int64)
    P = st.num_patches
    asset = SruAsset(
        ctrl_frac_bits=12, control_points=ctrl_q,
        patch_indices=np.zeros((0, 4, 4), dtype=np.int64),
        patch_basis=np.zeros(P, dtype=np.int8),
        patch_material=np.zeros(P, dtype=np.int32),
        patch_double_sided=np.ones(P, dtype=np.uint8),
        patch_flip=np.zeros(P, dtype=np.uint8),
        patch_texture_slot=np.full(P, -1, np.int32),
        patch_max_displacement=np.zeros(P, dtype=np.int32),
        materials=[{"category": "mesh", "color": [190, 190, 195]}],
        metadata={
            "source": Path(obj_path).name, "source_path": str(obj_path),
            "license": source_note or "see source model license (not bundled)",
            "credit": source_note or "see source model README",
            "generator": generator, "patches": int(P),
            "control_points": int(ctrl_q.shape[0]),
            "scale_obj_to_m": float(obj.scale),
            "target_extent_m": float(extent),
            "texture": Path(texture_path).name if texture_path else None,
            "texture_size": list(obj.texture_size),
            "disp_edge": disp_edge, "same_face_hits": bool(same_face_hits),
            "disp_cap_max_mm": float(cap_max_mm), "level_rule": f"uniform{int(level)}",
            "cage": rows,
        },
        stencil_mode=True, patch_neighbors=st.patch_neighbors,
        patch_row_template=st.patch_row_template.astype(np.int64),
        patch_row_local=st.patch_row_local,
        stencil_weights=[np.asarray(w, np.int64) for w in st.row_template_weights],
        stencil_slots=[np.asarray(x, np.int64) for x in (st.row_template_slots or [])],
        stencil_frac_bits=14)
    C_all = patch_control_points(Vall, st)
    levels = np.full(P, int(level), np.int64)
    kw = dict(levels=levels, budget=P, verbose=verbose,
              shared_edges=(disp_edge == "shared"),
              cap_mode=("patch" if disp_edge == "shared" else None),
              color_mode="nearest", color_sample="base",
              level_rule="view", level_opts=None)
    # M2.58 起烘焙参数直接收 cap_max_mm / same_face_hits（老的运行期覆盖已移除）。
    try:
        res = bakemod.bake_asset(units, C_all, patch_unit, model,
                                 cap_max_mm=cap_max_mm,
                                 same_face_hits=same_face_hits, **kw)
    except TypeError:
        res = bakemod.bake_asset(units, C_all, patch_unit, model, **kw)
    lc = np.log2(np.asarray(getattr(res, "level_color", lambda: res.levels)()
                            if hasattr(res, "level_color") else res.levels,
                            np.int64)).astype(np.uint8)
    ld = (np.log2(np.asarray(res.level_disp(), np.int64)).astype(np.uint8)
          if hasattr(res, "level_disp") else lc)
    asset.bake_level_log2 = lc
    asset.bake_disp_level_log2 = None if np.array_equal(lc, ld) else ld
    asset.bake_disp_step_q16 = np.asarray(res.step_q16, dtype=np.int32)
    asset.bake_disp = list(res.disp)
    asset.bake_color = list(res.color)
    asset.bake_alpha = list(res.alpha)
    asset.bake_flags = (np.asarray(res.disp_const, np.uint8)
                        | (np.asarray(res.color_const, np.uint8) << 1)
                        | (np.asarray(res.alpha_const, np.uint8) << 2))
    asset.bake_color_mode = 1
    asset.patch_max_displacement = np.rint(
        np.asarray(res.max_disp_mm, np.float64) * 1e-3 * 4096).astype(np.int32)
    if disp_edge == "shared":
        asset.disp_edge = bakemod.disp_edge_payload(res)
        asset.metadata["disp_edge_stats"] = {
            **{k: v for k, v in res.stats.get("disp_edge_stats", {}).items()},
            "edge_reason": dict(res.stats.get("edge_reason", {})),
            "edge_maps_written": int(res.stats.get("edge_maps_written", 0))}
    asset.metadata["bake"] = {
        "levels": {int(k): int((res.levels == int(k)).sum())
                   for k in np.unique(res.levels)},
        "bytes": int(res.total_bytes()),
        "nohit_frac_mean": float(res.stats.get("nohit_frac_mean", 0.0)),
        "level_hist": {int(k): int(v) for k, v in
                       zip(*np.unique(res.levels, return_counts=True))}}
    meta = {"obj": str(obj_path), "patches": int(P),
            "control_points": int(ctrl_q.shape[0]), "scale": float(obj.scale),
            "cage_rows": rows,
            "patch_check": {k: report[k] for k in
                            ("area_ratio_min", "area_ratio_median", "area_ratio_max",
                             "corner_err_max_mm", "inflated_count")},
            "bake": asset.metadata["bake"], "disp_edge": disp_edge,
            "level_rule": "uniform", "level": int(level),
            "bbox_diag_m": float(obj.diag), "texture_size": list(obj.texture_size)}
    if out is not None:
        out = Path(out)
        write_sru(out, asset)
        np.savez(out.with_suffix(".cage.npz"), vertices=Vall, quads=Qall,
                 patch_unit=patch_unit, crease=np.zeros((0, 2), np.int64))
        meta["out"] = str(out)
        meta["size_bytes"] = int(out.stat().st_size)
    return asset, obj, meta


# --------------------------------------------------------------------------- #
# CLI（只做「三角 OBJ -> 四边形笼 OBJ」，编译在 m2_59_spot.py 里）
# --------------------------------------------------------------------------- #

def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return o


def main(argv=None):
    ap = argparse.ArgumentParser(description="M2.59 QuadriFlow 重网格 -> 纯四边形笼")
    ap.add_argument("--obj", required=True, help="输入三角网格 OBJ")
    ap.add_argument("--faces", type=int, required=True, help="目标四边形数")
    ap.add_argument("--out", type=Path, required=True, help="输出纯四边形 OBJ")
    ap.add_argument("--blender", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preserve-boundary", action="store_true", default=True)
    ap.add_argument("--no-preserve-boundary", dest="preserve_boundary",
                    action="store_false")
    ap.add_argument("--preserve-sharp", action="store_true")
    ap.add_argument("--symmetry", action="store_true")
    a = ap.parse_args(argv)
    from sru.asset import generic

    obj = generic.load_obj(a.obj, None)
    rec = quadriflow(obj.positions, obj.triangles, a.faces, blender=a.blender,
                     seed=a.seed, preserve_boundary=a.preserve_boundary,
                     preserve_sharp=a.preserve_sharp, symmetry=a.symmetry,
                     name=Path(a.obj).stem)
    if rec["status"] != "ok":
        print(json.dumps({k: v for k, v in rec.items()
                          if k not in ("vertices", "faces")}, indent=1,
                         ensure_ascii=False))
        raise SystemExit(1)
    write_obj(a.out, rec["vertices"], rec["faces"],
              header=f"quadriflow target {a.faces}")
    st = quad_mesh_stats(rec["vertices"], rec["faces"], obj.positions, obj.triangles)
    print(json.dumps(_jsonable({k: v for k, v in rec.items()
                                if k not in ("vertices", "faces")}),
                     indent=1, ensure_ascii=False))
    print(json.dumps(_jsonable(st), indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
