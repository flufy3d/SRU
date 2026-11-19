"""m2_39 探针：head_back_Head_p0（头饰褶边）的拓扑、连通性、双向距离与候选路线。

用法:
  m2_39_probe.py topo                      # 拓扑/连通/分片/y 分布
  m2_39_probe.py dist <cage_npz> [label]   # 双向距离（资产 npz，按 orig_comp 取）
  m2_39_probe.py cand                      # 候选路线对比（弦收缩 target 扫、sheet、rim、tube）
"""
import sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from sru.asset.stencil import build_stencils  # noqa: E402
from sru.asset.fit import build_M, nearest_targets  # noqa: E402
from sru.asset import gridcage as gc  # noqa: E402
from sru.asset import quadsimp, meshpatch, ribbon  # noqa: E402

UNIT = "head_back_Head_p0"
CAGE = REPO / "tmp/cage_grid/5000" / f"{UNIT}.npz"
ORIG = REPO / "tmp/cage_grid/5000/orig" / f"{UNIT}.npz"


def load():
    o = np.load(ORIG)
    return np.asarray(o["vertices"], np.float64), np.asarray(o["triangles"], np.int64)


def measure(v, q, ov, ot, ce=None, label=""):
    st = build_stencils(v, q, crease=ce if (ce is not None and len(ce)) else None)
    M, S = build_M(st, n_samples=8)
    pts = np.asarray(M @ v)
    _, d1, _, _ = nearest_targets(pts, ov, ot, normals=None)
    P, n = len(q), 8
    idx = np.arange(P * S).reshape(P, n, n)
    tri = np.concatenate([
        np.stack([idx[:, :-1, :-1], idx[:, :-1, 1:], idx[:, 1:, 1:]], -1).reshape(-1, 3),
        np.stack([idx[:, :-1, :-1], idx[:, 1:, 1:], idx[:, 1:, :-1]], -1).reshape(-1, 3)])
    _, d2, _, _ = nearest_targets(ov, pts, tri, normals=None)
    print(f"[{label}] 点 {len(v)} 片 {len(q)} 残差 我们→原 "
          f"{np.median(d1)*1000:.2f} / {np.percentile(d1,95)*1000:.2f} / {d1.max()*1000:.2f} mm | 原→我们 "
          f"{np.median(d2)*1000:.2f} / {np.percentile(d2,95)*1000:.2f} / {d2.max()*1000:.2f} mm")
    return (np.median(d1), np.percentile(d1, 95), d1.max(),
            np.median(d2), np.percentile(d2, 95), d2.max())


def topo():
    v, t = load()
    print(f"{UNIT}: {len(v)} 顶点 / {len(t)} 三角形")
    print(f"  bbox {np.round(v.min(0)*1000,1)} .. {np.round(v.max(0)*1000,1)} mm")
    print(f"  y {v[:,1].min():.4f}..{v[:,1].max():.4f}  z {v[:,2].min():.4f}..{v[:,2].max():.4f}")
    loops, _ = gc.boundary_loops(t)
    per = []
    for l in loops:
        p = v[l]
        per.append((len(l), float(np.linalg.norm(np.diff(np.vstack([p, p[:1]]), axis=0), axis=1).sum()) * 1000))
    per.sort(key=lambda x: -x[1])
    print(f"  边界环 {len(loops)} 条：最长 {per[:6]}  (点数, 周长 mm)")
    ee = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
    cnt = np.unique(ee, axis=0, return_counts=True)[1]
    print(f"  开放边 {int((cnt == 1).sum())}  非流形边 {int((cnt > 2).sum())}")
    # 平均二面角
    nrm = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-20)
    key = ee[:, 0] * len(v) + ee[:, 1]
    f = np.tile(np.arange(len(t)), 3)
    o = np.argsort(key, kind="stable")
    key, f, ee2 = key[o], f[o], ee[o]
    same = key[1:] == key[:-1]
    a, b = f[:-1][same], f[1:][same]
    L = np.linalg.norm(v[ee2[:-1][same, 0]] - v[ee2[:-1][same, 1]], axis=1)
    ang = np.degrees(np.arccos(np.clip((nrm[a] * nrm[b]).sum(1), -1, 1)))
    print(f"  平均二面角（按边长加权）{(L*ang).sum()/L.sum():.1f}°  中位 {np.median(ang):.1f}°  "
          f"p95 {np.percentile(ang,95):.1f}°  max {ang.max():.1f}°")
    # 按空间查：每个 5° 水平角桶里半径跨多少（两层折回的判据）
    cx, cz = 0.5 * (v[:, 0].min() + v[:, 0].max()), 0.5 * (v[:, 2].min() + v[:, 2].max())
    ang_h = np.degrees(np.arctan2(v[:, 2] - cz, v[:, 0] - cx))
    rad = np.hypot(v[:, 0] - cx, v[:, 2] - cz)
    bins = np.floor((ang_h + 180) / 5).astype(int)
    spans = [np.percentile(rad[bins == k], 97) - np.percentile(rad[bins == k], 3)
             for k in np.unique(bins) if (bins == k).sum() > 20]
    print(f"  5° 桶内半径跨（中位）{np.median(spans)*1000:.1f} mm，最大 {max(spans)*1000:.1f} mm")
    # 分片
    patches = meshpatch.split_all(v, t)
    print(f"  沿非流形边拆开：{len(patches)} 片")
    for i, (pv, pt) in enumerate(sorted(patches, key=lambda x: -len(x[0]))):
        area = 0.5 * float(np.linalg.norm(np.cross(pv[pt[:, 1]] - pv[pt[:, 0]],
                                                  pv[pt[:, 2]] - pv[pt[:, 0]]), axis=1).sum())
        lo, hi = gc.boundary_loops(pt)
        print(f"    片 {i}: {len(pv):4d} 顶点 {len(pt):4d} 三角形 面积 {area*1e6:9.1f} mm² "
              f"y {pv[:,1].min():.3f}..{pv[:,1].max():.3f} 边界环 {len(lo)}")
    # y 直方图
    hist, edges = np.histogram(v[:, 1], bins=8)
    print("  y 直方图:", {f"{edges[i]:.3f}": int(hist[i]) for i in range(len(hist))})


def dist(cage_npz, label=None):
    d = np.load(cage_npz)
    cv, cq, cc = np.asarray(d["vertices"], np.float64), np.asarray(d["quads"], np.int64), d["cage_comp"]
    ov, ot = load()
    sel = (cc[cq] == 1).all(1)
    cq = cq[sel]
    used = np.unique(cq)
    remap = -np.ones(len(cv), np.int64)
    remap[used] = np.arange(len(used))
    cv, cq = cv[used], remap[cq]
    ce = np.asarray(d["crease_edges"]) if "crease_edges" in d.files else np.zeros((0, 2), np.int64)
    ce = remap[ce[(ce >= 0).all(1)]] if len(ce) else None
    measure(cv, cq, ov, ot, ce, label or Path(cage_npz).stem)


def prep():
    """原网格 → 三角配对后的弦收缩初态（与 build_quadsimp_cages 一致：不拆片，不标折痕）。"""
    v, t = load()
    q, tt, _ = ribbon.pair_quads(v, t)
    w = np.ones(len(v))
    m = quadsimp.build_mesh(v, t, q, tt, weight=w)
    return m, v, t


def cand():
    from sru.asset import gridcage
    m, ov, ot = prep()
    print(f"初态 {len(m.v)} 点")
    import copy
    for tgt, mt in ((0, 5e-3), (1600, 5e-3), (900, 5e-3), (700, 5e-3), (600, 5e-3), (500, 5e-3)):
        mm = copy.deepcopy(m)
        tau = quadsimp.simplify_group([mm], tgt, max_tau=mt)
        quadsimp.fit_limit_to_surface(mm)
        nq = len(mm.quads) + (len(mm.tris) if hasattr(mm, "tris") and mm.tris is not None else 0)
        tri = np.asarray(mm.tris, np.int64).reshape(-1, 3)
        degq = (np.stack([tri[:, 0], tri[:, 1], tri[:, 2], tri[:, 2]], 1)
                if len(tri) else np.zeros((0, 4), np.int64))
        qq = np.concatenate([np.asarray(mm.quads, np.int64), degq], 0)
        measure(np.asarray(mm.v), qq, ov, ot, None,
                f"quadsimp target {tgt} (tau {tau:.2e})")
    for tgt in (455, 700, 900):
        g = gridcage.sheet_grid(ov, ot, tgt)
        measure(np.asarray(g.vertices), np.asarray(g.quads), ov, ot, None, f"sheet {g.note} {tgt}")
    for tgt in (455, 700):
        g = gridcage.rim_grid(ov, ot, tgt)
        if g is not None:
            measure(np.asarray(g.vertices), np.asarray(g.quads), ov, ot, None, f"rim {g.note} {tgt}")
    for tgt in (455, 700):
        g = gridcage.tube_grid(ov, ot, tgt)
        if g is not None:
            measure(np.asarray(g.vertices), np.asarray(g.quads), ov, ot, None, f"tube {g.note} {tgt}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "topo"
    if cmd == "topo":
        topo()
    elif cmd == "dist":
        dist(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    elif cmd == "cand":
        cand()
