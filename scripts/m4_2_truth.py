#!/usr/bin/env python
"""M4.2 阴影真值（离线，允许浮点）：原三角网格上的光线投射。

  python scripts/m4_2_truth.py --tag upper --camera 0 1.4 1.75 0 1.4 0 30 \
      --size 400 300 --lightyaw 0 --lightpitch 0

对每个被金模型覆盖的相机像素，从恢复出的世界点沿 `w`（指向光源）射一条光线，
统计它是否打到原三角网格（`sru.asset.parts.build_unit_set` 拼接出的世界空间三角
面，和 M2.x 的参考同源）。结果写 `tmp/m42/truth_<tag>.npy`（bool，True = 被遮挡）
和一份统计。

这是**离线对照工具**，不进金模型、不是阴影通道的实现：M4.2 的阴影通道仍然是
「换一台相机再调一次金模型」。射线用 numpy 的 BVH（中位数切分 + 向量化遍历），
不引入任何通用三角形光栅化到渲染路径。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"
OUT = REPO / "tmp" / "m42"


# --------------------------------------------------------------------------- #
# BVH（中位数切分，节点数组）
# --------------------------------------------------------------------------- #


class BVH:
    """中位数切分 AABB 树；查询按「层」向量化（每条光线的栈深度相同）。"""

    def __init__(self, verts: np.ndarray, tris: np.ndarray, leaf: int = 8):
        self.v = np.asarray(verts, dtype=np.float64)
        self.t = np.asarray(tris, dtype=np.int64)
        v0 = self.v[self.t[:, 0]]
        v1 = self.v[self.t[:, 1]]
        v2 = self.v[self.t[:, 2]]
        self.cent = (v0 + v1 + v2) / 3.0
        lo = np.minimum(np.minimum(v0, v1), v2)
        hi = np.maximum(np.maximum(v0, v1), v2)
        self.node_lo, self.node_hi = [], []
        self.node_left, self.node_right = [], []
        self.node_start, self.node_count = [], []
        self.leaf = int(leaf)
        self._order = []
        self._leaf_start = 0
        self._build(np.arange(self.t.shape[0], dtype=np.int64), lo, hi)
        self.node_lo = np.asarray(self.node_lo, dtype=np.float64)
        self.node_hi = np.asarray(self.node_hi, dtype=np.float64)
        self.node_left = np.asarray(self.node_left, dtype=np.int64)
        self.node_right = np.asarray(self.node_right, dtype=np.int64)
        self.node_start = np.asarray(self.node_start, dtype=np.int64)
        self.node_count = np.asarray(self.node_count, dtype=np.int64)
        self.tri_order = (np.concatenate(self._order) if self._order
                          else np.zeros(0, dtype=np.int64))

    def _build(self, idx, lo, hi):
        n = len(self.node_lo)
        self.node_lo.append(lo[idx].min(axis=0))
        self.node_hi.append(hi[idx].max(axis=0))
        self.node_left.append(-1)
        self.node_right.append(-1)
        self.node_start.append(-1)
        self.node_count.append(0)
        if idx.size <= self.leaf:
            self.node_start[-1] = self._leaf_start
            self.node_count[-1] = int(idx.size)
            self._order.append(idx)
            self._leaf_start += int(idx.size)
            return n
        c = self.cent[idx]
        axis = int(np.argmax(self.node_hi[-1] - self.node_lo[-1]))
        order = np.argsort(c[:, axis], kind="stable")
        half = idx.size // 2
        l = self._build(idx[order[:half]], lo, hi)
        r = self._build(idx[order[half:]], lo, hi)
        self.node_left[n] = l
        self.node_right[n] = r
        return n

    def _slab(self, o, inv, nodes):
        lo = self.node_lo[nodes]
        hi = self.node_hi[nodes]
        t1 = (lo - o) * inv
        t2 = (hi - o) * inv
        tn = np.minimum(t1, t2).max(axis=1)
        tf = np.maximum(t1, t2).min(axis=1)
        return tf >= np.maximum(tn, 0.0)

    def _leaf_hits(self, o, d, r_idx, n_idx, tbest, eps):
        start = self.node_start[n_idx]
        cnt = self.node_count[n_idx]
        for j in range(int(cnt.max()) if cnt.size else 0):
            use = cnt > j
            if not use.any():
                continue
            rs = r_idx[use]
            tri = self.t[self.tri_order[start[use] + j]]
            a = self.v[tri[:, 0]]
            e1 = self.v[tri[:, 1]] - a
            e2 = self.v[tri[:, 2]] - a
            oo = o[rs]
            dd = d[rs]
            p = np.cross(dd, e2)
            det = np.einsum("ij,ij->i", e1, p)
            ok = np.abs(det) > 1e-12
            inv_det = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
            tv = oo - a
            u = np.einsum("ij,ij->i", tv, p) * inv_det
            q = np.cross(tv, e1)
            vv = np.einsum("ij,ij->i", dd, q) * inv_det
            t = np.einsum("ij,ij->i", e2, q) * inv_det
            good = ok & (u >= 0) & (vv >= 0) & (u + vv <= 1) & (t > eps)
            if good.any():
                np.minimum.at(tbest, rs[good], t[good])

    def nearest(self, origin, direction, eps: float = 1e-6) -> np.ndarray:
        """每条光线到最近三角面的距离（米），没有命中是 +inf。广度优先、按层向量化。"""
        o = np.asarray(origin, dtype=np.float64)
        d = np.asarray(direction, dtype=np.float64)
        inv = 1.0 / np.where(np.abs(d) < 1e-12, 1e-12, d)
        m = o.shape[0]
        tbest = np.full(m, np.inf)
        layers = [(np.arange(m, dtype=np.int64), np.zeros(m, dtype=np.int64))]
        depth = 0
        while layers:
            r, n = layers.pop()
            keep = self._slab(o[r], inv[r], n)
            r, n = r[keep], n[keep]
            if r.size == 0:
                continue
            cnt = self.node_count[n]
            leaf = cnt > 0
            if leaf.any():
                self._leaf_hits(o, d, r[leaf], n[leaf], tbest, eps)
            inner = ~leaf
            if inner.any():
                ri, ni = r[inner], n[inner]
                layers.append((np.concatenate([ri, ri]),
                               np.concatenate([self.node_left[ni],
                                               self.node_right[ni]])))
            depth += 1
            if depth > 200:
                raise RuntimeError("BVH 遍历深度异常")
        return tbest


def load_triangles():
    from sru.asset.parts import build_unit_set, load_model
    model = load_model(MODEL)
    units = build_unit_set(model).units
    vs, ts, off = [], [], 0
    for u in units:
        v = np.asarray(u.positions, dtype=np.float64)
        t = np.asarray(u.triangles, dtype=np.int64)
        if t.size == 0 or v.size == 0:
            continue
        vs.append(v)
        ts.append(t + off)
        off += len(v)
    return np.concatenate(vs), np.concatenate(ts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="M4.2 阴影真值光线投射")
    ap.add_argument("--tag", default="upper")
    ap.add_argument("--camera", type=float, nargs=7, required=True)
    ap.add_argument("--size", type=int, nargs=2, default=(400, 300))
    ap.add_argument("--lightyaw", type=float, default=0.0)
    ap.add_argument("--lightpitch", type=float, default=0.0)
    ap.add_argument("--asset", type=Path, default=REPO / "tmp" / "m41_shade.sru")
    ap.add_argument("--stride", type=int, default=1,
                    help="只对每 N×N 块取一个采样点（默认 1 = 全像素）")
    args = ap.parse_args(argv)

    import m4_2_shadow as M
    from sru import shadow as SH
    from sru import xp as _xp

    t0 = time.time()
    verts, tris = load_triangles()
    print(f"triangles {len(tris)}  ({time.time() - t0:.1f} s)", flush=True)
    bvh = BVH(verts, tris)
    print(f"bvh nodes {len(bvh.node_lo)}  ({time.time() - t0:.1f} s)", flush=True)

    sc = M.Scene(args.asset)
    cam = M.make_camera(args.camera, args.size)
    frame, camq = sc.camera_pass(cam)
    w = M.key_dir(args.lightyaw, args.lightpitch)

    pos, covered = SH.world_position(frame, camq)
    origin = np.asarray(_xp.asnumpy(pos), dtype=np.float64).reshape(-1, 3) / 4096.0
    sel = np.nonzero(covered.reshape(-1))[0]
    stride = max(1, int(args.stride))
    h, wd = covered.shape
    yy, xx = np.divmod(sel, wd)
    sel = sel[(yy % stride == 0) & (xx % stride == 0)]

    # 相机眼睛：从视图矩阵还原（world = 相机 -> 表面，eye 在 -Z 方向）
    view = np.asarray(camq.view, dtype=np.float64) / 4096.0
    eye = -view[:3, :3].T @ view[:3, 3]
    direction = origin[sel] - eye
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)

    print(f"rays {sel.size} of {int(covered.sum())} covered", flush=True)
    t1 = time.time()
    # 1) 相机光线打到**原网格**表面（真值几何自己的深度，避免拿面片表面当起点）
    t_cam = bvh.nearest(eye + 1e-3 * direction, direction)
    ok = np.isfinite(t_cam)
    print(f"camera rays hit mesh {ok.mean() * 100:.1f}%  ({time.time() - t1:.1f} s)",
          flush=True)
    base = eye + np.minimum(np.where(ok, t_cam, 0.0), 1e3)[:, None] * direction
    # 2) 从真值表面沿光源方向再射一条
    dist = bvh.nearest(base + 2e-3 * w, np.broadcast_to(w, (sel.size, 3)).copy())
    print(f"cast {time.time() - t1:.1f} s  occluded(<inf) "
          f"{np.isfinite(dist).mean() * 100:.1f}%  in 2-20mm "
          f"{np.isfinite(dist & (dist > 0.002) & (dist < 0.02)).mean() * 100:.1f}%"
          f"  >=20mm {(np.isfinite(dist) & (dist >= 0.02)).mean() * 100:.1f}%",
          flush=True)

    truth_dist = np.full(h * wd, np.inf, dtype=np.float32)
    truth_dist[sel] = np.minimum(dist, 1e3).astype(np.float32)
    truth_dist = truth_dist.reshape(h, wd)
    truth = truth_dist < np.inf
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / f"truth_{args.tag}.npy", truth)
    np.save(OUT / f"truthdist_{args.tag}.npy", truth_dist)
    np.save(OUT / f"truthpos_{args.tag}.npy", origin[sel])
    stats = {"tag": args.tag, "camera": list(args.camera), "size": list(args.size),
             "lightyaw": args.lightyaw, "lightpitch": args.lightpitch,
             "triangles": int(len(tris)), "bvh_nodes": int(len(bvh.node_lo)),
             "rays": int(sel.size), "stride": stride,
             "occluded_frac": float(np.isfinite(dist).mean()),
             "definite_frac": float((np.isfinite(dist) & (dist > 0.02)).mean()),
             "mesh_hit_frac": float(ok.mean()),
             "seconds": round(time.time() - t0, 1)}
    (OUT / f"truth_{args.tag}.json").write_text(
        __import__("json").dumps(stats, indent=2), encoding="utf-8")
    print(stats, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
