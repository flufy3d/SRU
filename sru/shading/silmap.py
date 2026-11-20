"""不透明物体的亚纹素阴影轮廓（Shadow Silhouette Maps 的整数版，2026-11-20 实验）。

方法出处：Pradeep Sen, Mike Cammarano, Pat Hanrahan, "Shadow Silhouette Maps",
ACM Transactions on Graphics 22(3) (Proc. SIGGRAPH 2003), pp. 521-526。
查阅日期 2026-11-20，公开副本 <https://graphics.stanford.edu/papers/silmap/silmap.pdf>。
用到的定义：

- 第 2 节：轮廓图每个纹素存**一个**轮廓上的点 (x, y)，空纹素按纹素中心处理；
  深度图相对轮廓图偏半个纹素，使深度样本落在轮廓纹素的**四个角**上；
  查询先做四角深度测试，四角一致就直接用，不一致时把当前点和上下左右四个
  邻居的轮廓点连起来，把纹素分成四个「斜象限」，每个象限跟它所含的角同色。
- 第 3.1 节：轮廓边按「经过的每个纹素都产生片段」光栅化，片段里取线段在纹素
  内的一点；只存光源看得见的轮廓（比四角深度都远就丢弃）；坐标存纹素局部坐标。
- 第 3.2 节：用 8 个扇形的直线测试判断落在哪个斜象限。
- 第 5 节：每纹素一个点限制了能表示的轮廓复杂度（两条不相交的轮廓穿过同一纹素
  会出错）；每个偏移 4 位就够（一个字节存两个偏移）。

## 本实现与原文的差别

- 轮廓边不从三角网格的邻接关系找，而是从光源通道**不透明面片自己的微四边形**找：
  按 1×1 网格切分后，每条四边形边（按两个端点的 Q4 屏幕坐标配对）若只属于一个
  四边形（开边界），或两侧四边形在光源视角下朝向相反，就是轮廓边。T 形接缝
  （相邻子片幂次不同）会多出一些假轮廓边，它们落在四角深度一致的区域，查询用不到。
- 线段进轮廓纹素的方式：线段按 1/4 纹素步长取点找出经过的纹素，在每个纹素里把线段
  裁到纹素方形（整数 Liang-Barsky 的等价写法：取经过该纹素的采样点的首尾中点），
  存 4+4 位局部坐标。同一纹素有多条时留**离光源最近**的一条（原文是最后写入的一条）。
- 只做二值的不透明遮挡；头发仍走深度阴影，最终可见性 = 头发 τ × 不透明可见性。

这是实验代码：没有接进 `render_lit` 的默认路径，只给 tmp/ 下的实验脚本调用。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core import xp as _xp
from . import dsm as _dsm
from . import shadow as _shadow

EMPTY = 0xFF          # 轮廓纹素为空（查询按中心 (8,8) 处理）
SIL_BITS = 4          # 每轴 4 位，纹素内 16 级


@dataclass
class SilhouetteMap:
    """`depth` (res,res) uint16：最近不透明层（1×1，纹素中心采样，0xFFFF 空）；
    `point` (res,res) uint8：轮廓纹素 (i,j) 的点，高 4 位 x、低 4 位 y，EMPTY=空。
    轮廓纹素 (i,j) 的四个角 = 深度纹素 (i,j)(i+1,j)(i,j+1)(i+1,j+1) 的中心。
    """

    depth: np.ndarray
    point: np.ndarray
    frustum: _shadow.ShadowFrustum
    stats: dict = field(default_factory=dict)


def _edges(prep):
    """光源视角下的轮廓边：(x0,y0,x1,y1,depth) Q4 / Q16。"""
    q = [np.asarray(_xp.asnumpy(getattr(prep, k)), np.int64)
         for k in ("q0", "q1", "q2", "q3")]
    seam = np.asarray(_xp.asnumpy(prep.qseam), bool) if prep.qseam is not None \
        else np.zeros(q[0].size, bool)
    keep = ~seam & (q[3] != q[0])
    q = [a[keep] for a in q]
    vx = np.asarray(_xp.asnumpy(prep.vx), np.int64)
    vy = np.asarray(_xp.asnumpy(prep.vy), np.int64)
    vd = np.asarray(_xp.asnumpy(prep.vd), np.int64)
    # 朝向：两条对角线叉积的符号（Q4²）
    ax, ay = vx[q[2]] - vx[q[0]], vy[q[2]] - vy[q[0]]
    bx, by = vx[q[3]] - vx[q[1]], vy[q[3]] - vy[q[1]]
    cross = ax * by - ay * bx
    face = np.sign(cross)
    ea = np.concatenate([q[0], q[1], q[2], q[3]])
    eb = np.concatenate([q[1], q[2], q[3], q[0]])
    ef = np.tile(face, 4)
    # 按端点位置配对（共享边在不同子片里是不同的顶点号，但位置相同）
    ka = (vx[ea] << 24) + vy[ea]
    kb = (vx[eb] << 24) + vy[eb]
    lo = np.minimum(ka, kb)
    hi = np.maximum(ka, kb)
    deg = lo == hi
    lo, hi, ef, ea, eb = lo[~deg], hi[~deg], ef[~deg], ea[~deg], eb[~deg]
    o = np.lexsort((hi, lo))
    lo, hi, ef, ea, eb = lo[o], hi[o], ef[o], ea[o], eb[o]
    new = np.r_[True, (lo[1:] != lo[:-1]) | (hi[1:] != hi[:-1])]
    gid = np.cumsum(new) - 1
    ng = int(gid[-1]) + 1 if gid.size else 0
    cnt = np.bincount(gid, minlength=ng)
    pos = np.bincount(gid, weights=(ef > 0), minlength=ng)
    neg = np.bincount(gid, weights=(ef < 0), minlength=ng)
    sil_g = (cnt == 1) | ((pos > 0) & (neg > 0))
    first = np.nonzero(new)[0]
    a, b = ea[first][sil_g], eb[first][sil_g]
    return (vx[a], vy[a], vx[b], vy[b], np.minimum(vd[a], vd[b]),
            {"quads": int(q[0].size), "edges": ng, "silhouette_edges": int(a.size)})


def _raster_segments(x0, y0, x1, y1, d, res: int):
    """线段 (Q4 光源像素坐标) -> 每个轮廓纹素一个点（4+4 位）。

    轮廓纹素 (i,j) 覆盖连续坐标 [i+0.5, i+1.5)，即 Q4 的 [16i+8, 16i+24)。
    每条线段按 Q4 步长 4（1/4 纹素）取点；同一 (线段, 纹素) 的首尾采样点中点
    就是线段在该纹素内的一点。同一纹素多条线段时留深度最小的。
    """
    L = np.maximum(np.abs(x1 - x0), np.abs(y1 - y0))
    n = L // 4 + 2
    seg = np.repeat(np.arange(n.size, dtype=np.int64), n)
    start = np.cumsum(n) - n
    k = np.arange(int(n.sum()), dtype=np.int64) - np.repeat(start, n)
    nn = np.repeat(n - 1, n)
    px = np.repeat(x0, n) + (np.repeat(x1 - x0, n) * k) // nn
    py = np.repeat(y0, n) + (np.repeat(y1 - y0, n) * k) // nn
    ci = (px - 8) >> 4
    cj = (py - 8) >> 4
    ok = (ci >= 0) & (ci < res - 1) & (cj >= 0) & (cj < res - 1)
    seg, px, py, ci, cj = seg[ok], px[ok], py[ok], ci[ok], cj[ok]
    cell = cj * res + ci
    o = np.lexsort((np.arange(seg.size), cell, seg))
    seg, px, py, cell = seg[o], px[o], py[o], cell[o]
    new = np.r_[True, (seg[1:] != seg[:-1]) | (cell[1:] != cell[:-1])]
    last = np.r_[new[1:], True]
    fx, fy = px[new], py[new]
    lx, ly = px[last], py[last]
    cs = cell[new]
    sd = d[seg[new]]
    mx = (fx + lx) >> 1
    my = (fy + ly) >> 1
    lxq = np.clip(mx - (((cs % res) << 4) + 8), 0, 15)
    lyq = np.clip(my - (((cs // res) << 4) + 8), 0, 15)
    # 每纹素留深度最小的线段
    o = np.lexsort((sd, cs))
    cs, lxq, lyq = cs[o], lxq[o], lyq[o]
    first = np.r_[True, cs[1:] != cs[:-1]]
    point = np.full(res * res, EMPTY, np.int64)
    point[cs[first]] = (lxq[first] << 4) | lyq[first]
    return point.reshape(res, res).astype(np.uint8), int(cs.size)


def build(asset, ctrl_q12, frustum: _shadow.ShadowFrustum, *, disp_map=None,
          g_px: int = 16, patch_alpha=None, stitch: bool = True) -> SilhouetteMap:
    """不透明面片在 1×1 上渲一遍：最近深度图 + 轮廓点图。"""
    from ..core import fill
    from ..asset.textures import render_kwargs

    res = int(frustum.res)
    kw = render_kwargs(asset, disp_map=disp_map)
    C, index = _dsm._stencil_controls(asset, np.asarray(ctrl_q12, np.int64))
    P = int(index.shape[0])
    if patch_alpha is None:
        patch_alpha = _dsm.patch_shadow_alpha(asset)
    pa = np.asarray(patch_alpha, np.uint8)
    order = np.nonzero(pa == 255)[0]
    fr1 = _dsm.fine_frustum(frustum, 1)
    prep = fill.prepare(C, index, "bezier", fr1.cam,
                        fill.density_from_g(int(g_px) * 16, 0), order=order, **kw)
    if stitch:
        fill.stitch_prepared(prep)
    w = fill._fill_quads(prep, "exact_interp", 0, "interp")
    pix = _dsm._flat(w, "pixel")
    dep = _dsm._flat(w, "depth")
    pat = _dsm._flat(w, "patch")
    o = np.lexsort((dep, pat, pix))
    pix, dep, pat = pix[o], dep[o], pat[o]
    uniq = np.r_[True, (pix[1:] != pix[:-1]) | (pat[1:] != pat[:-1])]
    n_writes = int(uniq.sum())
    z16 = np.clip(np.right_shift(dep, 4) - int(frustum.depth_base_q12), 0,
                  _dsm.DSM_DEPTH_EMPTY - 1)
    depth = np.full(res * res, _dsm.DSM_DEPTH_EMPTY, np.int64)
    np.minimum.at(depth, pix, z16)
    x0, y0, x1, y1, ed, est = _edges(prep)
    ez = np.clip(np.right_shift(ed, 4) - int(frustum.depth_base_q12), 0, 65534)
    point, n_frag = _raster_segments(x0, y0, x1, y1, ez, res)
    st = {"writes": n_writes, "silhouette_fragments": n_frag,
          "silhouette_texels": int((point != EMPTY).sum()), "patches": int(order.size),
          "samples": int(prep.n_vertices)}
    st.update(est)
    return SilhouetteMap(depth=depth.reshape(res, res).astype(np.uint16),
                         point=point, frustum=frustum, stats=st)


def _cross(ax, ay, bx, by):
    return ax * by - ay * bx


def query(frame, cam_q12, sm: SilhouetteMap, params=None):
    """相机 G-buffer -> 不透明可见性（Q8，0 或 256）。偏移与 `dsm.query` 相同。"""
    params = params or _dsm.DSMParams()
    fr = sm.frustum
    xp = _xp.pick_arrs(frame.gbuffer)
    px_l, py_l, zq, covered = _dsm._light_coords(frame, cam_q12, fr, xp)
    bias = _dsm._bias_lsb(frame, fr, params, xp)
    px_l = np.asarray(_xp.asnumpy(px_l), np.int64)
    py_l = np.asarray(_xp.asnumpy(py_l), np.int64)
    covered = np.asarray(_xp.asnumpy(covered), bool)
    z_eval = (np.asarray(_xp.asnumpy(zq), np.int64)
              - np.asarray(_xp.asnumpy(bias), np.int64))
    res = int(fr.res)
    # 连续坐标 Q8 -> 轮廓纹素 (i,j) 与局部 Q4 坐标（角 = 深度纹素中心）
    qx = px_l - 128
    qy = py_l - 128
    ci = qx >> 8
    cj = qy >> 8
    lx = (qx & 255) >> 4          # 0..15（Q4，纹素内）
    ly = (qy & 255) >> 4
    D = sm.depth.astype(np.int64)

    def lit_at(i, j):
        ii = np.clip(i, 0, res - 1)
        jj = np.clip(j, 0, res - 1)
        inside = (i >= 0) & (i < res) & (j >= 0) & (j < res)
        z = D[jj, ii]
        return ~inside | (z == _dsm.DSM_DEPTH_EMPTY) | (z > z_eval)

    c00 = lit_at(ci, cj)
    c10 = lit_at(ci + 1, cj)
    c01 = lit_at(ci, cj + 1)
    c11 = lit_at(ci + 1, cj + 1)
    agree = (c00 == c10) & (c00 == c01) & (c00 == c11)
    Pt = sm.point.astype(np.int64)

    def pt(i, j):
        """邻居轮廓点，换到当前纹素的局部 Q4 坐标（空 = 中心 (8,8)）。"""
        ii = np.clip(i, 0, res - 1)
        jj = np.clip(j, 0, res - 1)
        v = Pt[jj, ii]
        x = np.where(v == EMPTY, 8, v >> 4)
        y = np.where(v == EMPTY, 8, v & 15)
        return x + ((i - ci) << 4), y + ((j - cj) << 4)

    ox, oy = pt(ci, cj)
    nbr = [pt(ci + 1, cj), pt(ci, cj + 1), pt(ci - 1, cj), pt(ci, cj - 1)]  # 右 下 左 上
    # 斜象限：相邻两条射线之间；右-下之间含角 (1,1)，下-左 (0,1)，左-上 (0,0)，上-右 (1,0)
    corner = [c11, c01, c00, c10]
    px = lx * 2 + 1 - ox * 2        # 采样点取 Q4 半格中心，坐标统一放大 2 倍
    py = ly * 2 + 1 - oy * 2
    res_lit = c00.copy()
    found = np.zeros(c00.shape, bool)
    for s in range(4):
        ax, ay = (nbr[s][0] - ox) * 2, (nbr[s][1] - oy) * 2
        bx, by = (nbr[(s + 1) % 4][0] - ox) * 2, (nbr[(s + 1) % 4][1] - oy) * 2
        # 屏幕 y 向下：右(+x) -> 下(+y) 是顺时针 = 叉积为正
        inside = (_cross(ax, ay, px, py) >= 0) & (_cross(px, py, bx, by) > 0)
        take = inside & ~found
        res_lit = np.where(take, corner[s], res_lit)
        found |= take
    # 退化（射线不成扇）时按最近角
    near = np.where(lx < 8, np.where(ly < 8, c00, c01), np.where(ly < 8, c10, c11))
    res_lit = np.where(found, res_lit, near)
    lit = np.where(agree, c00, res_lit)
    cov = np.asarray(covered, bool)
    vis = np.where(cov & ~lit, 0, 256).astype(np.int64)
    return vis, {"disagree_px": int((~agree & cov).sum()),
                 "sector_fallback_px": int((~agree & ~found & cov).sum())}
