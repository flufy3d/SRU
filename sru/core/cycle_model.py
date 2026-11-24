"""帧周期估算：属主复制按子片串行、四边形经 Hi-Z 进多路填充的排队模型。

与 `golden.frame_cycles` 的纸面模型（顶点 1 + 四边形 12 + 写入 2）不同，本模块
按 RTL 的结构逐子片、逐四边形推进：前端对每个子片花「收顶点 / 角点表 / 等缝合
登记 / 查边 / 回放」几段，回放的四边形经 Hi-Z 按 `sru_lane_map` 分给各路，每路
前面一个深 `qdepth` 的队列；队列满时回放停住。每路对每个四边形的服务时间是
`lane_setup + 包围盒候选像素数`（`sru_quad_raster` 的扫描时间），多路时再加
每个片段对共用 z-buffer 写口的占用；颜色块装载与位移块装载共用浅 FIFO 的
DDR 读口，按命令的往返与字数排队。

金模型侧只用整数、时间戳递推；浮点只在命令行工具的表里出现。所有常数集中在
`DEFAULT_PARAMS`，来源逐条写在字段注释里。模型不含 GPU / 后端。

用法：

    from sru.core import cycle_model
    est = cycle_model.estimate(prep, lanes=4, hiz=True, depth=depth)
    est["total"]            # 整帧拍数
    est["front"]["query"]   # 前端查边总拍数，等等

`depth` 是金模型渲染出的深度图（可选）。给了它、且 `hiz=True` 时用
`fill.hiz_cull` 的保守判据算剔除表；不给就按「四边形一个都不剔」估算（偏保守）。
RTL 的 Hi-Z 是边写边维护的块表，比金模型整帧重建的块表剔得少（4 路胸像
17 761 / 73 703（含缝合三角形）对金模型 20 251），这一差别让本模型偏向乐观，
见 `docs/rtl.md` 4.11 节。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

__all__ = ["DEFAULT_PARAMS", "CycleParams", "estimate"]


@dataclass(frozen=True)
class CycleParams:
    """周期模型的全部常数（整数）。逐条注明来源。

    改这些数等于改模型的标定；除 `quad_depth` 外都按 2026-11-24 的 4 路胸像
    整帧（`gbuf_lanes4_color_upper_on`，2 957 204 拍）对过。不要按机位分别调。
    """

    # ---- 前端 ----
    # 角点表：每个子片 4 个角点，每个角点 3 拍（S_CORN / S_CORN2 / S_CORN3）。
    # 来源：prof_owner corner_tab / 子片 = 11.79（胸像）、11.69（全身）、11.10（脸）。
    corner_lookups: int = 4
    corner_cycles: int = 3
    # 其余状态（S_CLEAR / S_PE / S_PE2 / S_PLAY0）合计约 3 拍 / 子片。
    # 来源：prof_owner other / 子片 = 3.0（三个机位都一样）。
    other_cycles: int = 3
    # 每条查询固定 16 拍、每条应答 1 拍。来源：查询总拍数
    # = 16 × 查询条数 + 应答数，三帧误差 < 0.5%（docs/rtl.md 4.11 的 17 拍是
    # 改流水前的纸面拆法；2026-11-24 实测拟合为 16）。
    query_fixed: int = 16
    query_per_response: int = 1
    # 等缝合登记：缝合单元从收到这个子片的第一条 PIECE 起要 S 拍，S =
    # stitch_base + stitch_per_piece_vert_q8 × E >> 8，E 是这个子片四条接口片
    # 的顶点数之和（n+1）。来源：用 4 路胸像的 prof_owner wait_stitch=724 033
    # 与脸、全身一起拟合（三个机位用同一组常数，误差 ≤ 1.4 拍 / 子片）：
    # 68 + 1.06 × E 给出 55.6 / 55.7 / 35.8 拍 / 子片，实测 55.6 / 55.3 / 36.6。
    stitch_base: int = 68
    stitch_per_piece_vert_q8: int = 271       # 1.06 × 256
    # 等上游：收顶点之间的空拍。模型用「上游每 2.36 拍送一个顶点，角点表的
    # 12 拍可以重叠」：up_wait = max(0, 2.36 × V - 12)。
    # 来源：4 路胸像 prof_owner recv_idle / 子片 = 13.85，V / 子片 = 10.94。
    # 这是降阶模型：单路胸像实测 recv_idle 只有 1.1 拍 / 子片（DDR 空），
    # 本式会报 13.9；脸部则从同样的结构得到 136 拍 / 子片（实测 136.1）。
    up_per_vert_q8: int = 604                 # 2.36 × 256
    up_overlap: int = 12

    # ---- Hi-Z ----
    # 查询流水稳定时每 4 拍收一条；关掉时一级寄存器直通，每拍一条。
    # 来源：rtl/src/fill/sru_hiz.sv 头注释与 docs/rtl.md 4.11。
    hiz_quad_cycles: int = 4
    hiz_bypass_cycles: int = 1
    # 块边长 8 像素（与 sru_hiz / fill.hiz_cull 的默认值一致）。
    hiz_block: int = 8

    # ---- 每路填充 ----
    # 一个四边形约 12 拍建立（ST_D0..ST_EI）+ 每个包围盒候选像素 1 拍
    # （ST_SCAN）。来源：sru_quad_raster.sv 头注释；三帧每路在忙拍数
    # = Σ(12 + 候选像素) 误差 2%–8%。
    lane_setup: int = 12
    lane_per_candidate: int = 1
    # 多路顶层里每一路每个片段对 z-buffer 写口的额外占用（单路顶层没有这个
    # 共用的写口仲裁，取 0）。来源：prof_lane 的 zb_not_ready / 四边形 =
    # 1.05（胸像）、1.5（全身）、5.5（脸），随每路片段数上升；单路胸像只有
    # 0.51 / 四边形（帧更长，写口更空）。
    lane_per_frag: int = 1
    # 前端四边形输出口在 Hi-Z 之外的每四边形固定拍（组装 / 分发握手）。
    # 来源：4 路胸像回放被挡 52.1 拍 / 子片，减去 Hi-Z 4 拍 × 5.42 与队列
    # 等待之后余 2 拍 / 四边形；单路胸像（无队列）用同一条偏 -12%。
    front_quad_extra: int = 2
    # 每路四边形队列深度（条）。RTL 参数 QDEPTH，默认 8；LANES=1 的单路顶层
    # 没有这个队列（Hi-Z 直接接填充），模型里按 1 处理。
    quad_depth: int = 8

    # ---- DDR 读口 ----
    # 颜色装载：目录 + 颜色块两条命令，24 字。来源：4 路三帧实测
    # cmd / color_load = 1.82（prof_ddr_master 各路合计 / color_loads），
    # words / color_load = 25.1 / 24.3 / 21.7，取 24。
    color_cmds: int = 2
    color_words: int = 24
    # 位移装载：目录 / 步长 / 边界三条命令，7 字。来源：前端主端口
    # words / disp_load = 6.95 / 6.91 / 6.55（prof_ddr_master port=front），取 7。
    disp_cmds: int = 3
    disp_words: int = 7
    # 一条命令从发出到数据开始的固定往返（不占总线）：颜色装载在 DDR 空闲时
    # 约 124 拍（脸 prof_color busy / load = 124），扣掉两条命令的 24 字 +
    # 2 × 4 拍命令开销后，这条往返约 46 拍；第二条命令要等第一条的数据回来
    # 再发，所以一次装载一共 2 × 46 + 24 + 2 × 4 ≈ 124 拍。
    ddr_cmd_latency: int = 46
    # 一条命令占数据总线的固定拍（地址 / 握手）。测试平台的 DDR 模型是命令
    # 队列深 4、每条命令随机等 2–20 拍；这里折成固定的 4 拍。
    ddr_cmd_setup: int = 4
    # 数据总线一次只服务一条命令；颜色装载请求到第一条命令发出之间的
    # 填充级流水（栅格 / 插值到颜色级）已经包含在 `lane_setup` 里，不再加。
    color_issue_delay: int = 0
    # 颜色装载最后一条数据回来之后，装载记录进缓冲 / 下游排空的固定拍。
    # 来源：prof_color 的 recv / load = 25.3（胸像）、22.8（全身）、22.0（脸）。
    # 只影响报告里的颜色等待，不影响帧拍数（栅格扫描与它重叠）。
    color_recv_cycles: int = 23


DEFAULT_PARAMS = CycleParams()


# --------------------------------------------------------------------------- 几何表

def _quad_tables(prep, lanes: int, cull: Optional[np.ndarray]):
    """每四边形的包围盒候选数、分发掩码、每路覆盖像素数（整数）。

    覆盖判据与 `fill._fill_quads` 的默认路径相同（exact_interp、dilate=0、
    qpad 逐四边形），也与 `sru_quad_raster` 逐位一致；这里只数像素、不插值。
    """
    W, H = int(prep.width), int(prep.height)
    nq = int(prep.n_quads)
    vx, vy = prep.vx, prep.vy
    q0, q1, q2, q3 = prep.q0, prep.q1, prep.q2, prep.q3
    xq = np.stack([vx[q0], vx[q1], vx[q2], vx[q3]], axis=1)
    yq = np.stack([vy[q0], vy[q1], vy[q2], vy[q3]], axis=1)
    x0, x1, x2, x3 = xq[:, 0], xq[:, 1], xq[:, 2], xq[:, 3]
    y0, y1, y2, y3 = yq[:, 0], yq[:, 1], yq[:, 2], yq[:, 3]
    d = np.stack([prep.vd[q0], prep.vd[q1], prep.vd[q2], prep.vd[q3]], axis=1)
    depth_max = 1 << 28
    depth_near = int(prep.cam.near) << 4
    depth_ok = (d > depth_near).all(axis=1) & (d < depth_max).all(axis=1)
    s1 = np.sign((x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0))
    s2 = np.sign((x2 - x0) * (y3 - y0) - (y2 - y0) * (x3 - x0))
    keep = depth_ok & ((s1 != 0) | (s2 != 0))
    pad = np.asarray(prep.qpad, dtype=np.int64)
    # padpx = pad > 0 ? (pad + 8) / 16 + 1 : 0（sru_quad_raster 的 padpx）
    padpx = np.where(pad > 0, (pad + 8) // 16 + 1, 0)
    minx = xq.min(axis=1); maxx = xq.max(axis=1)
    miny = yq.min(axis=1); maxy = yq.max(axis=1)
    # ceil((min-8)/16) = (min+7)>>4；floor((max-8)/16) = (max-8)>>4（算术右移）
    pxlo = np.maximum(((minx + 7) >> 4) - padpx, 0)
    pxhi = np.minimum(((maxx - 8) >> 4) + padpx, W - 1)
    pylo = np.maximum(((miny + 7) >> 4) - padpx, 0)
    pyhi = np.minimum(((maxy - 8) >> 4) + padpx, H - 1)
    wq = np.maximum(pxhi - pxlo + 1, 0)
    hq = np.maximum(pyhi - pylo + 1, 0)
    cand = np.where(keep, wq * hq, 0).astype(np.int64)
    # 分发掩码：像素包围盒（>>4 取整）四边各外扩 2 像素，换成 4x4 块；
    # 块范围超过 4x4 时给全部路。与 sru_gbuf_lanes::lane_mask 一致。
    mp0 = np.clip((minx >> 4) - 2, 0, W - 1)
    mp1 = np.clip((maxx >> 4) + 2, 0, W - 1)
    mq0 = np.clip((miny >> 4) - 2, 0, H - 1)
    mq1 = np.clip((maxy >> 4) + 2, 0, H - 1)
    tx0, tx1 = mp0 >> 4, mp1 >> 4
    ty0, ty1 = mq0 >> 4, mq1 >> 4
    wide = ((tx1 - tx0) > 3) | ((ty1 - ty0) > 3)
    allmask = (1 << lanes) - 1
    mask = np.zeros(nq, dtype=np.uint8)
    shift = 0 if lanes == 1 else lanes // 2
    for by in range(4):
        yy = ty0 + by
        ok_y = yy <= ty1
        for bx in range(4):
            xx = tx0 + bx
            ok = ok_y & (xx <= tx1)
            bit = (1 << ((xx + shift * yy) & (lanes - 1))).astype(np.uint8)
            mask[ok] |= np.where(wide[ok], np.uint8(allmask), bit[ok])
    mask[~keep] = 0
    # 每路覆盖像素数：分块展开候选像素，按边函数判覆盖，按块 lane 累加。
    frag = np.zeros((nq, lanes), dtype=np.int64)
    if cull is None:
        use = keep
    else:
        use = keep & ~np.asarray(cull, dtype=bool)
    chunk = 4096
    valid = np.nonzero(use)[0].tolist()
    for c0 in range(0, len(valid), chunk):
        idx = np.asarray(valid[c0:c0 + chunk], dtype=np.int64)
        area = cand[idx]
        total = int(area.sum())
        if total == 0:
            continue
        cum = np.cumsum(area)
        qid = np.repeat(np.arange(idx.size, dtype=np.int64), area)
        loc = np.arange(total, dtype=np.int64) - np.repeat(cum - area, area)
        wid = wq[idx][qid]
        pxc = pxlo[idx][qid] + loc % wid
        pyc = pylo[idx][qid] + loc // wid
        xc = pxc * 16 + 8
        yc = pyc * 16 + 8

        def edge(ax, ay, bx, by):
            return (bx - ax) * (yc - ay) - (by - ay) * (xc - ax)

        e01 = edge(x0[idx][qid], y0[idx][qid], x1[idx][qid], y1[idx][qid])
        e12 = edge(x1[idx][qid], y1[idx][qid], x2[idx][qid], y2[idx][qid])
        ed = edge(x2[idx][qid], y2[idx][qid], x0[idx][qid], y0[idx][qid])
        ss1 = s1[idx][qid]
        dd = pad[idx][qid]

        def inside(e, s, ax, ay, bx, by):
            v = s * e
            dx, dy = bx - ax, by - ay
            inc = (dy > 0) | ((dy == 0) & (dx < 0))
            r = (v > 0) | ((v == 0) & inc)
            if bool((dd > 0).any()):
                r = r | ((dd > 0) & (v >= -dd * (np.abs(dx) + np.abs(dy))))
            return r

        t1 = (inside(e01, ss1, x0[idx][qid], y0[idx][qid], x1[idx][qid], y1[idx][qid]) &
              inside(e12, ss1, x1[idx][qid], y1[idx][qid], x2[idx][qid], y2[idx][qid]) &
              inside(-ed, ss1, x2[idx][qid], y2[idx][qid], x0[idx][qid], y0[idx][qid]) &
              (ss1 != 0))
        ed2 = edge(x0[idx][qid], y0[idx][qid], x2[idx][qid], y2[idx][qid])
        e23 = edge(x2[idx][qid], y2[idx][qid], x3[idx][qid], y3[idx][qid])
        e30 = edge(x3[idx][qid], y3[idx][qid], x0[idx][qid], y0[idx][qid])
        ss2 = s2[idx][qid]
        t2 = (inside(ed2, ss2, x0[idx][qid], y0[idx][qid], x2[idx][qid], y2[idx][qid]) &
              inside(e23, ss2, x2[idx][qid], y2[idx][qid], x3[idx][qid], y3[idx][qid]) &
              inside(e30, ss2, x3[idx][qid], y3[idx][qid], x0[idx][qid], y0[idx][qid]) &
              (ss2 != 0))
        covered = t1 | t2
        if not bool(covered.any()):
            continue
        qq = idx[qid[covered]]
        ll = ((pxc[covered] >> 4) + shift * (pyc[covered] >> 4)) & (lanes - 1)
        cnt = np.bincount(qq * lanes + ll, minlength=nq * lanes).reshape(nq, lanes)
        frag += cnt
    return keep, cand, mask, frag


# --------------------------------------------------------------------------- 主入口

def estimate(prep, lanes: int = 4, hiz: bool = True,
             params: CycleParams = DEFAULT_PARAMS, *,
             cull: Optional[np.ndarray] = None,
             depth: Optional[np.ndarray] = None,
             queries=None, overlap_receive: bool = False,
             overlap_stitch: bool = False) -> dict:
    """估一帧的拍数与分项（整数）。

    `prep` 是 `fill.prepare` 的结果；要含缝合三角形（先调 `fill.stitch_prepared`），
    这样四边形数、每路片段数与 RTL 一致。`overlap_receive=True` 是评估用的
    假设：下一个子片的收顶点与角点表不占串行的一圈（与当前子片的查边 / 回放
    重叠），用来估计属主复制双缓冲的收益；默认关闭。`overlap_stitch=True`
    进一步假设缝合登记也在这个重叠窗口里做（属主复制双缓冲同时把下一子片的
    顶点送进缝合单元）；只对 `overlap_receive=True` 有意义。`depth` 可给金模型渲染的深度图，用来
    算 Hi-Z 剔除；`cull` 可以直接给剔除掩码（优先）。`queries` 可传
    `owner_stream.edge_lookups(prep)` 的结果，避免重算。

    返回的字典：

        total                 整帧拍数
        front                 recv / corner / stitch / query / replay_hs /
                              replay_stall / upstream / other 各段总拍数
        front_per_sub         同上，按子片平均（四舍五入到整数）
        front_per_sub_q8      同上，Q8 定点（×256）的精确值
        lane                  每路的 in_fire / in_stall / in_idle / color_loads /
                              color_wait
        lane_quads            每路收下的四边形数
        color_loads_total     全帧颜色装载次数
        disp_loads            位移块装载次数（每个换面片的子片一次）
        ddr                   cmds / words（模型按命令与字数算的读口用量）
        quads                 送进填充的四边形数（含缝合三角形，去 Hi-Z 剔除后）
        quads_all             四边形总数（含剔除）
        hiz_culled            Hi-Z 剔除数（`hiz=False` 时为 0）
        tail                  前端结束后各路排空的追加拍数
    """
    if lanes not in (1, 2, 4, 8):
        raise ValueError("lanes 必须是 1、2、4 或 8")
    if params.lane_setup < 0 or params.quad_depth < 1:
        raise ValueError("参数不合法")

    cull_mask = None
    if hiz:
        if cull is not None:
            cull_mask = np.asarray(cull, dtype=bool)
        elif depth is not None:
            from . import fill
            cull_mask, _ = fill.hiz_cull(prep, depth, block=int(params.hiz_block))
        # 没给 cull / depth：按不剔除算（保守）
    _keep, cand, mask, frag = _quad_tables(prep, lanes, cull_mask)

    # 每个子片的顶点、四边形、面片号与缝合登记查询
    subs = prep.subs
    nsub = len(subs)
    V = np.fromiter((int(s["nu1"]) * int(s["nv1"]) for s in subs),
                    dtype=np.int64, count=nsub)
    orig = np.fromiter((int(s["orig"]) for s in subs), dtype=np.int64, count=nsub)
    if queries is None:
        from .owner_stream import edge_lookups
        queries = edge_lookups(prep, None, {})
    P = np.fromiter((len(q) for q in queries), dtype=np.int64, count=nsub)
    E = np.fromiter((sum(int(x["n"]) + 1 for x in q) for q in queries),
                    dtype=np.int64, count=nsub)

    # RTL 的四边形顺序：子片按提交顺序，片内按 qlocal；缝合三角形跟在
    # 同一个子片的普通四边形之后。剔除过的四边形不占队列。
    qsub = np.asarray(prep.qsub, dtype=np.int64)
    qlocal = np.asarray(prep.qlocal, dtype=np.int64)
    seam = np.asarray(getattr(prep, "qseam", np.zeros(prep.n_quads, dtype=bool)),
                      dtype=bool)
    order = np.lexsort((qlocal, seam.astype(np.int8), qsub))
    if cull_mask is not None:
        order = order[~cull_mask[order]]
    qsub_o = qsub[order]
    # 每个子片的四边形在 order 里的区间
    bounds = np.searchsorted(qsub_o, np.arange(nsub + 1))

    lanes_n = int(lanes)
    qdepth = 1 if lanes_n == 1 else int(params.quad_depth)
    hiz_svc = int(params.hiz_quad_cycles if hiz else params.hiz_bypass_cycles)
    lane_setup = int(params.lane_setup)
    lane_per_cand = int(params.lane_per_candidate)
    lane_per_frag = int(params.lane_per_frag)
    front_extra = int(params.front_quad_extra)

    from collections import deque
    lane_free = [0] * lanes_n
    lane_dq = [deque() for _ in range(lanes_n)]
    lane_fire = [0] * lanes_n
    lane_stall = [0] * lanes_n
    lane_patch = [-1] * lanes_n
    color_req = []          # (time, lane)
    color_loads = [0] * lanes_n
    disp_req = []
    last_orig = -1
    hiz_free = 0
    stitch_free = 0
    prev_query_start = 0
    t = 0
    seg = {"recv": 0, "corner": 0, "stitch": 0, "query": 0,
           "replay_hs": 0, "replay_stall": 0, "upstream": 0, "other": 0}
    corner_cycles = int(params.corner_lookups) * int(params.corner_cycles)
    up_q8 = int(params.up_per_vert_q8)
    up_overlap = int(params.up_overlap)
    for s in range(nsub):
        v = int(V[s])
        # 等上游：收顶点之间的空拍；先算再收，时间戳不倒退。
        up = (up_q8 * v) >> 8
        up = up - up_overlap
        if up > 0:
            t += up
            seg["upstream"] += up
        # 收顶点（每个顶点一拍）与角点表。overlap_receive 时这两段不占串行时间。
        recv_start = t
        e = int(E[s])
        S = 0
        if int(P[s]) > 0:
            S = int(params.stitch_base) + ((int(params.stitch_per_piece_vert_q8) * e) >> 8)
        if not overlap_receive:
            t += v
            seg["recv"] += v
            t += corner_cycles
            seg["corner"] += corner_cycles
        # 等缝合单元登记（收顶点时缝合单元同时在收这个子片的接口片）。
        # 双缓冲的 what-if：登记与上一子片的查边 / 回放重叠，从上一子片开始
        # 查边那一拍起算。
        wait = 0
        if int(P[s]) > 0:
            job_start = (prev_query_start if (overlap_receive and overlap_stitch)
                         else recv_start)
            stitch_free = max(stitch_free, job_start + S)
            wait = stitch_free - t
        if wait > 0:
            t += wait
            seg["stitch"] += wait
        # 查边：每条 16 拍 + 每条应答 1 拍
        qcycles = int(params.query_fixed) * int(P[s]) + e
        prev_query_start = t
        t += qcycles
        seg["query"] += qcycles
        # 换面片：位移级发一次装载请求（与前端收顶点并行，这里只记 DDR 用量）
        if int(orig[s]) != last_orig:
            disp_req.append((recv_start, s))
            last_orig = int(orig[s])
        # 回放：V 个顶点握手；每个四边形经 Hi-Z（每 hiz_svc 拍一条）、
        # 需要掩码里所有路都有空位才压进队列。
        r0 = t
        a, b = int(bounds[s]), int(bounds[s + 1])
        nq = b - a
        last = r0 + v
        for j in range(a, b):
            qi = int(order[j])
            nat = r0 + (v * (j - a + 1)) // max(nq, 1)
            push = nat if nat > hiz_free else hiz_free
            m = int(mask[qi])
            while True:
                need = 0
                for li in range(lanes_n):
                    if not (m >> li) & 1:
                        continue
                    dq = lane_dq[li]
                    while dq and dq[0] <= push:
                        dq.popleft()
                    k = len(dq)
                    if k >= qdepth:
                        t0 = dq[k - qdepth]
                        if t0 > need:
                            need = t0
                if need <= push:
                    break
                push = need
            hiz_free = push + hiz_svc + front_extra
            if hiz_free > last:
                last = hiz_free
            cq = int(cand[qi])
            for li in range(lanes_n):
                if not (m >> li) & 1:
                    continue
                svc = lane_setup + lane_per_cand * cq
                if lanes_n > 1:
                    svc += lane_per_frag * int(frag[qi, li])
                start = lane_free[li] if lane_free[li] > push else push
                lane_free[li] = start + svc
                lane_fire[li] += 1
                lane_stall[li] += (svc - 1) if svc > 0 else 0
                lane_dq[li].append(start)
                # 颜色级看到这个面片号变了才装（只有真的产生片段的路才看）
                if int(frag[qi, li]) > 0:
                    pid = int(prep.qpatch[qi])
                    if pid != lane_patch[li]:
                        lane_patch[li] = pid
                        color_req.append((start + int(params.color_issue_delay), li))
                        color_loads[li] += 1
        r1 = r0 + v
        if last > r1:
            r1 = last
            seg["replay_stall"] += r1 - r0 - v
        seg["replay_hs"] += v
        t = r1 + int(params.other_cycles)
        seg["other"] += int(params.other_cycles)

    front_end = t
    tail = 0
    if lane_free:
        last_lane = max(lane_free)
        if last_lane > front_end:
            tail = last_lane - front_end
    if hiz_free > front_end + tail:
        tail = hiz_free - front_end
    total = front_end + tail

    # ---- DDR 读口：位移装载与颜色装载共用一条数据总线 ----
    # 颜色装载是「目录 / 边界」一条命令 + 颜色块一条命令（第二条等第一条的
    # 数据回来再发）；位移装载的三条命令互不依赖，同时发。总线一次只服务一条
    # 命令，占 `ddr_cmd_setup + 字数` 拍；命令从发出到数据开始另有固定的
    # `ddr_cmd_latency` 拍（不占总线）。用按发出时间的小根堆推进。
    import heapq
    bus_free = 0
    color_wait = [0] * lanes_n
    heap = []
    seq = 0
    cw = int(params.color_words)
    dw = int(params.disp_words)
    # 颜色：目录/边界 2 字，颜色块 cw - 2 字；第二条等第一条的数据回来再发
    color_words = (2, max(cw - 2, 1))
    # 位移：三条命令（目录 / 步长 / 边界与位移块），互不依赖
    disp_cmd_words = (1, 1, max(dw - 2, 1))
    for (tr, li) in color_req:
        heapq.heappush(heap, (tr, seq, tr, 1, li, 0)); seq += 1
    for (tr, _s) in disp_req:
        heapq.heappush(heap, (tr, seq, tr, 0, -1, 0)); seq += 1
    while heap:
        when, _, tr, kind, li, cmd = heapq.heappop(heap)
        words = color_words[cmd] if kind == 1 else disp_cmd_words[cmd]
        service = words + int(params.ddr_cmd_setup)
        data = when + int(params.ddr_cmd_latency)
        if bus_free > data:
            data = bus_free
        end = data + service
        bus_free = end
        if kind == 1 and cmd == 0:
            heapq.heappush(heap, (end + 1, seq, tr, 1, li, 1)); seq += 1
        elif kind == 1:
            color_wait[li] += end - tr + int(params.color_recv_cycles)
        elif kind == 0 and cmd < len(disp_cmd_words) - 1:
            # 位移的三条命令同时发：按原发出时间入堆，只是命令序号加一
            heapq.heappush(heap, (when, seq, tr, 0, li, cmd + 1)); seq += 1
    # 输出命令数与字数的报账按 RTL 的每装载条数算，调度里拆开的命令数只影响时序
    ddr_cmds_report = (int(params.color_cmds) * len(color_req)
                       + int(params.disp_cmds) * len(disp_req))
    ddr_words_report = (int(params.color_words) * len(color_req)
                        + int(params.disp_words) * len(disp_req))

    lane = []
    for li in range(lanes_n):
        idle = total - lane_fire[li] - lane_stall[li]
        if idle < 0:
            idle = 0
        lane.append({"in_fire": int(lane_fire[li]),
                     "in_stall": int(lane_stall[li]),
                     "in_idle": int(idle),
                     "color_loads": int(color_loads[li]),
                     "color_wait": int(color_wait[li])})

    front_per_sub_q8 = {}
    front_per_sub = {}
    for key, val in seg.items():
        front_per_sub_q8[key] = int((val * 256) // nsub) if nsub else 0
        front_per_sub[key] = int((val + nsub // 2) // nsub) if nsub else 0
    return {
        "total": int(total),
        "front": {k: int(v) for k, v in seg.items()},
        "front_per_sub": front_per_sub,
        "front_per_sub_q8": front_per_sub_q8,
        "front_end": int(front_end),
        "tail": int(tail),
        "lane": lane,
        "lane_quads": [int(x) for x in lane_fire],
        "color_loads_total": int(sum(color_loads)),
        "disp_loads": int(len(disp_req)),
        "ddr": {"cmds": int(ddr_cmds_report), "words": int(ddr_words_report)},
        "quads": int(order.size),
        "quads_all": int(prep.n_quads),
        "hiz_culled": int(0 if cull_mask is None else cull_mask.sum()),
        "subs": int(nsub),
        "vertices": int(V.sum()),
        "params": params,
        "lanes": lanes_n,
        "hiz": bool(hiz),
    }
