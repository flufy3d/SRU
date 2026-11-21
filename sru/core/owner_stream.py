"""位移后公共边属主复制的流式模型（硬件定义）。

金模型 `sru.core.fill._shared_edge_stitch_positions` 一次看整帧：把同一条公共边上同一个
参数点、同一个笼顶点的全部顶点排序，取最先到达的那个的位置。硬件一片一片处理，只有
「当前子片 + 缝合单元的边缓冲 + 一张角点表」。本模块按硬件能做的方式重做一遍，结果与
金模型逐顶点相同（`tests/test_bake_shared_edge.py`；正式资产三个机位、两种提交顺序
也逐顶点相同，脚本在 `tmp/owner_hw/`，不进仓库）。

按 `prep.subs` 的顺序（面片按提交顺序、片内深度优先）处理每个子片：

1. **角点**：子片网格的四个角里，同时落在面片两条边界上的那些就是笼顶点。面片不是退化面片
   时，用笼顶点号查角点表：表里有就把这个顶点的 (x, y, 深度) 换成表里的；没有就把自己的
   存进去。
2. **边界点**：子片落在面片边界上的每条边（接口片，`kind == 0`），只处理被两个及以上面片
   用到的边（`edge_count >= 2`，与缝合单元存不存这条边的条件相同）。除去笼顶点后的每个
   顶点，沿边的规范参数是 `N / 2^E`。在这条边已经缓冲的接口片里（**包括同一个面片先到的
   子片**）找参数相同的顶点：某一片 `q` 覆盖 `[N0_q, N0_q + n_q]`（单位 `2^-E_q`），放到
   共同分辨率 `D = max(E, E_q)` 后，偏移落在片内且是 `2^(D - E_q)` 的整数倍就是同一个点。
   找到就复制它**当前**的位置（它自己可能也是复制来的，所以总是最先到达者的值）。
3. 这个子片的四条边都查完之后，才把它的接口片挂进边缓冲（同一个子片的两条边不互相查）。

规范方向、边号、`edge_count` 都来自缝合的邻接表 `stitch_stream.edge_table`；接口片的
描述符就是 `stitch_stream._sub_edge_piece` 给缝合用的那一个。边缓冲什么时候释放不影响
结果（用到这条边的面片都处理完之后才可以释放，与缝合相同），这里不模拟释放。

全整数；每个子片的工作量是它的边界顶点数乘以边上已有的接口片数（正式资产最多 7 片）。
"""

from __future__ import annotations

import numpy as np

from . import stitch_stream

# 与 `fill._CORNER_LUT` 相同：[v 在高端, u 在高端] -> `patch_corner_vid` 的列
_CORNER_LUT = ((0, 3), (1, 2))


def _degenerate(de) -> np.ndarray:
    if "patch_degenerate" in de:
        return np.asarray(de["patch_degenerate"], dtype=bool)
    pc = np.asarray(de["patch_corner_vid"], dtype=np.int64)
    deg = np.zeros(pc.shape[0], dtype=bool)
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
        deg |= pc[:, a] == pc[:, b]
    return deg


def edge_lookups(prep, table=None, stats=None) -> list:
    """每个子片要向边缓冲发的查询，以及每个顶点查到的是谁（只看结构，不看位置数值）。

    返回的列表按 `prep.subs` 的顺序，每个子片一项：这个子片的查询列表（按边 0..3，
    只含落在面片边界上、`edge_count >= 2` 的边）。一条查询是一个字典：
      side、edge_id、E、num0、flip、n   接口片描述符（同 `stitch_stream._sub_edge_piece`）
      n0      规范方向上的起点（flip 时是 `2^E - (num0 + n)`，否则是 num0）
      vi      长 n + 1：规范方向上第 t 个顶点在 `prep` 里的下标
      hit     长 n + 1：查到的顶点在 `prep` 里的下标；没查到、或这个点是笼顶点（`n0 + t`
              等于 0 或 `2^E`，归角点表）时是 -1
    硬件的查询口（`sru_stitch` 的 oq_* / or_*）照这个定义：按到达顺序扫这条边上已缓冲的
    接口片，第一个含这个参数点的就是。
    """
    if table is None:
        table = stitch_stream.edge_table(prep.pc_all)
    ecount = np.asarray(table["edge_count"], dtype=np.int64)
    if stats is None:
        stats = {}
    for k in ("edge_lookups", "edge_hits", "pieces_scanned", "max_pieces_on_edge"):
        stats.setdefault(k, 0)
    edge_bufs: dict = {}        # 边号 -> 已缓冲的接口片（到达顺序）
    out = []
    for rank, sub in enumerate(prep.subs):
        queries = []
        for side in range(4):
            p = stitch_stream._sub_edge_piece(sub, rank, side, table)
            if int(p["kind"]) != 0:
                continue
            eid = int(p["edge_id"])
            if int(ecount[eid]) < 2:
                continue
            e = int(p["E"])
            n = int(p["n"])
            vs, vstep = int(p["Vs"]), int(p["Vstep"])       # 已按规范方向排（flip 时反向）
            n0 = ((1 << e) - (int(p["num0"]) + n)) if p["flip"] else int(p["num0"])
            buf = edge_bufs.get(eid, ())
            if len(buf) > stats["max_pieces_on_edge"]:
                stats["max_pieces_on_edge"] = len(buf)
            vi = vs + np.arange(n + 1, dtype=np.int64) * vstep
            hit = np.full(n + 1, -1, dtype=np.int64)
            for t in range(n + 1):
                num = n0 + t
                if num == 0 or num == (1 << e):
                    continue                                 # 笼顶点，归角点表
                stats["edge_lookups"] += 1
                for q in buf:
                    stats["pieces_scanned"] += 1
                    qe, qn0, qn, qvs, qvstep = q
                    d = e if e > qe else qe
                    off = (num << (d - e)) - (qn0 << (d - qe))
                    sh = d - qe
                    if off < 0 or off > (qn << sh) or (off & ((1 << sh) - 1)):
                        continue
                    hit[t] = qvs + (off >> sh) * qvstep
                    stats["edge_hits"] += 1
                    break
            queries.append({"side": side, "edge_id": eid, "E": e, "num0": int(p["num0"]),
                            "flip": bool(p["flip"]), "n": n, "n0": n0, "vi": vi, "hit": hit,
                            "piece": (e, n0, n, vs, vstep)})
        # 这个子片的四条边都查完之后才挂进边缓冲
        for q in queries:
            edge_bufs.setdefault(q["edge_id"], []).append(q["piece"])
        out.append(queries)
    return out


def fix_positions(prep, de, table=None) -> dict:
    """就地把 `prep.vx / vy / vd` 改成属主复制之后的值，返回统计。

    `prep` 必须是还没做过属主复制的（各片自己算出的位移后位置）。`de` 只用它的
    `patch_corner_vid`（与 `patch_degenerate`）；`table` 是 `stitch_stream.edge_table`
    的结果，不给就现算。
    """
    if table is None:
        table = stitch_stream.edge_table(prep.pc_all)
    pcorner = np.asarray(de["patch_corner_vid"], dtype=np.int64)
    pdeg = _degenerate(de)
    vx, vy, vd = prep.vx, prep.vy, prep.vd

    corner_tab: dict = {}       # 笼顶点号 -> (x, y, 深度)
    stats = {"edge_lookups": 0, "edge_hits": 0, "edge_changed": 0,
             "corner_lookups": 0, "corner_hits": 0, "corner_changed": 0,
             "pieces_scanned": 0, "max_pieces_on_edge": 0}
    lookups = edge_lookups(prep, table, stats)

    for rank, sub in enumerate(prep.subs):
        orig = int(sub["orig"])
        su, sv = int(sub["su"]), int(sub["sv"])
        iu, iv = int(sub["iu"]), int(sub["iv"])
        nu1, nv1, vbase = int(sub["nu1"]), int(sub["nv1"]), int(sub["vbase"])

        # 1) 角点
        if not bool(pdeg[orig]):
            for cv in (0, 1):
                on_v = (iv == 0) if cv == 0 else (iv + 1 == (1 << sv))
                if not on_v:
                    continue
                for cu in (0, 1):
                    on_u = (iu == 0) if cu == 0 else (iu + 1 == (1 << su))
                    if not on_u:
                        continue
                    vi = vbase + cv * (nv1 - 1) * nu1 + cu * (nu1 - 1)
                    vid = int(pcorner[orig, _CORNER_LUT[cv][cu]])
                    stats["corner_lookups"] += 1
                    got = corner_tab.get(vid)
                    if got is None:
                        corner_tab[vid] = (int(vx[vi]), int(vy[vi]), int(vd[vi]))
                        continue
                    stats["corner_hits"] += 1
                    if (int(vx[vi]), int(vy[vi]), int(vd[vi])) != got:
                        stats["corner_changed"] += 1
                    vx[vi], vy[vi], vd[vi] = got

        # 2) 边界点：复制查到的那个顶点**当前**的位置
        for q in lookups[rank]:
            for vi, vj in zip(q["vi"].tolist(), q["hit"].tolist()):
                if vj < 0:
                    continue
                if (vx[vi] != vx[vj]) or (vy[vi] != vy[vj]) or (vd[vi] != vd[vj]):
                    stats["edge_changed"] += 1
                vx[vi], vy[vi], vd[vi] = vx[vj], vy[vj], vd[vj]

    return stats
