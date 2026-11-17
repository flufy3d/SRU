"""共享边位移的拓扑表（M2.44 原型，可选模式）。

背景：0.4.0 规范要求面片四条边上的位移恒为 0，水密性由构造保证。M2.43 证明这条
规则把位移原语的能力全部锁死。M2.44 试验「公共边上位移可以不为零」：相邻两片在
公共边上读**逐位相同**的位移样本与顶点位置。

本模块只做离线（资产编译）侧的拓扑整理，输出运行时需要的那几张表：

- `patch_edge_id (P,4)`：每片 4 条边对应的笼边编号（−1 = 钉 0）。
- `patch_edge_flip (P,4)`：该片这条边的参数方向是否与笼边的规范方向相反。
- `patch_corner_vid (P,4)`：每片 4 个角点对应的笼顶点编号。
- `edge_a/edge_b (E,2)`：每条笼边的两个端点（规范方向 = 小编号 → 大编号）。
- `edge_reason (E,)`：0 可共享；1 开放边界；2 退化边；3 折痕；4 两侧法线夹角超阈值。

面的 4 个角按控制笼四边面的约定排：`q = [c0, c1, c2, c3]` 对应
`(u,v) = (0,0), (0,1), (1,1), (1,0)`；4 条边按金模型顺序 `u0,u1,v0,v1`：
`u0 = c0→c1`（沿 v）、`u1 = c3→c2`、`v0 = c0→c3`（沿 u）、`v1 = c1→c2`。
这条顺序与 `sru/asset/bake.py::_edge_corners` 完全一致。

判据只用几何/拓扑量，不按单元名或类别名：

1. 只被 1 片使用的边 = 开放边界 → 钉 0（M2.43 §5：开放边界放开会打到 40 mm
   外的任意面，上衣躯干因此崩掉）。
2. 两个端点相同的边 = 退化四边面的塌陷边 → 钉 0（规范 13.6）。
3. 控制笼里标了折痕的边 → 钉 0（规范 13.3）。
4. 两侧在边界上算出的**极限曲面法线**夹角超过阈值（默认 45°）→ 钉 0。用极限
   法线而不是控制笼的面法线：光滑边上控制笼面法线可以差几十度，而实际用来位移
   的差分法线只差一点点；薄片的正反两面则是接近 180°。

所有浮点只出现在这个离线模块里，运行时读到的都是整数。
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

# 边编号的槽位（与金模型 fill/stitch 一致）
SIDE_U0, SIDE_U1, SIDE_V0, SIDE_V1 = 0, 1, 2, 3
SIDE_NAMES = ("u0", "u1", "v0", "v1")
# q 的角点顺序（与 `bake._edge_corners` / 控制笼四边面一致）：
#   c0=(u0,v0), c1=(u0,v1), c2=(u1,v1), c3=(u1,v0)
# 金模型的 u 沿控制点第一个下标；M2.44 用两片共边的合成网格实测（见
# tests/test_m2_44_shared_edge.py）：四条边对应
#   u0 = c0→c1、u1 = c3→c2、v0 = c0→c3、v1 = c1→c2
SIDE_CORNERS = ((0, 1), (3, 2), (0, 3), (1, 2))

REASON_OK = 0
REASON_OPEN = 1
REASON_DEGENERATE = 2
REASON_CREASE = 3
REASON_ANGLE = 4
REASON_BAD = 5
REASON_NAMES = {
    REASON_OK: "ok",
    REASON_OPEN: "open",
    REASON_DEGENERATE: "degenerate",
    REASON_CREASE: "crease",
    REASON_ANGLE: "angle",
    REASON_BAD: "bad",
}

# 法线判据在边上的采样位置（4 个控制点的中间两个）
_EDGE_SAMPLES = (1, 2)


def _bezier_edge_normals(C, side: int) -> np.ndarray:
    """一条边在若干参数处的极限法线（未归一化），形状 (k,3)。

    `C` 是 (4,4,3)，`C[u,v]`（与 `fill`/`stitch` 的 pc 同序）。法线 = cross(du, dv)，
    四个角的朝向一致，所以两侧可以直接比夹角。
    """
    C = np.asarray(C, dtype=np.float64)
    if C.ndim == 3:
        C = C[None]
    S = np.array(_EDGE_SAMPLES)
    if side == SIDE_U0:
        du = C[:, 1, S, :] - C[:, 0, S, :]
        dv = C[:, 0, S + 1, :] - C[:, 0, S, :]
    elif side == SIDE_U1:
        du = C[:, 3, S, :] - C[:, 2, S, :]
        dv = C[:, 3, S + 1, :] - C[:, 3, S, :]
    elif side == SIDE_V0:
        du = C[:, S + 1, 0, :] - C[:, S, 0, :]
        dv = C[:, S, 1, :] - C[:, S, 0, :]
    else:
        du = C[:, S + 1, 3, :] - C[:, S, 3, :]
        dv = C[:, S, 3, :] - C[:, S, 2, :]
    return np.cross(du, dv)


def _cage_face_normals(q: np.ndarray) -> np.ndarray:
    """没有控制点时退回：用控制笼 4 个角算面法线（du = c3-c0, dv = c1-c0）。"""
    c = np.asarray(q, dtype=np.float64).reshape(-1, 4, 3)
    du = c[:, 3, :] - c[:, 0, :]
    dv = c[:, 1, :] - c[:, 0, :]
    return np.cross(du, dv)


def _angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    la = np.linalg.norm(a, axis=-1)
    lb = np.linalg.norm(b, axis=-1)
    ok = (la > 1e-12) & (lb > 1e-12)
    cos = np.ones_like(la)
    cos[ok] = np.einsum("kc,kc->k", a[ok], b[ok]) / (la[ok] * lb[ok])
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def build_edge_table(quads, C_all=None, crease_edges=None,
                     angle_thresh_deg: float = 45.0,
                     n_vertices: Optional[int] = None,
                     vertices=None) -> Dict:
    """从控制笼的四边面表建共享边表。全部只依赖几何/拓扑。

    `quads (P,4)`：全局笼顶点编号；`C_all (P,4,4,3)`：每片的 Bézier 控制点（可选，
    有它才用极限法线判据）；没有 C_all 时若给了 `vertices (V,3)` 就用笼面法线；
    `crease_edges (k,2)`：折痕边（全局顶点编号，顺序无关）。
    """
    q = np.asarray(quads, dtype=np.int64).reshape(-1, 4)
    P = int(q.shape[0])
    if P == 0:
        z = np.zeros(0, dtype=np.int64)
        return {
            "patch_edge_id": np.zeros((0, 4), dtype=np.int32),
            "patch_edge_flip": np.zeros((0, 4), dtype=bool),
            "patch_edge_pinned": np.zeros((0, 4), dtype=bool),
            "patch_degenerate": np.zeros(0, dtype=bool),
            "patch_corner_vid": np.zeros((0, 4), dtype=np.int32),
            "edge_a": np.zeros((0, 2), dtype=np.int64),
            "edge_reason": z,
            "edge_sides": [],
            "edge_angle_deg": z.astype(np.float64),
            "vert_ok": np.zeros(int(n_vertices or 0), dtype=bool),
            "edge_corners": np.zeros((0, 4), dtype=np.int64),
            "stats": {"edges": 0},
        }
    if n_vertices is None:
        n_vertices = int(q.max()) + 1
    nV = int(n_vertices)

    # 4 条边 × P 行
    a_l, b_l, p_l, s_l = [], [], [], []
    for side, (ca, cb) in enumerate(SIDE_CORNERS):
        a_l.append(q[:, ca])
        b_l.append(q[:, cb])
        p_l.append(np.arange(P, dtype=np.int64))
        s_l.append(np.full(P, side, dtype=np.int64))
    va = np.concatenate(a_l)
    vb = np.concatenate(b_l)
    vp = np.concatenate(p_l)
    vs = np.concatenate(s_l)
    nS = int(va.size)

    lo = np.minimum(va, vb)
    hi = np.maximum(va, vb)
    key = lo * np.int64(nV) + hi
    uniq, inv = np.unique(key, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    E = int(uniq.size)

    counts = np.bincount(inv, minlength=E).astype(np.int64)
    edge_a = np.stack([uniq // np.int64(nV), uniq % np.int64(nV)], axis=1)
    reason = np.zeros(E, dtype=np.int64)
    reason[counts < 2] = REASON_OPEN
    reason[(edge_a[:, 0] == edge_a[:, 1])] = REASON_DEGENERATE
    reason[(edge_a[:, 0] == edge_a[:, 1]) & (counts < 2)] = REASON_DEGENERATE

    if crease_edges is not None and len(np.asarray(crease_edges)):
        ce = np.asarray(crease_edges, dtype=np.int64).reshape(-1, 2)
        ck = (np.minimum(ce[:, 0], ce[:, 1]) * np.int64(nV)
              + np.maximum(ce[:, 0], ce[:, 1]))
        hit = np.isin(uniq, ck)
        reason[(reason == REASON_OK) & hit] = REASON_CREASE

    # 两侧法线夹角（有控制点用极限法线，否则退回笼面法线）
    if E:
        normals = np.zeros((nS, 3), dtype=np.float64)
        if C_all is not None:
            C_all = np.asarray(C_all, dtype=np.float64).reshape(-1, 4, 4, 3)
            for side in range(4):
                m = vs == side
                if bool(m.any()):
                    nm = _bezier_edge_normals(C_all[vp[m]], side)   # (k,n,3)
                    # 取该边中点的法线参与比较
                    normals[m] = nm[:, len(_EDGE_SAMPLES) // 2, :]
        elif vertices is not None:
            vv = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
            fn = _cage_face_normals(vv[q])
            normals = fn[vp]
        # 每条边取参与比较的第一条侧（按 (边, 槽位, 片号) 排序后的第一个）
        order = np.lexsort((vp, vs, inv))
        first_idx = np.zeros(E, dtype=np.int64)
        rev = order[::-1]
        first_idx[inv[rev]] = rev
        ang = _angle_deg(normals, normals[first_idx[inv]])
        ang = np.where(np.arange(nS) == first_idx[inv], 0.0, ang)
        max_ang = np.zeros(E, dtype=np.float64)
        np.maximum.at(max_ang, inv, ang)
        hit = max_ang > float(angle_thresh_deg)
        reason[(reason == REASON_OK) & hit] = REASON_ANGLE
    else:
        max_ang = np.zeros(E, dtype=np.float64)

    # 每片每条边的编号与方向
    patch_edge_id = -np.ones((P, 4), dtype=np.int32)
    patch_edge_flip = np.zeros((P, 4), dtype=bool)
    patch_edge_id[vp, vs] = inv
    patch_edge_flip[vp, vs] = va > vb
    # 钉 0 的边仍保留编号（水密性修复要按边把两侧顶点绑在一起），另用标志位
    # 表示位移取 0。`-1` 只用于「没有这条边」的情形，正常拓扑不会出现。
    sane = reason[inv].reshape(4, P).T != REASON_OK
    patch_edge_pinned = sane.reshape(P, 4)
    # 退化四边面（相邻角点重合）：参数角的角色映射不可靠，角点不进顶点样本
    # 分组（它们的真实边仍按边号共享）。规范 13.6。
    qq = q
    degen = np.zeros(P, dtype=bool)
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
        degen |= qq[:, a] == qq[:, b]

    # 顶点样本：只要挂到一条被钉 0 的边，就钉 0（避免在开口/折痕角上打结）
    vert_ok = np.ones(nV, dtype=bool)
    bad_side = sane
    for side in range(4):
        ca, cb = SIDE_CORNERS[side]
        bad = bad_side[:, side]
        vert_ok[q[bad, ca]] = False
        vert_ok[q[bad, cb]] = False

    edge_sides: List[List[tuple]] = [[] for _ in range(E)]
    for k in range(nS):
        edge_sides[int(inv[k])].append(
            (int(vp[k]), int(vs[k]), bool(va[k] > vb[k])))

    okm = reason == REASON_OK
    if E and bool(okm.any()):
        ang_ok = np.asarray(max_ang)[okm]
        ang_stats = {"p50": float(np.percentile(ang_ok, 50)),
                     "p95": float(np.percentile(ang_ok, 95)),
                     "p99": float(np.percentile(ang_ok, 99)),
                     "max": float(ang_ok.max()),
                     "frac_gt_0.1": float((ang_ok > 0.1).mean())}
    else:
        ang_stats = {}
    stats = {
        "edge_angle_deg": ang_stats,
        "edges": int(E),
        "reason": {REASON_NAMES[r]: int((reason == r).sum())
                   for r in sorted(set(reason.tolist()))},
        "shared_edges": int((reason == REASON_OK).sum()),
        "patches": int(P),
        "vertices": int(nV),
        "verts_ok": int(vert_ok.sum()),
        "patches_with_bad_edge": int(np.any(sane, axis=1).sum()),
    }
    return {
        "patch_edge_id": patch_edge_id.astype(np.int32),
        "patch_edge_flip": patch_edge_flip.astype(bool),
        "patch_edge_pinned": patch_edge_pinned.astype(bool),
        "patch_degenerate": degen.astype(bool),
        "patch_corner_vid": q.astype(np.int32),
        "edge_a": edge_a,
        "edge_reason": reason.astype(np.int64),
        "edge_sides": edge_sides,
        "edge_angle_deg": max_ang,
        "vert_ok": vert_ok,
        "stats": stats,
    }


def pack_disp_edge(table: Dict, edge_cols, edge_len, edge_step_q16,
                   vert_disp, vert_step_q16) -> Dict:
    """把烘焙出来的边/顶点样本打包成渲染函数要的整数块（可选模式）。"""
    return {
        "patch_edge_id": np.asarray(table["patch_edge_id"], dtype=np.int32),
        "patch_edge_flip": np.asarray(table["patch_edge_flip"], dtype=bool),
        "patch_edge_pinned": np.asarray(table.get("patch_edge_pinned",
            np.zeros_like(np.asarray(table["patch_edge_id"]), dtype=bool)), dtype=bool),
        "patch_degenerate": np.asarray(table.get("patch_degenerate",
            np.zeros(np.asarray(table["patch_edge_id"]).shape[0], dtype=bool)), dtype=bool),
        "patch_corner_vid": np.asarray(table["patch_corner_vid"], dtype=np.int32),
        "edge_cols": np.asarray(edge_cols, dtype=np.uint8),
        "edge_len": np.asarray(edge_len, dtype=np.int32),
        "edge_step_q16": np.asarray(edge_step_q16, dtype=np.int32),
        "vert_disp": np.asarray(vert_disp, dtype=np.uint8),
        "vert_step_q16": np.asarray(vert_step_q16, dtype=np.int32),
    }


def empty_disp_edge(n_edges=0, n_verts=0, n_patches=0) -> Dict:
    return pack_disp_edge(
        {"patch_edge_id": -np.ones((n_patches, 4), dtype=np.int32),
         "patch_edge_flip": np.zeros((n_patches, 4), dtype=bool),
         "patch_edge_pinned": np.ones((n_patches, 4), dtype=bool),
         "patch_degenerate": np.zeros(n_patches, dtype=bool),
         "patch_corner_vid": np.zeros((n_patches, 4), dtype=np.int32)},
        np.full((n_edges, 1), 128, dtype=np.uint8), np.ones(n_edges, np.int32),
        np.ones(n_edges, np.int32), np.full(n_verts, 128, np.uint8),
        np.ones(n_verts, np.int32))
