"""共享边位移来源选择：角点 / 边界 / 内部 → 位移码值与步长（全整数，向量化）。

与金模型 `sru.core.fill._shared_edge_samples` 逐位相同。硬件不按边号间接查表，
每个面片在设置时装入一条固定的 128 字节边界记录（两个 64 字节 DDR 字），
顶点流过时按 `vu / vv` 选角点样本、边列样本或内部贴图采样值。

边界记录的字节布局（`boundary_record` 生成，RTL 的 `rec[8*i +: 8]` 是第 i 字节）：

======  ==========================================================
字节    内容
======  ==========================================================
0..63   4 条边（槽位 0..3 = u0 / u1 / v0 / v1）各 16 字节边列样本；
        按边列规范方向原样存，不足 16 个的补 0
64..67  4 条边各 1 字节标志：`[2:0]` = 边列长度 log2（0..4），
        `[3]` = 方向位（`patch_edge_flip`），`[4]` = 有效
        （`patch_edge_id >= 0` 且没有被钉住），其余 0
68..71  4 条边各自的步长（`edge_step_q16`，无效边写 1）
72..75  4 个角点的码值（`vert_disp[patch_corner_vid]`，角点下标 0..3
        按 `_CORNER_LUT`：0=(u0,v0)、1=(u0,v1)、2=(u1,v1)、3=(u1,v0)）
76..79  4 个角点的步长（`vert_step_q16`）
80..87  4 个角点的笼顶点号（`patch_corner_vid`），各 16 位小端；
        属主复制的角点表按它寻址（`sru.core.owner_stream`）
88      `[0]` = 退化面片（`patch_degenerate`：相邻角点是同一个笼顶点，
        它的角点不参加属主复制），`[1]` = 笼顶点号有效（恒 1；
        没有共享边数据的资产写全 0 的记录时为 0），其余 0
89..127 补 0
======  ==========================================================

各量的位宽：

- 边列样本、角点码值：无符号 8 位（0..255）。
- 边列长度：1 / 2 / 4 / 8 / 16，log2 占 3 位。
- 步长：记录里存无符号 8 位（0..255）；`select` 返回 Python 整数。
  RTL 的 `SW` 默认 8 位有符号，正式资产实测边步长 1..4、顶点步长 1..2。
- `vu / vv`：无符号 17 位，0..65536（`fill.prepare` 的 Q16 参数在 1 端
  是 65536；金模型判边界用 `>= 65535`）。
- `t`：沿边参数，裁到 16 位无符号 0..65535；`p = t * (len - 1)` 20 位。
- 插值权重 `f`：16 位无符号；中间量 `c0*65536 + (c1-c0)*f` 需 26 位有符号。

`select` 的规则逐条照 `_shared_edge_samples`：

1. `bu = (vu <= 0) | (vu >= 65535)`，`bv` 同；`bu & bv` 是角点，
   读该角点的顶点样本（`_CORNER_LUT[v1, u1]`，行 = v 是否在 1 端，
   列 = u 是否在 1 端）。
2. 只在 u 边界上：槽位 0（u=0）或 1（u=1），沿边参数 `t = vv`；
   只在 v 边界上：槽位 2（v=0）或 3（v=1），`t = vu`。
3. 方向位为真时 `t = 65536 - t`，随后裁到 0..65535。
4. 边列采样：`p = t * (len - 1)`、`i0 = p >> 16`、
   `i1 = min(i0 + 1, len - 1)`、`f = p & 65535`、
   `q = (c0 * (65536 - f) + c1 * f) >> 16`。
5. 无效边（边号 < 0 或被钉住）→ 码值 128、步长 1。
6. 内部顶点 → `code_in / step_in` 原样。

`fill.prepare` 传给 `_shared_edge_samples` 的 `vu / vv` 与它内部重算的
`t_u / t_v` 逐位相同（2026-11-21 正式资产 upper / face / full 三机位全部顶点
142609 / 168320 / 177261 个，不同数均为 0；子片参数 D = su + ku >= 1，
取整公式与 `prepare` 的 Q16 公式是同一个），所以本模块直接用 `vu / vv`。
三机位实测 `vu / vv` 最大值都是 65536，所以端口用 17 位。
"""

from __future__ import annotations

import numpy as np

ZERO = 128                  # 位移码值的中性值
ONE = 1 << 16               # Q16 的 1.0
LMAX = 16                   # 边列最多 16 个样本
NBYTES = 128                # 一条边界记录的字节数
CORNER_LUT = np.array([[0, 3], [1, 2]], dtype=np.int64)   # [v1, u1]


# --------------------------------------------------------------------------- 记录打包

def _edge_len_log2(lens: np.ndarray) -> np.ndarray:
    """1/2/4/8/16 → 0..4；不是 2 的幂或超过 16 时报错。"""
    lens = np.asarray(lens, dtype=np.int64)
    if lens.size == 0:
        return np.zeros(0, dtype=np.uint8)
    if np.any(lens < 1) or np.any(lens > LMAX):
        bad = int(lens[(lens < 1) | (lens > LMAX)][0])
        raise ValueError(f"边列长度 {bad} 超出 1..{LMAX}")
    if np.any((lens & (lens - 1)) != 0):
        bad = int(lens[(lens & (lens - 1)) != 0][0])
        raise ValueError(f"边列长度 {bad} 不是 2 的幂")
    out = np.zeros(lens.shape, dtype=np.uint8)
    for k in range(5):
        out[lens == (1 << k)] = k
    return out


def _check_step(name: str, step: np.ndarray) -> None:
    step = np.asarray(step, dtype=np.int64)
    if np.any(step < 0) or np.any(step > 255):
        bad = int(step[(step < 0) | (step > 255)][0])
        raise ValueError(f"{name} 的步长 {bad} 超出记录的无符号 8 位（0..255）")


def boundary_records(de, patches=None) -> np.ndarray:
    """把若干面片的边界记录打包成 `(N, 128)` uint8；参数见模块文档。

    `de` 是资产里的共享边字典（`patch_edge_id` 等，字段见
    `docs/spec/primitive-fd-bicubic-v0.md` 第 14.7 节）。`patches` 缺省为全部面片。
    """
    peid = np.asarray(de["patch_edge_id"], dtype=np.int64)
    pflip = np.asarray(de["patch_edge_flip"], dtype=bool)
    if "patch_edge_pinned" in de:
        ppin = np.asarray(de["patch_edge_pinned"], dtype=bool)
    else:
        ppin = np.zeros_like(peid, dtype=bool)
    pcorner = np.asarray(de["patch_corner_vid"], dtype=np.int64)
    cols = np.asarray(de["edge_cols"], dtype=np.uint8)
    lens = np.asarray(de["edge_len"], dtype=np.int64).reshape(-1)
    estep = np.asarray(de["edge_step_q16"], dtype=np.int64).reshape(-1)
    vdisp = np.asarray(de["vert_disp"], dtype=np.uint8).reshape(-1)
    vstep = np.asarray(de["vert_step_q16"], dtype=np.int64).reshape(-1)

    if peid.ndim != 2 or peid.shape[1] != 4:
        raise ValueError(f"patch_edge_id 必须是 (P,4)，实际 {peid.shape}")
    if pflip.shape != peid.shape or ppin.shape != peid.shape:
        raise ValueError("patch_edge_flip / patch_edge_pinned 的形状必须与 patch_edge_id 相同")
    if pcorner.shape != peid.shape:
        raise ValueError(f"patch_corner_vid 必须是 (P,4)，实际 {pcorner.shape}")
    if cols.ndim != 2 or cols.shape[0] != lens.size or lens.size != estep.size:
        raise ValueError(f"边列数组形状不一致：cols {cols.shape}、len {lens.shape}、step {estep.shape}")

    _edge_len_log2(lens)
    _check_step("edge_step_q16", estep)
    _check_step("vert_step_q16", vstep)

    all_patches = np.arange(peid.shape[0], dtype=np.int64)
    idx = all_patches if patches is None else np.asarray(patches, dtype=np.int64).reshape(-1)
    if idx.size and (idx.min() < 0 or idx.max() >= peid.shape[0]):
        raise ValueError(f"面片下标超出 0..{peid.shape[0] - 1}")

    n = int(idx.size)
    rec = np.zeros((n, NBYTES), dtype=np.uint8)
    eid = peid[idx]
    flip = pflip[idx]
    pin = ppin[idx]
    valid = (eid >= 0) & (~pin)
    safe = np.where(eid >= 0, eid, 0)
    llog = _edge_len_log2(lens[safe])
    llog = np.where(eid >= 0, llog, 0)
    lens_sel = lens[safe]
    step_sel = np.where(valid, estep[safe], 1)
    _check_step("边界记录里的边步长", step_sel)

    # 边列：有效或钉住的边（边号 >= 0）照抄，边号 < 0 的补 0。
    has_col = eid >= 0
    width = min(int(cols.shape[1]), LMAX)
    col = np.zeros((n, 4, LMAX), dtype=np.uint8)
    col[:, :, :width] = cols[safe][:, :width]
    inside = np.arange(LMAX, dtype=np.int64)[None, None, :] < lens_sel[:, :, None]
    col = np.where(inside & has_col[:, :, None], col, 0)
    rec[:, 0:64] = col.reshape(n, 64)

    for side in range(4):
        rec[:, 64 + side] = (llog[:, side]
                             | (flip[:, side].astype(np.uint8) << 3)
                             | (valid[:, side].astype(np.uint8) << 4))
        rec[:, 68 + side] = step_sel[:, side].astype(np.uint8)

    vid = pcorner[idx]
    if vid.size and (vid.min() < 0 or vid.max() >= vdisp.size):
        raise ValueError(f"patch_corner_vid 超出 vert_disp 的范围 0..{vdisp.size - 1}")
    ccode = vdisp[vid]
    cstep = vstep[vid]
    _check_step("角点步长", cstep)
    rec[:, 72:76] = ccode
    rec[:, 76:80] = cstep.astype(np.uint8)
    if vid.size and int(vid.max()) >= (1 << 16):
        raise ValueError(f"笼顶点号 {int(vid.max())} 超出 16 位")
    rec[:, 80:88:2] = (vid & 0xFF).astype(np.uint8)
    rec[:, 81:88:2] = (vid >> 8).astype(np.uint8)
    if "patch_degenerate" in de:
        deg = np.asarray(de["patch_degenerate"], dtype=bool).reshape(-1)[idx]
    else:
        deg = np.zeros(n, dtype=bool)
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
            deg |= vid[:, a] == vid[:, b]
    rec[:, 88] = deg.astype(np.uint8) | 2
    return rec


def boundary_record(de, patch: int) -> bytes:
    """一个面片的 128 字节边界记录（字节布局见模块文档）。"""
    return boundary_records(de, [int(patch)])[0].tobytes()


# --------------------------------------------------------------------------- 运行时选择

def select(record, code_in, step_in, vu, vv, rec_index=None):
    """按边界记录选择每个顶点的位移码值与步长，返回 `(code, step)`。

    `record` 可以是：
      - 一条记录的 128 字节（bytes / uint8 `(128,)`），广播到所有顶点；
      - `(N,128)` 数组，第 i 行给第 i 个顶点；
      - `(P,128)` 数组加 `rec_index (N,)`，第 i 个顶点用第 `rec_index[i]` 行。
    `code_in / step_in / vu / vv` 是长度 N 的逐顶点数组（标量会广播）。
    返回 int64 数组；`code` 在 0..255，`step` 原样来自记录或 `step_in`。
    """
    if isinstance(record, (bytes, bytearray, memoryview)):
        r = np.frombuffer(record, dtype=np.uint8)
    else:
        r = np.asarray(record)
        if r.dtype != np.uint8:
            r = r.astype(np.uint8)
    if r.ndim == 1:
        if r.size != NBYTES:
            raise ValueError(f"单条边界记录必须是 {NBYTES} 字节，实际 {r.size}")
        n_probe = max(np.asarray(vu).size, np.asarray(vv).size,
                      np.asarray(code_in).size, np.asarray(step_in).size)
        r = np.broadcast_to(r, (max(n_probe, 1), NBYTES))
    elif r.ndim != 2 or r.shape[1] != NBYTES:
        raise ValueError(f"边界记录必须是 (N,{NBYTES})，实际 {r.shape}")
    if rec_index is not None:
        ri = np.asarray(rec_index, dtype=np.int64).reshape(-1)
        r = r[ri]
    if r.shape[0] == 1:
        n_probe = max(np.asarray(vu).size, np.asarray(vv).size,
                      np.asarray(code_in).size, np.asarray(step_in).size)
        r = np.broadcast_to(r, (max(n_probe, 1), NBYTES))

    vu = np.atleast_1d(np.asarray(vu, dtype=np.int64))
    vv = np.atleast_1d(np.asarray(vv, dtype=np.int64))
    code_in = np.atleast_1d(np.asarray(code_in, dtype=np.int64))
    step_in = np.atleast_1d(np.asarray(step_in, dtype=np.int64))
    n = r.shape[0]
    vals = {}
    for name, arr in (("code_in", code_in), ("step_in", step_in),
                      ("vu", vu), ("vv", vv)):
        if arr.size == 1:
            arr = np.broadcast_to(arr, (n,))
        elif arr.size != n:
            raise ValueError(f"{name} 有 {arr.size} 个值，与 {n} 条记录不符")
        vals[name] = arr
    code_in = vals["code_in"]
    step_in = vals["step_in"]
    vu = vals["vu"]
    vv = vals["vv"]
    if np.any(vu < 0) or np.any(vu > ONE) or np.any(vv < 0) or np.any(vv > ONE):
        raise ValueError("vu / vv 必须在 0..65536（Q16 参数）")

    rows = np.arange(n, dtype=np.int64)

    # 边界分类与槽位：0/1 = u=0/u=1（沿 v），2/3 = v=0/v=1（沿 u）。
    bu = (vu <= 0) | (vu >= 65535)
    bv = (vv <= 0) | (vv >= 65535)
    u1 = vu >= 65535
    v1 = vv >= 65535
    corner = bu & bv
    u_edge = bu & ~bv
    v_edge = bv & ~bu
    bnd = bu | bv
    side = np.where(u_edge, np.where(u1, 1, 0), np.where(v1, 3, 2))

    flags = r[:, 64:68].astype(np.int64)             # (N,4)
    eflag = flags[rows, side]
    flip = ((eflag >> 3) & 1) != 0
    evalid = ((eflag >> 4) & 1) != 0
    llog = eflag & 7
    lens = np.left_shift(np.int64(1), llog)

    # 沿边参数：u 边界用 vv，v 边界用 vu；方向位翻转后裁到 0..65535。
    t = np.where(u_edge, vv, vu)
    t = np.where(flip, ONE - t, t)
    t = np.clip(t, 0, 65535)

    p = t * (lens - 1)                                # <= 65535*15
    i0 = p >> 16
    i1 = np.minimum(i0 + 1, lens - 1)
    frac = p & (ONE - 1)

    base = side * 16
    c0 = r[rows, base + i0].astype(np.int64)
    c1 = r[rows, base + i1].astype(np.int64)
    edge_code = (c0 * ONE + (c1 - c0) * frac) >> 16
    edge_step = r[:, 68:72].astype(np.int64)[rows, side]

    corner_idx = CORNER_LUT[v1.astype(np.int64), u1.astype(np.int64)]
    corner_code = r[:, 72:76].astype(np.int64)[rows, corner_idx]
    corner_step = r[:, 76:80].astype(np.int64)[rows, corner_idx]

    code = np.array(code_in, dtype=np.int64, copy=True)
    step = np.array(step_in, dtype=np.int64, copy=True)

    m = bnd & ~corner
    good = m & evalid
    bad = m & ~evalid
    code[good] = edge_code[good]
    step[good] = edge_step[good]
    code[bad] = ZERO
    step[bad] = 1

    code[corner] = corner_code[corner]
    step[corner] = corner_step[corner]
    return code, step
