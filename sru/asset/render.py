"""读资产 -> 金模型渲染参数的统一入口（M2.46）。

资产 0.4.1 起可以带一个可选的共享边位移块（`CHUNK_DISP_EDGE`，规则见原语规范
`docs/spec/primitive-fd-bicubic-v0.md` 第 14 节，0.6.0 定稿）。带这个块时，边界顶点的位移不再恒为 0，
而是读每条笼边共用的一列样本；不带时报文里 `disp_edge=None`，渲染走 0.4.0 的旧模式
（与之前逐位相同）。

所有「读 .sru 再渲染」的入口都用 `render_kwargs(asset, ...)` 组装参数，避免每个脚本
各写一遍 `disp_edge=...`（漏写就会悄悄退回旧模式）。

M2.58（格式 0.5.0）起等级表有两张：颜色/alpha 用 `bake_level_log2`，位移用
`bake_disp_level_log2`。**所有把等级展开成 dense map 或按片取等级的地方都调这里的
`level_tables` / `dense_maps` / `bake_bytes`**，不要各脚本自己 `1 << asset.bake_level_log2`
（漏用位移表会让位移按颜色等级读，形状对不上或读到错的纹素）。
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def disp_edge_of(asset) -> Optional[dict]:
    """资产里的共享边块；没有（0.4.0 资产）返回 None。"""
    de = getattr(asset, "disp_edge", None)
    return de if de is not None else None


def level_tables(asset) -> Tuple[np.ndarray, np.ndarray]:
    """(颜色/alpha 等级 log2, 位移等级 log2)，各 (P,) int64。

    0.4.1 及以前的资产（以及默认 view 规则新编的资产）两张表相同 —— 调用方不需要
    自己判断。断言长度与面片数一致。
    """
    lc, ld = asset.level_log2_tables()
    P = int(getattr(asset, "num_patches", lc.size))
    if lc.size and lc.size != P:
        raise ValueError(f"颜色等级表长度 {lc.size} != 面片数 {P}")
    if ld.size and ld.size != P:
        raise ValueError(f"位移等级表长度 {ld.size} != 面片数 {P}")
    return lc, ld


def patch_levels(asset) -> Tuple[np.ndarray, np.ndarray]:
    """(颜色贴图边长, 位移贴图边长)，各 (P,) int64（1..64）。"""
    lc, ld = level_tables(asset)
    return np.left_shift(1, lc), np.left_shift(1, ld)


def dense_maps(asset, stride: int = 64):
    """把每片贴图最近邻展开成 (P, stride, stride)：`(disp, color, alpha)`。

    位移用位移等级表，颜色与 alpha 用颜色等级表（M2.58）。这是金模型唯一吃的形态
    （`golden.render_stencil(disp_map=..., alpha_map=...)` 与 `deferred_color(color_map=...)`），
    渲染循环本身不碰等级表。
    """
    P = int(asset.num_patches)
    Lc, Ld = patch_levels(asset)
    dm = np.zeros((P, stride, stride), dtype=np.int64)
    cm = np.zeros((P, stride, stride), dtype=np.int64)
    am = np.full((P, stride, stride), 255, dtype=np.int64)
    for p in range(P):
        ld = int(Ld[p])
        lc = int(Lc[p])
        li = (np.arange(stride, dtype=np.int64) * ld) // stride
        dm[p] = np.asarray(asset.bake_disp[p]).reshape(ld, ld)[li][:, li]
        lj = (np.arange(stride, dtype=np.int64) * lc) // stride
        cm[p] = np.asarray(asset.bake_color[p]).reshape(lc, lc)[lj][:, lj]
        am[p] = np.asarray(asset.bake_alpha[p]).reshape(lc, lc)[lj][:, lj]
    return dm, cm, am


def dense_disp(asset, stride: int = 64):
    """只展开位移贴图：`(P, stride, stride)` uint8，与 `dense_maps` 的第一项逐位相同。

    按等级分组批量重采样（不为 1.6 万片写 Python 循环），给只要位移的脚本用
    （例如 M3.4 的 `--disp`）：内存是 `dense_maps` 的三分之一。
    """
    P = int(asset.num_patches)
    _lc, ld = level_tables(asset)
    dm = np.zeros((P, int(stride), int(stride)), dtype=np.uint8)
    if P == 0:
        return dm
    li = {int(lv): (np.arange(int(stride), dtype=np.int64) * (1 << int(lv))) // int(stride)
          for lv in np.unique(ld)}
    for lv, idx in li.items():
        sel = np.nonzero(ld == lv)[0]
        if sel.size == 0:
            continue
        L = 1 << int(lv)
        tiles = np.asarray([asset.bake_disp[int(p)] for p in sel],
                           dtype=np.uint8).reshape(sel.size, L, L)
        dm[sel] = tiles[:, idx][:, :, idx]
    return dm


def bake_bytes(asset) -> dict:
    """烘焙块的字节拆分（位移 / 颜色 / alpha / 等级表），按 0.5.0 的存法逐片算。

    - 位移：1 B/纹素（常数片 1 B），纹素数用**位移**等级；
    - 颜色：BC1（`bake_color_mode=1`）时每 4×4 块 8 B = L²/2，否则 2 B/纹素；
      常数色片 2 B；纹素数用**颜色**等级；
    - alpha：1 B/纹素（常数片不存），纹素数用颜色等级；
    - 等级表：两张表不同时 2 B/片（0.5.0），相同 1 B/片（0.4.1 布局）。
    不含 chunk 头（8 + 4 B）与 CRC。
    """
    lc, ld = level_tables(asset)
    P = int(lc.size)
    if P == 0:
        return {"disp": 0, "color": 0, "alpha": 0, "level_tables": 0,
                "total": 0, "patches": 0}
    Lc = np.left_shift(1, lc)
    Ld = np.left_shift(1, ld)
    fl = (np.asarray(asset.bake_flags, dtype=np.int64).reshape(-1)
          if np.asarray(asset.bake_flags).size else np.zeros(P, np.int64))
    cmode = int(getattr(asset, "bake_color_mode", 0))
    disp = np.where(fl & 1, 1, Ld * Ld)
    if cmode:
        nblk = ((Lc + 3) // 4) ** 2
        cbytes = np.where(fl & 2, 2, nblk * 8)
    else:
        cbytes = np.where(fl & 2, 2, Lc * Lc * 2)
    alpha = np.where(fl & 4, 0, Lc * Lc)
    tables = 2 * P if bool(
        getattr(asset, "bake_disp_level_log2", None) is not None
        and not np.array_equal(lc, ld)) else P
    out = {"disp": int(disp.sum()), "color": int(cbytes.sum()),
           "alpha": int(alpha.sum()), "level_tables": int(tables),
           "patches": P}
    out["total"] = out["disp"] + out["color"] + out["alpha"] + out["level_tables"]
    return out


def render_kwargs(asset, disp_map=None, alpha_map=None,
                  normal_after_disp: str = "keep",
                  alpha_threshold: int = 128) -> dict:
    """组装 `golden.render_stencil` 的位移/alpha 参数。

    - 只有给了 `disp_map`（即真的做位移）时才带共享边块：没有位移就没有边界位移，
      `disp_edge` 不起作用，但带着它会多做一遍属主复制（纯开销）；
    - `disp_step_q16` 从资产的 BAKE 块取，调用方不用重复取；
    - 资产没有共享边块时返回的字典里没有 `disp_edge`，行为与 0.4.0 相同。
    """
    kw: dict = {"normal_after_disp": normal_after_disp}
    if disp_map is not None:
        kw["disp_map"] = disp_map
        kw["disp_step_q16"] = np.asarray(asset.bake_disp_step_q16, dtype=np.int64)
        de = disp_edge_of(asset)
        if de is not None:
            kw["disp_edge"] = de
    if alpha_map is not None:
        kw["alpha_map"] = alpha_map
        kw["alpha_threshold"] = int(alpha_threshold)
    return kw
