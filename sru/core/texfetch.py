"""按等级存储的贴图块采样：硬件的贴图读取定义（全整数）。

金模型采样的是「每片贴图最近邻展开成 64×64」的稠密图
（`sru.asset.textures.dense_maps`），硬件存的是每片按自己等级 `L`
（1/2/4/…/64）的小块，读不出稠密形态。本模块把金模型的三处采样改写成
硬件能做的两级：

1. `*_addr(L, ...)`：只算坐标 → **4 个贴图块下标**（`iv0/iu0/iv1/iu1`，都在
   0..L-1）与两个权重（`fu/fv`：位移是 16 位 0..65535，alpha 与颜色是 8 位
   0..255，与金模型各自的取值一致）。一次采样读 4 个纹素，不会读第 5 个。
2. `*_blend(...)`：四抽头双线性，一次移位舍入。

改写之所以逐位成立，是因为稠密图是最近邻展开：稠密下标 `i` 沿一个轴正好等于
贴图块下标 `(i * L) // 64`（与 `dense_maps` 里的
`li = (np.arange(64) * L) // 64` 同一式）。把「稠密下标」换成「贴图块下标」只是
查表的索引变了，权重与乘法顺序都不变，所以结果与金模型逐位相同——包括 L = 1 的
常数片（四个抽头都落在同一个纹素上，混合恰好还原它）。

三个对应关系：

| 本模块 | 金模型 | 稠密图边长 | 权重 |
|---|---|---|---|
| `disp_sample` | `sru.core.fill._sample_attr_q16` | 64 | Q16 |
| `alpha_sample` | `sru.core.fill._sample_alpha_frag` | 64 | Q8 |
| `color_sample_565` | `sru.core.golden.sample_patch_map_565` | 64 | Q8 |

位宽的写法约定：`(n)` 表示该量占 n 位无符号（权重、下标），有符号累加器另行注明。
模块里没有浮点、没有除法：唯一的取整是右移（`>> 6` 把稠密下标换成块内下标，
混合各用一次 `>> 16` 或 `>> 32`）。
"""

from __future__ import annotations

import numpy as np

S = 64                      # 金模型稠密图的边长（dense_maps 的 stride）
LEVELS = (1, 2, 4, 8, 16, 32, 64)
_Q16 = 1 << 16
_Q16_MASK = _Q16 - 1
_Q8 = 1 << 8
_Q8_MASK = _Q8 - 1


def _check_level(L) -> int:
    """等级必须是 2 的幂且不超过 64（硬件等级 0..6）。"""
    L = int(L)
    if L not in LEVELS:
        raise ValueError(f"贴图块边长必须是 2 的幂且 <= {S}: {L}")
    return L


def _as_tile(tile, L: int) -> np.ndarray:
    """贴图块必须是 (L,L) 的整数数组；浮点输入直接拒绝。"""
    t = np.asarray(tile)
    if t.shape != (L, L):
        raise ValueError(f"贴图块形状应为 ({L},{L})，实际 {t.shape}")
    if t.dtype.kind not in "iu":
        raise ValueError(f"贴图块必须是整数类型，实际 {t.dtype}")
    return t.astype(np.int64, copy=False)


def _q16_axis(t) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """顶点路径的一维地址：Q16 坐标 -> (稠密下标 i0、i1，权重 f)。

    逐项照 `_sample_attr_q16`（该函数的 S = 64）：
    `p = clip(t,0,65535) * (S-1)`、`i0 = min(p >> 16, S-1)`、`f = p & 0xFFFF`、
    `i1 = min(i0+1, S-1)`。

    位宽：`t` 16 位；`p = t * 63` 22 位（≤ 4 128 705）；`i0`、`i1` 6 位；
    `f` 16 位。
    """
    t = np.clip(np.asarray(t, dtype=np.int64), 0, _Q16 - 1)
    p = t * (S - 1)
    i0 = np.minimum(p >> 16, S - 1)
    f = p & _Q16_MASK
    i1 = np.minimum(i0 + 1, S - 1)
    return i0, i1, f


def _q8_axis(t) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """片段路径的一维地址：0..255 坐标 -> (稠密下标 i0、i1，权重 f)。

    逐项照 `_sample_alpha_frag` / `sample_patch_map_565` 的
    `p = clip(t,0,255) * S`、`i0 = p >> 8`（再钳到 S-1）、`f = p & 255`、
    `i1 = min(i0+1, S-1)`。

    位宽：`t` 8 位；`p = t * 64` 14 位（≤ 16 320）；`i0`、`i1` 6 位；`f` 8 位。
    注意 `p >> 8` 最大 63，钳制在 S = 64 时不会触发，但保留它以保证与金模型
    逐位相同（将来 S 变小也成立）。
    """
    t = np.clip(np.asarray(t, dtype=np.int64), 0, _Q8 - 1)
    p = t * S
    i0 = np.minimum(p >> 8, S - 1)
    f = p & _Q8_MASK
    i1 = np.minimum(i0 + 1, S - 1)
    return i0, i1, f


def _q16_to_q8(t) -> np.ndarray:
    """Q16 -> 0..255：与 `_sample_alpha_frag` 的 `clip(t,0,65535) >> 8` 相同。"""
    return np.clip(np.asarray(t, dtype=np.int64), 0, _Q16 - 1) >> 8


def _tile_axis(i, L: int) -> np.ndarray:
    """稠密下标（0..63）-> 贴图块下标（0..L-1）：`(i * L) // 64`。

    这就是 `dense_maps` 里 `li` 那张表的同一个式子。位宽：`i` 6 位、`L` 7 位，
    乘积 12 位，右移 6 位后 6 位。
    """
    return (np.asarray(i, dtype=np.int64) * int(L)) >> 6


def _blend4_q16(a00, a10, a01, a11, fu, fv) -> np.ndarray:
    """四抽头双线性，Q16 权重（位移用；金模型的乘法顺序与舍入）。

    `fu`/`fv` 是 0..65535，先在 u 方向混合两次，再在 v 方向混合，最后 `>> 32`。
    每个抽头的幅度是 A（位移 8 位）：`a*(65536-f) <= A * 2^16`，中间量
    `top`/`bot` 是 A+16 位；第二步再乘 2^16，累加器是 A+32 = 40 位，有符号 41 位。
    """
    fu = np.asarray(fu, dtype=np.int64)
    fv = np.asarray(fv, dtype=np.int64)
    top = (np.asarray(a00, dtype=np.int64) * (_Q16 - fu)
           + np.asarray(a10, dtype=np.int64) * fu)
    bot = (np.asarray(a01, dtype=np.int64) * (_Q16 - fu)
           + np.asarray(a11, dtype=np.int64) * fu)
    return (top * (_Q16 - fv) + bot * fv) >> 32


def _blend4_q8(a00, a10, a01, a11, fu, fv) -> np.ndarray:
    """四抽头双线性，Q8 权重（alpha 与颜色用；`>> 16`）。

    金模型的 `pu = u8 * S`、`fu = pu & 255` 给出 0..255 的权重，混合是
    `(top*(256-fv) + bot*fv) >> 16`。抽头幅度 A（alpha 8 位、颜色分量 5/6 位）：
    `top`/`bot` 是 A+8 位，累加器是 A+16 位（alpha 24 位、颜色 21/22 位）。
    """
    fu = np.asarray(fu, dtype=np.int64)
    fv = np.asarray(fv, dtype=np.int64)
    top = (np.asarray(a00, dtype=np.int64) * (_Q8 - fu)
           + np.asarray(a10, dtype=np.int64) * fu)
    bot = (np.asarray(a01, dtype=np.int64) * (_Q8 - fu)
           + np.asarray(a11, dtype=np.int64) * fu)
    return (top * (_Q8 - fv) + bot * fv) >> 16


# ------------------------------------------------------------------ 位移

def disp_addr(L, u_q16, v_q16) -> dict:
    """位移采样要读的 4 个贴图块下标与权重（对应 `_sample_attr_q16`）。

    返回 dict：
    - `iu0`/`iu1`：u 方向的两个贴图块列号（0..L-1，6 位；L = 1 时恒 0）；
    - `iv0`/`iv1`：v 方向的两个贴图块行号（同上）；
    - `fu`/`fv`：u、v 方向的权重（0..65535，16 位）。
    """
    L = _check_level(L)
    iu0, iu1, fu = _q16_axis(u_q16)
    iv0, iv1, fv = _q16_axis(v_q16)
    return {"iu0": _tile_axis(iu0, L), "iu1": _tile_axis(iu1, L),
            "iv0": _tile_axis(iv0, L), "iv1": _tile_axis(iv1, L),
            "fu": fu, "fv": fv}


def disp_blend(a00, a10, a01, a11, fu, fv) -> np.ndarray:
    """位移的四抽头混合：8 位纹素、16 位权重、41 位累加器，结果 8 位。"""
    return _blend4_q16(a00, a10, a01, a11, fu, fv)


def disp_sample(tile, L, u_q16, v_q16) -> np.ndarray:
    """在一片 L×L 位移贴图上按 (u_q16, v_q16) 采样（8 位码值）。

    `a00 = tile[iv0, iu0]`、`a10 = tile[iv0, iu1]`、`a01 = tile[iv1, iu0]`、
    `a11 = tile[iv1, iu1]`，与 `_sample_attr_q16` 的四个抽头一一对应。
    常数片（L = 1）同样按 4 抽头算，四个值相同，混合恰好还原它。
    """
    L = _check_level(L)
    t = _as_tile(tile, L)
    w = disp_addr(L, u_q16, v_q16)
    return disp_blend(t[w["iv0"], w["iu0"]], t[w["iv0"], w["iu1"]],
                      t[w["iv1"], w["iu0"]], t[w["iv1"], w["iu1"]],
                      w["fu"], w["fv"])


# ------------------------------------------------------------------ alpha

def alpha_addr(L, u_q16, v_q16) -> dict:
    """alpha 采样要读的 4 个贴图块下标与权重（对应 `_sample_alpha_frag`）。

    先把 Q16 坐标截到 0..65535 再取高 8 位（与金模型同序），后面与颜色同一个
    地址公式。返回的键与 `disp_addr` 相同，权重宽 8 位（0..255）。
    """
    L = _check_level(L)
    iu0, iu1, fu = _q8_axis(_q16_to_q8(u_q16))
    iv0, iv1, fv = _q8_axis(_q16_to_q8(v_q16))
    return {"iu0": _tile_axis(iu0, L), "iu1": _tile_axis(iu1, L),
            "iv0": _tile_axis(iv0, L), "iv1": _tile_axis(iv1, L),
            "fu": fu, "fv": fv}


def alpha_blend(a00, a10, a01, a11, fu, fv) -> np.ndarray:
    """alpha 的四抽头混合：8 位纹素、8 位权重、24 位累加器，结果 8 位。

    与颜色同一个公式（`(top*(256-fv) + bot*fv) >> 16`），因为金模型的 alpha
    采样走的就是 `sample_patch_map_q8` 的那套 8 位权重。
    """
    return _blend4_q8(a00, a10, a01, a11, fu, fv)


def alpha_sample(tile, L, u_q16, v_q16) -> np.ndarray:
    """在一片 L×L alpha 贴图上按 (u_q16, v_q16) 采样（0..255）。

    参数与 `sru.core.fill._sample_alpha_frag(alpha_map, patch, uu, vv, xp)`
    的前四个量同构（`patch` 由调用方先换成该片的贴图块）。
    """
    L = _check_level(L)
    t = _as_tile(tile, L)
    w = alpha_addr(L, u_q16, v_q16)
    return alpha_blend(t[w["iv0"], w["iu0"]], t[w["iv0"], w["iu1"]],
                       t[w["iv1"], w["iu0"]], t[w["iv1"], w["iu1"]],
                       w["fu"], w["fv"])


# ------------------------------------------------------------------ 颜色

def color_addr(L, u8, v8) -> dict:
    """RGB565 采样要读的 4 个贴图块下标与权重（对应 `sample_patch_map_565`）。

    `u8`/`v8` 是 0..255 的片段参数（金模型的 `u8 = (u_q16*256 + 32768) >> 16`）。
    返回的键与 `disp_addr` 相同，权重宽 8 位。
    """
    L = _check_level(L)
    iu0, iu1, fu = _q8_axis(u8)
    iv0, iv1, fv = _q8_axis(v8)
    return {"iu0": _tile_axis(iu0, L), "iu1": _tile_axis(iu1, L),
            "iv0": _tile_axis(iv0, L), "iv1": _tile_axis(iv1, L),
            "fu": fu, "fv": fv}


def color_blend(t00, t10, t01, t11, fu, fv) -> tuple:
    """4 个 RGB565 纹素的混合，按通道插值（避免打包整数的进位串色）。

    返回 `(r5, g6, b5)` 三个 5/6/5 位数组。每个通道一次 `_blend4_q8`：分量 5 或
    6 位、权重 8 位，累加器 21/22 位。乘法 3 通道 × 6 = 18 次。
    """
    out = []
    for shift, mask in ((11, 31), (5, 63), (0, 31)):
        c00 = (np.asarray(t00, dtype=np.int64) >> shift) & mask
        c10 = (np.asarray(t10, dtype=np.int64) >> shift) & mask
        c01 = (np.asarray(t01, dtype=np.int64) >> shift) & mask
        c11 = (np.asarray(t11, dtype=np.int64) >> shift) & mask
        out.append(_blend4_q8(c00, c10, c01, c11, fu, fv))
    return out[0], out[1], out[2]


def color_sample_565(tile, L, u8, v8) -> tuple:
    """在一片 L×L 的 RGB565 贴图上按 (u8, v8) 采样。

    返回 `(r5, g6, b5)`，与 `sru.core.golden.sample_patch_map_565` 在
    `patch_id >= 0` 时逐位相同（面片号由调用方选块，本函数不处理负片号）。
    读 4 个 16 位纹素、18 次乘法。
    """
    L = _check_level(L)
    t = _as_tile(tile, L)
    w = color_addr(L, u8, v8)
    return color_blend(t[w["iv0"], w["iu0"]], t[w["iv0"], w["iu1"]],
                       t[w["iv1"], w["iu0"]], t[w["iv1"], w["iu1"]],
                       w["fu"], w["fv"])


def texel_index(L, addr: dict) -> tuple:
    """把 `*_addr` 的四个块下标折成块内**行优先**线性下标（给读地址用）。

    `iv * L + iu` 是块内的纹素序号，与 `dense_maps` 的行优先存储一致。
    返回 `(i00, i10, i01, i11)`，顺序同 `*_blend` 的四个抽头。
    """
    L = _check_level(L)
    iv0, iv1 = np.asarray(addr["iv0"], np.int64), np.asarray(addr["iv1"], np.int64)
    iu0, iu1 = np.asarray(addr["iu0"], np.int64), np.asarray(addr["iu1"], np.int64)
    return (iv0 * L + iu0, iv0 * L + iu1, iv1 * L + iu0, iv1 * L + iu1)
