"""把资产的贴图排进 DDR 映像，并给出按帧统计的突发读模型（离线工具）。

DDR 一字 64 字节、字地址 25 位（`docs/spec/shell-core-interface-v0.md` 第 4 节）。
本模块做三件事：把 `asset.bake_*` 里**按等级存储的贴图块**摆成一块连续映像
（`build_image` / `read_tile`），按「一片一块、整块顺序读」的策略把一帧折算成
DDR 读命令（`frame_read_trace`），以及给出映像大小与片上缓冲需求的报表
（`image_report`）。另外给出硬件贴图装载单元的位精确定义（`LoaderModel`）：
一次请求读出目录、步长并给出信息记录与装载记录，RTL `rtl/src/tex/sru_tex_loader.sv`
以它为准。

映像布局（字偏移相对 `base`，`base` 是贴图区第一个字的地址）：

| 字偏移 | 内容 |
|---:|---|
| 0 | 面片目录：每片 16 字节、4 条一字，按面片号顺序 |
| `ceil(16P/64)` | 位移步长表：每片 4 字节 `<i4`（`asset.bake_disp_step_q16`），16 条一字 |
| `bnd_word0 = dir_words + step_words` | 边界记录表：每片 128 字节（2 个字），按面片号顺序 |
| `data_word0 = bnd_word0 + 2P` | 贴图数据：按面片号顺序，每片依次 [位移块][颜色块][alpha 块] |

边界记录的内容与 `sru/core/dispedge.py` 的 `boundary_record` 相同：4 条边的边列
样本、每条边的长度 / 方向位 / 有效位 / 步长、4 个角点的码值与步长。资产带共享边
块（`textures.disp_edge_of(asset)` 不是 `None`）时直接用它打包；不带时每片写一条
「四条边全部无效、四个角点码值 128、步长全 1」的记录，即金模型在没有共享边数据
时「边界位移恒为 0」的行为。`read_boundary` 读回一条记录。

- 三种块**各自**从字边界开始，不足补 0；规格是「一片一块」，块内行优先。
- 位移块 `Ld×Ld` 个 1 字节码值；颜色块 `Lc×Lc` 个 RGB565，每个 2 字节小端；
  alpha 块 `Lc×Lc` 个 1 字节。`format.py` 读进来的 `bake_color` 已经是 BC1 解出来
  的 RGB565（`_bc1_decode`），所以映像里直接存它，硬件不做 BC1 解码。
- 常数块不占数据区：值放在目录里（位置见下）。

目录记录（16 字节，小端）：

| 字节 | 含义 |
|---:|---|
| 0–3 | 位移块字偏移；位移常数片时**低 8 位是常数值**，其余 0 |
| 4–7 | 颜色块字偏移；颜色常数片时**低 16 位是 RGB565 常数值** |
| 8–11 | alpha 块字偏移；alpha 常数片时为 0（恒 255，不存值） |
| 12 | `disp_level_log2[3:0]`、`color_level_log2[7:4]` |
| 13 | 标志：bit0 位移常数、bit1 颜色常数、bit2 alpha 常数（照 `bake_flags`） |
| 14–15 | 保留 0 |

常数为什么放在各自的偏移字段里：三个块可以同时是常数（正式资产里就有这种片），
16 字节的记录里放不下「位移 8 位 + 颜色 16 位」两个值；而常数片的偏移字段本来
就用不到，用它当值字段后 8 种标志组合都没有歧义，记录仍是定长 16 字节，
剩下 2 字节留作扩展。常数块的「边长」按 1 处理（读一次纹素就是那个值），
目录里的等级位仍记录烘焙时的等级，供统计与调试用。
"""

from __future__ import annotations

import struct
from typing import Optional

import numpy as np

from ..core import dispedge, texfetch
from .textures import bake_bytes, disp_edge_of, level_tables

WORD_BYTES = 64          # DDR 一字
ADDR_BITS = 25           # 字地址位宽（每路 2 GiB）
CMD_MAX_WORDS = 64       # 一条读命令 1..64 字
REC_BYTES = 16           # 目录记录
STEP_BYTES = 4           # 每片位移步长
BND_BYTES = dispedge.NBYTES   # 每片边界记录

FLAG_DISP_CONST = 1
FLAG_COLOR_CONST = 2
FLAG_ALPHA_CONST = 4

KINDS = ("disp", "color", "alpha")


# ------------------------------------------------------------------ 小工具

def _align(n: int, unit: int = WORD_BYTES) -> int:
    """向上取整到 unit 的整数倍。"""
    return (int(n) + unit - 1) // unit * unit


def _words(nbytes: int) -> int:
    return _align(nbytes) // WORD_BYTES


def _patch_flags(asset, P: int) -> np.ndarray:
    f = np.asarray(getattr(asset, "bake_flags", np.zeros(0)), dtype=np.int64).reshape(-1)
    if f.size == 0:
        return np.zeros(P, dtype=np.int64)
    if f.size != P:
        raise ValueError(f"bake_flags 长度 {f.size} != 面片数 {P}")
    return f


def _default_boundary_records(P: int) -> np.ndarray:
    """没有共享边数据时每片的边界记录：四条边全无效、角点码值 128、步长全 1。

    字节布局照 `sru/core/dispedge.py` 模块头：边列 0..63、边标志 64..67、
    边步长 68..71、角点码值 72..75、角点步长 76..79，其余 0。
    """
    rec = np.zeros((P, BND_BYTES), dtype=np.uint8)
    rec[:, 68:72] = 1              # 边步长：无效边给 1
    rec[:, 72:76] = dispedge.ZERO  # 角点码值 128
    rec[:, 76:80] = 1              # 角点步长 1
    return rec


def _boundary_table(asset, P: int) -> np.ndarray:
    """整张边界记录表 `(P, 128)` uint8，按面片号顺序。"""
    de = disp_edge_of(asset)
    if de is None:
        return _default_boundary_records(P)
    rec = np.asarray(dispedge.boundary_records(de), dtype=np.uint8)
    if rec.shape != (P, BND_BYTES):
        raise ValueError(f"边界记录形状 {rec.shape} 与面片数 {P} 不符")
    return rec


# ------------------------------------------------------------------ 建映像

def build_image(asset, base: int = 0):
    """把资产的贴图排进 DDR 映像。

    返回 `(image, meta)`：`image` 是 `bytes`（长度是 64 的整数倍），`meta` 是
    字典（每片一块的偏移 / 长度 / 等级 / 标志，都是按面片号索引的数组，
    外加 `sizes` 与 `stats`）。`base` 是贴图区第一个字的字地址，目录里的偏移
    都相对它。
    """
    P = int(getattr(asset, "num_patches", len(getattr(asset, "bake_disp", []))))
    flags = _patch_flags(asset, P)
    if P == 0:
        return b"", {
            "base": int(base), "word_bytes": WORD_BYTES, "record_bytes": REC_BYTES,
            "patches": 0, "dir_words": 0, "step_words": 0, "bnd_word0": 0,
            "bnd_words": 0, "data_word0": 0,
            "words": 0, "bytes": 0,
            "disp_word": np.zeros(0, np.int64), "color_word": np.zeros(0, np.int64),
            "alpha_word": np.zeros(0, np.int64),
            "disp_len": np.zeros(0, np.int64), "color_len": np.zeros(0, np.int64),
            "alpha_len": np.zeros(0, np.int64),
            "disp_level_log2": np.zeros(0, np.int64),
            "color_level_log2": np.zeros(0, np.int64),
            "flags": np.zeros(0, np.int64), "disp_step_q16": np.zeros(0, np.int64),
            "sizes": {"dir_words": 0, "step_words": 0, "bnd_words": 0,
                      "disp_words": 0,
                      "color_words": 0, "alpha_words": 0, "total_words": 0,
                      "total_bytes": 0},
            "stats": {},
        }

    lc, ld = level_tables(asset)
    if lc.size != P or ld.size != P:
        raise ValueError(f"等级表长度 {lc.size}/{ld.size} != 面片数 {P}")
    Lc = np.left_shift(1, lc)
    Ld = np.left_shift(1, ld)
    step = np.asarray(getattr(asset, "bake_disp_step_q16", np.zeros(0)),
                      dtype=np.int64).reshape(-1)
    if step.size != P:
        step = np.zeros(P, dtype=np.int64)

    dir_bytes = _align(P * REC_BYTES)
    step_bytes = _align(P * STEP_BYTES)
    dir_words = dir_bytes // WORD_BYTES
    step_words = step_bytes // WORD_BYTES
    bnd = _boundary_table(asset, P)
    bnd_words = 2 * P                       # 每片 128 字节 = 2 个字，天然对齐
    if bnd.nbytes != bnd_words * WORD_BYTES:
        raise AssertionError("边界记录表的字数与逐片统计不一致")
    bnd_word0 = dir_words + step_words
    data_word0 = bnd_word0 + bnd_words

    # 第一遍：逐片按 [位移][颜色][alpha] 排字节偏移，每块起点对齐到字。
    off = np.full((P, 3), -1, dtype=np.int64)   # 字节偏移，-1 = 常数块
    blen = np.zeros((P, 3), dtype=np.int64)     # 块字节数（不含对齐）
    cur = data_word0 * WORD_BYTES
    for p in range(P):
        f = int(flags[p])
        if not (f & FLAG_DISP_CONST):
            off[p, 0] = cur
            blen[p, 0] = int(Ld[p]) ** 2
            cur = _align(cur + blen[p, 0])
        if not (f & FLAG_COLOR_CONST):
            off[p, 1] = cur
            blen[p, 1] = int(Lc[p]) ** 2 * 2
            cur = _align(cur + blen[p, 1])
        if not (f & FLAG_ALPHA_CONST):
            off[p, 2] = cur
            blen[p, 2] = int(Lc[p]) ** 2
            cur = _align(cur + blen[p, 2])
    total = cur

    image = bytearray(total)
    step_off = dir_bytes
    consts = {"disp": np.zeros(P, dtype=np.int64), "color": np.zeros(P, dtype=np.int64)}

    for p in range(P):
        f = int(flags[p])
        lvb = (int(ld[p]) & 0xF) | ((int(lc[p]) & 0xF) << 4)
        # 常数块的偏移字段当值字段用。
        dw = int(off[p, 0] // WORD_BYTES) if not (f & FLAG_DISP_CONST) else 0
        cw = int(off[p, 1] // WORD_BYTES) if not (f & FLAG_COLOR_CONST) else 0
        aw = int(off[p, 2] // WORD_BYTES) if not (f & FLAG_ALPHA_CONST) else 0
        dv = 0
        cv = 0
        if f & FLAG_DISP_CONST:
            d = np.asarray(asset.bake_disp[p], dtype=np.uint8).reshape(-1)
            dv = int(d[0]) & 0xFF
            dw = dv
        if f & FLAG_COLOR_CONST:
            c = np.asarray(asset.bake_color[p], dtype=np.uint16).reshape(-1)
            cv = int(c[0]) & 0xFFFF
            cw = cv
        struct.pack_into("<IIIBBBB", image, p * REC_BYTES,
                         dw, cw, aw, lvb, f, dv, 0)
        consts["disp"][p] = dv
        consts["color"][p] = cv
        if not (f & FLAG_DISP_CONST):
            d = np.ascontiguousarray(np.asarray(asset.bake_disp[p], dtype=np.uint8)
                                     .reshape(int(Ld[p]), int(Ld[p])))
            image[int(off[p, 0]):int(off[p, 0]) + d.size] = d.tobytes()
        if not (f & FLAG_COLOR_CONST):
            c = np.ascontiguousarray(np.asarray(asset.bake_color[p], dtype="<u2")
                                     .reshape(int(Lc[p]), int(Lc[p])))
            image[int(off[p, 1]):int(off[p, 1]) + c.size * 2] = c.tobytes()
        if not (f & FLAG_ALPHA_CONST):
            a = np.ascontiguousarray(np.asarray(asset.bake_alpha[p], dtype=np.uint8)
                                     .reshape(int(Lc[p]), int(Lc[p])))
            image[int(off[p, 2]):int(off[p, 2]) + a.size] = a.tobytes()

    image[step_off:step_off + 4 * P] = np.asarray(step, dtype="<i4").tobytes()
    image[bnd_word0 * WORD_BYTES:bnd_word0 * WORD_BYTES + bnd.nbytes] = bnd.tobytes()

    # ---- 统计 ----
    block_words = np.where(off >= 0, (blen + WORD_BYTES - 1) // WORD_BYTES, 0)
    disp_words = int(block_words[:, 0].sum())
    color_words = int(block_words[:, 1].sum())
    alpha_words = int(block_words[:, 2].sum())
    data_words = disp_words + color_words + alpha_words
    total_words = data_word0 + data_words
    if total_words != total // WORD_BYTES:
        raise AssertionError("映像字数与逐片统计不一致")

    stored = {"disp": int(blen[:, 0].sum()), "color": int(blen[:, 1].sum()),
              "alpha": int(blen[:, 2].sum())}
    saved_bake = bake_bytes(asset)
    pad_bytes = int((block_words * WORD_BYTES).sum()) - sum(stored.values())
    bc1_extra = stored["color"] - int(saved_bake["color"])
    meta = {
        "base": int(base),
        "word_bytes": WORD_BYTES,
        "record_bytes": REC_BYTES,
        "patches": P,
        "dir_words": dir_words,
        "step_words": step_words,
        "bnd_word0": bnd_word0,
        "bnd_words": bnd_words,
        "data_word0": data_word0,
        "words": total_words,
        "bytes": total,
        "disp_word": np.where(off[:, 0] >= 0, off[:, 0] // WORD_BYTES, 0),
        "color_word": np.where(off[:, 1] >= 0, off[:, 1] // WORD_BYTES, 0),
        "alpha_word": np.where(off[:, 2] >= 0, off[:, 2] // WORD_BYTES, 0),
        "disp_off": off[:, 0].copy(),
        "color_off": off[:, 1].copy(),
        "alpha_off": off[:, 2].copy(),
        "disp_len": blen[:, 0].copy(),
        "color_len": blen[:, 1].copy(),
        "alpha_len": blen[:, 2].copy(),
        "disp_level_log2": ld.astype(np.int64),
        "color_level_log2": lc.astype(np.int64),
        "flags": flags.astype(np.int64),
        "disp_const": consts["disp"],
        "color_const": consts["color"],
        "disp_step_q16": step.astype(np.int64),
        "sizes": {
            "dir_words": dir_words, "step_words": step_words,
            "bnd_words": bnd_words,
            "disp_words": disp_words, "color_words": color_words,
            "alpha_words": alpha_words, "data_words": data_words,
            "total_words": total_words, "total_bytes": total,
        },
        "stats": {
            "bake": saved_bake,
            "stored_bytes": stored,
            "align_pad_bytes": pad_bytes,
            "bc1_expand_bytes": bc1_extra,
            "dir_bytes": dir_bytes,
            "step_bytes": step_bytes,
            "bnd_bytes": bnd.nbytes,
            "total_bytes": total,
            "total_mb": total / 1e6,
        },
    }
    return bytes(image), meta


def image_report(meta: dict) -> dict:
    """映像的大小报表（字数、MB、与 `bake_bytes` 的差）。"""
    s = dict(meta["sizes"])
    st = meta["stats"]
    wb = meta["word_bytes"]
    return {
        "patches": meta["patches"],
        "dir_words": s["dir_words"], "dir_bytes": s["dir_words"] * wb,
        "step_words": s["step_words"], "step_bytes": s["step_words"] * wb,
        "bnd_words": s["bnd_words"], "bnd_bytes": s["bnd_words"] * wb,
        "disp_words": s["disp_words"], "disp_bytes": s["disp_words"] * wb,
        "color_words": s["color_words"], "color_bytes": s["color_words"] * wb,
        "alpha_words": s["alpha_words"], "alpha_bytes": s["alpha_words"] * wb,
        "total_words": s["total_words"], "total_bytes": s["total_bytes"],
        "total_mb": st["total_mb"],
        "bake_bytes": st["bake"],
        "stored_bytes": st["stored_bytes"],
        "align_pad_bytes": st["align_pad_bytes"],
        "bc1_expand_bytes": st["bc1_expand_bytes"],
    }


# ------------------------------------------------------------------ 读回

def read_tile(image: bytes, meta: dict, patch: int, kind: str):
    """从映像里读回一块：`(tile, L)`，常数块返回 1×1 的块与 L = 1。

    `tile` 的 dtype：位移与 alpha 是 `uint8`，颜色是 `<u2`（RGB565）。
    """
    if kind not in KINDS:
        raise ValueError(f"未知块类型 {kind!r}")
    p = int(patch)
    P = int(meta["patches"])
    if not 0 <= p < P:
        raise IndexError(f"面片号越界 {p} / {P}")
    # 从映像里的目录记录解码，而不是从 meta 的数组（测的是实际字节）。
    _dw, _cw, _aw, _lvb, f, _dv, _res = struct.unpack_from(
        "<IIIBBBB", image, p * REC_BYTES)
    if kind == "disp":
        if f & FLAG_DISP_CONST:
            return np.full((1, 1), _dw & 0xFF, np.uint8), 1
        L = 1 << int(meta["disp_level_log2"][p])
        off = int(meta["disp_off"][p])
        t = np.frombuffer(image, dtype=np.uint8, count=L * L, offset=off)
        return t.reshape(L, L).copy(), L
    if kind == "color":
        if f & FLAG_COLOR_CONST:
            return np.full((1, 1), _cw & 0xFFFF, np.uint16), 1
        L = 1 << int(meta["color_level_log2"][p])
        off = int(meta["color_off"][p])
        t = np.frombuffer(image, dtype="<u2", count=L * L, offset=off)
        return t.reshape(L, L).copy(), L
    if f & FLAG_ALPHA_CONST:
        return np.full((1, 1), 255, np.uint8), 1
    L = 1 << int(meta["color_level_log2"][p])
    off = int(meta["alpha_off"][p])
    t = np.frombuffer(image, dtype=np.uint8, count=L * L, offset=off)
    return t.reshape(L, L).copy(), L


def read_step_q16(image: bytes, meta: dict, patch: int) -> int:
    """读回一片的位移步长（`bake_disp_step_q16`）。"""
    p = int(patch)
    off = int(meta["dir_words"]) * int(meta["word_bytes"]) + 4 * p
    return int(np.frombuffer(image, dtype="<i4", count=1, offset=off)[0])


def read_boundary(image: bytes, meta: dict, patch: int) -> bytes:
    """读回一片的 128 字节边界记录（布局见 `sru/core/dispedge.py` 模块头）。"""
    p = int(patch)
    P = int(meta["patches"])
    if not 0 <= p < P:
        raise IndexError(f"面片号越界 {p} / {P}")
    off = int(meta["bnd_word0"]) * int(meta["word_bytes"]) + BND_BYTES * p
    return bytes(image[off:off + BND_BYTES])


# ------------------------------------------------------------------ 突发读模型

def _merge_runs(words: np.ndarray, base_word: int) -> list:
    """把升序、去重后的字地址合并成连续突发（每条最多 64 字）。"""
    ws = np.unique(np.asarray(words, dtype=np.int64))
    out = []
    i = 0
    n = int(ws.size)
    while i < n:
        start = int(ws[i])
        prev = start
        i += 1
        while i < n and int(ws[i]) == prev + 1 and (prev + 1 - start) < CMD_MAX_WORDS:
            prev = int(ws[i])
            i += 1
        out.append((base_word + start, prev - start + 1))
    return out


def _block_cmds(addr_word: int, n_words: int) -> list:
    """一块内的连续字：每条最多 64 字，跨块不合并。"""
    out = []
    while n_words > 0:
        n = min(int(n_words), CMD_MAX_WORDS)
        out.append((int(addr_word), n))
        addr_word += n
        n_words -= n
    return out


def _sampled_words(meta: dict, kind: str, patch, a, b) -> int:
    """实际采样碰到的字数（按面片去重）：4 个抽头各落到哪个字。

    常数块不读数据区（值在目录里），不计字。
    """
    patch = np.asarray(patch, dtype=np.int64).reshape(-1)
    a = np.asarray(a, dtype=np.int64).reshape(-1)
    b = np.asarray(b, dtype=np.int64).reshape(-1)
    if patch.size == 0:
        return 0
    f = np.asarray(meta["flags"], dtype=np.int64)[patch]
    const_bit = {"disp": FLAG_DISP_CONST, "color": FLAG_COLOR_CONST,
                 "alpha": FLAG_ALPHA_CONST}[kind]
    level = meta["disp_level_log2"] if kind == "disp" else meta["color_level_log2"]
    level = np.asarray(level, dtype=np.int64)[patch]
    base_off = np.asarray(meta[kind + "_off"], dtype=np.int64)[patch]
    bpp = 2 if kind == "color" else 1
    keys = []
    for lv in np.unique(level):
        sel = np.nonzero((level == lv) & ((f & const_bit) == 0))[0]
        if sel.size == 0:
            continue
        L = 1 << int(lv)
        if kind == "disp":
            w = texfetch.disp_addr(L, a[sel], b[sel])
        elif kind == "alpha":
            w = texfetch.alpha_addr(L, a[sel], b[sel])
        else:
            w = texfetch.color_addr(L, a[sel], b[sel])
        i00, i10, i01, i11 = texfetch.texel_index(L, w)
        base_word = (base_off[sel] >> 6).astype(np.int64)
        pp = patch[sel]
        for t in (i00, i10, i01, i11):
            word = base_word + ((t * bpp) >> 6)
            keys.append((pp << 32) | word)
    if not keys:
        return 0
    return int(np.unique(np.concatenate(keys)).size)


def frame_read_trace(meta: dict, patches, samples: Optional[dict] = None, *,
                     fps: float = 60.0, ddr_bytes_per_s: float = 34.1e9) -> dict:
    """一帧的贴图读命令序列与统计。

    `patches`：本帧处理到的**原始面片号**，按处理顺序（`prep.subs` 里 `orig`
    第一次出现的顺序）；只出现一次即可。
    `samples`：可选，实际采样的输入，用来算「只读碰到的字」的下界：
    `{'disp': (patch, u_q16, v_q16), 'alpha': (patch, u_q16, v_q16),
    'color': (patch, u8, v8)}`。

    策略（最简单、可直接实现）：
    - 目录：按面片顺序读被处理面片所在的那个 64 字节字（4 条记录一字），同一个
      字只读一次，相邻字合并成连续突发；步长表同理（16 条一字）。
    - 边界记录：要位移的面片各读一条两字的命令（每片 2 个字，不做合并）；排在该片
      的贴图块之前。
    - 位移：每个被处理的面片在**面片设置**时整块读一次（切分时边到边用，
      顶点采样顺序行优先，与块内行优先一致）。
    - 颜色 / alpha：每个被处理的面片在片段访问前整块读一次，进片上缓冲后随机采样。
    - 常数块不读：值在目录记录里。
    - 每块内的字连续合并，一条命令最多 64 字；**跨块不合并**。
    """
    base = int(meta["base"])
    patches = np.asarray(patches, dtype=np.int64).reshape(-1)
    if patches.size:
        # 去重、保留第一次出现的顺序（面片设置顺序）；目录/步长表只看集合。
        _, first = np.unique(patches, return_index=True)
        patches = patches[np.sort(first)]

    cmds = []            # (addr, len, kind, patch)
    # 目录与步长表
    if patches.size:
        cmds += [(a, n, "dir", -1) for a, n in
                 _merge_runs(patches >> 2, base)]
        cmds += [(a, n, "step", -1) for a, n in
                 _merge_runs(int(meta["dir_words"]) + (patches >> 4), base)]
    # 每片的边界记录（要位移的面片各一条两字命令）与三个块
    for p in patches:
        p = int(p)
        cmds.append((base + int(meta["bnd_word0"]) + 2 * p, 1, "bnd", p))
        f = int(meta["flags"][p])
        for kind, bit in (("disp", FLAG_DISP_CONST), ("color", FLAG_COLOR_CONST),
                          ("alpha", FLAG_ALPHA_CONST)):
            if f & bit:
                continue
            off = int(meta[kind + "_off"][p])
            nbytes = int(meta[kind + "_len"][p])
            word = off // meta["word_bytes"]
            cmds += [(base + a, n, kind, p) for a, n in
                     _block_cmds(word, _words(nbytes))]

    names = ("disp", "color", "alpha", "dir", "step", "bnd")
    kind_of = {name: i for i, name in enumerate(names)}
    addr = np.array([c[0] for c in cmds], dtype=np.int64)
    length = np.array([c[1] for c in cmds], dtype=np.int64)
    kind = np.array([kind_of[c[2]] for c in cmds], dtype=np.int8)
    pids = np.array([c[3] for c in cmds], dtype=np.int64)

    per_kind = {}
    for k, name in enumerate(names):
        sel = kind == k
        per_kind[name] = {
            "commands": int(sel.sum()),
            "words": int(length[sel].sum()),
            "bytes": int(length[sel].sum()) * int(meta["word_bytes"]),
        }
    total_words = int(length.sum())
    total_bytes = total_words * int(meta["word_bytes"])

    hist = {"1": 0, "2-7": 0, "8-63": 0, "64": 0}
    for n in length.tolist():
        if n == 1:
            hist["1"] += 1
        elif n <= 7:
            hist["2-7"] += 1
        elif n < 64:
            hist["8-63"] += 1
        else:
            hist["64"] += 1

    out = {
        "patches": int(patches.size),
        "commands": int(addr.size),
        "words": total_words,
        "bytes": total_bytes,
        "cmd_addr": addr, "cmd_len": length, "cmd_kind": kind, "cmd_patch": pids,
        "kind_names": names,
        "per_kind": per_kind,
        "burst_hist": hist,
        "mb_per_s": total_bytes * float(fps) / 1e6,
        "pct_of_ddr": total_bytes * float(fps) / float(ddr_bytes_per_s) * 100.0,
        "buffer_bytes": {
            "disp": int(np.max(meta["disp_len"])) if meta["patches"] else 0,
            "color": int(np.max(meta["color_len"])) if meta["patches"] else 0,
            "alpha": int(np.max(meta["alpha_len"])) if meta["patches"] else 0,
        },
        "buffer_bytes_level6": {"disp": 64 * 64, "color": 64 * 64 * 2,
                                "alpha": 64 * 64},
    }
    if samples:
        low = {}
        for k in KINDS:
            if k not in samples:
                continue
            pa, a, b = samples[k]
            low[k] = _sampled_words(meta, k, pa, a, b)
        low_words = int(sum(low.values()))
        whole = sum(int(per_kind[k]["words"]) for k in KINDS)
        out["touch"] = {
            "per_kind_words": low,
            "words": low_words,
            "bytes": low_words * int(meta["word_bytes"]),
            "whole_block_words": whole,
            "ratio": (low_words / whole) if whole else 0.0,
        }
    return out


# ------------------------------------------------------------------ 装载单元模型

def _signed32(v: int) -> int:
    """32 位二进制补码 → Python 有符号整数。"""
    v = int(v) & 0xFFFFFFFF
    return v - (1 << 32) if v & 0x80000000 else v


class LoaderModel:
    """贴图装载单元的位精确定义（RTL `sru_tex_loader` 照它实现）。

    一次 `load` 对应硬件处理一个面片请求：先从 DDR 读面片目录字（4 条记录一字，
    字地址 `base + (patch >> 2)`），需要位移时再读步长字（16 条一字，字地址
    `base + dir_words + (patch >> 4)`）和这一片的边界记录（两个字，字地址
    `base + bnd_word0 + 2*patch`），然后输出一条面片贴图信息记录，最后按
    [边界记录][位移][颜色][alpha] 的顺序输出被请求的块。目录字与步长字各缓存
    一个字：下一次请求的字地址与缓存相同就不发读命令；`reset_frame()` 让两个缓存
    失效（硬件上是 `frame_start`）。边界记录不缓存，每片都读。

    目录记录按模块头的字节布局从 512 位字里切出来（字节 0 是 [7:0]，小端），
    不走 `read_tile`。信息记录里的等级是**有效等级**：常数块的等级记 0，非常数
    块照目录里的等级。`disp_lvl` 供位移块、`color_lvl` 供颜色块、`alpha_lvl`
    供 alpha 块；颜色与 alpha 共用目录里的颜色等级字段，但两个常数标志独立。
    步长只在请求位移时读，否则信息里的步长是 0。

    边界记录：请求位移时读 `(base + bnd_word0 + 2*patch, 1)`（两个字的命令），
    两个字各输出一条装载记录 `kind = 3`、`word = 0 / 1`、`last` 在第二条为 1；
    `done` 仍随这次请求的最后一条贴图块记录或信息记录带出。

    贴图块：非常数块从目录里的字偏移开始读
    `ceil(L*L*每纹素字节数 / 64)` 个字，一条命令最多 64 字（等级 6 的颜色块是
    128 字，分两条），每个字输出一条装载记录。常数块不读 DDR，合成一条
    `word = 0`、`last = 1` 的记录，最低一个纹素是常数值（位移取位移偏移字段的低
    8 位、颜色取颜色偏移字段的低 16 位、alpha 恒 255），其余位 0。

    返回的字典：

    - `cmds`：发出的读命令 `[(字地址, 字数 - 1), ...]`，按发出顺序；
    - `info`：信息记录（`patch`、`disp_lvl`、`color_lvl`、`alpha_lvl`、`flags`、
      `step_q16`、`done`）；
    - `loads`：装载记录（`kind`、`word`、`data`、`last`、`done`），`kind` 与
      `sru_tex_sample` 的 `KIND` 相同：0 位移、1 alpha、2 颜色、3 边界记录；
    - `done`：本次请求结束的标记（随最后一条装载记录或信息记录带出）。
    """

    def __init__(self, image: bytes, meta: dict):
        self.image = bytes(image)
        self.meta = meta
        self.base = int(meta["base"])
        self.dir_words = int(meta["dir_words"])
        self.bnd_word0 = int(meta["bnd_word0"])
        self.word_bytes = int(meta.get("word_bytes", WORD_BYTES))
        self.words = int(meta["words"])
        self.patches = int(meta["patches"])
        if self.word_bytes != WORD_BYTES:
            raise ValueError(f"字宽 {self.word_bytes} != {WORD_BYTES}")
        if len(self.image) != self.words * WORD_BYTES:
            raise ValueError(f"映像 {len(self.image)} 字节与 {self.words} 字不符")
        self.reset_frame()

    def reset_frame(self) -> None:
        """帧开始：两个字缓存置无效。"""
        self._dir_addr = -1
        self._dir_word = 0
        self._step_addr = -1
        self._step_word = 0

    def _read_word(self, addr: int) -> int:
        off = (int(addr) - self.base) * WORD_BYTES
        if off < 0 or off + WORD_BYTES > len(self.image):
            raise IndexError(f"字地址 {addr} 在映像外（base={self.base}，"
                             f"{self.words} 字）")
        return int.from_bytes(self.image[off:off + WORD_BYTES], "little")

    def load(self, patch: int, want_disp: bool = False, want_color: bool = False,
             want_alpha: bool = False) -> dict:
        """一个请求：返回这次应当发出的命令、信息记录与装载记录。"""
        p = int(patch)
        if not 0 <= p < self.patches:
            raise IndexError(f"面片号越界 {p} / {self.patches}")
        cmds: list = []

        # 1) 目录字（每拍 4 条记录）。
        dir_addr = self.base + (p >> 2)
        if dir_addr != self._dir_addr:
            self._dir_word = self._read_word(dir_addr)
            self._dir_addr = dir_addr
            cmds.append((dir_addr, 0))
        rec = self._dir_word
        sh = (p & 3) * 128
        disp_field = (rec >> sh) & 0xFFFFFFFF
        color_field = (rec >> (sh + 32)) & 0xFFFFFFFF
        alpha_field = (rec >> (sh + 64)) & 0xFFFFFFFF
        lvb = (rec >> (sh + 96)) & 0xFF
        flags = (rec >> (sh + 104)) & 0x7
        disp_lvl_raw = lvb & 0xF
        color_lvl_raw = (lvb >> 4) & 0xF

        # 2) 步长字（每拍 16 条记录），只有要位移时才读。
        if want_disp:
            step_addr = self.base + self.dir_words + (p >> 4)
            if step_addr != self._step_addr:
                self._step_word = self._read_word(step_addr)
                self._step_addr = step_addr
                cmds.append((step_addr, 0))
            step_q16 = _signed32((self._step_word >> ((p & 15) * 32)) & 0xFFFFFFFF)
        else:
            step_q16 = 0

        disp_const = bool(flags & FLAG_DISP_CONST)
        color_const = bool(flags & FLAG_COLOR_CONST)
        alpha_const = bool(flags & FLAG_ALPHA_CONST)
        disp_lvl = 0 if disp_const else (disp_lvl_raw & 0x7)
        color_lvl = 0 if color_const else (color_lvl_raw & 0x7)
        alpha_lvl = 0 if alpha_const else (color_lvl_raw & 0x7)

        # 3) 面片贴图信息。
        info = {
            "patch": p,
            "disp_lvl": int(disp_lvl),
            "color_lvl": int(color_lvl),
            "alpha_lvl": int(alpha_lvl),
            "flags": int(flags),
            "step_q16": int(step_q16),
            "done": False,
        }

        # 4) 边界记录：要位移时每片都读两个字（不缓存），kind = 3。
        loads: list = []
        if want_disp:
            bnd_addr = self.base + self.bnd_word0 + 2 * p
            cmds.append((bnd_addr, 1))
            for w in range(2):
                loads.append({"kind": 3, "word": w,
                              "data": self._read_word(bnd_addr + w),
                              "last": int(w == 1), "done": 0})

        # 5) 贴图块：位移、颜色、alpha 里被要的那些。
        order = []
        if want_disp:
            order.append(0)
        if want_color:
            order.append(1)
        if want_alpha:
            order.append(2)
        last_bidx = order[-1] if order else -1
        if not order:
            info["done"] = True
        for bidx in order:
            if bidx == 0:
                is_const, field, lvl = disp_const, disp_field, disp_lvl_raw & 0x7
                kind, bpp, cval = 0, 1, disp_field & 0xFF
            elif bidx == 1:
                is_const, field, lvl = color_const, color_field, color_lvl_raw & 0x7
                kind, bpp, cval = 2, 2, color_field & 0xFFFF
            else:
                is_const, field, lvl = alpha_const, alpha_field, alpha_lvl
                kind, bpp, cval = 1, 1, 0xFF
            blk_done = (bidx == last_bidx)
            if is_const:
                loads.append({"kind": kind, "word": 0, "data": int(cval),
                              "last": 1, "done": int(blk_done)})
                continue
            nbytes = (1 << (2 * lvl)) * bpp
            nwords = (nbytes + 63) // 64
            addr0 = self.base + int(field)
            for s in range(0, nwords, CMD_MAX_WORDS):
                n = min(CMD_MAX_WORDS, nwords - s)
                cmds.append((addr0 + s, n - 1))
            for w in range(nwords):
                loads.append({
                    "kind": kind, "word": w,
                    "data": self._read_word(addr0 + w),
                    "last": int(w == nwords - 1),
                    "done": int(w == nwords - 1 and blk_done),
                })

        done = bool(info["done"] or (loads and loads[-1]["done"]))
        return {"cmds": cmds, "info": info, "loads": loads, "done": done}
