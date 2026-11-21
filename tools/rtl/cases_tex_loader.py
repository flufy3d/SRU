#!/usr/bin/env python
"""贴图装载单元 `sru_tex_loader` 的仿真用例。

三个用例：

- `tex_loader_synth`：手工构造的小假资产（`_SynthAsset`，64 片）**带共享边数据**：
  位移与颜色等级 0..6 都出现，三种常数标志的 8 种组合都出现，`base` 取非零值。
  默认 400 个请求：面片号随机，并固定插入连续相同的、同一目录字里相邻的、跨目录字
  的请求；三路 `want` 随机（含全 0），中间插几次 `frame_start`。等级 6 的颜色块
  （128 字、两条命令）与等级 6 的位移块（64 字）都有专门的请求。
- `tex_loader_synth_noedge`：同一个假资产但不带共享边数据：每片的边界记录是
  「四条边全无效、角点码值 128、步长全 1」，验证这条缺省路径。
- `tex_loader_asset`：正式资产 `tmp/m41_shade.sru`，映像 `build_image(asset, base=0)`，
  边界记录用它的共享边数据。默认 300 个请求：一段连续的面片号（模拟按片顺序）
  加一些随机的；`want_disp = want_color = 1`、`want_alpha = 0`。资产不在时导出报清楚的错。

期望值全部来自 `sru.asset.ddrimage.LoaderModel`（硬件照它实现）：读命令序列、
信息记录、装载记录。映像按 512 位字写成 `img` 流，测试平台把它读进 512 位宽的
存储器；`cfg` 流给 `base`、`dir_words` 与边界记录表第一个字的绝对地址
`bnd_base`；`in` 流里 `start = 1` 的记录是 `frame_start`（单拍清缓存）。

跑法：

    python -m tools.rtl_sim tex_loader_synth
    python -m tools.rtl_sim tex_loader_synth --seed 7 --bp 70
    python -m tools.rtl_sim tex_loader_synth --bp 0
    python -m tools.rtl_sim tex_loader_synth_noedge
    python -m tools.rtl_sim tex_loader_asset
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tools.rtl.cases import CASES, Case, Stream
from tools.rtl.vec import Field

REPO = Path(__file__).resolve().parents[2]
ASSET = REPO / "tmp" / "m41_shade.sru"

SYNTH_PATCHES = 64                # 8 种标志组合 × 8 组等级
SYNTH_BASE = 0x2400               # 非零字地址
SYNTH_SEED = 20261121

CFG_FIELDS = [
    Field("base", 25, False),
    Field("dir_words", 25, False),
    Field("bnd_base", 25, False),      # 边界记录表第一个字的绝对地址
]

IMG_FIELDS = [
    Field("data", 512, False),
]

IN_FIELDS = [
    Field("start", 1, False),
    Field("patch", 14, False),
    Field("want_disp", 1, False),
    Field("want_color", 1, False),
    Field("want_alpha", 1, False),
]

CMD_FIELDS = [
    Field("addr", 25, False),
    Field("len", 7, False),        # 字数减 1
]

INFO_FIELDS = [
    Field("patch", 14, False),
    Field("disp_lvl", 3, False),
    Field("color_lvl", 3, False),
    Field("alpha_lvl", 3, False),
    Field("flags", 3, False),
    Field("step_q16", 32, True),
    Field("done", 1, False),
]

LD_FIELDS = [
    Field("kind", 2, False),       # 0 位移、1 alpha、2 颜色、3 边界记录
    Field("word", 7, False),
    Field("data", 512, False),
    Field("last", 1, False),
    Field("done", 1, False),
]

_SOURCES = [
    "rtl/src/tex/sru_tex_loader.sv",
    "rtl/tb/common/tb_clkrst.sv",
    "rtl/tb/common/vec_source.sv",
    "rtl/tb/common/vec_sink.sv",
    "rtl/tb/tex/tb_tex_loader.sv",
]

_SRC_CFG = ("sru.asset.ddrimage.build_image(..., base=...)[1] 的 base / dir_words / "
            "base + bnd_word0")
_SRC_IMG = "sru.asset.ddrimage.build_image 的映像按 512 位字拆开"
_SRC_IN = "tools.rtl.cases_tex_loader（合成请求 / 正式资产按片顺序 + 随机）"
_SRC_CMD = "sru.asset.ddrimage.LoaderModel.load 的 cmds"
_SRC_INFO = "sru.asset.ddrimage.LoaderModel.load 的 info"
_SRC_LD = "sru.asset.ddrimage.LoaderModel.load 的 loads"


# --------------------------------------------------------------------------- 假资产

def _synth_disp_edge(seed: int = SYNTH_SEED):
    """假资产的共享边块（字段同 `sru/core/dispedge.py`，值随机）。

    边列长度 1/2/4/8/16 都出现；边号有负数（无共享边）和被钉住的边（无效），
    所以每片的四条边里有有效的、也有走「128 / 步长 1」的。
    """
    rng = np.random.default_rng(int(seed) ^ 0x5BD1E995)
    P = SYNTH_PATCHES
    n_edges = 3 * P
    edge_len = np.array([1, 2, 4, 8, 16], dtype=np.int64)[
        rng.integers(0, 5, n_edges)]
    eid = rng.integers(0, n_edges, (P, 4), dtype=np.int64)
    eid[rng.integers(0, 2, (P, 4)) == 0] = -1          # 约一半的边没有共享边
    pinned = rng.integers(0, 16, (P, 4)) == 0          # 少量钉住的边
    vid = np.arange(4 * P, dtype=np.int64).reshape(P, 4)
    return {
        "patch_edge_id": eid,
        "patch_edge_flip": rng.integers(0, 2, (P, 4)) == 1,
        "patch_edge_pinned": pinned,
        "patch_corner_vid": vid,
        "edge_cols": rng.integers(0, 256, (n_edges, 16), dtype=np.uint8),
        "edge_len": edge_len,
        "edge_step_q16": rng.integers(1, 5, n_edges, dtype=np.int64),
        "vert_disp": rng.integers(0, 256, 4 * P, dtype=np.uint8),
        "vert_step_q16": rng.integers(1, 3, 4 * P, dtype=np.int64),
    }


class _SynthAsset:
    """64 片的小假资产：等级 0..6、8 种常数标志组合都有。

    `flags = p % 8`，位移等级 `p % 7`，颜色等级 `(p // 3) % 7`。常数块按
    `tests/test_texfetch.py::FakeAsset` 的办法填成常数值（位移取低 8 位、颜色取
    低 16 位、alpha 恒 255），`build_image` 把值放进目录字段。
    `shared_edge=False` 时没有 `disp_edge`（边界记录走缺省的全无效记录）。
    """

    def __init__(self, seed: int = SYNTH_SEED, shared_edge: bool = True):
        rng = np.random.default_rng(seed)
        p = np.arange(SYNTH_PATCHES, dtype=np.int64)
        self.num_patches = SYNTH_PATCHES
        self.bake_disp_level_log2 = (p % 7).astype(np.uint8)
        self.bake_level_log2 = ((p // 3) % 7).astype(np.uint8)
        self.bake_flags = (p % 8).astype(np.uint8)
        step = rng.integers(-(1 << 31), 1 << 31, SYNTH_PATCHES, dtype=np.int64)
        step[:6] = np.array([0, 1, -1, (1 << 31) - 1, -(1 << 31), 12345],
                            dtype=np.int64)
        self.bake_disp_step_q16 = step.astype(np.int32)
        self.bake_disp = []
        self.bake_color = []
        self.bake_alpha = []
        for q in range(SYNTH_PATCHES):
            f = int(self.bake_flags[q])
            Ld = 1 << int(self.bake_disp_level_log2[q])
            Lc = 1 << int(self.bake_level_log2[q])
            dv = int(rng.integers(0, 256))
            cv = int(rng.integers(0, 1 << 16))
            self.bake_disp.append(
                (np.full(Ld * Ld, dv, np.uint8) if (f & 1) else
                 rng.integers(0, 256, Ld * Ld, dtype=np.uint8)).reshape(Ld, Ld))
            self.bake_color.append(
                (np.full(Lc * Lc, cv, np.uint16) if (f & 2) else
                 rng.integers(0, 1 << 16, Lc * Lc, dtype=np.uint16)).reshape(Lc, Lc))
            self.bake_alpha.append(
                (np.full(Lc * Lc, 255, np.uint8) if (f & 4) else
                 rng.integers(0, 256, Lc * Lc, dtype=np.uint8)).reshape(Lc, Lc))
        self.bake_color_mode = 1
        if shared_edge:
            self.disp_edge = _synth_disp_edge(seed)

    def level_log2_tables(self):
        return self.bake_level_log2, self.bake_disp_level_log2


def synth_image(base: int = SYNTH_BASE, shared_edge: bool = True):
    """假资产的映像与 meta（同一个资产可在多个用例里复用）。"""
    from sru.asset.ddrimage import build_image

    asset = _SynthAsset(shared_edge=shared_edge)
    image, meta = build_image(asset, base=int(base))
    return asset, image, meta


# --------------------------------------------------------------------------- 请求

def synth_events(n: int, seed: int):
    """合成请求事件：[(start, patch, wd, wc, wa), ...]，start = 1 是 frame_start。"""
    if n < 0:
        raise ValueError(f"请求数不能为负：{n}")
    rng = np.random.default_rng(int(seed))
    P = SYNTH_PATCHES

    # 固定前缀：三个 want 的 8 种组合各至少一次、连续相同、同一目录字、跨目录字、
    # 等级 6 的颜色 / 位移块，以及「颜色常数、alpha 非常数」和「颜色非常数、
    # alpha 常数」两种片（两者的 color_lvl / alpha_lvl 不一样）。
    forced = [
        (0, 0, 0, 0, 0),          # want 全 0，只读目录
        (0, 0, 1, 1, 1),
        (0, 0, 1, 1, 1),          # 连续相同面片（目录 / 步长都命中）
        (0, 5, 1, 0, 0),          # 只要位移
        (0, 6, 0, 1, 0),          # 5..7 同一目录字；只要颜色
        (0, 7, 1, 1, 0),
        (0, 8, 0, 0, 1),          # 跨到下一个目录字
        (0, 40, 1, 0, 1),
        (0, 11, 0, 1, 1),         # 颜色常数、alpha 非常数（color_lvl 0 / alpha_lvl 3）
        (0, 40, 1, 1, 1),         # 等级 6 颜色块：128 字，两条命令
        (0, 48, 1, 1, 0),         # 等级 6 位移块：64 字
        (0, 3, 1, 0, 0),
        (0, 12, 0, 1, 1),         # 颜色非常数、alpha 常数（color_lvl 4 / alpha_lvl 0）
    ]
    reqs = list(forced[:n])
    prev = forced[min(len(forced), n) - 1][1] if n else 0
    while len(reqs) < n:
        i = len(reqs)
        mode = int(rng.integers(0, 5))
        if mode == 0:
            patch = prev                               # 连续相同
        elif mode in (1, 2):
            patch = (prev + int(rng.integers(-3, 4))) % P   # 相邻（含同字 / 跨字）
        else:
            patch = int(rng.integers(0, P))
        wants = int(rng.integers(0, 8))
        if i % 53 == 0:
            wants = 0                                  # 周期性再插一个全 0
        reqs.append((0, patch, wants & 1, (wants >> 1) & 1, (wants >> 2) & 1))
        prev = patch

    # 中间插几次 frame_start（在请求之间；清缓存后紧接着的请求必然要重新读目录）。
    starts = {max(1, n // 4), max(1, n // 2), max(1, (3 * n) // 4)}
    events = []
    for i, r in enumerate(reqs):
        if i in starts:
            events.append((1, 0, 0, 0, 0))
        events.append(r)
    return events


# --------------------------------------------------------------------------- 导出

def _image_words(image: bytes) -> np.ndarray:
    """映像按 512 位字拆成 Python 整数（小端），给 img 流用。"""
    n = len(image) // 64
    out = np.empty(n, dtype=object)
    for i in range(n):
        out[i] = int.from_bytes(image[64 * i:64 * (i + 1)], "little")
    return out


def _pack_events(events, model):
    """按事件顺序跑模型，返回三路期望列与统计。"""
    cmd_addr = []
    cmd_len = []
    info = {k: [] for k in ("patch", "disp_lvl", "color_lvl", "alpha_lvl",
                            "flags", "step_q16", "done")}
    ld = {k: [] for k in ("kind", "word", "data", "last", "done")}
    n_requests = 0
    n_starts = 0
    n_words = 0
    for start, patch, wd, wc, wa in events:
        if start:
            model.reset_frame()
            n_starts += 1
            continue
        out = model.load(int(patch), bool(wd), bool(wc), bool(wa))
        n_requests += 1
        for addr, length in out["cmds"]:
            cmd_addr.append(int(addr))
            cmd_len.append(int(length))
            n_words += int(length) + 1
        for key in info:
            info[key].append(out["info"][key])
        for rec in out["loads"]:
            for key in ld:
                ld[key].append(rec[key])
    cmd_cols = {"addr": np.array(cmd_addr, dtype=np.int64),
                "len": np.array(cmd_len, dtype=np.int64)}
    info_cols = {k: np.array(v, dtype=np.int64) for k, v in info.items()}
    ld_cols = {
        "kind": np.array(ld["kind"], dtype=np.int64),
        "word": np.array(ld["word"], dtype=np.int64),
        "data": np.array(ld["data"], dtype=object),
        "last": np.array(ld["last"], dtype=np.int64),
        "done": np.array(ld["done"], dtype=np.int64),
    }
    stats = {"requests": n_requests, "starts": n_starts,
             "cmds": len(cmd_addr), "words": n_words,
             "loads": len(ld_cols["kind"])}
    return cmd_cols, info_cols, ld_cols, stats


def _streams(base: int, dir_words: int, bnd_base: int, image: bytes, events,
             model, label: str):
    cmd_cols, info_cols, ld_cols, st = _pack_events(events, model)
    ins = [
        Stream(arg="cfg", fields=list(CFG_FIELDS),
               columns={"base": np.array([base], dtype=np.int64),
                        "dir_words": np.array([dir_words], dtype=np.int64),
                        "bnd_base": np.array([bnd_base], dtype=np.int64)},
               source=_SRC_CFG),
        Stream(arg="img", fields=list(IMG_FIELDS),
               columns={"data": _image_words(image)}, source=_SRC_IMG),
        Stream(arg="in", fields=list(IN_FIELDS),
               columns={
                   "start": np.array([e[0] for e in events], dtype=np.int64),
                   "patch": np.array([e[1] for e in events], dtype=np.int64),
                   "want_disp": np.array([e[2] for e in events], dtype=np.int64),
                   "want_color": np.array([e[3] for e in events], dtype=np.int64),
                   "want_alpha": np.array([e[4] for e in events], dtype=np.int64),
               },
               source=_SRC_IN),
    ]
    exps = [
        Stream(arg="cmd", fields=list(CMD_FIELDS), columns=cmd_cols,
               source=_SRC_CMD, mode="ordered"),
        Stream(arg="info", fields=list(INFO_FIELDS), columns=info_cols,
               source=_SRC_INFO, mode="ordered"),
        Stream(arg="ld", fields=list(LD_FIELDS), columns=ld_cols,
               source=_SRC_LD, mode="ordered"),
    ]
    print(f"{label} 向量：{st['requests']} 个请求、{st['starts']} 次 frame_start、"
          f"读命令 {st['cmds']} 条（{st['words']} 字）、装载记录 {st['loads']} 条；"
          f"base={base} dir_words={dir_words} bnd_base={bnd_base} "
          f"映像 {len(image) // 64} 字", flush=True)
    return ins, exps


def _synth_export(params: dict, shared_edge: bool = True):
    from sru.asset.ddrimage import LoaderModel

    _asset, image, meta = synth_image(shared_edge=shared_edge)
    n = int(params["n"])
    events = synth_events(n, int(params["seed"]))
    model = LoaderModel(image, meta)
    label = "tex_loader_synth" if shared_edge else "tex_loader_synth_noedge"
    return _streams(int(meta["base"]), int(meta["dir_words"]),
                    int(meta["base"]) + int(meta["bnd_word0"]), image,
                    events, model, label)


def _synth_noedge_export(params: dict):
    return _synth_export(params, shared_edge=False)


def _dir_pair(meta):
    """找一对目录字地址只差 256 字（低 8 位相同）、信息字段不同的面片。

    用它们抓「目录缓存命中只比较低 8 位」这类错误：第二片的目录字地址低 8 位
    与第一片相同，真缓存必须按完整 25 位地址比较。两片在记录里的下标相同
    （相差 1024 片 = 256 个目录字），所以错命中会拿到第一片的等级 / 标志。
    """
    P = int(meta["patches"])
    flags = np.asarray(meta["flags"], dtype=np.int64)
    disp = np.asarray(meta["disp_level_log2"], dtype=np.int64)
    color = np.asarray(meta["color_level_log2"], dtype=np.int64)

    def sig(p):
        f = int(flags[p])
        return (f & 7, 0 if f & 1 else int(disp[p]),
                0 if f & 2 else int(color[p]),
                0 if f & 4 else int(color[p]))

    for p0 in range(0, P - 1024, 4):
        p1 = p0 + 1024
        if sig(p0) != sig(p1):
            return p0, p1
    raise ValueError("资产里找不到低 8 位地址相同、信息字段不同的一对目录字")


def _asset_export(params: dict):
    from sru.asset.ddrimage import LoaderModel, build_image

    if not ASSET.is_file():
        raise FileNotFoundError(
            f"缺少资产 {ASSET.relative_to(REPO).as_posix()}：贴图装载单元对拍要它。"
            f"按 docs/setup.md 第 3 节把它拷到 tmp/ 再跑")
    from sru.asset.format import read_sru

    asset = read_sru(ASSET)
    image, meta = build_image(asset, base=0)
    P = int(meta["patches"])
    n = int(params["n"])
    if n < 0:
        raise ValueError(f"请求数不能为负：{n}")
    seed = int(params["seed"])
    rng = np.random.default_rng(seed)

    # 先从正式资产里挑几片等级 6 的颜色块（128 字、两条命令），再挑一对
    # 目录字地址低 8 位相同、信息字段不同的面片（缓存比较必须用完整的 25 位）。
    level6 = np.flatnonzero((np.asarray(meta["color_level_log2"]) == 6)
                            & ((np.asarray(meta["flags"]) & 2) == 0))
    forced = [int(p) for p in level6[:3]]
    pair = _dir_pair(meta)

    reqs = []
    # 一段连续的面片号，模拟按片顺序处理。
    seg_start = min(max(P // 3, 0), max(P - 1, 0))
    seg_len = min(max(n - 40, 0), max(P - seg_start, 0))
    reqs += [seg_start + i for i in range(seg_len)]
    reqs[:0] = list(forced) + [int(pair[0]), int(pair[1])]
    while len(reqs) < n:
        reqs.append(int(rng.integers(0, P)))
    reqs = reqs[:max(n, 0)]
    events = [(0, p, 1, 1, 0) for p in reqs]
    # 中间插两次 frame_start（不占请求数）。
    for pos in (max(1, len(events) // 2), max(1, (7 * len(events)) // 8)):
        if pos < len(events):
            events.insert(pos, (1, 0, 0, 0, 0))
    model = LoaderModel(image, meta)
    return _streams(0, int(meta["dir_words"]),
                    int(meta["base"]) + int(meta["bnd_word0"]), image,
                    events, model, "tex_loader_asset")


# --------------------------------------------------------------------------- 登记

CASES["tex_loader_synth"] = Case(
    name="tex_loader_synth",
    top="tb_tex_loader",
    sources=list(_SOURCES),
    export=_synth_export,
    default_n=400,
)

CASES["tex_loader_synth_noedge"] = Case(
    name="tex_loader_synth_noedge",
    top="tb_tex_loader",
    sources=list(_SOURCES),
    export=_synth_noedge_export,
    default_n=400,
)

CASES["tex_loader_asset"] = Case(
    name="tex_loader_asset",
    top="tb_tex_loader",
    sources=list(_SOURCES),
    export=_asset_export,
    default_n=300,
)
