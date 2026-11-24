#!/usr/bin/env python
"""突发读适配 `sru_rd_adapt` 与根面片送入 `sru_patch_feed` 的仿真用例。

- `rd_adapt_random`：随机突发读命令（长度 1–128、地址随机），上游随机反压；
  下游是 512 位存储模型（随机 `c_ready`、5–40 拍读延迟、按序、遵守 `r_ready`）。
  期望的读数据与 `last` 从同一份存储映像算出。
- `patch_feed_teapot`：茶壶整帧用例（`gbuf_stitch_teapot`）的根面片表，按
  `patchrec.pack` 打包进存储模型；`sru_patch_feed` + `sru_rd_adapt` 串起来，
  输出的 `s_*` 流与那条用例的 `in` 流逐字段一致。连送两帧，第二帧换基址、
  面片顺序倒过来。
- `patch_feed_random`：随机内容，面片数 0 / 1 / 31 / 32 / 33 / 100 / 513，逐帧检查
  `done` 恰好一拍、`busy` 落下、`err = 0`（测试平台自己检查），输出与期望逐字段比较。

跑法：

    python -m tools.rtl_sim rd_adapt_random   --seed 1 --bp 50
    python -m tools.rtl_sim patch_feed_teapot --seed 1 --bp 50
    python -m tools.rtl_sim patch_feed_random --seed 1 --bp 50

`rd_adapt_random` 的 `n` 是随机突发条数（固定边界突发另加 3 条）。
两个 patch_feed 用例的帧表是固定的，`n` 不起作用。
"""

from __future__ import annotations

import numpy as np

from sru.board import patchrec
from tools.rtl.cases import CASES, Case, Stream
from tools.rtl.cases_gbuf_pipe import GBUF_IN_FIELDS_STITCH
from tools.rtl.vec import Field

# --------------------------------------------------------------------------- 字段

RD_CMD_FIELDS = [
    Field("addr", 25, False),
    Field("len", 7, False),
]

RD_DAT_FIELDS = [
    Field("data", 512, False),
    Field("last", 1, False),
]

MEM_FIELDS = [Field("data", 512, False)]

FRAME_FIELDS = [
    Field("base", 25, False),
    Field("count", 16, False),
]

RD_CMD_SOURCE = "tools.rtl.cases_core_io（随机突发读命令：addr / len）"
RD_DAT_SOURCE = "tools.rtl.cases_core_io（存储映像按命令顺序读出的数据与 last）"
MEM_SOURCE = "tools.rtl.cases_core_io（512 位存储映像，小端字节序）"
FRAME_SOURCE = "tools.rtl.cases_core_io（每帧的根面片表基址与面片数）"
PATCH_SOURCE = ("sru.board.patchrec.pack / sru.core.stitch_stream.edge_table 与 "
                "golden.depth_bucket_order（与 gbuf_stitch_teapot 的 in 流相同）")

# 与测试平台的 tb_ddr_rd_model 参数一致。
RD_BASE = 0x1000
RD_MEM_WORDS = 1 << 14

# 茶壶两帧的表基址。
TEAPOT_BASES = (0x1000, 0x2000)

# patch_feed_random 的面片数。
RANDOM_COUNTS = (0, 1, 31, 32, 33, 100, 513)


# --------------------------------------------------------------------------- 小工具

def _rand512(rng) -> int:
    """一个随机的 512 位字（8 个 64 位通道）。"""
    v = 0
    for lane in range(8):
        v |= int(rng.integers(0, 1 << 32)) << (32 * lane)
    return v


def _words_from_bytes(raw: bytes) -> list[int]:
    """DDR 字节（每个字小端）→ 512 位整数的列表，与 vec 的 512 位字段一致。"""
    return [int.from_bytes(raw[i:i + 64], "little")
            for i in range(0, len(raw), 64)]


def _mem_stream(words: list[int], source: str = MEM_SOURCE) -> Stream:
    return Stream(arg="mem", fields=list(MEM_FIELDS),
                  columns={"data": np.array(words, dtype=object)},
                  source=source)


def _frames_stream(frames: list[dict]) -> Stream:
    return Stream(arg="frames", fields=list(FRAME_FIELDS),
                  columns={
                      "base": np.array([f["base"] for f in frames], dtype=np.int64),
                      "count": np.array([f["count"] for f in frames], dtype=np.int64),
                  },
                  source=FRAME_SOURCE)


def _concat(values: list[np.ndarray], width: int, dtype=np.int64) -> np.ndarray:
    if not values:
        return np.zeros((0, width), dtype=dtype) if width > 1 else np.zeros(0, dtype=dtype)
    if len(values) == 1:
        return values[0]
    return np.concatenate(values, axis=0)


def _expected_s(frames: list[dict]) -> Stream:
    """把各帧的面片数组拼成与 `GBUF_IN_FIELDS_STITCH` 相同的期望输出流。"""
    pids = _concat([np.asarray(f["pids"], dtype=np.int64) for f in frames], 1)
    eids = _concat([np.asarray(f["eids"], dtype=np.int64) for f in frames], 4)
    flips = _concat([np.asarray(f["flips"], dtype=np.int64) for f in frames], 1)
    counts = _concat([np.asarray(f["counts"], dtype=np.int64) for f in frames], 4)
    ctrl = _concat([np.asarray(f["ctrl"], dtype=np.int64).reshape(-1, 48) for f in frames], 48)

    columns = {
        "pid": pids,
        "flip": flips,
    }
    for s in range(4):
        columns[f"eid{s}"] = eids[:, s] if len(eids) else np.zeros(0, np.int64)
        columns[f"count{s}"] = counts[:, s] if len(counts) else np.zeros(0, np.int64)
    for a in range(4):
        for b in range(4):
            for c in range(3):
                k = (a * 4 + b) * 3 + c
                columns[f"p_{a}_{b}_{c}"] = ctrl[:, k] if len(ctrl) else np.zeros(0, np.int64)

    return Stream(arg="s", fields=list(GBUF_IN_FIELDS_STITCH), columns=columns,
                  source=PATCH_SOURCE, mode="ordered")


def _patch_frames(frames: list[dict]) -> tuple[list[int], list[dict]]:
    """打包各帧的表，返回 (存储映像字列表, 补上了字节与字数的帧表)。"""
    words: dict[int, int] = {}
    for f in frames:
        raw = patchrec.pack(f["pids"], f["eids"], f["flips"],
                            f["counts"], f["ctrl"])
        if len(raw) != int(f["count"]) * patchrec.BYTES_PER_PATCH:
            raise ValueError(f"帧 {f['base']:#x}：打包字节数 {len(raw)} 与面片数不符")
        f["raw"] = raw
        for i, w in enumerate(_words_from_bytes(raw)):
            words[int(f["base"]) + i] = w
    size = (max(words) + 1) if words else 0
    image = [0] * size
    for addr, w in words.items():
        image[addr] = w
    return image, frames


# --------------------------------------------------------------------------- rd_adapt

def _rd_adapt_export(params: dict):
    n = int(params["n"])
    seed = int(params["seed"])
    if n < 0:
        raise ValueError(f"n 不能为负：{n}")
    rng = np.random.default_rng(seed)

    mem = [_rand512(rng) for _ in range(RD_MEM_WORDS)]
    max_start = RD_MEM_WORDS - 128

    # 固定的边界突发：单字、128 字、贴着映像尾部。
    bursts = [(RD_BASE + 0, 0), (RD_BASE + 100, 127), (RD_BASE + max_start, 127)]
    for _ in range(n):
        addr = RD_BASE + int(rng.integers(0, max_start + 1))
        length = int(rng.integers(0, 128))
        bursts.append((addr, length))

    cmd_addr, cmd_len = [], []
    dat_data, dat_last = [], []
    for addr, length in bursts:
        off = addr - RD_BASE
        if off < 0 or off + length >= RD_MEM_WORDS:
            raise ValueError(f"突发地址越界：{addr:#x} + {length}")
        cmd_addr.append(addr)
        cmd_len.append(length)
        for k in range(length + 1):
            dat_data.append(mem[off + k])
            dat_last.append(1 if k == length else 0)

    cmd_stream = Stream(arg="cmd", fields=list(RD_CMD_FIELDS),
                        columns={"addr": np.array(cmd_addr, dtype=np.int64),
                                 "len": np.array(cmd_len, dtype=np.int64)},
                        source=RD_CMD_SOURCE)
    dat_stream = Stream(arg="rd", fields=list(RD_DAT_FIELDS),
                        columns={"data": np.array(dat_data, dtype=object),
                                 "last": np.array(dat_last, dtype=np.int64)},
                        source=RD_DAT_SOURCE, mode="ordered")
    print(f"rd_adapt_random 向量：{len(bursts)} 个突发、{len(dat_data)} 个字，"
          f"seed={seed}", flush=True)
    return [cmd_stream, _mem_stream(mem)], [dat_stream]


# --------------------------------------------------------------------------- 茶壶

def _teapot_patch_arrays():
    """与 `gbuf_stitch_teapot` 同一批根面片：按深度桶顺序、带邻接表。"""
    from sru.core import fill, golden, quantize, stitch_stream
    from sru.scene.raster import Camera, look_at
    from tools.rtl.cases_depth import G_Q4, HEIGHT, WIDTH
    from tools.rtl.cases_dice_front import _scene

    cam = Camera(width=WIDTH, height=HEIGHT,
                 view=look_at((0.0, 2.2, 4.0), (0.0, 0.0, 0.0)))
    ctrl_q, index, basis = quantize.quantize_scene(_scene("teapot"))
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    ctrl_view = golden.view_transform(ctrl_q, np.asarray(cam_q.view))
    patch_index = np.asarray(index)
    count = len(patch_index)

    order = np.asarray(golden.depth_bucket_order(ctrl_q, patch_index, cam_q),
                       dtype=np.int64)
    if order.size != count or np.unique(order).size != count:
        raise ValueError("depth_bucket_order 不是全部根面片的排列")
    pids = order.copy()
    ctrl = np.ascontiguousarray(ctrl_view[patch_index[order]], dtype=np.int64)

    prep = fill.prepare(ctrl_q, patch_index, basis, cam_q,
                        fill.density_from_g(G_Q4), order=order)
    table = stitch_stream.edge_table(prep.pc_all)
    ecnt = np.asarray(table["edge_count"], dtype=np.int64)
    eids = np.asarray(table["edge_id"], dtype=np.int64)
    eflip = np.asarray(table["edge_flip"], dtype=bool)

    eid_cols = np.stack([eids[pids, s] for s in range(4)], axis=1)
    count_cols = np.stack([np.minimum(ecnt[eids[pids, s]], 7) for s in range(4)],
                          axis=1)
    flips = np.sum(eflip[pids].astype(np.int64) << np.arange(4, dtype=np.int64),
                   axis=1)
    return pids, eid_cols, flips, count_cols, ctrl


def _patch_feed_teapot_export(params: dict):
    pids, eids, flips, counts, ctrl = _teapot_patch_arrays()
    frames = [
        {"base": TEAPOT_BASES[0], "count": len(pids),
         "pids": pids, "eids": eids, "flips": flips, "counts": counts, "ctrl": ctrl},
        # 第二帧：同一批面片倒序，换一个表基址。
        {"base": TEAPOT_BASES[1], "count": len(pids),
         "pids": pids[::-1], "eids": eids[::-1], "flips": flips[::-1],
         "counts": counts[::-1], "ctrl": ctrl[::-1]},
    ]
    image, frames = _patch_frames(frames)
    print(f"patch_feed_teapot 向量：茶壶 {len(pids)} 个根面片，两帧（第二帧倒序），"
          f"映像 {len(image)} 字，基址 {TEAPOT_BASES[0]:#x} / {TEAPOT_BASES[1]:#x}",
          flush=True)
    return [ _frames_stream(frames), _mem_stream(image) ], [_expected_s(frames)]


# --------------------------------------------------------------------------- 随机

def _patch_feed_random_export(params: dict):
    seed = int(params["seed"])
    rng = np.random.default_rng(seed)
    pids_pool = rng.permutation(1 << 14)

    frames = []
    base = 0x1000
    for count in RANDOM_COUNTS:
        c = int(count)
        pids = np.asarray(pids_pool[:c], dtype=np.int64)
        eids = rng.integers(0, 1 << 16, (c, 4), dtype=np.int64)
        flips = rng.integers(0, 1 << 4, c, dtype=np.int64)
        counts = rng.integers(0, 1 << 3, (c, 4), dtype=np.int64)
        ctrl = rng.integers(-(1 << 31), 1 << 31, (c, 4, 4, 3), dtype=np.int64)
        frames.append({"base": base, "count": c, "pids": pids, "eids": eids,
                       "flips": flips, "counts": counts, "ctrl": ctrl})
        base += c * patchrec.WORDS_PER_PATCH + 16

    image, frames = _patch_frames(frames)
    print(f"patch_feed_random 向量：面片数 {list(RANDOM_COUNTS)}，"
          f"映像 {len(image)} 字，seed={seed}", flush=True)
    return [ _frames_stream(frames), _mem_stream(image) ], [_expected_s(frames)]


# --------------------------------------------------------------------------- 登记

_PATCH_SOURCES = [
    "rtl/src/top/sru_patch_feed.sv",
    "rtl/src/shell/sru_rd_adapt.sv",
    "rtl/tb/common/vec_source.sv",
    "rtl/tb/common/vec_sink.sv",
    "rtl/tb/shell/tb_ddr_rd_model.sv",
    "rtl/tb/top/tb_patch_feed.sv",
]

CASES["rd_adapt_random"] = Case(
    name="rd_adapt_random", top="tb_rd_adapt",
    sources=[
        "rtl/src/shell/sru_rd_adapt.sv",
        "rtl/tb/common/vec_source.sv",
        "rtl/tb/common/vec_sink.sv",
        "rtl/tb/shell/tb_ddr_rd_model.sv",
        "rtl/tb/shell/tb_rd_adapt.sv",
    ],
    export=_rd_adapt_export, default_n=64,
)

CASES["patch_feed_teapot"] = Case(
    name="patch_feed_teapot", top="tb_patch_feed",
    sources=list(_PATCH_SOURCES),
    export=_patch_feed_teapot_export, default_n=0,
)

CASES["patch_feed_random"] = Case(
    name="patch_feed_random", top="tb_patch_feed",
    sources=list(_PATCH_SOURCES),
    export=_patch_feed_random_export, default_n=0,
)
