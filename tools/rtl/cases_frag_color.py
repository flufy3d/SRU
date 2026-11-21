#!/usr/bin/env python
"""片段颜色级 `sru_frag_color` 的仿真用例。

三个用例：

- `frag_color_asset`（需要 `tmp/m41_shade.sru`）：脸部机位 200×150，按正式资产的
  模板控制点走 `fill.prepare` + `stitch_prepared` + `render_prepared`，临时包一层
  `golden.sample_patch_map_565` 截获填充阶段每一次颜色采样（输入 `patch_id` /
  `u8` / `v8`，输出 RGB565）。片段流就是截获到的采样记录，按截获顺序；高 48 位用
  种子生成的随机数填，低 16 位是参数模式的 `(u8 << 8) | v8`。默认取前 n = 20000
  条（`--n 0` 取全部）。导出时另用 `LoaderModel(只请求颜色块) + texfetch.
  color_sample_565` 把同一批片段走一遍，与截获的 RGB565 逐个比较，不同就报错停下。
  截到的不是全部写入片段（正式资产这一帧写入 17 万个片段，颜色模式只为深度并列的
  写入和每个被覆盖像素的赢家采样），导出时打印截到的组成。
- `frag_color_bypass`：同一批片段，`cfg_color_en = 0`，期望输出等于输入，
  装载数与读命令数都应为 0。
- `frag_color_small`：手工小假资产（24 片），覆盖颜色等级 0..6、常数颜色块、
  面片来回切换（A B A B）、同一片分两段、两帧（中间 frame_start，第二帧第一片
  与第一帧最后一片同号）。每段 5–8 个片段，`u8` / `v8` 取边界与内点。期望值与统计
  由 `LoaderModel(只请求颜色块) → texfetch.color_sample_565` 给出。

跑法：

    python -m tools.rtl_sim frag_color_asset
    python -m tools.rtl_sim frag_color_asset --n 0
    python -m tools.rtl_sim frag_color_asset --seed 7 --bp 60
    python -m tools.rtl_sim frag_color_small
    python -m tools.rtl_sim frag_color_bypass
    python -m tools.rtl_sim frag_color_small --corrupt --no-sim
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tools.rtl.cases import CASES, Case, Stream
from tools.rtl.vec import Field

REPO = Path(__file__).resolve().parents[2]
ASSET = REPO / "tmp" / "m41_shade.sru"

UW = 16                     # user 位宽
SMALL_PATCHES = 24          # 假资产的面片数
SMALL_BASE = 0x2000         # 假资产映像的非零字地址
ASSET_BASE = 0x1000         # 正式资产映像的非零字地址
SMALL_SEED = 20261121
G_Q4 = 64                   # 与其它整帧用例相同的目标间距（Q4）

CFG_FIELDS = [
    Field("color_en", 1, False),
    Field("tex_base", 25, False),
    Field("dir_words", 25, False),
    Field("bnd_base", 25, False),
]

IMG_FIELDS = [
    Field("data", 512, False),
]

IN_FIELDS = [
    Field("start", 1, False),
    Field("pid", 14, False),
    Field("word", 64, False),
    Field("user", UW, False),
]

OUT_FIELDS = [
    Field("word", 64, False),
    Field("user", UW, False),
]

STAT_FIELDS = [
    Field("loads", 16, False),
    Field("cmds", 32, False),
]

_SOURCES = [
    "rtl/src/tex/sru_tex_loader.sv",
    "rtl/src/tex/sru_tex_sample.sv",
    "rtl/src/tex/sru_frag_color.sv",
    "rtl/tb/common/tb_clkrst.sv",
    "rtl/tb/common/vec_source.sv",
    "rtl/tb/common/vec_sink.sv",
    "rtl/tb/tex/tb_frag_color.sv",
]

_SRC_CFG = "sru.asset.ddrimage.build_image(...)[1] 的 base / dir_words"
_SRC_IMG = "sru.asset.ddrimage.build_image 的映像按 512 位字拆开"
_SRC_IN = "tools.rtl.cases_frag_color（截获的填充采样 / 假资产片段 / 旁路）"
_SRC_OUT = ("frag_color_asset：截获的 sru.core.golden.sample_patch_map_565 输出；"
            "frag_color_small：LoaderModel → texfetch.color_sample_565；"
            "frag_color_bypass：输入原样")
_SRC_STAT = ("LoaderModel.load 的命令数 + sru_frag_color 的装载计数"
             "（frame_start 清零）；旁路为 0")


# --------------------------------------------------------------------------- 假资产

class _SmallColorAsset:
    """24 片的小假资产：颜色等级 0..6、几个常数颜色块，位移与 alpha 全是常数。

    位移 / alpha 用常数标志，映像里只有颜色块；本用例只请求颜色块，所以映像大小
    与等级直接对应（等级 6 的颜色块是 128 个字）。
    """

    def __init__(self, seed: int = SMALL_SEED):
        rng = np.random.default_rng(int(seed))
        P = SMALL_PATCHES
        p = np.arange(P, dtype=np.int64)
        self.num_patches = P
        self.bake_level_log2 = (p % 7).astype(np.uint8)        # 0..6
        self.bake_disp_level_log2 = np.zeros(P, dtype=np.uint8)
        # bit0 位移常数、bit2 alpha 常数恒开；bit1 颜色常数只给 {2, 7, 14, 23}。
        const = np.isin(p, [2, 7, 14, 23])
        self.bake_flags = (1 | 4 | np.where(const, 2, 0)).astype(np.uint8)
        self.bake_disp_step_q16 = np.ones(P, dtype=np.int32)
        self.bake_disp = []
        self.bake_color = []
        self.bake_alpha = []
        for q in range(P):
            L = 1 << int(self.bake_level_log2[q])
            self.bake_disp.append(np.full((1, 1), 128, dtype=np.uint8))
            if const[q]:
                self.bake_color.append(
                    np.full((L, L), int(rng.integers(0, 1 << 16)), dtype=np.uint16))
            else:
                self.bake_color.append(
                    rng.integers(0, 1 << 16, L * L, dtype=np.uint16).reshape(L, L))
            self.bake_alpha.append(np.full((L, L), 255, dtype=np.uint8))
        self.bake_color_mode = 0

    def level_log2_tables(self):
        return self.bake_level_log2, self.bake_disp_level_log2


def small_image(base: int = SMALL_BASE):
    """假资产的映像与 meta。"""
    from sru.asset.ddrimage import build_image

    asset = _SmallColorAsset()
    image, meta = build_image(asset, base=int(base))
    return asset, image, meta


# --------------------------------------------------------------------------- Python 链

class _ColorPatch:
    """一次颜色块装载后的这一片：有效等级与 RGB565 贴图块。"""

    __slots__ = ("lvl", "tile")

    def __init__(self, lvl: int, tile: np.ndarray):
        self.lvl = int(lvl)
        self.tile = tile


def _color_words(recs) -> bytes:
    """颜色装载记录按 512 位小端字拼回字节（常数记录也补成 64 字节）。"""
    return b"".join(int(r["data"]).to_bytes(64, "little") for r in recs)


def _color_patch_from_load(out: dict) -> _ColorPatch:
    """LoaderModel 的输出 → 采样单元看到的内容（只要颜色块）。"""
    info = out["info"]
    lvl = int(info["color_lvl"])
    L = 1 << lvl
    words = _color_words([r for r in out["loads"] if int(r["kind"]) == 2])
    if len(words) < L * L * 2:
        raise ValueError(f"颜色块 {len(words)} 字节 < 等级 {lvl} 的 {L * L} 个纹素")
    tile = np.frombuffer(words[:L * L * 2], dtype="<u2").reshape(L, L)
    return _ColorPatch(lvl, tile)


def _rgb565(r5, g6, b5):
    """三个 5/6/5 位分量 → 16 位字。"""
    return (np.asarray(r5, dtype=np.int64) << 11) | \
           (np.asarray(g6, dtype=np.int64) << 5) | \
            np.asarray(b5, dtype=np.int64)


def _run_chain(image: bytes, meta: dict, records: list):
    """把片段记录走一遍硬件链，返回每条的 RGB565、装载数与读命令数。

    `records` 的元素是 None（frame_start）或片段字典（pid / hi / u8 / v8 / user）。
    装载请求的顺序与 `sru_frag_color` 的门一致：frame_start 清掉已装载面片，
    其余每次面片号变化发一次「只要颜色块」的请求。
    """
    from sru.asset.ddrimage import LoaderModel
    from sru.core import texfetch

    model = LoaderModel(image, meta)
    cache: dict = {}
    loaded = None
    frame_loads = 0
    total_loads = 0
    cmds = 0

    rgb: list = []
    for rec in records:
        if rec is None:
            model.reset_frame()
            loaded = None
            frame_loads = 0
            continue
        p = int(rec["pid"])
        if loaded != p:
            res = model.load(p, False, True, False)
            cmds += len(res["cmds"])
            total_loads += 1
            frame_loads += 1
            cache[p] = _color_patch_from_load(res)
            loaded = p
        pat = cache[p]
        r5, g6, b5 = texfetch.color_sample_565(
            pat.tile, 1 << pat.lvl,
            np.array([int(rec["u8"])], dtype=np.int64),
            np.array([int(rec["v8"])], dtype=np.int64))
        rgb.append(int(_rgb565(r5, g6, b5)[0]))

    stats = {"loads": total_loads, "frame_loads": frame_loads, "cmds": cmds}
    return np.array(rgb, dtype=np.int64), stats


def _chain_probe(asset, records: list, base: int):
    """对假资产 / 截获的正式资产片段跑 Python 链（导出自检与测试共用）。"""
    from sru.asset.ddrimage import build_image

    image, meta = build_image(asset, base=int(base))
    rgb, st = _run_chain(image, meta, records)
    return image, meta, rgb, st


# --------------------------------------------------------------------------- 小用例的片段

_U8 = (0, 1, 63, 64, 127, 128, 200, 254, 255)
_V8 = (0, 63, 1, 127, 64, 200, 128, 255, 254)
_PER_SEG = 8


def _small_fragment(p: int, k: int, hi: int, user: int) -> dict:
    """第 p 片的第 k 个片段：坐标按固定表轮换，覆盖边界与内点。"""
    u8 = _U8[k % len(_U8)]
    v8 = _V8[(k * 5 + p) % len(_V8)]
    hi = int(hi) & ((1 << 48) - 1)
    return {
        "pid": int(p),
        "u8": int(u8),
        "v8": int(v8),
        "hi": hi,
        "user": int(user) & ((1 << UW) - 1),
        "word": (hi << 16) | (int(u8) << 8) | int(v8),
    }


def small_records(seed: int = SMALL_SEED) -> list:
    """两帧的片段记录：等级 0..6、常数块、A B A B、同一片分两段、跨帧同号。"""
    rng = np.random.default_rng(int(seed) ^ 0x9E3779B9)
    recs: list = []
    user = 0

    def seg(p: int, count: int = _PER_SEG) -> None:
        nonlocal user
        for k in range(count):
            recs.append(_small_fragment(p, k, int(rng.integers(0, 1 << 48)),
                                        user))
            user += 1

    recs.append(None)                 # 第 1 帧开始
    seg(3)                            # A
    seg(11)                           # B
    seg(3)                            # A B A
    seg(11)                           # A B A B
    seg(6)                            # 颜色等级 6：128 字的块
    seg(7, 5)                         # 常数颜色块，分两段
    seg(14, 5)                        # 另一个常数颜色块
    seg(7, 3)                         # 7 的后半段（必须重新装载）
    seg(0, 5)
    seg(1, 5)
    seg(2, 5)                         # 目录等级 2、实际是常数块
    seg(4, 5)
    seg(5, 5)
    seg(2, 5)                         # 第 1 帧最后一片
    recs.append(None)                 # 第 2 帧开始
    seg(2, 6)                         # 与第 1 帧最后一片同号：frame_start 后必须重装
    seg(23, 6)                        # 常数颜色块
    seg(9, 6)
    seg(23, 4)                        # 23 再分两段，中间隔 9
    seg(18, 6)
    seg(9, 6)                         # 9 的后半段
    seg(0, 6)                         # 第 2 帧最后一片
    return recs


# --------------------------------------------------------------------------- 正式资产截获

def _asset_records(n: int):
    """渲一帧脸部机位，截获填充阶段的每一次颜色采样。

    返回 (asset, image, meta, records, golden_rgb)。records 是截获到的前 n 条
    （n <= 0 取全部），顺序与截获顺序相同。golden_rgb 是截获的 RGB565。
    """
    if not ASSET.is_file():
        raise ValueError(
            f"frag_color_asset 需要正式资产 {ASSET.relative_to(REPO).as_posix()}"
            f"（仓库根的 tmp/m41_shade.sru）；没有这个文件就无法导出该用例")

    from sru.asset.ddrimage import build_image
    from sru.asset.format import read_sru
    from sru.asset.textures import dense_maps, render_kwargs
    from sru.core import fill, golden, quantize, xp
    from tools import evaluate_bake as E

    xp.set_backend("cpu")
    asset = read_sru(ASSET)
    _dm, cm, _am = dense_maps(asset)
    dm = _dm

    # 根面片：模板控制点 → 每片 16 个 Q12 Bézier 控制点。
    ti, tw, _k = golden.build_stencil_terms(
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights)
    ctrl = np.asarray(xp.asnumpy(golden.apply_stencils(
        np.asarray(asset.control_points, dtype=np.int64), ti, tw,
        frac_bits=int(asset.stencil_frac_bits))), dtype=np.int64).reshape(-1, 3)
    index = np.arange(ctrl.shape[0], dtype=np.int64).reshape(-1, 4, 4)
    cam = E.make_camera("face", 200, 150)
    cam_q = quantize.quantize_camera(cam, rate=1.0)

    calls: list = []
    orig = golden.sample_patch_map_565

    def sample_wrapper(map_arr, patch_id, u8, v8, tag="color_map"):
        out = orig(map_arr, patch_id, u8, v8, tag=tag)
        calls.append((
            np.array(patch_id, dtype=np.int64).reshape(-1),
            np.array(u8, dtype=np.int64).reshape(-1),
            np.array(v8, dtype=np.int64).reshape(-1),
            np.array(out[0], dtype=np.int64).reshape(-1),
            np.array(out[1], dtype=np.int64).reshape(-1),
            np.array(out[2], dtype=np.int64).reshape(-1)))
        return out

    golden.sample_patch_map_565 = sample_wrapper
    try:
        # render_kwargs 在这个版本里没有 color_map 参数，颜色贴图直接交给 prepare
        # （与 lighting.render_lit 把 kw["color_map"] 传下去的做法相同）。
        kw = render_kwargs(asset, disp_map=dm)
        prep = fill.prepare(ctrl, index, "bezier", cam_q,
                            fill.density_from_g(G_Q4), color_map=cm, **kw)
        st = fill.stitch_prepared(prep)
        frame = fill.render_prepared(prep, "exact_interp", "interp")
    finally:
        golden.sample_patch_map_565 = orig

    if not calls:
        raise ValueError("frag_color_asset：相机通道没有截获到颜色采样")
    pat = np.concatenate([c[0] for c in calls])
    u8 = np.concatenate([c[1] for c in calls])
    v8 = np.concatenate([c[2] for c in calls])
    r5 = np.concatenate([c[3] for c in calls])
    g6 = np.concatenate([c[4] for c in calls])
    b5 = np.concatenate([c[5] for c in calls])
    total = int(pat.size)
    if not (pat.size == u8.size == v8.size == r5.size == g6.size == b5.size):
        raise ValueError("frag_color_asset：截获的各列长度不一致")
    if pat.min() < 0 or pat.max() >= (1 << 14):
        raise ValueError(f"frag_color_asset：截获的面片号越界 {pat.min()}..{pat.max()}")

    calls_per = [int(c[0].size) for c in calls]
    tie_n = calls_per[0] if calls_per else 0
    win_n = total - tie_n
    writes = int(frame.stats.get("writes", 0))
    covered = int((np.asarray(frame.depth) != -1).sum())
    print(f"frag_color_asset 截获：{len(calls)} 次 sample_patch_map_565 调用，"
          f"共 {total} 条颜色采样（第一次调用 {tie_n} 条 = 深度并列的写入，"
          f"其余 {win_n} 条 = 每个被覆盖像素的赢家）；本帧写入 {writes} 个片段，"
          f"覆盖 {covered} 像素", flush=True)
    if total != writes:
        print(f"  注意：截到的不是全部写入片段（{total} < {writes}），片段流就是"
              f"上面截到的这些采样记录，按截获顺序", flush=True)
    print(f"frag_color_asset 片段流：取前 {total if n <= 0 else min(int(n), total)} 条"
          f"（--n 0 取全部）", flush=True)
    take = total if n <= 0 else min(int(n), total)
    pv = pat[:take]
    chg = int(np.count_nonzero(pv[1:] != pv[:-1])) if take else 0
    aba = int(np.count_nonzero((pv[2:] == pv[:-2]) & (pv[1:-1] != pv[:-2]))) \
        if take >= 2 else 0
    print(f"frag_color_asset 面片号变化：{chg} 次（至少 {chg + 1 if take else 0} 次装载），"
          f"其中变回上一个面片（A B A）：{aba} 次", flush=True)

    image, meta = build_image(asset, base=ASSET_BASE)
    return asset, image, meta, (pat[:take], u8[:take], v8[:take], r5[:take],
                                g6[:take], b5[:take])


def _asset_export(params: dict):
    from sru.asset.ddrimage import LoaderModel
    from sru.core import texfetch

    n = int(params["n"])
    seed = int(params["seed"])
    if n < 0:
        raise ValueError(f"n 不能为负：{n}")
    _asset, image, meta, cols = _asset_records(n)
    pat, u8, v8, r5, g6, b5 = cols
    total = int(pat.size)

    # 导出自检：LoaderModel（只请求颜色块）→ texfetch.color_sample_565。
    model = LoaderModel(image, meta)
    cache: dict = {}
    loaded = None
    loads = 0
    cmds = 0
    rgb_chain = np.zeros(total, dtype=np.int64)
    start = 0
    while start < total:
        end = start + 1
        while end < total and pat[end] == pat[start]:
            end += 1
        p = int(pat[start])
        if loaded != p:
            res = model.load(p, False, True, False)
            cmds += len(res["cmds"])
            loads += 1
            cache[p] = _color_patch_from_load(res)
            loaded = p
        tile = cache[p]
        r, g, b = texfetch.color_sample_565(tile.tile, 1 << tile.lvl,
                                            u8[start:end], v8[start:end])
        rgb_chain[start:end] = _rgb565(r, g, b)
        start = end

    rgb_gold = _rgb565(r5, g6, b5)
    bad = int(np.count_nonzero(rgb_chain != rgb_gold))
    print(f"frag_color_asset 自检：{total} 条片段，Python 链与截获不同 {bad} 条，"
          f"装载 {loads} 次、读命令 {cmds} 条", flush=True)
    if bad:
        k = int(np.argmax(rgb_chain != rgb_gold))
        raise ValueError(
            f"Python 链与截获不同：第一个不一致在片段 {k}（面片 {int(pat[k])}，"
            f"u8={int(u8[k])} v8={int(v8[k])}，链 {int(rgb_chain[k]):#06x} vs "
            f"截获 {int(rgb_gold[k]):#06x}）")

    rng = np.random.default_rng(seed)
    hi = rng.integers(0, 1 << 48, total, dtype=np.int64)
    user = np.arange(total, dtype=np.int64) & ((1 << UW) - 1)
    hi_u = hi.astype(np.uint64)
    word_in = ((hi_u << np.uint64(16)) | (u8.astype(np.uint64) << np.uint64(8))
               | v8.astype(np.uint64))
    word_exp = (hi_u << np.uint64(16)) | rgb_gold.astype(np.uint64)
    ins = [
        _cfg_stream(1, meta),
        _img_stream(image),
        _in_stream(_pack_records([{"pid": int(p), "word": int(w),
                                   "user": int(u)}
                                  for p, w, u in zip(pat, word_in, user)])),
    ]
    exps = [
        _out_stream({"word": word_exp, "user": user}, _SRC_OUT),
        _stat_stream(loads, cmds),
    ]
    return ins, exps


# --------------------------------------------------------------------------- 旁路

def _bypass_export(params: dict):
    n = int(params["n"])
    seed = int(params["seed"])
    if n < 0:
        raise ValueError(f"n 不能为负：{n}")
    if ASSET.is_file():
        _asset, _image, _meta, cols = _asset_records(n)
        pat, u8, v8, _r5, _g6, _b5 = cols
        total = int(pat.size)
        rng = np.random.default_rng(seed)
        hi = rng.integers(0, 1 << 48, total, dtype=np.int64)
        user = np.arange(total, dtype=np.int64) & ((1 << UW) - 1)
        word = ((hi.astype(np.uint64) << np.uint64(16))
                | (u8.astype(np.uint64) << np.uint64(8)) | v8.astype(np.uint64))
        recs = [{"pid": int(pat[i]), "word": int(word[i]), "user": int(user[i])}
                for i in range(total)]
        cols_in = _pack_records(recs)
    else:
        recs = [r for r in small_records() if r is not None]
        total = len(recs)
        rng = np.random.default_rng(seed)
        hi = rng.integers(0, 1 << 48, total, dtype=np.int64)
        for i, r in enumerate(recs):
            r["hi"] = int(hi[i])
            r["word"] = (int(hi[i]) << 16) | (int(r["u8"]) << 8) | int(r["v8"])
            r["user"] = i & ((1 << UW) - 1)
        cols_in = _pack_records(recs)
    out = {"word": cols_in["word"].copy(), "user": cols_in["user"].copy()}
    print(f"frag_color_bypass 向量：{total} 个片段（cfg_color_en = 0）", flush=True)
    return ([_cfg_stream(0, {"base": 0, "dir_words": 0}),
             _img_stream(bytes(64)), _in_stream(cols_in)],
            [_out_stream(out, _SRC_OUT), _stat_stream(0, 0)])


# --------------------------------------------------------------------------- 小用例

def _small_export(params: dict):
    asset, image, meta = small_image()
    recs = small_records()
    rgb, st = _run_chain(image, meta, recs)
    frags = [r for r in recs if r is not None]
    total = len(frags)
    hi = np.array([r["hi"] for r in frags], dtype=np.uint64)
    word_exp = (hi << np.uint64(16)) | rgb.astype(np.uint64)
    user = np.array([r["user"] for r in frags], dtype=np.int64)
    print(f"frag_color_small 向量：{len(recs)} 条记录（"
          f"{sum(1 for r in recs if r is None)} 次 frame_start、{total} 个片段）、"
          f"假资产 {asset.num_patches} 片、装载 {st['loads']} 次"
          f"（末帧 {st['frame_loads']}）、读命令 {st['cmds']} 条", flush=True)
    return ([_cfg_stream(1, meta), _img_stream(image),
             _in_stream(_pack_records(recs))],
            [_out_stream({"word": word_exp, "user": user}, _SRC_OUT),
             _stat_stream(st["frame_loads"], st["cmds"])])


# --------------------------------------------------------------------------- 流打包

def _image_words(image: bytes) -> np.ndarray:
    """映像按 512 位字拆成 Python 整数（小端）。"""
    n = len(image) // 64
    out = np.empty(n, dtype=object)
    for i in range(n):
        out[i] = int.from_bytes(image[64 * i:64 * (i + 1)], "little")
    return out


def _pack_records(records: list) -> dict:
    """把记录列表（None = frame_start）打成输入列。"""
    n = len(records)
    cols = {
        "start": np.zeros(n, dtype=np.int64),
        "pid": np.zeros(n, dtype=np.int64),
        "word": np.zeros(n, dtype=object),
        "user": np.zeros(n, dtype=np.int64),
    }
    for i, r in enumerate(records):
        if r is None:
            cols["start"][i] = 1
            continue
        cols["pid"][i] = int(r["pid"])
        cols["word"][i] = int(r["word"])
        cols["user"][i] = int(r["user"])
    return cols


def _cfg_stream(color_en: int, meta: dict):
    return Stream(
        arg="cfg", fields=list(CFG_FIELDS),
        columns={
            "color_en": np.array([int(color_en)], dtype=np.int64),
            "tex_base": np.array([int(meta["base"])], dtype=np.int64),
            "dir_words": np.array([int(meta["dir_words"])], dtype=np.int64),
            # 本级不读边界记录；仍按映像的实际值给出，免得配置看起来是假的。
            "bnd_base": np.array([int(meta["base"]) + int(meta.get("bnd_word0", 0))],
                                 dtype=np.int64),
        },
        source=_SRC_CFG)


def _img_stream(image: bytes):
    return Stream(arg="img", fields=list(IMG_FIELDS),
                  columns={"data": _image_words(image)}, source=_SRC_IMG)


def _in_stream(cols: dict):
    return Stream(arg="in", fields=list(IN_FIELDS),
                  columns={k: cols[k] for k in ("start", "pid", "word", "user")},
                  source=_SRC_IN)


def _out_stream(cols: dict, source: str):
    return Stream(arg="out", fields=list(OUT_FIELDS), columns=cols,
                  source=source, mode="ordered")


def _stat_stream(loads: int, cmds: int):
    return Stream(arg="stat", fields=list(STAT_FIELDS),
                  columns={
                      "loads": np.array([int(loads)], dtype=np.int64),
                      "cmds": np.array([int(cmds)], dtype=np.int64),
                  },
                  source=_SRC_STAT, mode="ordered")


# --------------------------------------------------------------------------- 登记

CASES["frag_color_asset"] = Case(
    name="frag_color_asset",
    top="tb_frag_color",
    sources=list(_SOURCES),
    export=_asset_export,
    default_n=20000,
)

CASES["frag_color_bypass"] = Case(
    name="frag_color_bypass",
    top="tb_frag_color",
    sources=list(_SOURCES),
    export=_bypass_export,
    default_n=20000,
)

CASES["frag_color_small"] = Case(
    name="frag_color_small",
    top="tb_frag_color",
    sources=list(_SOURCES),
    export=_small_export,
    default_n=0,
)
