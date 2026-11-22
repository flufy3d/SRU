#!/usr/bin/env python
"""顶点位移级 `sru_vertex_disp` 的仿真用例。

三个用例：

- `vertex_disp_asset`（需要 `tmp/m41_shade.sru`）：用 `lighting.render_lit` 渲
  200×150 的脸部机位，打补丁截获 `fill.prepare` 里每个顶点位移前的
  `x_q / y_q / d_q`、法线、`u_q16 / v_q16`、面片号，以及 `displace_q16` 的输出。
  顶点按面片号升序分组（同一面片的顶点连续），取前 n 个面片（默认 400）的全部
  顶点作向量；期望直接用截获的位移后位置。导出时再用 Python 把同一批输入走一遍
  `LoaderModel → texfetch.disp_sample → dispedge.select → displace_q16`，与截获的
  码值 / 步长 / 位置逐个比较，不同就报错停下。
- `vertex_disp_bypass`：同一批顶点（没有正式资产时用假资产的顶点），
  `cfg_disp_en = 0`，期望输出等于输入，读命令数与装载数都应为 0。
- `vertex_disp_small`：手工小假资产（24 片，带共享边数据），每片 5×5 顶点网格
  （四角、四边、内部都有）。面片号故意不按升序，同一片分两段到达、中间隔着别的
  片；两帧之间有一次 frame_start，第二帧第一片与第一帧最后一片同号。期望值与
  统计（装载数 / 读命令数）由上面那条 Python 链给出。

跑法：

    python -m tools.rtl_sim vertex_disp_asset
    python -m tools.rtl_sim vertex_disp_asset --seed 7 --bp 60
    python -m tools.rtl_sim vertex_disp_asset --bp 0
    python -m tools.rtl_sim vertex_disp_small
    python -m tools.rtl_sim vertex_disp_bypass
    python -m tools.rtl_sim vertex_disp_small --corrupt --no-sim
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tools.rtl.cases import CASES, Case, Stream
from tools.rtl.vec import Field

REPO = Path(__file__).resolve().parents[2]
ASSET = REPO / "tmp" / "m41_shade.sru"

XW = 40                     # x / y / d 位宽（sru_vertex_q16 的输出）
UW = 16                     # user 位宽
SMALL_PATCHES = 24          # 假资产的面片数
SMALL_BASE = 0x1800         # 假资产映像的非零字地址
ASSET_BASE = 0x1000         # 正式资产映像的非零字地址
SMALL_SEED = 20261121

CFG_FIELDS = [
    Field("disp_en", 1, False),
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
    Field("x", XW, True),
    Field("y", XW, True),
    Field("d", XW, True),
    Field("nx", 16, True),
    Field("ny", 16, True),
    Field("nz", 16, True),
    Field("u", 17, False),
    Field("v", 17, False),
    Field("user", UW, False),
]

OUT_FIELDS = [
    Field("x", XW, True),
    Field("y", XW, True),
    Field("d", XW, True),
    Field("user", UW, False),
]

STAT_FIELDS = [
    Field("loads", 16, False),
    Field("cmds", 32, False),
    Field("err", 1, False),
]

_SOURCES = [
    "rtl/src/common/sru_stream_reg.sv",
    "rtl/src/tex/sru_tex_loader.sv",
    "rtl/src/tex/sru_tex_sample.sv",
    "rtl/src/tex/sru_disp_select.sv",
    "rtl/src/tex/sru_displace.sv",
    "rtl/src/tex/sru_vertex_disp.sv",
    "rtl/tb/common/tb_clkrst.sv",
    "rtl/tb/common/vec_source.sv",
    "rtl/tb/common/vec_sink.sv",
    "rtl/tb/tex/tb_vertex_disp.sv",
]

_SRC_CFG = "sru.asset.ddrimage.build_image(...)[1] 的 base / dir_words / base + bnd_word0"
_SRC_IMG = "sru.asset.ddrimage.build_image 的映像按 512 位字拆开"
_SRC_IN = "tools.rtl.cases_vertex_disp（截获的 prepare 顶点 / 假资产网格 / 旁路）"
_SRC_OUT = ("vertex_disp_asset：截获的 sru.core.displace.displace_q16 输出；"
            "vertex_disp_small：LoaderModel → texfetch.disp_sample → dispedge.select "
            "→ displace_q16；vertex_disp_bypass：输入原样")
_SRC_STAT = ("LoaderModel.load 的命令数 + sru_vertex_disp 的装载计数"
             "（frame_start 清零）；旁路为 0")


# --------------------------------------------------------------------------- 假资产

def _small_disp_edge(seed: int = SMALL_SEED):
    """假资产的共享边块：边列长度 1/2/4/8/16 都出现，含无效边与钉住边。"""
    rng = np.random.default_rng(int(seed) ^ 0x5BD1E995)
    P = SMALL_PATCHES
    n_edges = 3 * P
    edge_len = np.array([1, 2, 4, 8, 16], dtype=np.int64)[
        rng.integers(0, 5, n_edges)]
    eid = rng.integers(0, n_edges, (P, 4), dtype=np.int64)
    eid[rng.integers(0, 2, (P, 4)) == 0] = -1
    pinned = rng.integers(0, 8, (P, 4)) == 0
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


class _SmallAsset:
    """24 片的小假资产：等级 0..4、8 种常数标志组合、四种步长。"""

    def __init__(self, seed: int = SMALL_SEED):
        rng = np.random.default_rng(int(seed))
        P = SMALL_PATCHES
        p = np.arange(P, dtype=np.int64)
        self.num_patches = P
        self.bake_disp_level_log2 = (p % 5).astype(np.uint8)
        self.bake_level_log2 = (p % 3).astype(np.uint8)
        self.bake_flags = (p % 8).astype(np.uint8)
        self.bake_disp_step_q16 = (1 + (p % 4)).astype(np.int32)
        self.bake_disp = []
        self.bake_color = []
        self.bake_alpha = []
        for q in range(P):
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
        self.disp_edge = _small_disp_edge(seed)

    def level_log2_tables(self):
        return self.bake_level_log2, self.bake_disp_level_log2


def small_image(base: int = SMALL_BASE):
    """假资产的映像与 meta。"""
    from sru.asset.ddrimage import build_image

    asset = _SmallAsset()
    image, meta = build_image(asset, base=int(base))
    return asset, image, meta


# --------------------------------------------------------------------------- Python 链

class _Patch:
    """一次装载后的这一片：步长、等级、边界记录、位移贴图块。"""

    __slots__ = ("step", "lvl", "rec", "tile")

    def __init__(self, step: int, lvl: int, rec: bytes, tile: np.ndarray):
        self.step = int(step)
        self.lvl = int(lvl)
        self.rec = rec
        self.tile = tile


def _words(recs):
    """装载记录的数据按 512 位小端字拼回字节（常数记录也补成 64 字节）。"""
    return b"".join(int(r["data"]).to_bytes(64, "little") for r in recs)


def _patch_from_load(out: dict) -> _Patch:
    """LoaderModel 的输出 → 采样 / 选择单元看到的内容。"""
    info = out["info"]
    lvl = int(info["disp_lvl"])
    L = 1 << lvl
    rec = _words([r for r in out["loads"] if int(r["kind"]) == 3])
    words = _words([r for r in out["loads"] if int(r["kind"]) == 0])
    if len(rec) != 128:
        raise ValueError(f"边界记录应是 128 字节，实际 {len(rec)}")
    if len(words) < L * L:
        raise ValueError(f"位移块 {len(words)} 字节 < 等级 {lvl} 的 {L * L} 个纹素")
    tile = np.frombuffer(words[:L * L], dtype=np.uint8).reshape(L, L).astype(np.int64)
    return _Patch(info["step_q16"], lvl, rec, tile)


def _run_chain(image: bytes, meta: dict, records: list):
    """把顶点记录走一遍硬件链，返回期望输出、中间量与统计。

    `records` 的元素是 None（frame_start）或顶点字典（pid / x / y / d / nx / ny /
    nz / u / v / user）。装载请求的顺序与 sru_vertex_disp 的门一致：frame_start
    清掉已装载面片，其余每次面片号变化发一次 `want_disp = 1`。
    """
    from sru.asset.ddrimage import LoaderModel
    from sru.core import dispedge, displace, texfetch

    model = LoaderModel(image, meta)
    cache: dict = {}
    loaded = None
    frame_loads = 0
    total_loads = 0
    cmds = 0

    out = {k: [] for k in ("x", "y", "d", "user")}
    mid = {k: [] for k in ("code", "step")}

    for rec in records:
        if rec is None:
            model.reset_frame()
            loaded = None
            frame_loads = 0
            continue
        p = int(rec["pid"])
        if loaded != p:
            res = model.load(p, True, False, False)
            cmds += len(res["cmds"])
            total_loads += 1
            frame_loads += 1
            cache[p] = _patch_from_load(res)
            loaded = p
        pat = cache[p]
        u = np.array([int(rec["u"])], dtype=np.int64)
        v = np.array([int(rec["v"])], dtype=np.int64)
        u16 = np.minimum(u, 65535)
        v16 = np.minimum(v, 65535)
        code = np.asarray(texfetch.disp_sample(pat.tile, 1 << pat.lvl, u16, v16),
                          dtype=np.int64)
        code2, step2 = dispedge.select(pat.rec, code, pat.step, u, v)
        ox, oy, od = displace.displace_q16(
            np.array([int(rec["x"])], dtype=np.int64),
            np.array([int(rec["y"])], dtype=np.int64),
            np.array([int(rec["d"])], dtype=np.int64),
            np.array([int(rec["nx"])], dtype=np.int64),
            np.array([int(rec["ny"])], dtype=np.int64),
            np.array([int(rec["nz"])], dtype=np.int64),
            code2, step2)
        out["x"].append(int(ox[0]))
        out["y"].append(int(oy[0]))
        out["d"].append(int(od[0]))
        out["user"].append(int(rec["user"]))
        mid["code"].append(int(code2[0]))
        mid["step"].append(int(step2[0]))

    out_cols = {k: np.array(v, dtype=np.int64) for k, v in out.items()}
    mid_cols = {k: np.array(v, dtype=np.int64) for k, v in mid.items()}
    stats = {"loads": total_loads, "frame_loads": frame_loads, "cmds": cmds}
    return out_cols, mid_cols, stats


def _chain_probe(asset, records: list, base: int):
    """对假资产 / 截获的正式资产顶点跑 Python 链（导出自检与测试共用）。"""
    from sru.asset.ddrimage import build_image

    image, meta = build_image(asset, base=int(base))
    return image, meta, _run_chain(image, meta, records)


# --------------------------------------------------------------------------- 小用例的顶点

_GRID = (0, 16384, 32768, 49152, 65536)


def _grid_order():
    """5×5 网格的访问顺序：先 16 个边界点，再 9 个内部点。

    内部点放最后：换片时流水里最后几个顶点是内部点（采样值不被来源选择覆盖），
    「不等流水排空就装载」这种错误才会改变结果。
    """
    boundary = [k for k in range(25) if k % 5 in (0, 4) or k // 5 in (0, 4)]
    inside = [k for k in range(25) if k not in set(boundary)]
    return boundary + inside


_SMALL_ORDER = _grid_order()


def _small_vertex(p: int, k: int) -> dict:
    """5×5 网格的第 k 个顶点：四角、四边、内部都有。"""
    g = _SMALL_ORDER[k]
    iu, iv = g % 5, g // 5
    u = _GRID[iu]
    v = _GRID[iv]
    return {
        "pid": p,
        "x": 200 + 31 * p + 7 * iu - 3 * iv,
        "y": -150 - 13 * p + 5 * iv + 2 * iu,
        "d": 4000 + 17 * p + 11 * iu + 13 * iv,
        "nx": (16384, -16384, 8192, -8192, 0)[(p + iu) % 5],
        "ny": (0, 8192, -8192, 16384, -16384)[(p + iv) % 5],
        "nz": (16384, 12288, -12288, 8192, -8192)[(p + 2 * iu + iv) % 5],
        "u": u,
        "v": v,
        "user": (p * 25 + k) & ((1 << UW) - 1),
    }


def small_records() -> list:
    """两帧的顶点记录：面片号不按升序，同一片分两段，第二帧第一片同号。"""
    recs: list = []

    def seg(p: int, a: int, b: int) -> None:
        for k in range(a, b):
            recs.append(_small_vertex(p, k))

    recs.append(None)                 # 第 1 帧开始
    seg(7, 0, 13)                     # 同一片分两段：7 的前 13 个
    seg(2, 0, 25)                     # 中间隔着别的片
    seg(7, 13, 25)                    # 7 的后 12 个（必须重新装载）
    seg(19, 0, 25)
    seg(4, 0, 25)
    seg(5, 0, 25)                     # 4..7 同一个目录字 / 步长字：元数据全命中
    seg(6, 0, 25)                     # （换片时装载单元最快，抓「不等排空」）
    seg(7, 0, 25)
    seg(11, 0, 25)
    seg(0, 0, 25)
    seg(23, 0, 25)
    seg(21, 0, 25)                    # 第 1 帧最后一片
    recs.append(None)                 # 第 2 帧开始
    seg(21, 0, 25)                    # 与第 1 帧最后一片同号：frame_start 后必须重装
    seg(3, 0, 25)
    seg(21, 0, 10)                    # 21 再分两段，中间隔 3
    seg(8, 0, 25)
    seg(21, 10, 25)
    seg(16, 0, 25)
    seg(5, 0, 25)
    seg(12, 0, 25)
    seg(1, 0, 25)
    seg(9, 0, 25)
    return recs


# --------------------------------------------------------------------------- 正式资产截获

def _asset_records(n: int):
    """渲一帧脸部机位，截获 prepare 的逐顶点输入与 displace_q16 的输出。

    返回 (records, golden)，golden 含截获的位移后位置、码值与步长（都按 records
    的顺序排好）。n 是取多少个面片（按面片号升序）。
    """
    if n < 1:
        raise ValueError(f"面片数必须 >= 1：{n}")
    if not ASSET.is_file():
        raise ValueError(
            f"vertex_disp_asset 需要正式资产 {ASSET.relative_to(REPO).as_posix()}"
            f"（仓库根的 tmp/m41_shade.sru）；没有这个文件就无法导出该用例")

    from sru.asset.format import read_sru
    from sru.asset.textures import dense_maps
    from sru.core import displace, fill, xp
    from sru.shading import lighting, shade
    from tools import evaluate_bake as E

    xp.set_backend("cpu")
    asset = read_sru(ASSET)
    table = shade.table_from_asset(asset)
    disp_map, color_map, alpha_map = dense_maps(asset)
    cam = E.make_camera("face", 200, 150)

    # 每次 prepare 是一个通道（相机 / 光源）；只留第 0 次（相机通道）。
    state = {"pass": -1, "uv": {}, "pos": {}}
    orig_prepare = fill.prepare
    orig_sample = fill._sample_attr_q16
    orig_disp = displace.displace_q16

    def prepare_wrapper(*args, **kwargs):
        state["pass"] += 1
        return orig_prepare(*args, **kwargs)

    def sample_wrapper(attr_map, vpatch, vu, vv):
        if attr_map is disp_map:
            p = state["pass"]
            state["uv"].setdefault(p, []).append((
                np.array(vpatch, dtype=np.int64, copy=True),
                np.array(vu, dtype=np.int64, copy=True),
                np.array(vv, dtype=np.int64, copy=True)))
        return orig_sample(attr_map, vpatch, vu, vv)

    def disp_wrapper(x_q, y_q, d_q, nx, ny, nz, code, step_q16, zero=128):
        out = orig_disp(x_q, y_q, d_q, nx, ny, nz, code, step_q16, zero=zero)
        state["pos"].setdefault(state["pass"], []).append(tuple(
            np.array(a, dtype=np.int64, copy=True)
            for a in (x_q, y_q, d_q, nx, ny, nz, code, step_q16) + tuple(out)))
        return out

    fill.prepare = prepare_wrapper
    fill._sample_attr_q16 = sample_wrapper
    displace.displace_q16 = disp_wrapper
    try:
        lighting.render_lit(asset, asset.control_points, cam,
                            disp_map=disp_map, color_map=color_map,
                            alpha_map=alpha_map, table=table, shadow=None)
    finally:
        fill.prepare = orig_prepare
        fill._sample_attr_q16 = orig_sample
        displace.displace_q16 = orig_disp

    uv_calls = state["uv"].get(0, [])
    pos_calls = state["pos"].get(0, [])
    if not uv_calls or not pos_calls:
        raise ValueError("vertex_disp_asset：相机通道没有截获到位移采样的顶点")
    uv = [np.concatenate([c[i] for c in uv_calls]) for i in range(3)]
    dp = [np.concatenate([c[i] for c in pos_calls]) for i in range(11)]
    pid, uu, vv = uv
    x, y, d, nx, ny, nz, code, step, ox, oy, od = dp
    if not (pid.size == uu.size == vv.size == x.size == y.size == d.size
            == nx.size == ny.size == nz.size == code.size == step.size
            == ox.size == oy.size == od.size):
        raise ValueError("vertex_disp_asset：截获的各列长度不一致")

    # 面片号升序取前 n 片；片内保持原来的到达顺序。
    pids = np.unique(pid)[:n]
    mask = np.isin(pid, pids)
    order = np.argsort(pid[mask], kind="stable")
    idx = np.flatnonzero(mask)[order]
    used = int(idx.size)
    if used == 0:
        raise ValueError("vertex_disp_asset：没有截获到顶点")

    user = np.arange(used, dtype=np.int64) & ((1 << UW) - 1)
    recs = [{
        "pid": int(pid[i]),
        "x": int(x[i]), "y": int(y[i]), "d": int(d[i]),
        "nx": int(nx[i]), "ny": int(ny[i]), "nz": int(nz[i]),
        "u": int(uu[i]), "v": int(vv[i]),
        "user": int(user[k]),
    } for k, i in enumerate(idx)]
    golden = {
        "x": ox[idx], "y": oy[idx], "d": od[idx], "user": user,
        "code": code[idx], "step": step[idx],
    }
    print(f"vertex_disp_asset 截获：{pids.size} 片、{used} 个顶点"
          f"（截获共 {pid.size} 个，u/v 范围 {int(uu.min())}..{int(uu.max())} / "
          f"{int(vv.min())}..{int(vv.max())}）", flush=True)
    return asset, recs, golden


def _asset_export(params: dict):
    from sru.asset.ddrimage import build_image

    n = int(params["n"])
    asset, recs, golden = _asset_records(n)
    image, meta = build_image(asset, base=ASSET_BASE)
    out, mid, st = _run_chain(image, meta, recs)

    # 导出自检：Python 链 == 金模型截获。
    d_code = int(np.count_nonzero(mid["code"] != golden["code"]))
    d_step = int(np.count_nonzero(mid["step"] != golden["step"]))
    d_x = int(np.count_nonzero(out["x"] != golden["x"]))
    d_y = int(np.count_nonzero(out["y"] != golden["y"]))
    d_d = int(np.count_nonzero(out["d"] != golden["d"]))
    print(f"vertex_disp_asset 自检：{len(recs)} 个顶点，码值不同 {d_code}、"
          f"步长不同 {d_step}、位置不同 {d_x + d_y + d_d}", flush=True)
    if d_code or d_step or d_x or d_y or d_d:
        bad = int(np.argmax(np.concatenate([
            (mid["code"] != golden["code"]),
            (mid["step"] != golden["step"]),
            (out["x"] != golden["x"]),
            (out["y"] != golden["y"]),
            (out["d"] != golden["d"])])))
        raise ValueError(
            f"Python 链与金模型截获不同：第一个不一致在顶点 {bad}（码值 "
            f"{int(mid['code'][bad])} vs {int(golden['code'][bad])}，步长 "
            f"{int(mid['step'][bad])} vs {int(golden['step'][bad])}，位置 "
            f"({int(out['x'][bad])},{int(out['y'][bad])},{int(out['d'][bad])}) vs "
            f"({int(golden['x'][bad])},{int(golden['y'][bad])},{int(golden['d'][bad])})）")

    ins = [
        _cfg_stream(1, meta),
        _img_stream(image),
        _in_stream(_pack_records(recs)),
    ]
    exps = [
        _out_stream({"x": golden["x"], "y": golden["y"], "d": golden["d"],
                     "user": golden["user"]}, _SRC_OUT),
        _stat_stream(st["frame_loads"], st["cmds"]),
    ]
    return ins, exps


# --------------------------------------------------------------------------- 旁路

def _bypass_records(n: int):
    """旁路用例的顶点：正式资产存在时与 vertex_disp_asset 同一批。"""
    if ASSET.is_file():
        _asset, recs, _golden = _asset_records(n)
        return recs
    # 没有正式资产：用假资产的顶点（不装载，内容不影响结果）。
    return [r for r in small_records() if r is not None]


def _bypass_export(params: dict):
    n = int(params["n"])
    if n < 1:
        raise ValueError(f"面片数必须 >= 1：{n}")
    recs = _bypass_records(n)
    cols = _pack_records(recs)
    out = {"x": cols["x"].copy(), "y": cols["y"].copy(),
           "d": cols["d"].copy(), "user": cols["user"].copy()}
    image = bytes(64)                       # 一个 0 字；旁路不应发任何读命令
    meta = {"base": 0, "dir_words": 0, "bnd_word0": 0, "words": 1}
    print(f"vertex_disp_bypass 向量：{len(recs)} 个顶点（cfg_disp_en = 0）",
          flush=True)
    return ([_cfg_stream(0, meta), _img_stream(image),
             _in_stream(cols)],
            [_out_stream(out, _SRC_OUT), _stat_stream(0, 0)])


# --------------------------------------------------------------------------- 小用例

def _small_export(params: dict):
    asset, image, meta = small_image()
    recs = small_records()
    out, _mid, st = _run_chain(image, meta, recs)
    print(f"vertex_disp_small 向量：{len(recs)} 条记录（"
          f"{sum(1 for r in recs if r is None)} 次 frame_start、"
          f"{sum(1 for r in recs if r is not None)} 个顶点）、假资产 "
          f"{asset.num_patches} 片、装载 {st['loads']} 次（末帧 {st['frame_loads']}）、"
          f"读命令 {st['cmds']} 条", flush=True)
    return ([_cfg_stream(1, meta), _img_stream(image),
             _in_stream(_pack_records(recs))],
            [_out_stream(out, _SRC_OUT),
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
        "x": np.zeros(n, dtype=np.int64),
        "y": np.zeros(n, dtype=np.int64),
        "d": np.zeros(n, dtype=np.int64),
        "nx": np.zeros(n, dtype=np.int64),
        "ny": np.zeros(n, dtype=np.int64),
        "nz": np.zeros(n, dtype=np.int64),
        "u": np.zeros(n, dtype=np.int64),
        "v": np.zeros(n, dtype=np.int64),
        "user": np.zeros(n, dtype=np.int64),
    }
    for i, r in enumerate(records):
        if r is None:
            cols["start"][i] = 1
            continue
        for key in ("pid", "x", "y", "d", "nx", "ny", "nz", "u", "v", "user"):
            cols[key][i] = int(r[key])
    return cols


def _cfg_stream(disp_en: int, meta: dict):
    return Stream(
        arg="cfg", fields=list(CFG_FIELDS),
        columns={
            "disp_en": np.array([int(disp_en)], dtype=np.int64),
            "tex_base": np.array([int(meta["base"])], dtype=np.int64),
            "dir_words": np.array([int(meta["dir_words"])], dtype=np.int64),
            "bnd_base": np.array([int(meta["base"]) + int(meta["bnd_word0"])],
                                 dtype=np.int64),
        },
        source=_SRC_CFG)


def _img_stream(image: bytes):
    return Stream(arg="img", fields=list(IMG_FIELDS),
                  columns={"data": _image_words(image)}, source=_SRC_IMG)


def _in_stream(cols: dict):
    return Stream(arg="in", fields=list(IN_FIELDS), columns=cols, source=_SRC_IN)


def _out_stream(cols: dict, source: str):
    return Stream(arg="out", fields=list(OUT_FIELDS), columns=cols,
                  source=source, mode="ordered")


def _stat_stream(loads: int, cmds: int):
    return Stream(arg="stat", fields=list(STAT_FIELDS),
                  columns={
                      "loads": np.array([int(loads)], dtype=np.int64),
                      "cmds": np.array([int(cmds)], dtype=np.int64),
                      "err": np.array([0], dtype=np.int64),
                  },
                  source=_SRC_STAT, mode="ordered")


# --------------------------------------------------------------------------- 登记

CASES["vertex_disp_asset"] = Case(
    name="vertex_disp_asset",
    top="tb_vertex_disp",
    sources=list(_SOURCES),
    export=_asset_export,
    default_n=400,
)

CASES["vertex_disp_bypass"] = Case(
    name="vertex_disp_bypass",
    top="tb_vertex_disp",
    sources=list(_SOURCES),
    export=_bypass_export,
    default_n=400,
)

CASES["vertex_disp_small"] = Case(
    name="vertex_disp_small",
    top="tb_vertex_disp",
    sources=list(_SOURCES),
    export=_small_export,
    default_n=0,
)
