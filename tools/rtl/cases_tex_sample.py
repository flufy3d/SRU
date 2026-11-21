#!/usr/bin/env python
"""贴图采样单元 `sru_tex_sample` 的仿真用例。

一片贴图块 = 等级 `lvl`（L = 1 << lvl，0..6）+ L×L 个纹素。输入流是两类记录按
「先装载整片、再采样 2000 次」的顺序排好的一段：

    ld  lvl  idx  texel  u  v  user

`ld = 1` 是装载记录（`idx` = 块内行优先下标 iv*L + iu，`texel` = 纹素值），
`ld = 0` 是采样记录（`u`、`v` 是坐标，KIND 0/1 是 Q16，KIND 2 只用低 8 位）。
测试平台按顺序执行：装载记录等流水排空后写一个纹素，采样记录发一次采样请求。
输出流每条采样一条：`user`（原样带回）、`data`。

三个用例：

- `tex_disp`：8 位纹素、Q16 权重，期望 `texfetch.disp_sample`；
- `tex_alpha`：8 位纹素、Q8 权重，期望 `texfetch.alpha_sample`；
- `tex_color`：RGB565 纹素、Q8 权重，期望 `texfetch.color_sample_565` 打包成
  `{r5, g6, b5}`（r 在 15:11、g 在 10:5、b 在 4:0）。

每片 2000 个采样：一半在坐标范围上均匀随机，一半取边界——0、最大值、每个稠密
格点两侧 ±1；KIND 1 还取两级截断（t >> 8 与 t8 >> 2）的跳变点，KIND 2 取 u8 的
跳变点。边界那一半里 u / v 交替只动一个方向，另外每三条约一条两个方向都取边界。

跑法：

    python -m tools.rtl_sim tex_disp
    python -m tools.rtl_sim tex_alpha --seed 7 --bp 60
    python -m tools.rtl_sim tex_color --bp 0

期望值只从金模型导出，导出脚本不自己算混合。
"""

from __future__ import annotations

import numpy as np

from tools.rtl.cases import CASES, Case, Stream
from tools.rtl.vec import Field

SAMPLES_PER_TILE = 2000          # 每片贴图块的采样数
TILE_LEVELS = 7                  # 等级 0..6

IN_FIELDS = [
    Field("ld", 1, False),
    Field("lvl", 3, False),
    Field("idx", 12, False),
    Field("texel", 16, False),
    Field("u", 16, False),
    Field("v", 16, False),
    Field("user", 16, False),
]

OUT_FIELDS = [
    Field("user", 16, False),
    Field("data", 16, False),
]

TEX_SOURCE_IN = ("tools.rtl.cases_tex_sample._tile_records（随机纹素 + 均匀 / 边界采样）")
TEX_SOURCE_OUT = ("sru.core.texfetch.disp_sample / alpha_sample / color_sample_565"
                  "（颜色打包成 {r5,g6,b5}）")

_SOURCES = [
    "rtl/src/sru_tex_sample.sv",
    "rtl/tb/tb_clkrst.sv",
    "rtl/tb/vec_source.sv",
    "rtl/tb/vec_sink.sv",
    "rtl/tb/tb_tex_sample.sv",
]

_KIND_NAME = {0: "disp", 1: "alpha", 2: "color"}


# --------------------------------------------------------------------------- 采样坐标

def _boundary_values(kind: int) -> np.ndarray:
    """边界采样值：0、最大值、每个稠密格点两侧 ±1。

    - KIND 0：Q16 坐标，i0 = (t*63) >> 16 的跳变点在 ceil(k*65536/63)；
    - KIND 1：Q16 坐标，先 t8 = t >> 8（跳变点 256k），再 u8 = t8 >> 2（跳变点 1024k）；
    - KIND 2：u8，i0 = u8 >> 2 的跳变点在 4k。

    每个跳变点取 b-1、b、b+1（截到合法范围），保证跨格点的两侧都采到。
    """
    if kind == 2:
        vals = {0, 255}
        for k in range(1, 64):
            b = 4 * k
            for d in (-1, 0, 1):
                vals.add(min(max(b + d, 0), 255))
    elif kind == 0:
        vals = {0, 65535}
        for k in range(1, 64):
            b = -(-k * 65536 // 63)          # ceil(k*65536/63)
            for d in (-1, 0, 1):
                vals.add(min(max(b + d, 0), 65535))
    else:
        vals = {0, 65535}
        for k in range(1, 256):
            b = 256 * k                      # t8 = t >> 8 的跳变
            for d in (-1, 0, 1):
                vals.add(min(max(b + d, 0), 65535))
        for k in range(1, 64):
            b = 1024 * k                     # t8 里 u8 = t8 >> 2 的跳变
            for d in (-1, 0, 1):
                vals.add(min(max(b + d, 0), 65535))
    return np.array(sorted(vals), dtype=np.int64)


def _sample_coords(kind: int, n: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """一片贴图块的 n 个采样坐标：一半均匀随机、一半取边界。

    KIND 2 的坐标仍给 16 位：只有低 8 位是 u8 / v8，高 8 位随机（验证硬件忽略它）。
    """
    n_uni = n // 2
    n_bnd = n - n_uni
    u = rng.integers(0, 65536, n, dtype=np.int64)
    v = rng.integers(0, 65536, n, dtype=np.int64)
    if n_bnd:
        bnd = _boundary_values(kind)
        i = np.arange(n_bnd, dtype=np.int64)
        mode = i % 3                       # 0：u 边界；1：v 边界；2：两边都边界
        # 用不同的步长挑边界值，避免 u、v 永远取同一对。
        if kind == 2:
            # 低 8 位取边界值，高 8 位保留随机值（硬件应当忽略）。
            u_b = (u[n_uni:] & 0xff00) | bnd[(i * 37) % bnd.size]
            v_b = (v[n_uni:] & 0xff00) | bnd[(i * 61) % bnd.size]
        else:
            u_b = bnd[(i * 37) % bnd.size]
            v_b = bnd[(i * 61) % bnd.size]
        u[n_uni:] = np.where(mode == 1, u[n_uni:], u_b)
        v[n_uni:] = np.where(mode == 0, v[n_uni:], v_b)
    return u, v


# --------------------------------------------------------------------------- 向量

def _tile_records(kind: int, params: dict):
    """拼出 n 片贴图块的记录：每片先装载 L×L 个纹素，再 2000 个采样。"""
    from sru.core import texfetch

    n_tiles = int(params["n"])
    seed = int(params["seed"])
    if n_tiles < 0:
        raise ValueError(f"贴图块片数不能为负：{n_tiles}")
    rng = np.random.default_rng(seed)
    texel_max = 1 << (8 if kind < 2 else 16)

    ld = []
    lvl_col = []
    idx_col = []
    texel_col = []
    u_col = []
    v_col = []
    user_col = []
    exp_data = []
    exp_user = []
    lvl_count = [0] * TILE_LEVELS
    total_samples = 0
    total_loads = 0

    for t in range(n_tiles):
        lvl = t % TILE_LEVELS
        L = 1 << lvl
        tile = rng.integers(0, texel_max, (L, L), dtype=np.int64)
        n_tex = L * L

        ld.append(np.ones(n_tex, dtype=np.int64))
        lvl_col.append(np.full(n_tex, lvl, dtype=np.int64))
        idx_col.append(np.arange(n_tex, dtype=np.int64))
        texel_col.append(tile.reshape(-1))
        u_col.append(np.zeros(n_tex, dtype=np.int64))
        v_col.append(np.zeros(n_tex, dtype=np.int64))
        user_col.append(np.zeros(n_tex, dtype=np.int64))
        total_loads += n_tex
        lvl_count[lvl] += 1

        u, v = _sample_coords(kind, SAMPLES_PER_TILE, rng)
        if kind == 0:
            data = np.asarray(texfetch.disp_sample(tile, L, u, v), dtype=np.int64)
        elif kind == 1:
            data = np.asarray(texfetch.alpha_sample(tile, L, u, v), dtype=np.int64)
        else:
            # 颜色：只用低 8 位，高 8 位被硬件忽略。
            r5, g6, b5 = texfetch.color_sample_565(tile, L, u & 0xff, v & 0xff)
            data = ((np.asarray(r5, dtype=np.int64) << 11)
                    | (np.asarray(g6, dtype=np.int64) << 5)
                    | np.asarray(b5, dtype=np.int64))
        n_samp = int(u.size)
        if data.size != n_samp or u.size != v.size:
            raise AssertionError(f"第 {t} 片：采样数与期望值条数不符")
        if int(data.min()) < 0 or int(data.max()) >= (1 << (8 if kind < 2 else 16)):
            raise AssertionError(f"第 {t} 片：期望值超出 {8 if kind < 2 else 16} 位")
        user = np.arange(total_samples, total_samples + n_samp, dtype=np.int64)

        ld.append(np.zeros(n_samp, dtype=np.int64))
        lvl_col.append(np.full(n_samp, lvl, dtype=np.int64))
        idx_col.append(np.zeros(n_samp, dtype=np.int64))
        texel_col.append(np.zeros(n_samp, dtype=np.int64))
        u_col.append(u)
        v_col.append(v)
        user_col.append(user)
        exp_data.append(data)
        exp_user.append(user)
        total_samples += n_samp

    if total_samples >= (1 << 16):
        raise ValueError(f"采样总数 {total_samples} 超出 user 字段的 16 位")

    cols = {
        "ld": np.concatenate(ld),
        "lvl": np.concatenate(lvl_col),
        "idx": np.concatenate(idx_col),
        "texel": np.concatenate(texel_col),
        "u": np.concatenate(u_col),
        "v": np.concatenate(v_col),
        "user": np.concatenate(user_col),
    }
    out_cols = {
        "user": np.concatenate(exp_user),
        "data": np.concatenate(exp_data),
    }
    if cols["ld"].size != total_loads + total_samples:
        raise AssertionError("输入记录条数不符")

    name = _KIND_NAME[kind]
    print(f"tex_{name} 向量：{n_tiles} 片贴图块（等级分布 {lvl_count}）、"
          f"{total_loads} 个装载、{total_samples} 个采样（seed={seed}）", flush=True)
    return cols, out_cols, total_loads, total_samples


def _export(kind: int, params: dict):
    cols, out_cols, _loads, samples = _tile_records(kind, params)
    if samples != len(out_cols["data"]):
        raise AssertionError("期望输出条数不符")
    in_stream = Stream(arg="in", fields=list(IN_FIELDS), columns=cols,
                       source=TEX_SOURCE_IN)
    out_stream = Stream(arg="out", fields=list(OUT_FIELDS), columns=out_cols,
                        source=TEX_SOURCE_OUT, mode="ordered")
    return [in_stream], [out_stream]


# --------------------------------------------------------------------------- 登记

for _kind in (0, 1, 2):
    _name = f"tex_{_KIND_NAME[_kind]}"
    CASES[_name] = Case(
        name=_name,
        top=f"tb_{_name}",
        sources=list(_SOURCES),
        export=(lambda k: (lambda params: _export(k, params)))(_kind),
        default_n=14,
    )
