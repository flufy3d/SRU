#!/usr/bin/env python
"""G-buffer 打包单元 `sru_gbuf_pack` 的仿真用例。

一条输入 = 一个被覆盖像素的 (tag, depth, patch, low16, nx, ny, nz)，一条期望输出 =
(tag, depth, word)。两部分一起对拍：

  1. **真实整帧**：茶壶与圆环默认机位（800x600，eye (0,2.2,4) -> 原点，rate 1.0，
     默认可见性路径 `quantize.render_scene`）各渲染一帧，取全部被覆盖像素的
     depth（Q16）、normal（Q1.14）、patch_id，低 16 位取 `golden.unpack_gbuffer(frame.gbuffer)`
     的 `u`、`v` 拼成 `(u8 << 8) | v8`。期望 word 直接就是同一像素上 `frame.gbuffer`
     的值——拿金模型的成品帧对拍。导出时断言：把这些输入再喂回
     `golden._pack_gbuffer` 得到的整幅帧与 `frame.gbuffer` 逐位相同。
     `n < 50000` 时每个场景只取前 `n` 个被覆盖像素（让测试跑得快）。
  2. **固定边界**：每个特殊法线配 6 个深度（0、15、16、2^20-1、2^20、2^28-1），
     patch 在 0 / 16383 之间轮换、low16 在 0 / 0xFFFF 之间轮换；特殊法线含六个轴端、
     全零、单位向量、各分量 ±16385 的单轴与全非零组合、nz = 0 与 nz = -1 的折叠分界。
  3. **随机**（`default_rng(seed)`，`n` 条）：法线一半是 `fill._normalize_q14` 归一化的
     Q1.14 方向，一半是各分量在 ±16385 上均匀的任意整数；depth、patch、low16 全范围随机。

第 2、3 部分的期望走 `golden._pack_gbuffer(depth, normal, patch, u8, v8, 1, N)`，
其中 `u8 = low16 >> 8`、`v8 = low16 & 0xFF`。`mode = "ordered"`。

跑法：

    python -m tools.rtl_sim gbuf_pack
    python -m tools.rtl_sim gbuf_pack --bp 0
    python -m tools.rtl_sim gbuf_pack --n 5000 --bp 80 --seed 3
"""

from __future__ import annotations

import numpy as np

from tools.rtl.cases import (CASES, Case, Stream, RECIP_LUT_FIELDS,
                             RECIP_LUT_SOURCE)
from tools.rtl.vec import Field

WIDTH, HEIGHT = 800, 600
EYE = (0.0, 2.2, 4.0)           # 与 cases_dice_front / fd_dicer 的默认机位相同
TARGET = (0.0, 0.0, 0.0)

REAL_N_CAP = 50000              # n 小于这个数时真实帧只取每个场景的前 n 个像素

GBUF_IN_FIELDS = [
    Field("tag", 32, False),
    Field("depth", 28, False),
    Field("patch", 14, False),
    Field("low16", 16, False),
    Field("nx", 16, True),
    Field("ny", 16, True),
    Field("nz", 16, True),
]

GBUF_OUT_FIELDS = [
    Field("tag", 32, False),
    Field("depth", 28, False),
    Field("word", 64, False),
]

GBUF_IN_SOURCE = ("tools.rtl.cases_gbuf（茶壶 / 圆环默认机位整帧的被覆盖像素 + "
                  "固定边界 + 随机）")
GBUF_OUT_SOURCE = "sru.core.golden._pack_gbuffer"

# 边界列表里的深度、patch、low16 取值（规范第 4 项）。
BOUNDARY_DEPTHS = (0, 15, 16, (1 << 20) - 1, 1 << 20, (1 << 28) - 1)
BOUNDARY_PATCHES = (0, (1 << 14) - 1)
BOUNDARY_LOW16 = (0, 0xFFFF)


def _boundary_normals() -> np.ndarray:
    """固定边界的法线（Q1.14，16 位有符号）：轴端、零、单位向量、±16385 组合、折叠分界。"""
    m = 16385                       # 归一化单元能输出的最大分量
    vals = [
        (0, 0, 16384), (0, 0, -16384),
        (16384, 0, 0), (-16384, 0, 0),
        (0, 16384, 0), (0, -16384, 0),
        (0, 0, 0),
        (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
        (1, 1, 1), (-1, -1, -1),
        # nz = 0 与 nz = -1：下半球折叠的分界
        (m, m, 0), (-m, m, 0), (m, -m, 0), (-m, -m, 0),
        (m, m, -1), (-m, m, -1), (m, -m, -1), (-m, -m, -1),
        # 各分量 ±16385 的单轴与全非零（2^3）组合
        (m, 0, 0), (-m, 0, 0), (0, m, 0), (0, -m, 0), (0, 0, m), (0, 0, -m),
        (m, m, m), (-m, m, m), (m, -m, m), (-m, -m, m),
        (m, m, -m), (-m, m, -m), (m, -m, -m), (-m, -m, -m),
    ]
    return np.array(vals, dtype=np.int64)


def _gbuf_boundary() -> dict:
    """固定边界输入：每个特殊法线配 6 个深度，patch / low16 轮换覆盖两个极值。"""
    normals = _boundary_normals()
    n_norm = normals.shape[0]
    n_dep = len(BOUNDARY_DEPTHS)

    depth = np.tile(np.array(BOUNDARY_DEPTHS, dtype=np.int64), n_norm)
    normal = np.repeat(normals, n_dep, axis=0)
    n = normal.shape[0]
    idx = np.arange(n, dtype=np.int64)
    patch = np.array(BOUNDARY_PATCHES, dtype=np.int64)[idx % 2]
    low16 = np.array(BOUNDARY_LOW16, dtype=np.int64)[(idx // 2) % 2]
    return {"depth": depth, "normal": normal, "patch": patch, "low16": low16}


_REAL_CACHE: dict = {}


def _real_frames() -> list[dict]:
    """茶壶与圆环默认机位的整帧：被覆盖像素的 depth / 法线 / patch / low16 / 期望字。

    渲染一次缓存起来（导出与对拍在同一个进程里共用）。导出时顺带断言：
    用 `golden._pack_gbuffer` 重算整幅帧与 `frame.gbuffer` 逐位相同。
    """
    if "frames" in _REAL_CACHE:
        return _REAL_CACHE["frames"]

    from sru.core import golden, quantize
    from sru.scene.raster import Camera, look_at
    from sru.scene.scenes import teapot, torus

    cam = Camera(width=WIDTH, height=HEIGHT, view=look_at(EYE, TARGET))
    frames = []
    for name, scene_fn in (("teapot", teapot), ("torus", torus)):
        frame = quantize.render_scene(scene_fn(), cam, rate=1.0)
        depth = np.asarray(frame.depth, dtype=np.int64)
        normal = np.asarray(frame.normal, dtype=np.int64)
        patch = np.asarray(frame.patch_id, dtype=np.int64)
        gbuf = np.asarray(frame.gbuffer, dtype=np.uint64)
        if depth.shape != (HEIGHT, WIDTH) or normal.shape != (HEIGHT, WIDTH, 3):
            raise ValueError(f"{name}：帧形状不对 depth {depth.shape}、normal {normal.shape}")

        # 低 16 位取金模型解包出的 u8 / v8（参数模式），再拼回 low16。
        un = golden.unpack_gbuffer(gbuf)
        low16_img = ((np.asarray(un["u"], dtype=np.int64) << 8)
                     | np.asarray(un["v"], dtype=np.int64))
        if int(low16_img.min()) < 0 or int(low16_img.max()) > 0xFFFF:
            raise ValueError(f"{name}：u8/v8 超出 8 位")

        # 断言：金模型重算整帧与成品帧逐位相同（期望值不是导出脚本自己算的）。
        rec = golden._pack_gbuffer(depth.reshape(-1),
                                   normal.reshape(-1, 3),
                                   patch.reshape(-1),
                                   (low16_img >> 8).reshape(-1),
                                   (low16_img & 0xFF).reshape(-1),
                                   HEIGHT, WIDTH)
        if not np.array_equal(np.asarray(rec, dtype=np.uint64), gbuf.reshape(-1)):
            bad = int(np.count_nonzero(np.asarray(rec, dtype=np.uint64)
                                       != gbuf.reshape(-1)))
            raise ValueError(f"{name}：_pack_gbuffer 重算与 frame.gbuffer 有 {bad} 处不同")

        cov = (depth != -1).reshape(-1)
        frames.append({
            "name": name,
            "depth": depth.reshape(-1)[cov],
            "normal": normal.reshape(-1, 3)[cov],
            "patch": patch.reshape(-1)[cov],
            "u8": (low16_img.reshape(-1)[cov] >> 8) & 0xFF,
            "v8": low16_img.reshape(-1)[cov] & 0xFF,
            "word": gbuf.reshape(-1)[cov],
        })

    _REAL_CACHE["frames"] = frames
    return frames


def _gbuf_random(rng, n: int) -> dict:
    """随机输入：法线一半是归一化的 Q1.14 方向、一半是 ±16385 上的任意整数。"""
    from sru.core import fill

    half = n // 2
    v = rng.integers(-(1 << 20), (1 << 20) + 1, (half, 3), dtype=np.int64)
    v[v.sum(axis=1) == 0, 0] = 1
    n_norm = np.asarray(fill._normalize_q14(v), dtype=np.int64)
    n_flat = rng.integers(-16385, 16386, (n - half, 3), dtype=np.int64)
    normal = np.concatenate([n_norm, n_flat], axis=0)
    return {
        "depth": rng.integers(0, 1 << 28, n, dtype=np.int64),
        "normal": normal,
        "patch": rng.integers(0, 1 << 14, n, dtype=np.int64),
        "low16": rng.integers(0, 1 << 16, n, dtype=np.int64),
    }


def _gbuf_pack_expected(depth, normal, patch, low16) -> np.ndarray:
    """第 2、3 部分的期望：整批走 `golden._pack_gbuffer`（u8/v8 由 low16 拆出）。"""
    from sru.core import golden

    depth = np.asarray(depth, dtype=np.int64)
    normal = np.asarray(normal, dtype=np.int64).reshape(-1, 3)
    patch = np.asarray(patch, dtype=np.int64).reshape(-1)
    low16 = np.asarray(low16, dtype=np.int64).reshape(-1)
    n = depth.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.uint64)
    out = golden._pack_gbuffer(depth, normal, patch, low16 >> 8, low16 & 0xFF, 1, n)
    return np.asarray(out, dtype=np.uint64)


def _gbuf_export(params: dict) -> tuple[list[Stream], list[Stream]]:
    """G-buffer 打包向量：lut 流是倒数查找表，in 流 = 真实整帧 + 边界 + 随机。"""
    from sru.core import golden

    n = int(params["n"])
    seed = int(params["seed"])
    if n < 0:
        raise ValueError(f"n 不能为负：{n}")
    rng = np.random.default_rng(seed)

    # n < 50000 时每个场景只取前 n 个被覆盖像素；n >= 50000 时取全部被覆盖像素。
    take = None if n >= REAL_N_CAP else n
    real_parts = []
    real_words = []
    for frame in _real_frames():
        sel = slice(None) if take is None else slice(0, take)
        real_parts.append({
            "depth": frame["depth"][sel],
            "normal": frame["normal"][sel],
            "patch": frame["patch"][sel],
            "low16": (np.asarray(frame["u8"][sel], dtype=np.int64) << 8)
                     | np.asarray(frame["v8"][sel], dtype=np.int64),
        })
        real_words.append(np.asarray(frame["word"][sel], dtype=np.uint64))
    n_real = sum(p["depth"].shape[0] for p in real_parts)

    bnd = _gbuf_boundary()
    rnd = _gbuf_random(rng, n)

    depth = np.concatenate([p["depth"] for p in real_parts]
                           + [bnd["depth"], rnd["depth"]]).astype(np.int64)
    normal = np.concatenate([p["normal"] for p in real_parts]
                            + [bnd["normal"], rnd["normal"]]).astype(np.int64)
    patch = np.concatenate([p["patch"] for p in real_parts]
                           + [bnd["patch"], rnd["patch"]]).astype(np.int64)
    low16 = np.concatenate([p["low16"] for p in real_parts]
                           + [bnd["low16"], rnd["low16"]]).astype(np.int64)

    total = int(depth.shape[0])
    if total != n_real + bnd["depth"].shape[0] + n:
        raise ValueError(f"向量条数 {total} 与各部分之和不符")
    if int(depth.min()) < 0 or int(depth.max()) >= (1 << 28):
        raise ValueError("深度超出 28 位")
    n_hi, n_lo = int(normal.max()), int(normal.min())
    if n_hi > 16385 or n_lo < -16385:
        raise ValueError(f"法线分量超出 Q1.14 的 ±16385：[{n_lo}, {n_hi}]")

    # 期望：真实部分直接用成品帧；边界与随机走 _pack_gbuffer（导出时已断言两者一致）。
    word = np.concatenate(real_words
                          + [_gbuf_pack_expected(bnd["depth"], bnd["normal"],
                                                 bnd["patch"], bnd["low16"]),
                             _gbuf_pack_expected(rnd["depth"], rnd["normal"],
                                                 rnd["patch"], rnd["low16"])])
    if word.shape[0] != total:
        raise ValueError(f"期望条数 {word.shape[0]} 与输入 {total} 不符")

    tag = np.arange(total, dtype=np.int64)
    print(f"gbuf_pack 向量：{total} 条（真实 {n_real}、边界 "
          f"{bnd['depth'].shape[0]}、随机 {n}，seed={seed}）", flush=True)

    # 位宽统计（RTL 模块注释里记的就是这组数）：l1、原始 ax/ay、r、s。
    for label, nl in (("真实", normal[:n_real]),
                      ("边界+随机", normal[n_real:])):
        if nl.shape[0] == 0:
            continue
        l1g = np.abs(nl).sum(axis=1)
        l1g = np.where(l1g == 0, 1, l1g)
        rg, sg = golden.reciprocal(l1g)
        hg = np.left_shift(np.ones_like(sg), sg - 1)
        axg = np.right_shift(np.abs(nl[:, 0]) * 255 * rg + hg, sg)
        ayg = np.right_shift(np.abs(nl[:, 1]) * 255 * rg + hg, sg)
        pg = np.maximum(np.abs(nl[:, 0]) * 255 * rg, np.abs(nl[:, 1]) * 255 * rg)
        print(f"  {label} {nl.shape[0]} 条：l1 {int(l1g.min())}..{int(l1g.max())}，"
              f"|n|*255 最大 {int(np.abs(nl).max()) * 255}，"
              f"乘积 |n|*255*r 最大 {int(pg.max())}，"
              f"ax/ay 原始最大 {int(axg.max())}/{int(ayg.max())}，"
              f"r {int(rg.min())}..{int(rg.max())}，s {int(sg.min())}..{int(sg.max())}",
              flush=True)

    lut_stream = Stream(
        arg="lut",
        fields=list(RECIP_LUT_FIELDS),
        columns={
            "addr": np.arange(1 << golden.RECIP_LUT_INDEX_BITS, dtype=np.int64),
            "data": np.asarray(golden.RECIP_LUT, dtype=np.int64),
        },
        source=RECIP_LUT_SOURCE,
    )
    in_stream = Stream(
        arg="in",
        fields=list(GBUF_IN_FIELDS),
        columns={
            "tag": tag,
            "depth": depth,
            "patch": patch,
            "low16": low16,
            "nx": normal[:, 0],
            "ny": normal[:, 1],
            "nz": normal[:, 2],
        },
        source=GBUF_IN_SOURCE,
    )
    out_stream = Stream(
        arg="out",
        fields=list(GBUF_OUT_FIELDS),
        columns={"tag": tag.copy(), "depth": depth.copy(), "word": word},
        source=GBUF_OUT_SOURCE,
        mode="ordered",
    )
    return [lut_stream, in_stream], [out_stream]


CASES["gbuf_pack"] = Case(
    name="gbuf_pack",
    top="tb_gbuf_pack",
    sources=[
        "rtl/tb/common/tb_clkrst.sv",
        "rtl/tb/common/vec_source.sv",
        "rtl/tb/common/vec_sink.sv",
        "rtl/src/common/sru_recip.sv",
        "rtl/src/fill/sru_gbuf_pack.sv",
        "rtl/tb/fill/tb_gbuf_pack.sv",
    ],
    export=_gbuf_export,
    default_n=50000,
)
