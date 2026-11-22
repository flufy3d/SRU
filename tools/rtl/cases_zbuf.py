#!/usr/bin/env python
"""z-buffer 读-改-写单元 `sru_zbuf` 的仿真用例。

三个场景：

- `zbuf_small`（顶层 `tb_zbuf_small`，NPIX = 64、AW = 6）：随机片段流，深度只取
  5 档、载荷只从一个 16 值池子里取（制造「深度相同、载荷相同」和「深度相同、
  载荷不同」两种平局），并掺入若干段连续 2–6 拍写同一像素（深度递减 / 相同 /
  递增）的序列压前递。8 个像素永远不写，留作空像素。期望值整批走金模型
  `sru.core.zbuffer.run_zbuffer`（read_latency=2、pipeline_stages=2、
  forward_depth=4），导出时再断言它等于「每个地址取 (depth, payload) 字典序
  最小」的直接计算——裁决与写入顺序无关。
- `zbuf_teapot` / `zbuf_torus`（顶层 `tb_zbuf_frame`，NPIX = 480000、AW = 19）：
  800x600 整帧。写入来自 `fill._fill_quads(prep, "exact_interp", 0, "interp")`，
  每条写入的 64 位载荷照抄 `fill._resolve` 里算 `word` 的那几行；输入顺序用
  `default_rng(seed)` 随机打乱。期望值是 `fill.render_prepared` 的 depth 与
  gbuffer（导出时同样断言它等于全部写入的 (depth, payload) 字典序最小值）。

跑法：

    python -m tools.rtl_sim zbuf_small
    python -m tools.rtl_sim zbuf_small --n 5000 --bp 0 --seed 2
    python -m tools.rtl_sim zbuf_teapot --bp 0
"""

from __future__ import annotations

import numpy as np

from tools.rtl.cases import CASES, Case, Stream
from tools.rtl.vec import Field

# --------------------------------------------------------------------------- 字段

ZBUF_IN_FIELDS = [
    Field("addr", 32, False),
    Field("depth", 28, False),
    Field("payload", 64, False),
]

ZBUF_OUT_FIELDS = [
    Field("addr", 32, False),
    Field("filled", 1, False),
    Field("depth", 28, False),
    Field("payload", 64, False),
]

NPIX_SMALL = 64
AW_SMALL = 6
NPIX_FRAME = 480000
AW_FRAME = 19

_SOURCE_SMALL_IN = ("tools.rtl.cases_zbuf（随机写入：深度 5 档、载荷 16 值池、"
                    "同像素连续 2–6 拍）")
_SOURCE_SMALL_OUT = "sru.core.zbuffer.run_zbuffer"
_SOURCE_FRAME_IN = ("sru.core.fill._fill_quads（exact_interp + interp，"
                    "写入顺序随机打乱）")
_SOURCE_FRAME_OUT = "sru.core.fill.render_prepared（depth + gbuffer）"

_SOURCES = [
    "rtl/tb/common/vec_source.sv",
    "rtl/tb/common/vec_sink.sv",
    "rtl/src/fill/sru_zbuf.sv",
    "rtl/tb/fill/tb_zbuf.sv",
]


# --------------------------------------------------------------------------- 公共

def _key_min(addr, depth, payload, num_pixels: int):
    """每个地址取 (depth, payload) 字典序最小的写入；没写过的地址为 -1 / 0。

    与 `sru.core.fill._resolve` 的 CPU 路径同一个算法（按 pixel、depth、word
    升序排，每像素取首条）。所有键统一成 uint64：int64 与 uint64 混用会被
    numpy 提升到 float64（53 位尾数），只差几十的载荷会被当成相等。
    """
    a = np.asarray(addr, dtype=np.uint64)
    d = np.asarray(depth, dtype=np.uint64)
    p = np.asarray(payload, dtype=np.uint64)
    order = np.lexsort((p, d, a))            # 最后一个键最优先
    uniq, first = np.unique(a[order], return_index=True)
    win = order[first]
    out_d = np.full(num_pixels, -1, dtype=np.int64)
    out_p = np.zeros(num_pixels, dtype=np.uint64)
    idx = uniq.astype(np.int64)
    out_d[idx] = np.asarray(depth, dtype=np.int64)[win]
    out_p[idx] = np.asarray(payload, dtype=np.uint64)[win]
    return out_d, out_p


def _check_key_premise(depth, payload, label: str,
                       allow_empty: bool = False) -> None:
    """核对拆分单元的前提：载荷 [63:48] = clip(depth >> 4, 0, 65535)。

    `allow_empty=True` 时 depth == -1 的空像素跳过（它的载荷必须是 0）。
    深度相等的两个片段，[63:48] 相等，所以片上 8 位并列键就是裁决时最先比的那 8 位。
    """
    depth = np.asarray(depth, dtype=np.int64)
    payload = np.asarray(payload, dtype=np.uint64)
    if depth.shape != payload.shape:
        raise ValueError(f"{label}：深度与载荷条数不同 {depth.shape} / {payload.shape}")
    if allow_empty:
        sel = depth != -1
        if np.any(payload[~sel] != 0):
            raise ValueError(f"{label}：空像素的载荷不是 0")
    else:
        sel = np.ones(depth.shape, dtype=bool)
        if np.any(depth < 0):
            raise ValueError(f"{label}：写入里有负深度")
    d = depth[sel]
    p = payload[sel]
    if d.size == 0:
        return
    want = np.clip(d >> 4, 0, (1 << 16) - 1).astype(np.uint64)
    got = (p >> np.uint64(48)) & np.uint64(0xFFFF)
    if not np.array_equal(got, want):
        bad = np.flatnonzero(got != want)
        i = int(bad[0])
        raise ValueError(
            f"{label}：载荷 [63:48] 不是深度的截短副本（第 {i} 条："
            f"depth={int(d[i])}，载荷顶 16 位 {int(got[i])}，应为 {int(want[i])}）")


def _out_stream(mem_depth, mem_payload, num_pixels: int, source: str) -> Stream:
    """把每像素的 (深度, 载荷) 变成一条输出记录：空像素 filled=0、其余为 0。

    `mem_payload` 必须是数值数组（金模型的 None 由调用方换成 0）。
    """
    filled = np.asarray(mem_depth, dtype=np.int64) != -1
    depth = np.where(filled, np.asarray(mem_depth, dtype=np.int64), 0)
    payload = np.zeros(num_pixels, dtype=np.uint64)
    payload[filled] = np.asarray(mem_payload, dtype=np.uint64)[filled]
    return Stream(
        arg="out",
        fields=list(ZBUF_OUT_FIELDS),
        columns={
            "addr": np.arange(num_pixels, dtype=np.int64),
            "filled": np.asarray(filled, dtype=np.int64),
            "depth": depth,
            "payload": payload,
        },
        source=source,
        mode="ordered",
    )


def _in_stream(addr, depth, payload, source: str) -> Stream:
    return Stream(
        arg="in",
        fields=list(ZBUF_IN_FIELDS),
        columns={
            "addr": np.asarray(addr, dtype=np.int64),
            "depth": np.asarray(depth, dtype=np.int64),
            "payload": np.asarray(payload, dtype=np.uint64),
        },
        source=source,
    )


def _check_order_free(addr, depth, payload, mem_depth, mem_payload) -> None:
    """断言 run_zbuffer / render_prepared 的结果 = 每地址 (depth, payload) 最小值。"""
    ref_d, ref_p = _key_min(addr, depth, payload, len(mem_depth))
    got_d = np.asarray(mem_depth, dtype=np.int64)
    if not np.array_equal(got_d, ref_d):
        bad = np.flatnonzero(got_d != ref_d)
        i = int(bad[0])
        raise AssertionError(
            f"地址 {i}：金模型深度 {int(got_d[i])}，字典序最小 {int(ref_d[i])}")
    got_p = np.array([0 if x is None else int(x) for x in mem_payload],
                     dtype=np.uint64)
    if not np.array_equal(got_p, ref_p):
        bad = np.flatnonzero(got_p != ref_p)
        i = int(bad[0])
        raise AssertionError(
            f"地址 {i}：金模型载荷 {int(got_p[i])}，字典序最小 {int(ref_p[i])}")


# --------------------------------------------------------------------------- zbuf_small

# 5 档深度：不含 0（0 会让每个像素的赢家都是 0，向量失去区分度；深度 0 的
#   「写进去再清掉」由垃圾写阶段覆盖）。
_SMALL_DEPTHS = np.array([1, 4096, 100_000, 1 << 27, (1 << 28) - 1],
                         dtype=np.int64)
# 8 个永远不写的地址，留作空像素。
_SMALL_EMPTY = np.array([3, 11, 19, 27, 35, 43, 51, 59], dtype=np.int64)
_SMALL_WRITABLE = np.setdiff1d(np.arange(NPIX_SMALL, dtype=np.int64),
                               _SMALL_EMPTY)
_SMALL_POOL_SIZE = 16


def _small_samples(n: int, seed: int):
    """n 条写入：随机填充 + 同像素连续段（深度递减 / 相同 / 递增）。

    每个地址有一个「下限」档位 lo = 地址 % 4，深度只从 DEPTHS[lo..4] 里取，
    载荷只从该地址对应的一对池值里取。这样每像素最终留下的 (深度, 载荷)
    各不相同，地址串线或深度比较错了都能看出来；不这么限制的话，每个像素
    收几百条写入后都会收敛到全局最小值，向量就没有区分度了。

    填充段在下限深度上只用较大的那个池值（pmax），所以每像素的「最小值」
    (DEPTHS[lo], pmin) 一定由流末的连续段首次写入。流末按地址分三组：

    - 等深递减载荷：同一深度先 pmax 后 pmin，深度相等时必须比载荷；
    - 2 拍递增：(lo, pmin) 紧接 (lo+1, pmax)，后一拍只能靠最近一级前递
      看到前一片的新最小值；
    - 中间隔一个别的地址：(lo, pmin)、另一个地址的一拍、再 (lo+1, pmax)。
      最后这一拍要看到两拍前的最小值，最近一级前递里是别的地址，只能靠
      最远一级前递；读数据里是更早的 pmax，少一级就会写回旧值。

    三组都是该地址最后的写入，后面没有别的片段兜底；少一级前递、或者深度
    相等时不比载荷，错值会直接留在最终结果里。
    """
    rng = np.random.default_rng(seed)
    if n < 0:
        raise ValueError(f"n 不能为负：{n}")

    # 16 值载荷池：两个钉住边界，其余随机（每个种子不同）。
    pool = rng.integers(0, 1 << 63, _SMALL_POOL_SIZE, dtype=np.uint64)
    pool[0] = np.uint64(0)
    pool[1] = np.uint64((1 << 64) - 1)
    ndep = _SMALL_DEPTHS.size

    def pair(a: int):
        """该地址用的两个池值：返回 (pmin, pmax, 大值在池里的下标)。"""
        i = (a * 2) % _SMALL_POOL_SIZE
        j = (i + 1) % _SMALL_POOL_SIZE
        lo_p, hi_p = pool[i], pool[j]
        if int(lo_p) <= int(hi_p):
            return lo_p, hi_p, j
        return hi_p, lo_p, i

    # ---- 尾段：每个地址一段，三组轮流 ----
    tail_a: list[int] = []
    tail_d: list[int] = []
    tail_p: list[int] = []
    order = [int(a) for a in rng.permutation(_SMALL_WRITABLE)]
    for slot, a in enumerate(order):
        lo = a % 4                          # 0..3，至少还有一档更高的深度
        pmin, pmax, _ = pair(a)
        group = slot % 3
        if group == 0:
            eq_len = 2 + int(rng.integers(0, 3))     # 2..4
            for k in range(eq_len):
                tail_a.append(a)
                tail_d.append(int(_SMALL_DEPTHS[lo]))
                tail_p.append(int(pmax if k == 0 else pmin))
        elif group == 1:
            tail_a += [a, a]
            tail_d += [int(_SMALL_DEPTHS[lo]), int(_SMALL_DEPTHS[lo + 1])]
            tail_p += [int(pmin), int(pmax)]
        else:
            # 中间插一个别的地址：它的深度比那个地址的下限高，赢不了，所以
            # 不会改变那个地址的最终结果，只用来占掉最近一级前递。
            b = order[(slot + 1) % len(order)]
            if b == a:
                b = order[(slot + 2) % len(order)]
            lo_b = b % 4
            _, pmax_b, _ = pair(b)
            tail_a += [a, b, a]
            tail_d += [int(_SMALL_DEPTHS[lo]),
                       int(_SMALL_DEPTHS[min(lo_b + 1, ndep - 1)]),
                       int(_SMALL_DEPTHS[lo + 1])]
            tail_p += [int(pmin), int(pmax_b), int(pmax)]

    if n <= len(tail_a):
        return (np.asarray(tail_a[:n], dtype=np.int64),
                np.asarray(tail_d[:n], dtype=np.int64),
                np.asarray(tail_p[:n], dtype=np.uint64))

    n_fill = n - len(tail_a)

    # ---- 填充段：随机写入；下限深度上只用 pmax，把最小值留给尾段 ----
    addr = rng.choice(_SMALL_WRITABLE, size=n_fill)
    lo_arr = addr % 4
    di = lo_arr + rng.integers(0, ndep - lo_arr)
    depth = _SMALL_DEPTHS[di]
    slot0 = (addr * 2) % _SMALL_POOL_SIZE
    slot1 = (addr * 2 + 1) % _SMALL_POOL_SIZE
    hi_slot = np.where(pool[slot0] >= pool[slot1], slot0, slot1)
    pick = np.where(rng.integers(0, 2, n_fill) == 0, slot0, slot1)
    pool_idx = np.where(di == lo_arr, hi_slot, pick)
    payload = pool[pool_idx]

    # ---- 填充段里掺连续段：2–6 拍同一地址，深度递减 / 相同 / 递增 ----
    pos = 0
    while pos + 2 <= n_fill:
        length = int(rng.integers(2, 7))
        if pos + length > n_fill:
            break
        a = int(_SMALL_WRITABLE[int(rng.integers(0, _SMALL_WRITABLE.size))])
        lo = a % 4
        pmin, pmax, _ = pair(a)
        mode = int(rng.integers(0, 3))      # 0 递减 / 1 相同 / 2 递增
        start = lo + int(rng.integers(0, ndep - lo))
        same_pay = bool(rng.integers(0, 2))
        for k in range(length):
            if mode == 0:
                idx = max(lo, start - k)
            elif mode == 2:
                idx = min(ndep - 1, start + k)
            else:
                idx = start
            addr[pos + k] = a
            depth[pos + k] = _SMALL_DEPTHS[idx]
            if idx == lo:
                payload[pos + k] = pmax
            else:
                payload[pos + k] = (pmin if (same_pay or k % 2 == 0) else pmax)
        pos += length + int(rng.integers(0, 10))

    return (np.concatenate([addr, np.asarray(tail_a, dtype=np.int64)]),
            np.concatenate([depth, np.asarray(tail_d, dtype=np.int64)]),
            np.concatenate([payload, np.asarray(tail_p, dtype=np.uint64)]))


def _zbuf_small_export(params: dict):
    from sru.core.zbuffer import run_zbuffer

    if NPIX_SMALL > (1 << AW_SMALL):
        raise ValueError(f"NPIX_SMALL={NPIX_SMALL} 超出 {AW_SMALL} 位地址")

    n = int(params["n"])
    seed = int(params["seed"])
    addr, depth, payload = _small_samples(n, seed)

    samples = list(zip(addr.tolist(), depth.tolist(),
                       [int(x) for x in payload.tolist()]))
    mem_depth, mem_payload = run_zbuffer(
        samples, NPIX_SMALL, read_latency=2, pipeline_stages=2, forward_depth=4)
    _check_order_free(addr, depth, payload, mem_depth, mem_payload)
    mem_payload_num = np.array([0 if x is None else int(x) for x in mem_payload],
                               dtype=np.uint64)

    print(f"zbuf_small 向量：{n} 条写入（深度 {_SMALL_DEPTHS.size} 档、"
          f"载荷池 {_SMALL_POOL_SIZE}、不写地址 {_SMALL_EMPTY.size} 个，"
          f"seed={seed}）；空像素 "
          f"{sum(1 for d in mem_depth if d == -1)} 个", flush=True)

    return ([_in_stream(addr, depth, payload, _SOURCE_SMALL_IN)],
            [_out_stream(mem_depth, mem_payload_num, NPIX_SMALL,
                         _SOURCE_SMALL_OUT)])


# --------------------------------------------------------------------------- 整帧

WIDTH, HEIGHT = 800, 600
G_Q4 = 64

_SCENE_FN = {}


def _scene(scene_name: str):
    """场景构造函数（延迟导入，导出时才需要 sru 的模块）。"""
    if not _SCENE_FN:
        from sru.scene.scenes import teapot, torus
        _SCENE_FN.update({"teapot": teapot, "torus": torus})
    return _SCENE_FN[scene_name]()


def _frame_data(scene_name: str, eye, target):
    """整帧用例的数据：填充写入（未打乱）与期望帧。

    返回 dict：pixel / depth / word（每条写入的像素、深度、64 位字）、
    fdepth / fgbuf（整帧期望）、m（写入条数）。裁决与顺序无关的断言也在这里做。
    `_frame_export` 与 `zbuf_split_*` 共用，免得复制场景、填充、打包那一段。
    """
    from sru.core import fill, golden, quantize
    from sru.scene.raster import Camera, look_at

    if NPIX_FRAME != WIDTH * HEIGHT:
        raise ValueError(f"NPIX_FRAME={NPIX_FRAME} 与 {WIDTH}x{HEIGHT} 不符")
    if NPIX_FRAME > (1 << AW_FRAME):
        raise ValueError(f"NPIX_FRAME={NPIX_FRAME} 超出 {AW_FRAME} 位地址")

    cam = Camera(width=WIDTH, height=HEIGHT, view=look_at(eye, target))
    ctrl_q, index, basis = quantize.quantize_scene(_scene(scene_name))
    cam_q = quantize.quantize_camera(cam, rate=1.0)

    prep = fill.prepare(ctrl_q, np.asarray(index), basis, cam_q,
                        fill.density_from_g(G_Q4))
    fill.stitch_prepared(prep)
    writes = fill._fill_quads(prep, "exact_interp", 0, "interp")
    if writes is None:
        raise ValueError(f"{scene_name} 在机位 {tuple(eye)} -> {tuple(target)} "
                         f"没有任何填充写入")

    def cat(key):
        parts = writes[key]
        return (np.concatenate(parts) if parts
                else np.zeros(0, dtype=np.int64))

    pixel = cat("pixel").astype(np.int64)
    depth = cat("depth").astype(np.int64)
    patch = cat("patch").astype(np.int64)
    u = cat("u").astype(np.int64)
    v = cat("v").astype(np.int64)
    nx = cat("nx").astype(np.int64)
    ny = cat("ny").astype(np.int64)
    nz = cat("nz").astype(np.int64)
    m = int(pixel.size)

    if not (depth.size == m and patch.size == m and u.size == m):
        raise ValueError(f"{scene_name}：写入各列条数不一致")
    if int(depth.min()) < 0 or int(depth.max()) >= (1 << 28):
        raise ValueError(f"{scene_name}：深度超出 28 位无符号范围 "
                         f"[{int(depth.min())}, {int(depth.max())}]")

    # 64 位 G-buffer 字：照抄 `sru/core/fill.py::_resolve` 里算 word 的那几行。
    u8 = np.clip((u * 256 + (1 << 15)) >> 16, 0, 255)
    v8 = np.clip((v * 256 + (1 << 15)) >> 16, 0, 255)
    word = golden._pack_gbuffer(depth, np.stack([nx, ny, nz], axis=1),
                                patch, u8, v8, HEIGHT, WIDTH)

    # 期望：金模型的最终帧。
    frame = fill.render_prepared(prep, "exact_interp", "interp")
    fdepth = np.asarray(frame.depth, dtype=np.int64).reshape(-1)
    fgbuf = np.asarray(frame.gbuffer, dtype=np.uint64).reshape(-1)
    if fdepth.size != NPIX_FRAME or fgbuf.size != NPIX_FRAME:
        raise ValueError(f"{scene_name}：帧大小 {fdepth.size} 与 {NPIX_FRAME} 不符")
    if int(fdepth.max()) >= (1 << 28):
        raise ValueError(f"{scene_name}：帧深度 {int(fdepth.max())} 超出 28 位")
    if int((fgbuf != 0).sum()) == 0:
        raise ValueError(f"{scene_name}：G-buffer 全为 0")

    # 裁决与顺序无关：render_prepared 的结果必须就是全部写入的字典序最小值。
    _check_order_free(pixel, depth, word, fdepth, list(fgbuf))

    return {
        "pixel": pixel,
        "depth": depth,
        "word": word,
        "fdepth": fdepth,
        "fgbuf": fgbuf,
        "m": m,
    }


def _frame_export(params: dict, scene_name: str, eye, target, *,
                  check_key: bool = False, label: str | None = None):
    """整帧写入：in = 每条填充写入（随机顺序），out = 每像素的 depth + gbuffer。

    `check_key=True` 时核对拆分单元的前提：每条写入（以及期望帧的每个覆盖像素）
    的载荷 [63:48] = clip(depth >> 4, 0, 65535)。
    """
    n = int(params["n"])
    seed = int(params["seed"])
    if n > 0:
        raise ValueError("整帧用例不使用 n（0 = 全部写入）")

    data = _frame_data(scene_name, eye, target)
    pixel = data["pixel"]
    depth = data["depth"]
    word = data["word"]
    fdepth = data["fdepth"]
    fgbuf = data["fgbuf"]
    m = data["m"]

    if check_key:
        _check_key_premise(depth, word, f"{scene_name} 的写入")
        _check_key_premise(fdepth, fgbuf, f"{scene_name} 的期望帧", allow_empty=True)

    # 输入顺序随机打乱（裁决不变，正是要验证的）。
    perm = np.random.default_rng(seed).permutation(m)
    addr_in = pixel[perm]
    depth_in = depth[perm]
    payload_in = word[perm]

    name = f"zbuf_{scene_name}" if label is None else label
    print(f"{name} 向量：写入 {m} 条（随机打乱，seed={seed}），"
          f"覆盖像素 {int(np.unique(pixel).size)} / {NPIX_FRAME}；"
          f"填充率 {100.0 * int((fdepth != -1).sum()) / NPIX_FRAME:.2f}%",
          flush=True)

    return ([_in_stream(addr_in, depth_in, payload_in, _SOURCE_FRAME_IN)],
            [_out_stream(fdepth, fgbuf, NPIX_FRAME, _SOURCE_FRAME_OUT)])


def _export_for(scene_name: str, eye, target):
    def _run(params: dict):
        return _frame_export(params, scene_name, eye, target)
    return _run


def _export_for_split(scene_name: str, eye, target):
    def _run(params: dict):
        return _frame_export(params, scene_name, eye, target, check_key=True,
                             label=f"zbuf_split_{scene_name}")
    return _run


# --------------------------------------------------------------------------- 登记

CASES["zbuf_small"] = Case(
    name="zbuf_small",
    top="tb_zbuf_small",
    sources=list(_SOURCES),
    export=_zbuf_small_export,
    default_n=20000,
)

for _name, _scene_name in (("zbuf_teapot", "teapot"), ("zbuf_torus", "torus")):
    CASES[_name] = Case(
        name=_name,
        top="tb_zbuf_frame",
        sources=list(_SOURCES),
        export=_export_for(_scene_name, (0.0, 2.2, 4.0), (0.0, 0.0, 0.0)),
        default_n=0,
    )
