#!/usr/bin/env python
"""缝合配对单元 `sru_stitch_pair` 的仿真用例。

顶点存储器排法（硬件规定，后续边缓冲照这个存）：一个接口片占连续 `n + 1` 项，地址
`base + t`（`t = 0..n`）是它的第 `t` 个顶点——`t` 是**规范方向**上的序号，也就是
`stitch_stream._sub_edge_piece` 算出的 `V[t] = Vs + t * Vstep`（方向位已经折进
`Vs / Vstep` 之后的序列）。每项 4 个有符号 20 位数 `{iy, ix, y, x}`：`x, y` 是
`V[t]` 的 Q4 屏幕坐标，`ix, iy` 是 `V[t] + inward` 的 Q4 坐标。

两个用例：

- `stitch_pair_scenes`（默认 `n = 0` = 每个场景的全部配对；`n > 0` 时每个场景取前 n 对）：
  茶壶、圆环、近景茶壶、圆环内部四个 800x600 机位跑 `fill.prepare` +
  `stitch_stream.build_stream`，在 `emit_pair` 处截获每一对（用 monkeypatch 给
  `stitch_stream._pair_stats` 包一层，不改金模型源码）。每一对给 a、b 各分配一段
  连续地址（用满 2^AW 回绕复用，先写后读，不会冲突），生成写存储器记录与配对记录；
  期望输出由 `_pair_stats` 的返回值换算：顶点号 → 存储器地址。
- `stitch_pair_random`（默认 3000 对）：随机合成的配对，覆盖真实场景里少见或没有的
  情况（E 相差 0..4、n 从 1 到 16、部分重叠 / 不重叠 / 端点相接 / 包含、两个方向位的
  4 种组合、`a_first` 两种、随机曲线上加 0..2 个 Q4 单位扰动、三点共线、坐标含负数
  与接近 ±2^19 的大数）。期望同样来自 `_pair_stats`。

期望输出的顺序：`_pair_stats` 返回的四个数组是「全部扇形在前、全部角落在后」（numpy
concatenate 的顺序），而 RTL 按任务规定的顺序输出「段号升序、段内 k 升序、该段的角落
紧跟其后」。两边集合相同，这里按 `(apex, local)` 排序合并成 RTL 的顺序。每对最后一条
是结束记录（tri = 0、last = 1，其余字段 0）。

跑法：

    python -m tools.rtl_sim stitch_pair_scenes
    python -m tools.rtl_sim stitch_pair_scenes --n 120 --bp 80 --seed 3
    python -m tools.rtl_sim stitch_pair_random --bp 0 --seed 2
    python -m tools.rtl_sim stitch_pair_random --n 500 --bp 80 --seed 3
"""

from __future__ import annotations

import numpy as np

from tools.rtl.cases import CASES, Case, Stream
from tools.rtl.vec import Field


def _tie(piece) -> int:
    """细侧的并列键，直接取金模型的（`stitch_stream._tie`）：E 相等时键小的一侧算细侧。"""
    from sru.core import stitch_stream
    return stitch_stream._tie(piece)

# --------------------------------------------------------------------------- 字段

STITCH_OP_FIELDS = [
    Field("kind", 8, False),        # 0 = 写顶点存储器，1 = 一对接口片
    Field("tag", 32, False),
    Field("addr", 16, False),       # 写：存储器地址
    Field("x", 20, True),
    Field("y", 20, True),
    Field("ix", 20, True),
    Field("iy", 20, True),
    Field("a_base", 16, False),
    Field("b_base", 16, False),
    Field("a_n", 8, False),
    Field("b_n", 8, False),
    Field("a_num0", 16, False),
    Field("b_num0", 16, False),
    Field("a_e", 8, False),
    Field("b_e", 8, False),
    Field("a_flip", 1, False),
    Field("b_flip", 1, False),
    Field("a_first", 1, False),
]

STITCH_OUT_FIELDS = [
    Field("tag", 32, False),
    Field("tri", 1, False),
    Field("last", 1, False),
    Field("apex", 16, False),       # AW 位地址，高 3 位恒 0
    Field("a", 16, False),
    Field("b", 16, False),
    Field("local", 8, False),
    Field("corner", 1, False),
    Field("fine_is_a", 1, False),
]

KIND_WRITE = 0
KIND_PAIR = 1

AW = 13                     # sru_stitch_pair 的地址位宽（与 rtl/src 的默认值一致）
MEMN = 1 << AW

WIDTH, HEIGHT = 800, 600
G_Q4 = 64

_SOURCE_SCENES = ("sru.core.stitch_stream._pair_stats（四个 800x600 场景的全部配对，"
                  "经 build_stream 的 emit_pair 截获）")
_SOURCE_RANDOM = "sru.core.stitch_stream._pair_stats（随机合成的一对接口片）"
_SOURCE_OUT = "sru.core.stitch_stream._pair_stats"

_SOURCES = [
    "rtl/tb/common/vec_source.sv",
    "rtl/tb/common/vec_sink.sv",
    "rtl/src/stitch/sru_stitch_pair.sv",
    "rtl/tb/stitch/tb_stitch_pair.sv",
]


# --------------------------------------------------------------------------- 公共

class _Stop(Exception):
    """截获够 n 对以后从 build_stream 里跳出来（只用于限制导出规模）。"""


def _collect_pairs(prep, table, limit: int = 0):
    """跑一次 `build_stream`，返回截获的 [(pa, pb, _pair_stats 的返回值)]。

    `_pair_stats` 只被 `emit_pair` 调用；给它包一层就截到了每一对（不改金模型源码）。
    `limit > 0` 时截够那么多对就抛异常中止，已经截到的照样返回。
    """
    from sru.core import stitch_stream

    out: list = []
    orig = stitch_stream._pair_stats

    def hook(pa, pb, vx, vy):
        if limit and len(out) >= int(limit):
            raise _Stop
        res = orig(pa, pb, vx, vy)
        out.append((pa, pb, res))
        return res

    stitch_stream._pair_stats = hook
    try:
        stitch_stream.build_stream(prep, table)
    except _Stop:
        pass
    finally:
        stitch_stream._pair_stats = orig
    return out


class _Alloc:
    """一份地址空间，按块往前分；放不下就回到 0 重新开始（先写后读，不会冲突）。"""

    def __init__(self, size: int = MEMN):
        self.size = int(size)
        self.next = 0

    def take(self, count: int) -> int:
        count = int(count)
        if count > self.size:
            raise ValueError(f"一块要 {count} 项，超过整个地址空间 {self.size}")
        if self.next + count > self.size:
            self.next = 0
        base = self.next
        self.next += count
        return base


def _piece_writes(p, base: int, vx, vy) -> list:
    """一个接口片的 n+1 项写存储器记录 (addr, x, y, ix, iy)。"""
    n = int(p["n"])
    vs = int(p["Vs"])
    step = int(p["Vstep"])
    inward = int(p["inward"])
    nv = int(vx.shape[0])
    out = []
    for t in range(n + 1):
        i = vs + t * step
        j = i + inward
        if not (0 <= i < nv and 0 <= j < nv):
            raise ValueError(f"顶点号越界：i={i} j={j} 共 {nv} 个顶点")
        out.append((int(base) + t, int(vx[i]), int(vy[i]), int(vx[j]), int(vy[j])))
    return out


def _pair_record(tag: int, pa, pb, a_first: int) -> tuple:
    """一条配对记录（写存储器用的字段填 0）。"""
    return (KIND_PAIR, int(tag), 0, 0, 0, 0, 0,
            int(pa["base"]), int(pb["base"]),
            int(pa["n"]), int(pb["n"]),
            int(pa["num0"]), int(pb["num0"]),
            int(pa["E"]), int(pb["E"]),
            int(bool(pa["flip"])), int(bool(pb["flip"])), int(a_first))


def _pair_expected(pa, pb, res, tag: int) -> list:
    """一对的期望三角形记录，按 RTL 的输出顺序（段号升序、段内 k 升序、角落紧跟其后）。"""
    ap, aa, ab, loc, st = res
    if ap is None or int(np.asarray(ap).size) == 0:
        return []
    ap = np.asarray(ap, dtype=np.int64)
    aa = np.asarray(aa, dtype=np.int64)
    ab = np.asarray(ab, dtype=np.int64)
    loc = np.asarray(loc, dtype=np.int64)
    nrec = int(ap.size)
    n_corner = int(st.get("corner_triangles", 0))

    # 细侧是 a：E 大的一侧；E 相等时并列键小的一侧——同 emit_pair 的算法。
    fine_is_a = int(int(pa["E"]) > int(pb["E"]) or
                    (int(pa["E"]) == int(pb["E"]) and
                     _tie(pa) < _tie(pb)))
    if fine_is_a:
        coarse, fine = pb, pa
    else:
        coarse, fine = pa, pb
    bc, bf = int(coarse["base"]), int(fine["base"])
    vsc, dsc = int(coarse["Vs"]), int(coarse["Vstep"])
    vsf, dsf = int(fine["Vs"]), int(fine["Vstep"])

    apex_t = (ap - vsc) // dsc
    if not np.array_equal(vsc + apex_t * dsc, ap):
        raise AssertionError("顶点号不在粗侧的参数序列上")
    fine_ta = (aa - vsf) // dsf
    if not np.array_equal(vsf + fine_ta * dsf, aa):
        raise AssertionError("a 顶点号不在细侧的参数序列上")

    # 角落在数组末尾的 n_corner 条：它的 b 是粗侧的 C_{q+1}，其余两条都在细侧。
    corner = np.zeros(nrec, dtype=np.int64)
    corner[nrec - n_corner:] = 1
    tb = np.empty(nrec, dtype=np.int64)
    for i in range(nrec):
        if corner[i]:
            tb[i] = (int(ab[i]) - vsc) // dsc
            if vsc + int(tb[i]) * dsc != int(ab[i]):
                raise AssertionError("角落三角形的 C 顶点不在粗侧的参数序列上")
        else:
            tb[i] = (int(ab[i]) - vsf) // dsf
            if vsf + int(tb[i]) * dsf != int(ab[i]):
                raise AssertionError("b 顶点号不在细侧的参数序列上")

    # 输出顺序：粗侧段号（= apex 的规范序号）升序，同段内 local 升序（角落的 local 最大）。
    order = np.lexsort((loc, apex_t))
    recs = []
    for i in order:
        recs.append((int(tag), 1, 0, bc + int(apex_t[i]), bf + int(fine_ta[i]),
                     bc + int(tb[i]) if corner[i] else bf + int(tb[i]),
                     int(loc[i]), int(corner[i]), fine_is_a))
    return recs


def _terminator(tag: int) -> tuple:
    return (int(tag), 0, 1, 0, 0, 0, 0, 0, 0)


def _op_stream(recs: list, source: str) -> Stream:
    names = [f.name for f in STITCH_OP_FIELDS]
    if recs:
        arr = np.array(recs, dtype=np.int64)
    else:
        arr = np.zeros((0, len(names)), dtype=np.int64)
    return Stream(arg="op", fields=list(STITCH_OP_FIELDS),
                  columns={n: arr[:, i] for i, n in enumerate(names)},
                  source=source)


def _out_stream(recs: list, source: str) -> Stream:
    names = [f.name for f in STITCH_OUT_FIELDS]
    if recs:
        arr = np.array(recs, dtype=np.int64)
    else:
        arr = np.zeros((0, len(names)), dtype=np.int64)
    return Stream(arg="out", fields=list(STITCH_OUT_FIELDS),
                  columns={n: arr[:, i] for i, n in enumerate(names)},
                  source=source, mode="ordered")


def _pair_stats():
    from sru.core import stitch_stream
    return stitch_stream._pair_stats


# --------------------------------------------------------------------------- 场景用例

def _local_scenes():
    """四个 800x600 机位（与 tmp/stitch_stream/full.py 的取法相同）。"""
    from sru.scene.scenes import teapot, torus

    return [
        ("teapot", teapot, (0.0, 2.2, 4.0), (0.0, 0.0, 0.0)),
        ("torus", torus, (0.0, 2.2, 4.0), (0.0, 0.0, 0.0)),
        ("teapot_close", teapot, (0.0, 1.2, 2.0), (0.0, 0.0, 0.0)),
        ("torus_inside", torus, (1.0, 0.15, 0.0), (0.0, 0.0, 1.0)),
    ]


def _scene_prep(scene, eye, target):
    from sru.core import fill, quantize
    from sru.scene.raster import Camera, look_at

    cam = Camera(width=WIDTH, height=HEIGHT, view=look_at(eye, target))
    ctrl_q, index, basis = quantize.quantize_scene(scene())
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    return fill.prepare(ctrl_q, index, basis, cam_q, fill.density_from_g(G_Q4))


def _scenes_export(params: dict):
    from sru.core import stitch_stream

    limit = int(params["n"])
    if limit < 0:
        raise ValueError(f"n 不能为负：{limit}")

    ops: list = []
    outs: list = []
    alloc = _Alloc()
    tag = 0
    n_pairs = 0
    n_tri = 0
    n_corner = 0
    n_deg = 0
    n_eq_tri = 0

    for name, scene, eye, target in _local_scenes():
        prep = _scene_prep(scene, eye, target)
        table = stitch_stream.edge_table(prep.pc_all)
        pairs = _collect_pairs(prep, table, limit)
        vx = np.asarray(prep.vx, dtype=np.int64)
        vy = np.asarray(prep.vy, dtype=np.int64)
        s_pairs = s_tri = s_corner = s_deg = s_eq = 0
        for pa, pb, res in pairs:
            base_a = alloc.take(int(pa["n"]) + 1)
            base_b = alloc.take(int(pb["n"]) + 1)
            pa = dict(pa)
            pb = dict(pb)
            pa["base"] = base_a
            pb["base"] = base_b
            a_first = int(_tie(pa) < _tie(pb))
            for (addr, x, y, ix, iy) in _piece_writes(pa, base_a, vx, vy):
                ops.append((KIND_WRITE, tag, addr, x, y, ix, iy, 0, 0,
                            0, 0, 0, 0, 0, 0, 0, 0, 0))
            for (addr, x, y, ix, iy) in _piece_writes(pb, base_b, vx, vy):
                ops.append((KIND_WRITE, tag, addr, x, y, ix, iy, 0, 0,
                            0, 0, 0, 0, 0, 0, 0, 0, 0))
            ops.append(_pair_record(tag, pa, pb, a_first))
            recs = _pair_expected(pa, pb, res, tag)
            outs.extend(recs)
            outs.append(_terminator(tag))
            ap, _aa, _ab, _loc, st = res
            s_pairs += 1
            s_tri += len(recs)
            s_corner += int(st.get("corner_triangles", 0))
            s_deg += int(st.get("degenerate", 0))
            if int(pa["E"]) == int(pb["E"]) and recs:
                s_eq += 1
            tag += 1
        n_pairs += s_pairs
        n_tri += s_tri
        n_corner += s_corner
        n_deg += s_deg
        n_eq_tri += s_eq
        print(f"stitch_pair_scenes {name}：配对 {s_pairs}，三角形 {s_tri}"
              f"（角落 {s_corner}），退化 {s_deg}，E 相等且出三角形 {s_eq}", flush=True)

    if n_pairs == 0:
        raise ValueError("stitch_pair_scenes：一对都没截到")
    print(f"stitch_pair_scenes 向量：配对 {n_pairs}，三角形 {n_tri}，角落 {n_corner}，"
          f"被剔掉的退化三角形 {n_deg}，E 相等的配对里出了三角形的有 {n_eq_tri} 对；"
          f"op 记录 {len(ops)}（写 {sum(1 for r in ops if r[0] == KIND_WRITE)}）、"
          f"输出记录 {len(outs)}，n 上限 {limit if limit else '全部'}", flush=True)

    return ([_op_stream(ops, _SOURCE_SCENES)], [_out_stream(outs, _SOURCE_OUT)])


# --------------------------------------------------------------------------- 随机用例

_COORD_MAX = (1 << 19) - 1          # 20 位有符号的上界
_COORD_MIN = -(1 << 19)


def _place_piece(rng, n: int, collinear: bool, line=None, along: int = 0):
    """造一片的顶点区域，返回 (vx 片段, vy 片段, Vs, Vstep, inward)。

    区域是一个 2 行 x W 列（W = n + 2）的网格，按一条随机曲线算出每个格点的 Q4 坐标，
    再给每个坐标加 0..2 个单位的扰动。四种 (Vstep, inward) 组合都是金模型里真实存在
    的形态（u 侧：Vstep = nu1、inward = ±1；v 侧：Vstep = 1、inward = ±nu1）。
    `collinear` 时两行落在同一条直线上、不加扰动（三点严格共线，叉积为 0）。
    `line` 是共线用的方向，`along` 是沿这条线的平移（让两片不在同一段落上）。
    """
    W = n + 2
    kind = int(rng.integers(0, 4))
    if kind == 0:
        vs, step, inward = 1, 1, W               # 沿行、向内是下一行
    elif kind == 1:
        vs, step, inward = W + n + 1, -1, -W     # 反向、向内是上一行
    elif kind == 2:
        vs, step, inward = 1, 1, -1              # 沿行、向内是前一列
    else:
        vs, step, inward = n + 1, -1, 1          # 反向、向内是后一列

    if collinear:
        dx, dy = int(line[0]), int(line[1])
        rx, ry = dx, dy
        cur = 0
    else:
        dx, dy = int(rng.integers(-8, 9)), int(rng.integers(-8, 9))
        if dx == 0 and dy == 0:
            dx = 3
        rx, ry = -dy, dx                         # 向内方向与沿边方向垂直
        if rx == 0 and ry == 0:
            rx = 1
        cur = int(rng.integers(-2, 3))

    pos_x = np.zeros((2, W), dtype=np.int64)
    pos_y = np.zeros((2, W), dtype=np.int64)
    for row in range(2):
        for col in range(W):
            u = col - 1
            base_x = u * dx + row * rx + ((cur * u * (n - u)) >> 4)
            base_y = u * dy + row * ry + ((cur * u * (n - u)) >> 5)
            pos_x[row, col] = base_x + along * dx
            pos_y[row, col] = base_y + along * dy
    if not collinear:
        pos_x += rng.integers(-2, 3, pos_x.shape, dtype=np.int64)
        pos_y += rng.integers(-2, 3, pos_y.shape, dtype=np.int64)

    return pos_x.reshape(-1), pos_y.reshape(-1), vs, step, inward


def _random_pair(rng):
    """合成一对：两个接口片 + 顶点数组。返回 (pa, pb, vx, vy)。"""
    Ea = int(rng.integers(2, 12))
    Eb = int(rng.integers(max(2, Ea - 4), min(12, Ea + 4) + 1))
    D = max(Ea, Eb)
    stepa = 1 << (D - Ea)
    stepb = 1 << (D - Eb)

    n_choices = np.array([1, 1, 2, 2, 3, 4, 4, 5, 6, 8, 8, 12, 16], dtype=np.int64)
    na = min(int(n_choices[int(rng.integers(0, n_choices.size))]), (1 << Ea) - 1)
    nb = min(int(n_choices[int(rng.integers(0, n_choices.size))]), (1 << Eb) - 1)

    ratio = max(1, stepb // stepa)       # n0a 取 stepa*ratio = stepb 的倍数
    qa_max = (1 << Ea) - na
    # 0 重叠 / 1 后不重叠 / 2 前不重叠 / 3 b 接 a 的终点 / 4 b 的终点接 a / 5 a 包含 b。
    # 重叠与包含多给一些：它们才出三角形；相接的配对按定义没有重叠，不出了。
    mode = int(np.array([0, 0, 0, 5, 5, 3, 3, 4, 1, 2])[
        int(rng.integers(0, 10))])
    if mode in (1, 2) and qa_max >= 3:
        # 不重叠要留出一侧的空间：a 放在中间
        qa = int(rng.integers(qa_max // 3, (2 * qa_max) // 3 + 1))
    elif mode == 3:                      # 要 (qa + na) 是 ratio 的倍数
        kmin = (na + ratio - 1) // ratio
        kmax = (qa_max + na) // ratio
        if kmin > kmax:
            mode = 0
            qa = int(rng.integers(0, qa_max + 1))
        else:
            qa = int(rng.integers(kmin, kmax + 1)) * ratio - na
    elif mode == 4:                      # 要 qa 是 ratio 的倍数
        kmax = qa_max // ratio
        qa = int(rng.integers(0, kmax + 1)) * ratio
    else:
        qa = int(rng.integers(0, qa_max + 1))
    n0a = qa * stepa
    a_lo, a_hi = n0a, n0a + na * stepa

    qb_max = (1 << Eb) - nb
    qb = None
    if mode == 0:                        # b 的起点落在 a 里面（一般重叠，可能包含）
        lo_q = max(0, (a_lo + stepb - 1) // stepb)
        hi_q = min(qb_max, (a_hi - 1) // stepb)
        if lo_q > hi_q:
            mode = 5
        else:
            qb = int(rng.integers(lo_q, hi_q + 1))
    if mode == 1:                        # b 在 a 后面，不重叠
        lo_q = (a_hi + stepb - 1) // stepb
        if lo_q > qb_max:
            mode = 0
        else:
            qb = int(rng.integers(lo_q, qb_max + 1))
    if mode == 2:                        # b 在 a 前面，不重叠
        hi_q = (a_lo - nb * stepb) // stepb
        if hi_q < 0:
            mode = 0
        else:
            qb = int(rng.integers(0, hi_q + 1))
    if mode == 3:                        # b 的起点接 a 的终点
        if a_hi % stepb != 0 or a_hi // stepb > qb_max:
            mode = 0
        else:
            qb = a_hi // stepb
    if mode == 4:                        # b 的终点接 a 的起点
        base = a_lo - nb * stepb
        if base % stepb != 0 or base < 0:
            mode = 0
        else:
            qb = base // stepb
    if mode == 5:                        # a 包含 b
        lo_q = (a_lo + stepb - 1) // stepb
        hi_q = (a_hi - nb * stepb) // stepb
        if lo_q > hi_q:
            lo_q = max(0, (a_lo + stepb - 1) // stepb)
            hi_q = min(qb_max, (a_hi - 1) // stepb)
            if lo_q > hi_q:
                lo_q, hi_q = 0, qb_max
        qb = int(rng.integers(lo_q, hi_q + 1))
    if qb is None:                       # 上面几种模式退回来了：按一般重叠取
        lo_q = max(0, (a_lo + stepb - 1) // stepb)
        hi_q = min(qb_max, (a_hi - 1) // stepb)
        if lo_q > hi_q:
            lo_q, hi_q = 0, qb_max
        qb = int(rng.integers(lo_q, hi_q + 1))
    n0b = qb * stepb

    fa = int(rng.integers(0, 2))
    fb = int(rng.integers(0, 2))
    num0a = (1 << Ea) - qa - na if fa else qa
    num0b = (1 << Eb) - qb - nb if fb else qb
    if not (0 <= num0a <= (1 << Ea) - na):
        raise AssertionError(f"num0a 越界：{num0a}（qa={qa} na={na} Ea={Ea}）")
    if not (0 <= num0b <= (1 << Eb) - nb):
        raise AssertionError(f"num0b 越界：{num0b}（qb={qb} nb={nb} Eb={Eb}）")

    collinear = bool(rng.integers(0, 5) == 0)          # 1/5 的配对三点共线
    if collinear:
        dx = int(rng.integers(1, 4)) * (1 if rng.integers(0, 2) else -1)
        dy = int(rng.integers(1, 4)) * (1 if rng.integers(0, 2) else -1)
        vxa, vya, vsa, dsa, ina = _place_piece(rng, na, True, (dx, dy), 0)
        vxb, vyb, vsb, dsb, inb = _place_piece(
            rng, nb, True, (dx, dy), int(rng.integers(-20, 21)))
    else:
        vxa, vya, vsa, dsa, ina = _place_piece(rng, na, False)
        vxb, vyb, vsb, dsb, inb = _place_piece(rng, nb, False)

    # 整体平移（两片共用）：1/3 的配对落在接近 ±2^19 的大数上，其余在原点附近。
    if rng.integers(0, 3) == 0:
        ox = int(rng.choice([-(1 << 19) + 4000, (1 << 19) - 4000]))
        oy = int(rng.choice([4000, -4000]))
    else:
        ox = int(rng.integers(-1000, 1001))
        oy = int(rng.integers(-1000, 1001))
    vxa = vxa + ox
    vya = vya + oy
    vxb = vxb + ox
    vyb = vyb + oy
    for arr, name in ((vxa, "x"), (vya, "y"), (vxb, "x"), (vyb, "y")):
        if int(arr.min()) < _COORD_MIN or int(arr.max()) > _COORD_MAX:
            raise AssertionError(
                f"{name} 超出 20 位有符号：{int(arr.min())}..{int(arr.max())}")

    vx = np.concatenate([vxa, vxb])
    vy = np.concatenate([vya, vyb])
    vsb += int(vxa.size)

    # rank：a_first = (rank_a < rank_b) 两种都要有（E 相等的配对靠它选细侧）
    ra_rank, rb_rank = (0, 1) if rng.integers(0, 2) else (1, 0)
    pa = {"n": na, "num0": num0a, "E": Ea, "flip": fa, "rank": ra_rank,
          "Vs": vsa, "Vstep": dsa, "inward": ina, "orig": 0, "kind": 0}
    pb = {"n": nb, "num0": num0b, "E": Eb, "flip": fb, "rank": rb_rank,
          "Vs": vsb, "Vstep": dsb, "inward": inb, "orig": 1, "kind": 0}
    return pa, pb, vx, vy


def _random_plan(n: int, seed: int):
    """合成 n 对。返回 [(pa, pb, res, vx, vy)]（res 是 _pair_stats 的返回值）。"""
    rng = np.random.default_rng(seed)
    stats = _pair_stats()
    plan = []
    for _ in range(int(n)):
        pa, pb, vx, vy = _random_pair(rng)
        res = stats(pa, pb, vx, vy)
        plan.append((pa, pb, res, vx, vy))
    return plan


def _plan_streams(plan, flip_first: bool = False):
    """把 plan 变成 (op 记录, out 记录)。flip_first 只用于测试：把 a_first 取反。"""
    ops: list = []
    outs: list = []
    alloc = _Alloc()
    stats = _pair_stats()
    for tag, (pa, pb, res, vx, vy) in enumerate(plan):
        base_a = alloc.take(int(pa["n"]) + 1)
        base_b = alloc.take(int(pb["n"]) + 1)
        a_first = int(int(pa["rank"]) < int(pb["rank"]))
        if flip_first:
            a_first = 1 - a_first
        ra = dict(pa)
        rb = dict(pb)
        ra["base"] = base_a
        rb["base"] = base_b
        ra["rank"] = 0 if a_first else 1
        rb["rank"] = 1 if a_first else 0
        for (addr, x, y, ix, iy) in _piece_writes(ra, base_a, vx, vy):
            ops.append((KIND_WRITE, tag, addr, x, y, ix, iy, 0, 0,
                        0, 0, 0, 0, 0, 0, 0, 0, 0))
        for (addr, x, y, ix, iy) in _piece_writes(rb, base_b, vx, vy):
            ops.append((KIND_WRITE, tag, addr, x, y, ix, iy, 0, 0,
                        0, 0, 0, 0, 0, 0, 0, 0, 0))
        ops.append(_pair_record(tag, ra, rb, a_first))
        r2 = stats(ra, rb, vx, vy) if flip_first else res
        outs.extend(_pair_expected(ra, rb, r2, tag))
        outs.append(_terminator(tag))
    return ops, outs


def _random_export(params: dict):
    n = int(params["n"])
    seed = int(params["seed"])
    if n < 1:
        raise ValueError(f"stitch_pair_random 的 n 必须 >= 1：{n}")

    plan = _random_plan(n, seed)
    ops, outs = _plan_streams(plan)
    n_tri = sum(1 for r in outs if r[1] == 1)
    n_corner = sum(1 for r in outs if r[7] == 1)
    n_deg = sum(int(res[4].get("degenerate", 0)) for (_pa, _pb, res, _vx, _vy) in plan)
    by_tag: dict = {}
    for r in outs:
        if r[1] == 1:
            by_tag[int(r[0])] = by_tag.get(int(r[0]), 0) + 1
    n_eq_tri = sum(1 for i, (pa, pb, _res, _vx, _vy) in enumerate(plan)
                   if int(pa["E"]) == int(pb["E"]) and by_tag.get(i, 0) > 0)
    print(f"stitch_pair_random 向量：配对 {len(plan)}，三角形 {n_tri}（角落 {n_corner}），"
          f"被剔掉的退化三角形 {n_deg}，E 相等的配对里出了三角形的有 {n_eq_tri} 对；"
          f"op 记录 {len(ops)}，输出记录 {len(outs)}，seed={seed}", flush=True)
    if n_tri == 0:
        raise ValueError("stitch_pair_random：一个三角形都没有")
    if n_corner == 0:
        raise ValueError("stitch_pair_random：一个角落三角形都没有")
    if n_eq_tri == 0:
        raise ValueError("stitch_pair_random：E 相等的配对里没有出三角形的（扰动不够）")
    return ([_op_stream(ops, _SOURCE_RANDOM)], [_out_stream(outs, _SOURCE_OUT)])


# --------------------------------------------------------------------------- 登记

CASES["stitch_pair_scenes"] = Case(
    name="stitch_pair_scenes",
    top="tb_stitch_pair",
    sources=list(_SOURCES),
    export=_scenes_export,
    default_n=0,
)

CASES["stitch_pair_random"] = Case(
    name="stitch_pair_random",
    top="tb_stitch_pair",
    sources=list(_SOURCES),
    export=_random_export,
    default_n=3000,
)
