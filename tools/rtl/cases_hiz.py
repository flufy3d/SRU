#!/usr/bin/env python
"""四边形级 Hi-Z 剔除单元 `sru_hiz` 的整数模型与仿真用例。

块表定义（硬件用的定义，与金模型的增量 Hi-Z 有差别）：

- 画面 `W x H`，块 `8 x 8`，块表 `BW x BH = ceil(W/8) x ceil(H/8)` 项。每项存
  `cnt`（块里已被 z-buffer 接受过的不同像素数，0..64）与 `mx`（这些写入的深度
  最大值）。
- 更新事件 `(x, y, depth, first)`：`cnt += first`，`mx = max(mx, depth)`。
- 块有效 ⟺ `cnt == 该块在画面内的像素数`（默认尺寸恒为 64；边缘块更少）。
- 查询的判据与 `sru/core/fill.py::_quad_cull_mask` 逐式相同（外扩 2 像素、夹取、
  `wide`、四个角块、严格小于）。无效块当 `+inf`。

三个用例：

- `hiz_random`（800x600，默认 20000 条记录）：先用 Python 模拟一个真实的
  z-buffer——随机矩形区域整片写同一深度附近的值，只有比该像素当前值更近（或像素
  为空）的写入才变成更新事件（`first` 照实给）；查询穿插其中，坐标取在刚写过的
  区域附近，`dmin` 取该处块最大深度附近（大量落在「刚好等于 / 差 1」上），另有
  越界坐标与很宽的包围盒；中间插 2 次清空。
- `hiz_edges`（800x600）：手工构造的边界（差 1 个像素没写满、`dmin == mx` 与
  `mx + 1`、跨 2 / 3 个块、夹取、四个角块、连续 64 条更新打同一个块、同一块先大
  后小 / 先小后大的两条更新、清空后失效）。每条查询的期望在导出时就断言过一遍。
- `hiz_small`（W = 20、H = 12，BW = 3、BH = 2，默认 5000 条）：同样的随机生成，
  验证「有效 = 画面内像素全覆盖」（右边一列块 4 像素宽、下边一行 4 像素高）。

跑法：

    python -m tools.rtl_sim hiz_random
    python -m tools.rtl_sim hiz_random --n 5000 --seed 3 --bp 80
    python -m tools.rtl_sim hiz_edges
    python -m tools.rtl_sim hiz_small
"""

from __future__ import annotations

import numpy as np

from tools.rtl.cases import CASES, Case, Stream
from tools.rtl.vec import Field

# --------------------------------------------------------------------------- 字段

HIZ_OP_FIELDS = [
    Field("kind", 8, False),      # 0 = 更新，1 = 查询，2 = 清空
    Field("tag", 32, False),
    Field("a", 32, True),         # 更新：x；查询：xmin
    Field("b", 32, True),         # 更新：y；查询：xmax
    Field("c", 32, True),         # 查询：ymin
    Field("d", 32, True),         # 查询：ymax
    Field("depth", 28, False),    # 更新：深度；查询：dmin
    Field("first", 8, False),     # 更新：1 = 该像素原来是空的
]

HIZ_OUT_FIELDS = [
    Field("tag", 32, False),
    Field("cull", 8, False),
]

KIND_UPD = 0
KIND_QRY = 1
KIND_CLR = 2

DEPTH_MAX = (1 << 28) - 1
COORD_MIN = -(1 << 19)

_SOURCE_OUT = "tools.rtl.cases_hiz.HizModel（硬件定义的块表；判据同 sru.core.fill._quad_cull_mask）"

_SOURCES = [
    "rtl/src/fill/sru_hiz.sv",
    "rtl/tb/common/vec_source.sv",
    "rtl/tb/common/vec_sink.sv",
    "rtl/tb/fill/tb_hiz.sv",
]


# --------------------------------------------------------------------------- 整数模型

class HizModel:
    """`sru_hiz` 用的块表与判据的纯整数模型（与 RTL 逐式对应）。

    - 块地址 = `by * BW + bx`，`bx = x >> 3`、`by = y >> 3`（像素坐标）。
    - `cnt` 饱和到 64（RTL 里防上游重复报 `first` 时回绕；正常输入到不了）。
    - `mx` 只增不减；`cnt == 0` 的项 `mx` 视为 0。
    - 有效 ⟺ `cnt == 该块在画面内的像素数`。
    - 查询：外扩 2、夹取到 `[0, BW*8 - 1] x [0, BH*8 - 1]`、`>> 3` 得块坐标；
      `wide` 时一律不剔；四个角块任一无效则不剔；严格小于才剔。
    """

    def __init__(self, width: int = 800, height: int = 600, block: int = 8,
                 depth_bits: int = 28):
        if int(block) != 8:
            raise ValueError(f"块大小固定为 8：{block}")
        self.width = int(width)
        self.height = int(height)
        self.block = int(block)
        self.depth_bits = int(depth_bits)
        self.bw = (self.width + 7) >> 3
        self.bh = (self.height + 7) >> 3
        self.xmax_clip = self.bw * 8 - 1
        self.ymax_clip = self.bh * 8 - 1
        bx = np.arange(self.bw, dtype=np.int64)
        by = np.arange(self.bh, dtype=np.int64)
        nx = np.minimum(8, self.width - (bx << 3))
        ny = np.minimum(8, self.height - (by << 3))
        # 每块在画面内的像素数（边缘块更少）
        self.full = (ny[:, None] * nx[None, :]).astype(np.int64)
        self.cnt = np.zeros((self.bh, self.bw), dtype=np.int64)
        self.mx = np.zeros((self.bh, self.bw), dtype=np.int64)

    # -- 状态 ---------------------------------------------------------------
    def clear(self) -> None:
        self.cnt[:] = 0
        self.mx[:] = 0

    def update(self, x: int, y: int, depth: int, first) -> None:
        bx = int(x) >> 3
        by = int(y) >> 3
        if not (0 <= bx < self.bw and 0 <= by < self.bh):
            raise ValueError(f"更新坐标越界：x={x} y={y}")
        c = int(self.cnt[by, bx]) + (1 if first else 0)
        self.cnt[by, bx] = min(c, 64)
        d = int(depth)
        if d > int(self.mx[by, bx]):
            self.mx[by, bx] = d

    # -- 查询 ---------------------------------------------------------------
    def blocks(self, xmin: int, xmax: int, ymin: int, ymax: int):
        """四个角块坐标 (bx0, bx1, by0, by1) 与 wide 标记（与 RTL / 金模型同式）。"""
        x0 = min(max(int(xmin) - 2, 0), self.xmax_clip)
        x1 = min(max(int(xmax) + 2, 0), self.xmax_clip)
        y0 = min(max(int(ymin) - 2, 0), self.ymax_clip)
        y1 = min(max(int(ymax) + 2, 0), self.ymax_clip)
        bx0, bx1 = x0 >> 3, x1 >> 3
        by0, by1 = y0 >> 3, y1 >> 3
        wide = (bx1 - bx0 > 1) or (by1 - by0 > 1)
        return bx0, bx1, by0, by1, wide

    def valid_max(self, xmin: int, xmax: int, ymin: int, ymax: int):
        """(四块都有效?, 四块 mx 的最大值)；无效返回 (False, None)。"""
        bx0, bx1, by0, by1, wide = self.blocks(xmin, xmax, ymin, ymax)
        if wide:
            return False, None
        blk = 0
        for by in (by0, by1):
            for bx in (bx0, bx1):
                if int(self.cnt[by, bx]) != int(self.full[by, bx]):
                    return False, None
                blk = max(blk, int(self.mx[by, bx]))
        return True, blk

    def query(self, xmin: int, xmax: int, ymin: int, ymax: int, dmin: int) -> bool:
        ok, blk = self.valid_max(xmin, xmax, ymin, ymax)
        if not ok:
            return False
        return blk < int(dmin)

    # -- 统计 ---------------------------------------------------------------
    def full_blocks(self) -> int:
        """已经「有效」的块数（cnt == 画面内像素数）。"""
        return int((self.cnt == self.full).sum())


# --------------------------------------------------------------------------- 记录序列

class _Seq:
    """按记录顺序生成向量，同时用 HizModel 顺序执行得到期望输出。"""

    def __init__(self, model: HizModel):
        self.model = model
        self.recs: list[tuple] = []
        self.culls: list[int] = []

    def __len__(self) -> int:
        return len(self.recs)

    def tag(self) -> int:
        return len(self.recs)

    def upd(self, x: int, y: int, depth: int, first) -> None:
        self.recs.append((KIND_UPD, self.tag(), int(x), int(y), 0, 0,
                          int(depth), 1 if first else 0))
        self.model.update(x, y, depth, first)

    def q(self, xmin: int, xmax: int, ymin: int, ymax: int, dmin: int,
          expect=None) -> bool:
        for v in (xmin, xmax, ymin, ymax):
            if not (COORD_MIN <= int(v) <= -COORD_MIN - 1):
                raise ValueError(f"查询坐标超出 20 位有符号：{v}")
        if not (0 <= int(dmin) <= DEPTH_MAX):
            raise ValueError(f"dmin 超出 28 位无符号：{dmin}")
        cull = self.model.query(xmin, xmax, ymin, ymax, dmin)
        if expect is not None and bool(cull) != bool(expect):
            raise AssertionError(
                f"第 {self.tag()} 条查询：模型给 cull={int(cull)}，"
                f"手工期望 {int(bool(expect))}"
                f"（xmin={xmin} xmax={xmax} ymin={ymin} ymax={ymax} dmin={dmin}）")
        self.recs.append((KIND_QRY, self.tag(), int(xmin), int(xmax),
                          int(ymin), int(ymax), int(dmin), 0))
        self.culls.append(1 if cull else 0)
        return cull

    def clear(self) -> None:
        self.recs.append((KIND_CLR, self.tag(), 0, 0, 0, 0, 0, 0))
        self.model.clear()


def _streams(seq: _Seq, source_in: str) -> tuple[list[Stream], list[Stream]]:
    recs = np.array(seq.recs, dtype=np.int64) if seq.recs else np.zeros((0, 8), np.int64)
    cols = {
        "kind": recs[:, 0], "tag": recs[:, 1],
        "a": recs[:, 2], "b": recs[:, 3], "c": recs[:, 4], "d": recs[:, 5],
        "depth": recs[:, 6], "first": recs[:, 7],
    }
    tags = np.array([int(r[1]) for r in seq.recs if r[0] == KIND_QRY], dtype=np.int64)
    culls = np.array(seq.culls, dtype=np.int64)
    stream_in = Stream(arg="op", fields=list(HIZ_OP_FIELDS), columns=cols,
                       source=source_in)
    stream_out = Stream(
        arg="out",
        fields=list(HIZ_OUT_FIELDS),
        columns={"tag": tags, "cull": culls},
        source=_SOURCE_OUT,
        mode="ordered",
    )
    return [stream_in], [stream_out]


def _replay(recs, width: int, height: int) -> np.ndarray:
    """把记录顺序重放到一个新的 HizModel，返回每条查询的 cull（自检用）。"""
    model = HizModel(width, height)
    out = []
    for kind, _tag, a, b, c, d, depth, first in recs:
        if kind == KIND_UPD:
            model.update(int(a), int(b), int(depth), int(first))
        elif kind == KIND_QRY:
            out.append(1 if model.query(int(a), int(b), int(c), int(d), int(depth)) else 0)
        elif kind == KIND_CLR:
            model.clear()
        else:
            raise ValueError(f"未知记录类型 {kind}")
    return np.array(out, dtype=np.int64)


# --------------------------------------------------------------------------- 随机用例

def _clip(v: int, lo: int, hi: int) -> int:
    """纯整数夹取（比用 np.clip 处理标量快得多）。"""
    v = int(v)
    return lo if v < lo else (hi if v > hi else v)


def _gen_random(n: int, seed: int, width: int, height: int,
                n_clears: int = 2, query_ratio: float = 0.7) -> tuple[_Seq, int, int]:
    """随机矩形写入 + 查询 + 中间清空。返回 (序列, 更新条数, 查询条数)。

    写入成片：矩形的中心在上一片附近小步随机游走（75% 接着上一片、25% 换地方），
    边长 1..40，深度 = 基值 + 0..3 的小随机数，基值一半从几个量级里挑、一半全范围
    随机；只有比该像素当前值更近（或像素为空）的写入成为更新事件。每写完一片就
    按这一片的更新条数配差不多同样多的查询，查询一半落在刚写过的块里、dmin 取该处
    块最大深度附近（-2..+3，大量落在「刚好等于 / 差 1」上），另有越界坐标与很宽
    的包围盒。
    """
    if n < 1:
        raise ValueError(f"n 必须 >= 1：{n}")
    rng = np.random.default_rng(seed)
    model = HizModel(width, height)
    seq = _Seq(model)
    cur = np.full((height, width), -1, dtype=np.int64)      # 真实 z-buffer
    bw, bh = model.bw, model.bh
    n_upd = 0
    n_qry = 0

    # 清空插在记录流的前段（1/5、2/5）：前面清掉，后面才有足够多的写入把块写满
    clear_at = [max(1, (n * (i + 1)) // 5) for i in range(n_clears)]

    # 最近一片写入的矩形（查询取在这里面）
    zone = {"cx": width // 2, "cy": height // 2,
            "x0": 0, "y0": 0, "rw": 1, "rh": 1}
    # 已经写满（有效）的块，查询优先取在这里面；清空后清掉
    full_list: list[tuple[int, int]] = []
    was_full = np.zeros((bh, bw), dtype=bool)
    n_full_peak = 0

    def write_rect() -> None:
        """整片写一个矩形；只有更近（或空）的写入成为更新事件。"""
        nonlocal n_upd, full_list, n_full_peak
        if rng.random() < 0.8:
            cx = _clip(zone["cx"] + int(rng.integers(-5, 6)), 0, width - 1)
            cy = _clip(zone["cy"] + int(rng.integers(-5, 6)), 0, height - 1)
        else:
            cx = int(rng.integers(0, width))
            cy = int(rng.integers(0, height))
        # 边长 1..40；多数取较大的片，块才写得满
        rw = min(int(rng.integers(8, 41)) if rng.random() < 0.75
                 else int(rng.integers(1, 41)), width)
        rh = min(int(rng.integers(8, 41)) if rng.random() < 0.75
                 else int(rng.integers(1, 41)), height)
        x0 = _clip(cx - rw // 2, 0, width - rw)
        y0 = _clip(cy - rh // 2, 0, height - rh)
        if rng.random() < 0.5:
            # 一半的片对齐到块边界：整块整块地覆盖，块很快写满
            x0 = min((x0 >> 3) << 3, width - 1)
            y0 = min((y0 >> 3) << 3, height - 1)
            rw = min(max(((rw + 7) >> 3) << 3, 8), width - x0)
            rh = min(max(((rh + 7) >> 3) << 3, 8), height - y0)
        zone.update(cx=cx, cy=cy, x0=x0, y0=y0, rw=rw, rh=rh)

        if rng.random() < 0.5:
            # 基值有大有小：从几个量级里挑
            layer = int(rng.integers(0, 5))
            base = (1 << 8) << (6 * layer)           # 256 .. 2^28
            base += int(rng.integers(0, max(1, base // 2 + 1)))
        else:
            base = int(rng.integers(1, DEPTH_MAX + 1))
        spread = int(rng.integers(0, 4))
        # 整片一起判（只有更近或空的像素才成为更新事件），再按行优先顺序出记录
        old = cur[y0:y0 + rh, x0:x0 + rw]
        depth = np.minimum(base + rng.integers(0, spread + 1, (rh, rw), dtype=np.int64),
                           DEPTH_MAX)
        acc = (old == -1) | (depth < old)
        jj, ii = np.nonzero(acc)
        if jj.size == 0:
            return
        first = old[jj, ii] == -1
        cur[y0 + jj, x0 + ii] = depth[jj, ii]
        for y, x, d, f in zip((y0 + jj).tolist(), (x0 + ii).tolist(),
                              depth[jj, ii].tolist(), first.tolist()):
            seq.upd(x, y, int(d), bool(f))
            n_upd += 1
            bx, by = x >> 3, y >> 3
            if (not was_full[by, bx]
                    and int(model.cnt[by, bx]) == int(model.full[by, bx])):
                was_full[by, bx] = True
                full_list.append((bx, by))
                n_full_peak = max(n_full_peak, len(full_list))

    def local_depth(x: int, y: int) -> int:
        d = int(cur[y, x])
        if d == -1:
            d = int(rng.integers(1, DEPTH_MAX + 1))
        return d

    def query_near_block() -> None:
        """单块内部的小包围盒，dmin 取该处块最大深度附近。"""
        nonlocal n_qry
        roll = rng.random()
        if full_list and roll < 0.6:
            bx, by = full_list[int(rng.integers(0, len(full_list)))]     # 写满的块
        elif roll < 0.85:
            x = _clip(zone["x0"] + int(rng.integers(0, zone["rw"])), 0, width - 1)
            y = _clip(zone["y0"] + int(rng.integers(0, zone["rh"])), 0, height - 1)
            bx, by = x >> 3, y >> 3
        else:
            bx = int(rng.integers(0, bw))
            by = int(rng.integers(0, bh))
        # 包围盒落在同一个块里（外扩 2 之后也不跨块）
        xmin = min(8 * bx + 2 + int(rng.integers(0, 3)), width - 1)
        ymin = min(8 * by + 2 + int(rng.integers(0, 3)), height - 1)
        xmax = min(xmin + int(rng.integers(0, 3)), width - 1)
        ymax = min(ymin + int(rng.integers(0, 3)), height - 1)
        if rng.random() < 0.25:
            xmax = min(xmax + 4, width - 1)           # 偶尔跨到相邻块
            ymax = min(ymax + 2, height - 1)
        ok, blk = model.valid_max(xmin, xmax, ymin, ymax)
        if ok and rng.random() < 0.85:
            delta = int(rng.integers(-2, 4))           # -2..3：一半落在 0 / +1 上
            dmin = blk + delta
        else:
            dmin = local_depth(xmin, ymin) + int(rng.integers(-3, 4))
        dmin = min(max(dmin, 0), DEPTH_MAX)
        seq.q(xmin, xmax, ymin, ymax, dmin)
        n_qry += 1

    def query_wide() -> None:
        """很宽的包围盒（wide）、越界坐标、画面边角。"""
        nonlocal n_qry
        kind = int(rng.integers(0, 4))
        if kind == 0:                                   # 横向跨 3 个块以上
            xmin = int(rng.integers(0, max(1, width - 24)))
            xmax = min(xmin + int(rng.integers(24, 400)), width + 200)
            ymin = int(rng.integers(0, height))
            ymax = min(ymin + int(rng.integers(0, 4)), height - 1)
            dmin = int(rng.integers(0, DEPTH_MAX + 1))
        elif kind == 1:                                 # 纵向跨很多块
            ymin = int(rng.integers(0, max(1, height - 24)))
            ymax = min(ymin + int(rng.integers(24, 300)), height + 200)
            xmin = int(rng.integers(0, width))
            xmax = min(xmin + int(rng.integers(0, 4)), width - 1)
            dmin = int(rng.integers(0, DEPTH_MAX + 1))
        elif kind == 2:                                 # 越界坐标（负、超画面、±2^19）
            vals = np.array([COORD_MIN, COORD_MIN + 1, -30000, -2, -1, 0,
                             width - 1, width, width + 1, 30000,
                             -COORD_MIN - 1], dtype=np.int64)
            pick = vals[rng.integers(0, vals.size, 4)]
            xmin, xmax = int(pick[0]), int(pick[1])
            ymin, ymax = int(pick[2]), int(pick[3])
            if xmin > xmax:
                xmin, xmax = xmax, xmin
            if ymin > ymax:
                ymin, ymax = ymax, ymin
            dmin = int(rng.integers(0, DEPTH_MAX + 1))
        else:                                           # 贴着画面四个角
            cx = int(rng.integers(0, 2))
            cy = int(rng.integers(0, 2))
            xmin = int(rng.integers(0, 4)) if cx == 0 else int(rng.integers(width - 4, width))
            ymin = int(rng.integers(0, 4)) if cy == 0 else int(rng.integers(height - 4, height))
            xmax = min(xmin + int(rng.integers(0, 3)), width - 1)
            ymax = min(ymin + int(rng.integers(0, 3)), height - 1)
            ok, blk = model.valid_max(xmin, xmax, ymin, ymax)
            dmin = (blk + int(rng.integers(-1, 3))) if ok else local_depth(xmin, ymin)
        dmin = min(max(dmin, 0), DEPTH_MAX)
        seq.q(xmin, xmax, ymin, ymax, dmin)
        n_qry += 1

    while len(seq.recs) < n:
        if clear_at and len(seq.recs) >= clear_at[0]:
            clear_at.pop(0)
            seq.clear()
            cur[:] = -1
            full_list = []
            was_full[:] = False
            continue
        before = len(seq.recs)
        write_rect()
        n_written = len(seq.recs) - before
        n_q = int(round(n_written * query_ratio)) + 1
        for _ in range(n_q):
            if len(seq.recs) >= n:
                break
            if rng.random() < 0.75:
                query_near_block()
            else:
                query_wide()
    seq.n_full_peak = n_full_peak
    return seq, n_upd, n_qry


def _random_export(params: dict):
    n = int(params["n"])
    seed = int(params["seed"])
    seq, n_upd, n_qry = _gen_random(n, seed, 800, 600)
    recs = seq.recs
    # 顺序重放自检：期望值与生成时的逐条结果必须相同
    replay = _replay(recs, 800, 600)
    expect = np.array(seq.culls, dtype=np.int64)
    if replay.shape != expect.shape or not np.array_equal(replay, expect):
        raise AssertionError("hiz_random：顺序重放的 cull 与生成时不一致")
    ratio = 100.0 * float(expect.sum()) / max(1, expect.size)
    model = seq.model
    print(f"hiz_random 向量：{len(recs)} 条记录（更新 {n_upd}、查询 {n_qry}、清空 2，"
          f"seed={seed}）；cull = 1 占 {ratio:.1f}%；写满的块 {model.full_blocks()}"
          f"（峰值 {seq.n_full_peak}） / {model.bw * model.bh}", flush=True)
    if not (10.0 <= ratio <= 60.0):
        raise ValueError(f"cull 比例 {ratio:.1f}% 不在 10%～60%：调生成参数")
    return _streams(seq, "tools.rtl.cases_hiz._gen_random（真实 z-buffer 接受判据："
                         "更近或空才成为更新事件）")


# --------------------------------------------------------------------------- 边界用例

def _edges_export(params: dict):
    if int(params["n"]) != 0:
        raise ValueError("hiz_edges 不使用 n（0 = 全部手工记录）")
    W, H = 800, 600
    model = HizModel(W, H)
    seq = _Seq(model)

    def fill_block(bx: int, by: int, depth, skip=None, step: int = 0) -> None:
        """把一个块在画面内的像素全部写一遍（first = 1）；step != 0 时深度随
        (i + j) 递增，用来钉住「mx 取最大」。"""
        for j in range(8):
            for i in range(8):
                if skip is not None and (i, j) == skip:
                    continue
                x, y = bx * 8 + i, by * 8 + j
                if x >= W or y >= H:
                    continue
                d = (int(depth) + step * (i + j)) if step else int(depth)
                seq.upd(x, y, d, 1)

    # 1) 一个块差 1 个像素没写满 → 不剔；写满 → dmin == mx 不剔、mx + 1 剔
    A = (20, 20)                                    # x 160..167、y 160..167
    fill_block(*A, 1000, skip=(7, 7))
    seq.q(164, 165, 164, 165, DEPTH_MAX, expect=False)
    seq.upd(167, 167, 1000, 1)                      # 最后一个像素
    seq.q(164, 165, 164, 165, 1000, expect=False)   # dmin == mx
    seq.q(164, 165, 164, 165, 999, expect=False)
    seq.q(164, 165, 164, 165, 1001, expect=True)    # dmin == mx + 1

    # 2) 包围盒跨 2 个块：一个有效一个无效 → 不剔；两个都有效 → 取大者
    B = (21, 20)                                    # x 168..175
    seq.q(164, 171, 164, 165, DEPTH_MAX, expect=False)
    fill_block(*B, 3000)
    seq.q(164, 171, 164, 165, 2000, expect=False)   # 取大者 3000
    seq.q(164, 171, 164, 165, 3000, expect=False)
    seq.q(164, 171, 164, 165, 3001, expect=True)
    # 纵向跨 2 个块（by0 != by1，仍然不 wide）
    seq.q(164, 165, 164, 171, 3001, expect=False)   # 下面的块 (20,21) 无效
    # 2b) 外扩 2 像素把包围盒带进相邻块：那个块无效 / 有效但更深，都会改变判据
    F = (50, 50)                                    # x 400..407、y 400..407
    fill_block(*F, 1000)
    seq.q(406, 407, 404, 405, 1001, expect=False)   # 不外扩只碰 (50,50) 会剔；外扩进 (51,50) 无效
    G = (51, 50)                                    # x 408..415
    fill_block(*G, 2000)
    seq.q(406, 407, 404, 405, 1500, expect=False)   # 外扩后取大者 2000
    seq.q(406, 407, 404, 405, 2001, expect=True)
    HB = (50, 51)                                   # 下面一行块 y 408..415
    fill_block(*HB, 1500)
    seq.q(404, 405, 406, 407, 1200, expect=False)   # 纵向外扩进 (50,51)
    seq.q(404, 405, 406, 407, 1501, expect=True)

    # 2c) 四个角块都有效、只有右下角的块 (by1, bx1) 最深；另有一条右下角块无效。
    # 漏读第 4 个块（恒当作有效且 0）时这两条的判据都会反。
    fill_block(60, 60, 1000)
    fill_block(61, 60, 1000)
    fill_block(60, 61, 1000)
    fill_block(61, 61, 5000)                        # (x 480..495, y 480..495)
    seq.q(484, 491, 484, 491, 2000, expect=False)   # 四块取大 5000，不剔
    seq.q(484, 491, 484, 491, 5001, expect=True)    # 5000 < 5001 → 剔
    fill_block(70, 70, 1000)                        # 右下角 (71, 71) 不写
    fill_block(71, 70, 1000)
    fill_block(70, 71, 1000)
    seq.q(564, 571, 564, 571, 2000, expect=False)   # (71, 71) 无效 → 不剔

    # 3) 跨 3 个块 → wide，一律不剔
    seq.q(164, 179, 164, 165, DEPTH_MAX, expect=False)   # bx 20..22
    seq.q(164, 165, 164, 179, DEPTH_MAX, expect=False)   # by 20..22

    # 4) 夹取：xmin - 2 < 0、xmax + 2 >= W，负坐标与超画面坐标
    fill_block(0, 0, 500)
    seq.q(-5, -2, -5, -2, 600, expect=True)         # 全夹到 0 → 块 (0,0)
    seq.q(COORD_MIN, -3, COORD_MIN, -3, 600, expect=True)
    seq.q(-3, 0, -3, 0, 500, expect=False)          # dmin == mx
    fill_block(99, 74, 700)                         # 右下角块（x 792..799、y 592..599）
    seq.q(800, 900, 600, 700, 800, expect=True)     # 超出画面，夹到 (99,74)
    seq.q(W, -COORD_MIN - 1, H, -COORD_MIN - 1, 701, expect=True)

    # 5) 画面四个角的块
    fill_block(99, 0, 600)                          # 右上角
    fill_block(0, 74, 650)                          # 左下角
    seq.q(0, 1, 0, 1, 600, expect=True)             # (0,0) mx = 500
    seq.q(795, 796, 4, 5, 700, expect=True)         # (99,0) mx = 600
    seq.q(4, 5, 596, 597, 800, expect=True)         # (0,74) mx = 650
    seq.q(795, 796, 596, 597, 701, expect=True)     # (99,74) mx = 700

    # 6) 连续 64 条更新打同一个块（深度按 i + j 递增）后立刻查询：前递 + mx 取最大
    C = (30, 30)
    fill_block(*C, 4096, step=1)                    # 64 条连续更新，同一块地址
    seq.q(244, 245, 244, 245, 4096 + 14, expect=False)
    seq.q(244, 245, 244, 245, 4096 + 15, expect=True)

    # 7) 同一个块的两条更新：先大后小 / 先小后大，mx 都取最大
    D = (40, 40)                                    # x 320..327
    fill_block(*D, 20000, skip=None)
    seq.upd(320, 320, 10000, 0)                     # 更近：被接受，first = 0
    seq.q(324, 325, 324, 325, 20001, expect=True)   # mx 仍是 20000
    seq.q(324, 325, 324, 325, 20000, expect=False)
    E = (41, 40)                                    # x 328..335
    seq.upd(328, 320, 5000, 1)                      # 空像素
    seq.upd(329, 320, 8000, 1)                      # 同一块里更远的一个像素：先小后大
    seq.upd(330, 320, 3000, 1)                      # 再近一些（不同像素）
    seq.upd(331, 320, 4000, 1)
    for j in range(8):                              # 把这一块其余像素写满
        for i in range(8):
            if (i, j) in ((0, 0), (1, 0), (2, 0), (3, 0)):
                continue
            seq.upd(41 * 8 + i, 40 * 8 + j, 8000, 1)
    seq.q(332, 333, 324, 325, 8001, expect=True)    # mx = 8000
    seq.q(332, 333, 324, 325, 8000, expect=False)

    # 8) 清空后原来有效的块变无效；重新写满又剔
    seq.clear()
    seq.q(164, 165, 164, 165, DEPTH_MAX, expect=False)
    seq.q(244, 245, 244, 245, DEPTH_MAX, expect=False)
    fill_block(*A, 1000)
    seq.q(164, 165, 164, 165, 1000, expect=False)
    seq.q(164, 165, 164, 165, 1001, expect=True)
    # 清空后再来一条会改变 cnt 的更新（重复报 first 也只加到 64 为止）
    seq.upd(167, 167, 1000, 1)
    seq.q(164, 165, 164, 165, 1001, expect=True)

    n_qry = sum(1 for r in seq.recs if r[0] == KIND_QRY)
    print(f"hiz_edges 向量：{len(seq.recs)} 条记录（更新 "
          f"{sum(1 for r in seq.recs if r[0] == KIND_UPD)}、查询 {n_qry}、清空 "
          f"{sum(1 for r in seq.recs if r[0] == KIND_CLR)}）；"
          f"cull = 1 占 {100.0 * sum(seq.culls) / max(1, len(seq.culls)):.1f}%",
          flush=True)
    return _streams(seq, "tools.rtl.cases_hiz._edges_export（手工构造的边界记录）")


# --------------------------------------------------------------------------- 小尺寸用例

def _small_export(params: dict):
    n = int(params["n"])
    seed = int(params["seed"])
    width, height = 20, 12
    seq, n_upd, n_qry = _gen_random(n, seed, width, height)
    model = seq.model
    # 边缘块：右边一列 4 像素宽、下边一行 4 像素高
    full = [int(x) for x in model.full.reshape(-1)]
    print(f"hiz_small 向量：{len(seq.recs)} 条记录（更新 {n_upd}、查询 {n_qry}、清空 2，"
          f"seed={seed}，W={width} H={height}，BW={model.bw} BH={model.bh}）；"
          f"每块画面内像素数 {full}；cull = 1 占 "
          f"{100.0 * sum(seq.culls) / max(1, len(seq.culls)):.1f}%", flush=True)
    return _streams(seq, "tools.rtl.cases_hiz._gen_random（W=20 H=12：边缘块不满 8x8）")


# --------------------------------------------------------------------------- 登记

CASES["hiz_random"] = Case(
    name="hiz_random",
    top="tb_hiz",
    sources=list(_SOURCES),
    export=_random_export,
    default_n=20000,
)

CASES["hiz_edges"] = Case(
    name="hiz_edges",
    top="tb_hiz",
    sources=list(_SOURCES),
    export=_edges_export,
    default_n=0,
)

CASES["hiz_small"] = Case(
    name="hiz_small",
    top="tb_hiz_small",
    sources=list(_SOURCES),
    export=_small_export,
    default_n=5000,
)
