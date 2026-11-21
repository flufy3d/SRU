#!/usr/bin/env python
"""采样点截短单元 `sru_vertex_q16` 的仿真用例。

两个场景：圆环（B 样条，`bspline = 1` → sc = 36）与茶壶（Bézier，`bspline = 0` → sc = 1）。
相机与 `patch_split_*` 用例相同（`tools.rtl.cases._project_scene_pc`）。

一条输入记录 = 一个采样点的 `ku`、`kv`、局部原点与切分器输出的相对坐标；一条期望输出 =
加回局部原点、除以 `fs_q` 之后的 Q16 视图坐标 `x_q / y_q / d_q`。期望值照抄金模型
`sru.core.fill.prepare` 里切分之后那三行（`patch.fd_scale` + `fill._round_div_half_even`），
输入按三部分拼成：

  1. 真实采样点（全部）：`fill.prepare` 接受的每个子片，局部原点取
     `(pc.min + pc.max) // 2`，`rel = pc - origin`，`patch.dice(rel, ku, kv, basis="bezier")`；
     顺序是子片按 `prep.subs`、子片内行 j 外层列 i 内层。
  2. 舍入边界：`raw = q*D + r`（`origin = 0`、`pos = raw`），`r` 取 `0`、`1`、`D/2-1`、`D/2`、
     `D/2+1`、`D-1`，`q` 取奇数、偶数、负数，覆盖全部 `(ku, kv)` 与两种 sc。
  3. 随机：`ku/kv` 随机 1..4，`origin` 各分量在 ±2^24 上均匀，`pos` 各分量在 ±2^40 上均匀；
     `n` 是这一部分的条数。

跑法：

    python -m tools.rtl_sim vertex_q16_torus
    python -m tools.rtl_sim vertex_q16_teapot
    python -m tools.rtl_sim vertex_q16_teapot --n 2000 --bp 80 --seed 3
"""

from __future__ import annotations

import numpy as np

from tools.rtl.cases import CASES, Case, Field, Stream, _project_scene_pc

G_Q4 = 64                       # 目标间距 4 像素（Q4），与 patch_split_* 用例相同
_RAND_BITS = 40                 # 随机 pos 的范围 ±2^40
_ORIGIN_BITS = 24               # 随机 origin 的范围 ±2^24
_MAX_RAW = 1 << 47              # 48 位有符号的输入范围（pos 字段）

_SOURCE_IN = ("tools.rtl.cases_vertex（真实采样点 + raw = q*D + r 的舍入边界 + "
              "原点 ±2^24、坐标 ±2^40 的随机）")
_SOURCE_OUT = "sru.core.fill.prepare（x_q / y_q / d_q）"

CFG_FIELDS = [Field("bspline", 1, False)]

IN_FIELDS = [
    Field("tag", 32, False),
    Field("ku", 3, False),
    Field("kv", 3, False),
    Field("ox", 48, True), Field("oy", 48, True), Field("oz", 48, True),
    Field("px", 48, True), Field("py", 48, True), Field("pz", 48, True),
]

OUT_FIELDS = [
    Field("tag", 32, False),
    Field("x_q", 40, True), Field("y_q", 40, True), Field("d_q", 40, True),
]

_SCENE_FN = {}


def _scene(scene_name: str):
    """场景构造函数（延迟导入，导出时才需要 sru 的模块）。"""
    if not _SCENE_FN:
        from sru.scene.scenes import teapot, torus
        _SCENE_FN.update({"teapot": teapot, "torus": torus})
    return _SCENE_FN[scene_name]()


def _real_samples(prep) -> tuple:
    """真实采样点：每个子片的 (ku, kv, origin, pos)。

    `origin` 与 `pos` 的取法照抄 `fill.prepare` 切分前那两行：
    `origin = (cmin + cmax) // 2`、`rel = pc - origin`，然后 `dice(rel, ku, kv, basis="bezier")`。
    顺序：子片按 `prep.subs`，子片内行 j 外层、列 i 内层（就是 dice 输出的 C 序展平）。
    """
    from sru.core import patch

    n_sub = len(prep.subs)
    ku = np.array([int(s["ku"]) for s in prep.subs], dtype=np.int64)
    kv = np.array([int(s["kv"]) for s in prep.subs], dtype=np.int64)
    origin = np.zeros((n_sub, 3), dtype=np.int64)
    rel = np.empty((n_sub, 4, 4, 3), dtype=np.int64)
    for k in range(n_sub):
        pc = np.asarray(prep.sub_pc[k], dtype=np.int64)
        flat = pc.reshape(-1, 3)
        o = (flat.min(axis=0) + flat.max(axis=0)) // 2
        origin[k] = o
        rel[k] = pc - o

    counts = (((1 << kv) + 1) * ((1 << ku) + 1)).astype(np.int64)
    total = int(counts.sum())
    offs = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    pos = np.empty((total, 3), dtype=np.int64)

    groups: dict = {}
    for k in range(n_sub):
        groups.setdefault((int(ku[k]), int(kv[k])), []).append(k)
    for (ku_g, kv_g), idx in groups.items():
        idx_arr = np.asarray(idx, dtype=np.int64)
        pts = patch.dice(rel[idx_arr], ku_g, kv_g, basis="bezier")
        for m, k in enumerate(idx):
            pos[offs[k]:offs[k + 1]] = np.asarray(pts[m], dtype=np.int64).reshape(-1, 3)

    ku_pt = np.repeat(ku, counts)
    kv_pt = np.repeat(kv, counts)
    origin_pt = np.repeat(origin, counts, axis=0)
    return ku_pt, kv_pt, origin_pt, pos


def _rounding_records() -> tuple:
    """舍入边界：`raw = q*D + r`，`origin = 0`、`pos = raw`。

    覆盖全部 16 种 `(ku, kv)` 与两种 sc（两者的 e 从 4 到 22 都出现）；`r` 取 0、1、
    D/2-1、D/2、D/2+1、D-1（D 是偶数，D/2 正好落在半数上），`q` 取奇数、偶数、负数，
    再加上该 D 下能放进 48 位输入的较大商。只检查余数，不模拟除法器。
    """
    from sru.core import patch

    ku_l, kv_l, origin_l, pos_l = [], [], [], []
    for ku in range(1, 5):
        for kv in range(1, 5):
            fs = patch.fd_scale(ku, kv)
            for sc in (1, 36):
                d = (fs >> 4) * sc
                q_max = (_MAX_RAW - 1) // d
                cand = [0, 1, 2, 3, 4, 7, -1, -2, -3, -8, q_max // 2, -(q_max // 2)]
                seen: set = set()
                for q in cand:
                    if q in seen:
                        continue
                    seen.add(q)
                    for r in (0, 1, d // 2 - 1, d // 2, d // 2 + 1, d - 1):
                        raw = q * d + r
                        if not -_MAX_RAW <= raw < _MAX_RAW:
                            raise ValueError(
                                f"舍入边界 raw = {raw} 超出 48 位输入范围（ku={ku} kv={kv} sc={sc}）")
                        ku_l.append(ku)
                        kv_l.append(kv)
                        origin_l.append((0, 0, 0))
                        pos_l.append((raw, -raw, raw))
    return (np.array(ku_l, dtype=np.int64), np.array(kv_l, dtype=np.int64),
            np.array(origin_l, dtype=np.int64).reshape(-1, 3),
            np.array(pos_l, dtype=np.int64).reshape(-1, 3))


def _expect(ku, kv, origin, pos, sc: int) -> tuple:
    """照抄金模型那三行算期望（`raw = pos + origin*fs`，`fs_q = (fs>>4)*sc`）。"""
    from sru.core import fill, patch

    xq = np.zeros(len(ku), dtype=np.int64)
    yq = np.zeros(len(ku), dtype=np.int64)
    dq = np.zeros(len(ku), dtype=np.int64)
    key = np.asarray(ku, dtype=np.int64) * 8 + np.asarray(kv, dtype=np.int64)
    with np.errstate(over="ignore"):
        for sel_key in np.unique(key):
            sel = key == sel_key
            ku_g, kv_g = int(sel_key) >> 3, int(sel_key) & 7
            fs = int(patch.fd_scale(ku_g, kv_g))
            fs_q = (fs >> 4) * int(sc)
            if fs_q < 1:
                fs_q = 1
            raw = np.asarray(pos, dtype=np.int64)[sel] + np.asarray(origin, dtype=np.int64)[sel] * fs
            xq[sel] = fill._round_div_half_even(raw[:, 0], fs_q)
            yq[sel] = fill._round_div_half_even(raw[:, 1], fs_q)
            dq[sel] = fill._round_div_half_even(-raw[:, 2], fs_q)
    return xq, yq, dq


def _bits(values) -> int:
    """位宽：最大绝对值的二进制位数（0 记 0 位）。"""
    v = np.asarray(values, dtype=np.int64)
    m = int(np.abs(v).max()) if v.size else 0
    return int(m).bit_length()


def _fd_scale(ku, kv) -> np.ndarray:
    """`patch.fd_scale(ku, kv)` 的逐元素版（只给导出时的位宽统计用）。"""
    return np.left_shift(np.int64(36), 3 * (np.asarray(ku, dtype=np.int64)
                                            + np.asarray(kv, dtype=np.int64))).astype(np.int64)


def _vertex_export(params: dict, scene_name: str):
    """一个场景的向量：cfg（bspline）+ in（采样点）→ out（Q16 视图坐标）。"""
    from sru.core import fill, quantize

    n = int(params["n"])
    seed = int(params["seed"])
    if n < 0:
        raise ValueError(f"n 不能为负：{n}")
    rng = np.random.default_rng(seed)

    cam_q, _ = _project_scene_pc()
    ctrl_q, index, basis = quantize.quantize_scene(_scene(scene_name))
    bspline = 1 if basis == "bspline" else 0
    sc = 36 if bspline else 1

    prep = fill.prepare(ctrl_q, index, basis, cam_q, fill.density_from_g(G_Q4))
    r_ku, r_kv, r_origin, r_pos = _real_samples(prep)
    n_real = int(r_ku.size)
    if n_real == 0:
        raise ValueError(f"{scene_name}：没有被接受的子片，用例无法对拍")

    b_ku, b_kv, b_origin, b_pos = _rounding_records()

    q_ku = rng.integers(1, 5, n, dtype=np.int64)
    q_kv = rng.integers(1, 5, n, dtype=np.int64)
    q_origin = rng.integers(-(1 << _ORIGIN_BITS), 1 << _ORIGIN_BITS, (n, 3),
                            dtype=np.int64)
    q_pos = rng.integers(-(1 << _RAND_BITS), 1 << _RAND_BITS, (n, 3), dtype=np.int64)

    ku = np.concatenate([r_ku, b_ku, q_ku])
    kv = np.concatenate([r_kv, b_kv, q_kv])
    origin = np.concatenate([r_origin, b_origin, q_origin], axis=0)
    pos = np.concatenate([r_pos, b_pos, q_pos], axis=0)
    total = int(ku.size)

    xq, yq, dq = _expect(ku, kv, origin, pos, sc)

    with np.errstate(over="ignore"):
        raw = pos + origin * _fd_scale(ku, kv).reshape(-1, 1)
    print(f"vertex_q16_{scene_name} 向量：{total} 条（真实采样点 {n_real}、"
          f"舍入边界 {b_ku.size}、随机 {n}，basis={basis} sc={sc}，seed={seed}）", flush=True)
    print(f"  位宽：真实采样点 x_q {_bits(xq[:n_real])} / y_q {_bits(yq[:n_real])} / "
          f"d_q {_bits(dq[:n_real])} 位；全部 raw {_bits(raw)} 位；"
          f"输出 x_q {_bits(xq)} / y_q {_bits(yq)} / d_q {_bits(dq)} 位", flush=True)

    tag = np.arange(total, dtype=np.int64)
    cfg_stream = Stream(
        arg="cfg",
        fields=list(CFG_FIELDS),
        columns={"bspline": np.array([bspline], dtype=np.int64)},
        source="tools.rtl.cases_vertex（从 quantize 的 basis 得到 sc = 36 / 1）",
    )
    in_cols = {
        "tag": tag,
        "ku": ku, "kv": kv,
        "ox": origin[:, 0], "oy": origin[:, 1], "oz": origin[:, 2],
        "px": pos[:, 0], "py": pos[:, 1], "pz": pos[:, 2],
    }
    in_stream = Stream(arg="in", fields=list(IN_FIELDS),
                       columns=in_cols, source=_SOURCE_IN)
    out_stream = Stream(arg="out", fields=list(OUT_FIELDS),
                        columns={"tag": tag.copy(), "x_q": xq, "y_q": yq, "d_q": dq},
                        source=_SOURCE_OUT, mode="ordered")
    return [cfg_stream, in_stream], [out_stream]


_VERTEX_SOURCES = [
    "rtl/tb/common/tb_clkrst.sv",
    "rtl/tb/common/vec_source.sv",
    "rtl/tb/common/vec_sink.sv",
    "rtl/src/dice/sru_vertex_q16.sv",
    "rtl/tb/dice/tb_vertex_q16.sv",
]


def _export_for(scene_name: str):
    def _run(params: dict):
        return _vertex_export(params, scene_name)
    return _run


for _name in ("torus", "teapot"):
    CASES[f"vertex_q16_{_name}"] = Case(
        name=f"vertex_q16_{_name}",
        top="tb_vertex_q16",
        sources=list(_VERTEX_SOURCES),
        export=_export_for(_name),
        default_n=20000,
    )
