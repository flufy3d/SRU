"""M4.3 Deep Shadow Maps：每个阴影纹素存压缩后的透光率函数（全整数）。

方法出处：Tom Lokovic, Eric Veach, "Deep Shadow Maps", Proceedings of ACM
SIGGRAPH 2000, pp. 385-392, DOI 10.1145/344779.344958。查阅日期 2026-11-19，
公开副本 <https://graphics.stanford.edu/papers/deepshadows/deepshad.pdf>
（本次读的是 JHU reading seminar 的同一篇 PDF）。用到的定义：

- 第 3.1 节：透光率 `T(x,y,z)` 是光束穿透到深度 `z` 后剩余的能量比例；
  一个像素存的就是 `T` 随 `z` 变化的函数（visibility function）。
- 第 3.2 节：每个像素取若干子样本（论文例子是 16 条 jittered 子光线），
  每条子光线沿深度把各层不透明度乘起来，再对邻近子样本做过滤。
- 第 3.3 节：压缩成 `(z, T)` 节点数组；论文用 L∞ 误差的贪心「最长线段」
  算法，一遍、常数状态。本文件的压缩器换成固定 N 的不透明度质量分位（见 `compress`），
  误差在第 2 节实测。
- 第 3.4 节：查询时先把每个像素的函数在常数深度 z 上求值，再做二维过滤。

## 和 M4.2 的关系

M4.2 的 `shadow.py` 一行不改，仍是 `shadow="single"` 时的路径；默认阴影在
2026-11-19 由用户定为深度阴影（`sru/lighting.py::render_lit`，N=8）。这里复用它的光源相机
（`ShadowFrustum`）、反投影（`shadow.world_position`）、偏移表和 2×2 双线性
足迹的写法；只把「一张 16 位深度图」换成「每纹素 N 个 (z16, T8) 节点」。

## 多层深度从哪里来

金模型的可见性是 Z 缓冲取最近，只留最前一层。本文件**不修改** `fill.py`：
调用 `fill.prepare` / `fill.stitch_prepared` / `fill._fill_quads` 拿到裁决之前的
微四边形写入流 `(pixel, depth, patch, ...)`，在 `sru/dsm.py` 里按
「生产纹素 × 子样本」分桶；每个子样本取最近写入，桶与桶之间保留所有层。
光源通道按 `res × subsample` 渲染（1024² 纹素、4×4 子样本 = 4096² 细网格），
细网格与生产阴影图严格纹素对齐（texel/subsample、focal×subsample）。

## 定点格式

- 深度：与 M4.2 同一个 `base_q12`，16 位，1 LSB = 2^-12 m = 0.244 mm；
  `0xFFFF` = 空。
- 透光率：8 位，`255 = 1.0`（全亮），`0 = 全挡`；`T8 = round(T·255)`。
- 材质阴影不透明度：`shadow_alpha_q8`（0..255，255 = 不透明），按材质归类
  给默认值（`sru.shading.shade.runtime_params`），不是按零件名。
- 节点间插值用 4096 项 Q24 倒数表（8 位尾数 + 4 位指数，覆盖 1..65535），
  **没有除法**。随机 20 万组实测最大分数误差 0.8%，对 τ 的影响 ≤2/255。
- 查询的深度偏移与 M4.2 等价：M4.2 判 `zq > zmap + bias`，这里在
  `z_eval = zq - bias` 处求透光率，只把严格在前方 bias 以外的层算作遮挡。

## 运算量（每像素，N=4）

反投影/世界/光空间/投影 ~22 乘 + 斜率偏移 4 乘；4 个双线性 tap，每 tap：
4 次节点比较、1 次倒数查表、3 乘、2 加；合计约 38 乘 / 40 加比 / 6 查表。
N=8 时约 42 乘 / 52 加比 / 6 查表。仍然没有除法。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core import golden
from ..core import xp as _xp
from . import shadow as _shadow
from .shade import SHADOW_ALPHA_BY_CLASS

DSM_DEPTH_EMPTY = 0xFFFF
DSM_TAU_ONE = 255
DEFAULT_NODES = 8               # 2026-11-19 用户定：默认每纹素 8 个节点
DEFAULT_SUBSAMPLE = 4          # 4×4 子样本 / 1024² 纹素
DEFAULT_HAIR_ALPHA_Q8 = SHADOW_ALPHA_BY_CLASS[1]   # 0.85
DEFAULT_OPAQUE_ALPHA_Q8 = 255


# ---- 倒数表 ---------------------------------------------------------------


def _bitlen_table() -> np.ndarray:
    """0..255 -> 二进制位数（0 -> 0）。离线常数，运行时只查表。"""
    t = np.zeros(256, dtype=np.int64)
    for i in range(1, 256):
        t[i] = int(i).bit_length()
    return t


_BITLEN = _bitlen_table()


def _recip_table() -> np.ndarray:
    """4096 项 Q24 倒数：索引 = (位数-1)·256 + (8 位尾数 - 128)。

    位数 1..16；位数 < 8 时尾数是左移出来的精确值，倒数是精确的；位数 >= 8
    时截掉低位，相对误差 ≤ 1/256（τ 上 <1 个 8 位级）。存 Q24：大 dz 的
    1/dz 只有 1–2，Q16 会被整数舍入放大到 30% 以上。
    """
    t = np.zeros(16 * 256, dtype=np.int64)
    for bl in range(1, 17):
        for mi in range(256):
            m = 128 + mi
            if bl >= 8:
                den = m << (bl - 8)
            else:
                den = max(1, m >> (8 - bl))
            t[(bl - 1) * 256 + mi] = int(round((1 << 24) / den))
    return t


RECIP_Q24 = _recip_table()


def _recip_index(dz, xp):
    """dz (1..65535) -> 倒数表索引。两次查表代替除法。"""
    dz = xp.clip(dz, 1, 65535)
    hi = xp.right_shift(dz, 8)
    bl_hi = xp.asarray(_BITLEN, dtype=xp.int64)[hi]
    bl_lo = xp.asarray(_BITLEN, dtype=xp.int64)[dz & 255]
    bl = xp.where(hi > 0, bl_hi + 8, bl_lo)
    shift = bl - 8
    m = xp.where(shift >= 0, xp.right_shift(dz, xp.maximum(shift, 0)),
                 xp.left_shift(dz, xp.maximum(-shift, 0)))
    return (bl - 1) * 256 + (m - 128)


# ---- 数据结构 -------------------------------------------------------------


@dataclass
class DSMParams:
    """查询参数。默认值与 M4.2 的偏移 / 足迹一致，便于并排比较。"""

    nodes: int = DEFAULT_NODES
    const_bias_lsb: int = _shadow.DEFAULT_CONST_BIAS_LSB
    slope: bool = True
    bilinear: bool = True
    key_only: bool = True


@dataclass
class DeepShadowMap:
    """每纹素 N 个节点的透光率函数。

    `z` (res,res,N) uint16：节点深度（与 M4.2 同一个 base_q12，0xFFFF=空）；
    `tau` (res,res,N) uint8：该节点之后（含该节点这一层）的透光率，255=1.0。
    节点按深度非降序排列，允许重复（覆盖不足 N 个深度组时重复最后一个）。
    """

    z: np.ndarray
    tau: np.ndarray
    frustum: _shadow.ShadowFrustum
    stats: dict = field(default_factory=dict)

    @property
    def nodes(self) -> int:
        return int(self.z.shape[-1])

    @property
    def bytes_per_texel(self) -> int:
        return 3 * self.nodes

    @property
    def bits(self) -> int:
        return int(self.z.size) * 24  # 每节点 16+8

    def coverage(self) -> float:
        return float((self.z[..., 0] != DSM_DEPTH_EMPTY).mean())


@dataclass
class LightSamples:
    """光源通道的逐子样本分层：`z` (res,res,S,K) uint16、`alpha` 同形 uint8。

    每个子样本最多保留 K 层（按深度从近到远）；更深的层把不透明度乘成一层，
    放在第 K 层的深度上（最终透光率仍然精确，中间深度是近似）。
    """

    z: np.ndarray
    alpha: np.ndarray
    frustum: _shadow.ShadowFrustum
    stats: dict = field(default_factory=dict)

    @property
    def subsample(self) -> int:
        s = float(self.z.shape[-2]) ** 0.5
        return int(round(s))

    @property
    def layers(self) -> int:
        return int(self.z.shape[-1])


# ---- 光源通道：填充写入流 -> 每纹素子样本 --------------------------------


def fine_frustum(fr: _shadow.ShadowFrustum, subsample: int) -> _shadow.ShadowFrustum:
    """与生产阴影图严格纹素对齐的 subsample× 细网格。"""
    s = int(subsample)
    if s < 1 or (s & (s - 1)) != 0:
        raise ValueError("subsample 必须是 2 的幂")
    texel = int(fr.texel_q12) // s
    if texel < 1:
        raise ValueError("texel 太小，放不下 subsample")
    res = int(fr.res) * s
    uc = int(fr.u0_q12) + (res * texel) // 2
    vc = int(fr.v0_q12) + (res * texel) // 2
    view = np.array(fr.view_q12, dtype=np.int64, copy=True)
    view[0, 3] = -uc
    view[1, 3] = -vc
    focal = int(fr.dist_q12 // texel)
    cam = golden.CameraI(width=res, height=res, view=view, focal=focal,
                         near=int(getattr(fr.cam, "near", 41)), rate=16)
    return _shadow.ShadowFrustum(
        res=res, texel_q12=int(texel), u_q12=np.array(fr.u_q12),
        v_q12=np.array(fr.v_q12), w_q12=np.array(fr.w_q12),
        u0_q12=int(fr.u0_q12), v0_q12=int(fr.v0_q12), uc_q12=uc, vc_q12=vc,
        dist_q12=int(fr.dist_q12), focal=focal,
        depth_base_q12=int(fr.depth_base_q12), cam=cam,
        extent_q12=int(fr.extent_q12), view_q12=view,
        snap_shift=int(fr.snap_shift))


def crop_frustum(fr: _shadow.ShadowFrustum, tx0: int, ty0: int,
                 texels: int) -> _shadow.ShadowFrustum:
    """从生产视锥裁一块 `texels²` 的窗口（对齐到生产纹素），texel 不变。"""
    tx0, ty0, n = int(tx0), int(ty0), int(texels)
    texel = int(fr.texel_q12)
    u0 = int(fr.u0_q12) + tx0 * texel
    # 图像行号随 sv 减小而增加（与 `_light_coords` 的 py 同号），所以裁窗口的
    # v0 要从生产视锥的**上边**（v0+res·texel）往下数。
    v0 = int(fr.v0_q12) + (int(fr.res) - ty0 - n) * texel
    uc = u0 + (n * texel) // 2
    vc = v0 + (n * texel) // 2
    view = np.array(fr.view_q12, dtype=np.int64, copy=True)
    view[0, 3] = -uc
    view[1, 3] = -vc
    cam = golden.CameraI(width=n, height=n, view=view, focal=int(fr.focal),
                         near=int(getattr(fr.cam, "near", 41)), rate=16)
    return _shadow.ShadowFrustum(
        res=n, texel_q12=texel, u_q12=np.array(fr.u_q12),
        v_q12=np.array(fr.v_q12), w_q12=np.array(fr.w_q12),
        u0_q12=u0, v0_q12=v0, uc_q12=uc, vc_q12=vc,
        dist_q12=int(fr.dist_q12), focal=int(fr.focal),
        depth_base_q12=int(fr.depth_base_q12), cam=cam,
        extent_q12=int(n * texel), view_q12=view,
        snap_shift=int(fr.snap_shift))


def patch_shadow_alpha(asset, table=None) -> np.ndarray:
    """每片的阴影不透明度（0..255）：按材质行的 `shadow_alpha_q8`，缺省按类回退。

    不按零件名写死；`sru.shading.shade.runtime_params` 会把归类结果写进材质行。
    """
    mats = list(getattr(asset, "materials", []) or [])
    out = np.full(len(mats), DEFAULT_OPAQUE_ALPHA_Q8, dtype=np.int64)
    for i, m in enumerate(mats):
        rt = m.get("runtime") or {}
        v = rt.get("shadow_alpha_q8")
        if v is None:
            try:
                cls = int(rt.get("class_id", 4))
            except Exception:
                cls = 4
            v = SHADOW_ALPHA_BY_CLASS[cls] if 0 <= cls < len(SHADOW_ALPHA_BY_CLASS) \
                else DEFAULT_OPAQUE_ALPHA_Q8
        out[i] = int(np.clip(v, 0, 255))
    pm = np.asarray(getattr(asset, "patch_material", np.zeros(0)), dtype=np.int64)
    if pm.size == 0 or len(out) == 0:
        n = int(pm.size if pm.size else getattr(asset, "num_patches", 0))
        return np.full(n, DEFAULT_OPAQUE_ALPHA_Q8, dtype=np.uint8)
    return out[np.clip(pm, 0, len(out) - 1)].astype(np.uint8)


def _stencil_controls(asset, ctrl_q12):
    term_idx, term_w, _K = golden.build_stencil_terms(
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights)
    C = golden.apply_stencils(ctrl_q12, term_idx, term_w,
                              frac_bits=int(asset.stencil_frac_bits))
    P = int(C.shape[0])
    index = np.arange(P * 16, dtype=np.int64).reshape(P, 4, 4)
    return C.reshape(P * 16, 3), index


def _layers_per_cell(writes, res: int, sub: int, layers: int,
                     patch_alpha: np.ndarray, depth_base_q12: int,
                     alpha_map=None):
    """写入流 -> (res,res,sub²,K) 的逐子样本分层。

    每个细像素（子样本）按深度保留最近 K 层；更深的层把不透明度乘成一层，
    放回第 K 层的深度（最终透光率精确，中间深度是近似，见结果文档第 1.2 节）。
    同一面片在同一个细像素上的重复写入先按最近深度去重（缝合/外扩会产生）。
    """
    R = res * sub
    K = int(layers)
    pix = np.concatenate([np.asarray(_xp.asnumpy(a), dtype=np.int64)
                          for a in writes["pixel"]])
    dep = np.concatenate([np.asarray(_xp.asnumpy(a), dtype=np.int64)
                          for a in writes["depth"]])
    pat = np.concatenate([np.asarray(_xp.asnumpy(a), dtype=np.int64)
                          for a in writes["patch"]])
    uu = np.concatenate([np.asarray(_xp.asnumpy(a), dtype=np.int64)
                         for a in writes["u"]])
    vv = np.concatenate([np.asarray(_xp.asnumpy(a), dtype=np.int64)
                         for a in writes["v"]])
    pat = np.clip(pat, 0, max(int(patch_alpha.size) - 1, 0))
    # 同一 (pixel, patch) 只留最近的一次
    order = np.lexsort((dep, pat, pix))
    pix, dep, pat, uu, vv = (pix[order], dep[order], pat[order],
                             uu[order], vv[order])
    first = np.r_[True, (pix[1:] != pix[:-1]) | (pat[1:] != pat[:-1])]
    pix, dep, pat, uu, vv = (pix[first], dep[first], pat[first],
                             uu[first], vv[first])
    # 每个细像素内按深度排序
    order = np.lexsort((dep, pix))
    pix, dep, pat, uu, vv = (pix[order], dep[order], pat[order],
                             uu[order], vv[order])
    n_write = int(pix.size)
    npix = R * R
    z16 = np.clip(np.right_shift(dep, 4) - int(depth_base_q12), 0,
                  DSM_DEPTH_EMPTY - 1).astype(np.uint16)
    newp = np.r_[True, pix[1:] != pix[:-1]]
    start = np.maximum.accumulate(np.where(newp, np.arange(n_write), 0))
    rank = np.arange(n_write) - start
    z_l = np.full((npix, K), DSM_DEPTH_EMPTY, dtype=np.uint16)
    a_l = np.zeros((npix, K), dtype=np.uint8)
    alpha_w = patch_alpha[pat].astype(np.int64)
    if alpha_map is not None:
        # M4.4：贴图 alpha × 材质阴影不透明度（Q8×Q8 -> Q8，乘 257>>16 代替 /255）
        a_tex = np.asarray(golden.sample_patch_map_q8(
            alpha_map, pat, uu >> 8, vv >> 8), dtype=np.int64)
        alpha_w = np.right_shift(alpha_w * a_tex * 257 + 32768, 16)
    # 更深层的不透明度乘积（255 = 1.0）
    tail = np.full(npix, 255, dtype=np.int64)
    max_rank = int(rank.max()) if n_write else 0
    for r in range(max_rank, K - 1, -1):
        m = rank == r
        if bool(m.any()):
            f = 255 - alpha_w[m]
            px = pix[m]
            tail[px] = np.right_shift(tail[px] * f * 257 + 32768, 16)
    keep = rank < K
    if bool(keep.any()):
        px = pix[keep]
        rk = rank[keep]
        z_l[px, rk] = z16[keep]
        a = alpha_w[keep]
        last = rk == (K - 1)
        if bool(last.any()):
            f = 255 - a[last]
            fe = np.right_shift(f * tail[px[last]] * 257 + 32768, 16)
            a = a.copy()
            a[last] = 255 - fe
        a_l[px, rk] = a.astype(np.uint8)
    z_l = z_l.reshape(res, sub, res, sub, K).transpose(0, 2, 1, 3, 4).reshape(
        res, res, sub * sub, K)
    a_l = a_l.reshape(res, sub, res, sub, K).transpose(0, 2, 1, 3, 4).reshape(
        res, res, sub * sub, K)
    return z_l, a_l, n_write


def build_light_samples(asset, ctrl_q12, frustum: _shadow.ShadowFrustum, *,
                        disp_map=None, subsample: int = DEFAULT_SUBSAMPLE,
                        layers: int = 4, g_px: int = 16, stitch: bool = True,
                        patch_alpha: np.ndarray | None = None,
                        alpha_map=None,
                        opaque_subsample: int | None = None,
                        plan: "BlockPlan | None" = None,
                        coarse_slope: bool = True) -> LightSamples:
    """光源通道：细网格上跑一遍填充，把写入流按子样本分桶、每个子样本留 K 层。

    `g_px` 是**细网格**的切分间距；默认 `16×subsample`，物理间距与 M4.2 的
    1024²/g=16 相同。只在 `fill.prepare` / `fill._fill_quads` 上调参数，
    没有改填充逻辑。

    降成本开关（2026-11-20，默认都关，关时输出逐位不变）：

    - `opaque_subsample`：不透明面片（`patch_alpha == 255`）在这个更粗的网格上
      单独渲一遍，每个写入复制到所在纹素的全部子样本；头发/睫毛仍按 `subsample`。
    - `plan`：按接收面分块（`plan_blocks`），细网格只建在 `plan.fine` 的块里，
      其余有接收像素的块用 `plan.coarse_subsample`，没有接收像素的块不建。
    - `coarse_slope`：粗网格写入复制到细网格时按相邻纹素外推子样本深度
      （`_replicate_sloped`）；关掉就是直接复制。
    两者可以叠加，见 `_build_grouped`。
    """
    if opaque_subsample is not None or plan is not None:
        return _build_grouped(asset, ctrl_q12, frustum, disp_map=disp_map,
                              subsample=subsample, layers=layers, g_px=g_px,
                              stitch=stitch, patch_alpha=patch_alpha,
                              alpha_map=alpha_map,
                              opaque_subsample=opaque_subsample, plan=plan,
                              coarse_slope=coarse_slope)
    from ..core import fill
    from ..asset.textures import render_kwargs

    s = int(subsample)
    K = int(layers)
    res = int(frustum.res)
    fine = fine_frustum(frustum, s)
    kw = render_kwargs(asset, disp_map=disp_map)
    C, index = _stencil_controls(asset, np.asarray(ctrl_q12, dtype=np.int64))
    P = int(index.shape[0])
    g_fine = int(g_px) * s
    prep = fill.prepare(C, index, "bezier", fine.cam,
                        fill.density_from_g(g_fine * 16, 0), **kw)
    if stitch:
        fill.stitch_prepared(prep)
    writes = fill._fill_quads(prep, "exact_interp", 0, "interp")
    if patch_alpha is None:
        patch_alpha = patch_shadow_alpha(asset)
    patch_alpha = np.asarray(patch_alpha, dtype=np.uint8)
    if writes is None or not writes["pixel"]:
        z = np.full((res, res, s * s, K), DSM_DEPTH_EMPTY, dtype=np.uint16)
        alpha = np.zeros((res, res, s * s, K), dtype=np.uint8)
        n_writes = 0
    else:
        z, alpha, n_writes = _layers_per_cell(
            writes, res, s, K, patch_alpha, int(frustum.depth_base_q12),
            alpha_map=alpha_map)
    stats = dict(getattr(prep, "stats", {}))
    stats.update({
        "samples": int(prep.n_vertices),
        "patches": P,
        "subsample": s,
        "layers": K,
        "fine_res": int(fine.res),
        "g_px_fine": int(g_fine),
        "writes": n_writes,
        "light_texels_covered": int((z[..., 0] != DSM_DEPTH_EMPTY).any(-1).sum()),
        "light_layers_mean_x100": int(
            100 * (z != DSM_DEPTH_EMPTY).sum() // max(int((z[..., 0] != DSM_DEPTH_EMPTY)
                                                        .any(-1).sum()), 1)),
    })
    return LightSamples(z=z, alpha=alpha, frustum=frustum, stats=stats)


# ---- 降成本：按面片子集 / 按块分组渲染（2026-11-20） ----------------------
#
# 两个开关都只是「按面片子集多跑几次 fill.prepare / _fill_quads」，在这里合并
# 写入流；`fill.py` 的填充逻辑不动（子集用 `prepare(order=...)`，片号保持原值）。
#
# 每一组 = (面片子集, 该组网格的子样本数 s_g, 生产纹素掩码)。组内写入先按
# (细像素, 面片) 去重——这就是「每帧写入」的计数口径（与 `build_light_samples`
# 的 stats["writes"] 相同）——再只保留落在掩码内的；然后把 s_g 网格上的写入
# 复制到 `subsample` 网格的 (subsample/s_g)² 个子样本（硬件上是压缩时按粗网格
# 读同一个值，不是额外写入），合并后走原来的 `_layers_per_cell` / `compress`。


DEFAULT_BLOCK = 16            # 16×16 纹素一块（1024² -> 64×64 块）


@dataclass
class BlockPlan:
    """按接收面的分块计划（生产纹素网格上，`block`×`block` 纹素一块）。

    `built` (nb,nb) bool：有接收像素（含 2×2 双线性的相邻纹素）的块，要建；
    `fine` (nb,nb) bool：需求密度达到阈值、用细网格的块（`fine ⊆ built`）；
    `pixels` / `texels` (nb,nb) int：每块的接收像素数 / 被接收像素命中的纹素数；
    `coarse_subsample`：`built & ~fine` 的块用的子样本数（默认 1×1）。
    """

    block: int
    built: np.ndarray
    fine: np.ndarray
    pixels: np.ndarray
    texels: np.ndarray
    coarse_subsample: int = 1
    threshold_q4: int = 0
    stats: dict = field(default_factory=dict)

    def texel_mask(self, blocks: np.ndarray) -> np.ndarray:
        b = int(self.block)
        return np.repeat(np.repeat(np.asarray(blocks, bool), b, 0), b, 1)


def receiver_blocks(frame, cam_q12, fr: _shadow.ShadowFrustum,
                    block: int = DEFAULT_BLOCK):
    """相机 G-buffer -> 每块的 (接收像素数, 命中纹素数, 双线性足迹块掩码)。

    坐标变换与 `query` 同一份（`_light_coords`）。双线性足迹的 4 个纹素都算进
    「要建」，否则块边上的像素会读到没建的纹素。返回 numpy 数组。
    """
    xp = _xp.pick_arrs(frame.gbuffer)
    px_l, py_l, _zq, covered = _light_coords(frame, cam_q12, fr, xp)
    px_l = np.asarray(_xp.asnumpy(px_l), np.int64)
    py_l = np.asarray(_xp.asnumpy(py_l), np.int64)
    cov = np.asarray(_xp.asnumpy(covered), bool)
    res = int(fr.res)
    b = int(block)
    nb = res // b
    tx = np.right_shift(px_l[cov], 8)
    ty = np.right_shift(py_l[cov], 8)
    ins = (tx >= 0) & (tx < res) & (ty >= 0) & (ty < res)
    tx, ty = tx[ins], ty[ins]
    pixels = np.zeros((nb, nb), np.int64)
    np.add.at(pixels, (ty // b, tx // b), 1)
    tid = np.unique(ty * res + tx)
    texels = np.zeros((nb, nb), np.int64)
    np.add.at(texels, ((tid // res) // b, (tid % res) // b), 1)
    # 双线性足迹：x0 = (px-128)>>8 与 x0+1
    x0 = np.right_shift(px_l[cov] - 128, 8)
    y0 = np.right_shift(py_l[cov] - 128, 8)
    foot = np.zeros((nb, nb), bool)
    for gx in (0, 1):
        for gy in (0, 1):
            xx = x0 + gx
            yy = y0 + gy
            ok = (xx >= 0) & (xx < res) & (yy >= 0) & (yy < res)
            foot[yy[ok] // b, xx[ok] // b] = True
    return pixels, texels, foot


def plan_blocks(frame, cam_q12, fr: _shadow.ShadowFrustum, *,
                threshold_q4: int = 16, block: int = DEFAULT_BLOCK,
                coarse_subsample: int = 1) -> BlockPlan:
    """需求密度 = 块内接收像素数 / 被命中的纹素数（1 个纹素盖多少相机像素）。

    `pixels·16 ≥ threshold_q4·texels` 的块用细网格（阈值 Q4，16 = 1 px/纹素）；
    `threshold_q4 = 0` 等于所有建了的块都细；没有接收像素的块不建。
    全整数比较，没有除法。
    """
    pixels, texels, foot = receiver_blocks(frame, cam_q12, fr, block)
    built = foot | (pixels > 0)
    if int(threshold_q4) <= 0:
        fine = built.copy()
    else:
        fine = built & (pixels > 0) & (
            pixels * 16 >= int(threshold_q4) * np.maximum(texels, 1))
    st = {"blocks_total": int(built.size), "blocks_built": int(built.sum()),
          "blocks_fine": int(fine.sum()), "receiver_pixels": int(pixels.sum()),
          "receiver_texels": int(texels.sum())}
    return BlockPlan(block=int(block), built=built, fine=fine, pixels=pixels,
                     texels=texels, coarse_subsample=int(coarse_subsample),
                     threshold_q4=int(threshold_q4), stats=st)


def patch_light_bbox(C, P: int, fr: _shadow.ShadowFrustum,
                     margin_q12: int = _shadow.SHADOW_MARGIN_Q12):
    """每片的光空间纹素包围盒 (tx0, ty0, tx1, ty1)，闭区间。

    Bézier 凸包：16 个控制点（`_stencil_controls` 之后的世界坐标 Q12）投到光空间
    取 min/max，不先切分；外加位移余量 `margin_q12`（与 `fit_light_camera` 同一个
    16 mm）换成纹素，再外扩 1 个纹素给填充的覆盖规则和投影舍入。
    """
    pts = np.asarray(_xp.asnumpy(C), np.int64).reshape(int(P), 16, 3)
    px, py, _ = project_light(pts, fr, np)
    m_q8 = (int(margin_q12) * 256 + int(fr.texel_q12) - 1) // int(fr.texel_q12) + 256
    x0 = np.right_shift(px.min(1) - m_q8, 8)
    x1 = np.right_shift(px.max(1) + m_q8, 8)
    y0 = np.right_shift(py.min(1) - m_q8, 8)
    y1 = np.right_shift(py.max(1) + m_q8, 8)
    return x0, y0, x1, y1


def bin_patches(bbox, res: int, block: int = DEFAULT_BLOCK):
    """包围盒 -> (面片号, 块号) 对，块号 = by·nb + bx。全部向量化。"""
    x0, y0, x1, y1 = [np.asarray(a, np.int64) for a in bbox]
    b = int(block)
    nb = int(res) // b
    bx0 = np.clip(x0 // b, 0, nb - 1)
    bx1 = np.clip(x1 // b, 0, nb - 1)
    by0 = np.clip(y0 // b, 0, nb - 1)
    by1 = np.clip(y1 // b, 0, nb - 1)
    off = (x1 < 0) | (y1 < 0) | (x0 >= res) | (y0 >= res)
    nx = np.where(off, 0, bx1 - bx0 + 1)
    ny = np.where(off, 0, by1 - by0 + 1)
    cnt = nx * ny
    pid = np.repeat(np.arange(cnt.size, dtype=np.int64), cnt)
    start = np.cumsum(cnt) - cnt
    k = np.arange(int(cnt.sum()), dtype=np.int64) - np.repeat(start, cnt)
    nxr = np.repeat(np.maximum(nx, 1), cnt)
    bx = np.repeat(bx0, cnt) + k % nxr
    by = np.repeat(by0, cnt) + k // nxr
    return pid, by * nb + bx


_WKEYS = ("pixel", "depth", "patch", "u", "v")


def _flat(writes, key):
    if not writes[key]:
        return np.zeros(0, np.int64)
    return np.concatenate([np.asarray(_xp.asnumpy(a), dtype=np.int64)
                           for a in writes[key]])


def _group_writes(C, index, frustum, order, s_g: int, g_px: int, kw,
                  stitch: bool, texel_mask):
    """一组面片在 s_g 网格上的写入：去重 -> 计数 -> 掩码。返回 (dict, 统计)。"""
    from ..core import fill
    res = int(frustum.res)
    R = res * int(s_g)
    empty = {k: np.zeros(0, np.int64) for k in _WKEYS}
    order = np.asarray(order, np.int64)
    st = {"patches": int(order.size), "subsample": int(s_g), "samples": 0,
          "writes_all": 0, "writes": 0}
    if order.size == 0:
        return empty, st
    fine = fine_frustum(frustum, int(s_g))
    prep = fill.prepare(C, index, "bezier", fine.cam,
                        fill.density_from_g(int(g_px) * int(s_g) * 16, 0),
                        order=order, **kw)
    if stitch:
        fill.stitch_prepared(prep)
    st["samples"] = int(prep.n_vertices)
    w = fill._fill_quads(prep, "exact_interp", 0, "interp")
    if w is None or not w["pixel"]:
        return empty, st
    out = {k: _flat(w, k) for k in _WKEYS}
    # 同一 (细像素, 面片) 只留最近一次：与 `_layers_per_cell` 同一口径
    o = np.lexsort((out["depth"], out["patch"], out["pixel"]))
    out = {k: v[o] for k, v in out.items()}
    pix, pat = out["pixel"], out["patch"]
    first = np.r_[True, (pix[1:] != pix[:-1]) | (pat[1:] != pat[:-1])]
    out = {k: v[first] for k, v in out.items()}
    st["writes_all"] = int(out["pixel"].size)
    if texel_mask is not None:
        py, px = out["pixel"] // R, out["pixel"] % R
        keep = np.asarray(texel_mask, bool)[py // int(s_g), px // int(s_g)]
        out = {k: v[keep] for k, v in out.items()}
    st["writes"] = int(out["pixel"].size)
    return out, st


def _replicate(w, res: int, s_from: int, s_to: int):
    """s_from 网格的写入复制到 s_to 网格（每个写入 -> (s_to/s_from)² 个子样本）。"""
    r = int(s_to) // int(s_from)
    if r == 1 or w["pixel"].size == 0:
        return w
    R0 = res * int(s_from)
    R1 = res * int(s_to)
    py, px = w["pixel"] // R0, w["pixel"] % R0
    dy, dx = np.divmod(np.arange(r * r, dtype=np.int64), r)
    npix = (py[:, None] * r + dy[None, :]) * R1 + px[:, None] * r + dx[None, :]
    out = {k: np.repeat(v, r * r) for k, v in w.items()}
    out["pixel"] = npix.reshape(-1)
    return out


def _replicate_sloped(w, res: int, s_from: int, s_to: int):
    """同 `_replicate`，但每个子样本的深度按同一面片在相邻纹素上的深度差外推。

    1×1 写入只有纹素中心一个深度；直接复制会让 16 个子样本深度完全相同，
    压缩器的质量分位节点全部挤到同一深度，「上一个节点 -> 这个不透明节点」的
    线性段把紧贴在它前面的接收点压暗（实测脸部皮肤 MAE 0.020 -> 0.048）。
    这里在压缩时读 3×3 邻域里**同一面片**的写入（层记录带片号），
    `gx2 = z(x+1) - z(x-1)`（缺一边用单边差 ×2，都缺为 0），
    子样本偏移 `(2d+1-r)/(2r)` 纹素：`z += (gx2·(2d+1-r) + 2r) >> log2(4r)`。
    全整数；不增加光源通道写入，只是压缩时多读邻居。
    """
    r = int(s_to) // int(s_from)
    if r == 1 or w["pixel"].size == 0:
        return w
    R0 = res * int(s_from)
    R1 = res * int(s_to)
    pix, dep, pat = w["pixel"], w["depth"], w["patch"]
    npix = R0 * R0
    key = pat * npix + pix
    o = np.argsort(key, kind="stable")
    ks = key[o]
    ds = dep[o]
    py, px = pix // R0, pix % R0

    def look(dx, dy):
        nx, ny = px + dx, py + dy
        ok = (nx >= 0) & (nx < R0) & (ny >= 0) & (ny < R0)
        k2 = pat * npix + np.clip(ny, 0, R0 - 1) * R0 + np.clip(nx, 0, R0 - 1)
        i = np.clip(np.searchsorted(ks, k2), 0, ks.size - 1)
        found = ok & (ks[i] == k2)
        return np.where(found, ds[i], 0), found

    def grad2(a, fa, b, fb):
        return np.where(fa & fb, b - a,
                        np.where(fb, 2 * (b - dep),
                                 np.where(fa, 2 * (dep - a), 0)))

    zl, fl = look(-1, 0)
    zr, fr = look(1, 0)
    zu, fu = look(0, -1)
    zd, fd = look(0, 1)
    gx2 = grad2(zl, fl, zr, fr)
    gy2 = grad2(zu, fu, zd, fd)
    sh = int(4 * r).bit_length() - 1
    dy, dx = np.divmod(np.arange(r * r, dtype=np.int64), r)
    ox = 2 * dx + 1 - r
    oy = 2 * dy + 1 - r
    zsub = dep[:, None] + np.right_shift(gx2[:, None] * ox[None, :]
                                         + gy2[:, None] * oy[None, :] + 2 * r, sh)
    npx = (py[:, None] * r + dy[None, :]) * R1 + px[:, None] * r + dx[None, :]
    out = {k: np.repeat(v, r * r) for k, v in w.items()}
    out["pixel"] = npx.reshape(-1)
    out["depth"] = np.maximum(zsub.reshape(-1), 0)
    return out


def _build_grouped(asset, ctrl_q12, frustum, *, disp_map, subsample, layers,
                   g_px, stitch, patch_alpha, alpha_map, opaque_subsample, plan,
                   coarse_slope=True):
    """`opaque_subsample` / `plan` 两个开关的实现（见 `build_light_samples`）。"""
    from ..asset.textures import render_kwargs

    s = int(subsample)
    K = int(layers)
    res = int(frustum.res)
    kw = render_kwargs(asset, disp_map=disp_map)
    C, index = _stencil_controls(asset, np.asarray(ctrl_q12, dtype=np.int64))
    P = int(index.shape[0])
    if patch_alpha is None:
        patch_alpha = patch_shadow_alpha(asset)
    patch_alpha = np.asarray(patch_alpha, dtype=np.uint8)
    pa = patch_alpha if patch_alpha.size == P else np.full(P, 255, np.uint8)
    allp = np.arange(P, dtype=np.int64)
    if opaque_subsample is not None:
        s_op = int(opaque_subsample)
        if s_op < 1 or s % s_op:
            raise ValueError("opaque_subsample 必须整除 subsample")
        hair = allp[pa < 255]
        opaque = allp[pa == 255]
    else:
        s_op = s
        hair, opaque = allp, np.zeros(0, np.int64)

    groups = []          # (名字, 面片, s_g, 纹素掩码)
    bin_stats = {}
    if plan is None:
        groups.append(("fine", hair, s, None))
        if opaque.size:
            groups.append(("opaque", opaque, s_op, None))
    else:
        b = int(plan.block)
        nb = res // b
        pid, blk = bin_patches(patch_light_bbox(C, P, frustum), res, b)
        built = np.asarray(plan.built, bool).reshape(-1)
        fine = np.asarray(plan.fine, bool).reshape(-1)
        coarse = built & ~fine
        in_built = built[blk]
        n_in = int(np.unique(pid).size)
        n_built = int(np.unique(pid[in_built]).size)
        bin_stats = {
            "bin_pairs_all": int(pid.size),
            "bin_patches_in_map": n_in,
            "bin_pairs_built": int(in_built.sum()),
            "bin_patches_built": n_built,
            "bin_pairs_fine": int(fine[blk].sum()),
            "bin_pairs_coarse": int(coarse[blk].sum()),
            "bin_blocks_per_patch": round(pid.size / max(n_in, 1), 3),
            "bin_blocks_per_patch_built": round(int(in_built.sum()) / max(n_built, 1), 3),
        }
        hit_fine = np.zeros(P, bool)
        hit_fine[pid[fine[blk]]] = True
        hit_coarse = np.zeros(P, bool)
        hit_coarse[pid[coarse[blk]]] = True
        fmask = plan.texel_mask(fine.reshape(nb, nb))
        cmask = plan.texel_mask(coarse.reshape(nb, nb))
        s_c = int(plan.coarse_subsample)
        if s % s_c:
            raise ValueError("coarse_subsample 必须整除 subsample")
        groups.append(("fine", hair[hit_fine[hair]], s, fmask))
        if opaque.size:
            groups.append(("opaque", opaque[hit_fine[opaque]], s_op, fmask))
        groups.append(("coarse", allp[hit_coarse], s_c, cmask))

    parts = []
    gstats = {}
    for name, sel, s_g, mask in groups:
        w, st = _group_writes(C, index, frustum, sel, s_g, g_px, kw, stitch, mask)
        gstats[name] = st
        rep = _replicate_sloped if coarse_slope else _replicate
        parts.append(rep(w, res, s_g, s))
    if sum(int(p["pixel"].size) for p in parts) == 0:
        z = np.full((res, res, s * s, K), DSM_DEPTH_EMPTY, dtype=np.uint16)
        alpha = np.zeros((res, res, s * s, K), dtype=np.uint8)
    else:
        merged = {k: [p[k] for p in parts] for k in _WKEYS}
        z, alpha, _n = _layers_per_cell(
            merged, res, s, K, patch_alpha, int(frustum.depth_base_q12),
            alpha_map=alpha_map)
    stats = {
        "samples": int(sum(g["samples"] for g in gstats.values())),
        "patches": P, "subsample": s, "layers": K,
        "fine_res": res * s, "g_px_fine": int(g_px) * s,
        "writes": int(sum(g["writes"] for g in gstats.values())),
        "groups": gstats,
        "opaque_subsample": None if opaque_subsample is None else int(s_op),
        "coarse_slope": bool(coarse_slope),
        "light_texels_covered": int((z[..., 0] != DSM_DEPTH_EMPTY).any(-1).sum()),
    }
    if plan is not None:
        stats["plan"] = dict(plan.stats)
        stats["plan"].update(bin_stats)
    return LightSamples(z=z, alpha=alpha, frustum=frustum, stats=stats)


# ---- 压缩 -----------------------------------------------------------------


def compress(samples: LightSamples, nodes: int = DEFAULT_NODES) -> DeepShadowMap:
    """把逐子样本的分层函数压成 N 个节点（固定 N、一遍扫描）。

    1. 每个子样本最多 K 层，层内已按深度排好（`_layers_per_cell`）；
    2. 把所有 `S×K` 个「层事件」按深度做稳定排序（S·K 很小，硬件用排序网络）；
    3. 节点深度取**不透明度质量**的分位：前 N-1 个在
       `(2t+1)/(2N)`，最后一个取最深一层（保证最终透光率不被截掉）；
    4. 在每个节点深度上按定义求值
       `τ = (1/S)·Σ_s Π_{层: z<=节点} (1-α)`，存成 8 位。

    与论文的 L∞ 贪心压缩相比，这里是「质量分位 + 节点处精确求值」：节点数固定、
    一遍、只需 S·K 个元素的小排序；误差见第 2 节。
    """
    n = int(nodes)
    if n < 1:
        raise ValueError("nodes 必须 >= 1")
    z = np.asarray(samples.z, dtype=np.int64)          # (R,R,S,K)
    a = np.asarray(samples.alpha, dtype=np.int64)
    R0, R1, S, K = z.shape
    M_all = R0 * R1
    # 只算有层的纹素（空纹素的结果固定是 (0xFFFF, 255)，与逐个算相同）；
    # 纯粹是金模型的速度优化，输出逐位不变。
    live = np.nonzero((z.reshape(M_all, S * K) != DSM_DEPTH_EMPTY).any(-1))[0]
    M = int(live.size)
    zs3 = z.reshape(M_all, S, K)[live]
    as3 = a.reshape(M_all, S, K)[live]
    zf = zs3.reshape(M, S * K)
    af = as3.reshape(M, S * K)
    order = np.argsort(zf, axis=-1, kind="stable")
    zsort = np.take_along_axis(zf, order, axis=-1)
    asort = np.take_along_axis(af, order, axis=-1)
    mass = np.where(zsort != DSM_DEPTH_EMPTY, asort, 0)
    cum = np.cumsum(mass, axis=1)
    total = cum[:, -1]
    rows = np.arange(M, dtype=np.int64)
    node_z = np.empty((M, n), dtype=np.int64)
    node_t = np.empty((M, n), dtype=np.int64)
    valid = total > 0
    for t in range(n):
        if n == 1:
            target = total
        else:
            # 质量分位：前 N-1 个在 (2t+1)/(2N)，最后一个取最深一层。
            # 节点都取「该位置所在深度组之后的累计透光率」，所以最终 τ 不会被截掉。
            target = total if t == n - 1 else ((2 * t + 1) * total) // (2 * n)
        ge = cum >= target[:, None]
        idx = np.argmax(ge, axis=1)
        nz = zsort[rows, idx]
        prod = np.full((M, S), 255, dtype=np.int64)
        for k in range(K):
            zk = zs3[:, :, k]
            ak = as3[:, :, k]
            blk = (zk != DSM_DEPTH_EMPTY) & (zk <= nz[:, None]) & (ak > 0)
            f = 255 - ak
            # τ ← τ·(255-α)/255，乘 257>>16 代替除法
            prod = np.where(blk, np.right_shift(prod * f * 257 + 32768, 16), prod)
        tau = (prod.sum(1) + S // 2) // S
        node_z[:, t] = nz
        node_t[:, t] = np.clip(tau, 0, 255)
        node_z[~valid, t] = DSM_DEPTH_EMPTY
        node_t[~valid, t] = DSM_TAU_ONE
    zfull = np.full((M_all, n), DSM_DEPTH_EMPTY, dtype=np.int64)
    tfull = np.full((M_all, n), DSM_TAU_ONE, dtype=np.int64)
    zfull[live] = node_z
    tfull[live] = node_t
    zz = zfull.reshape(R0, R1, n).astype(np.uint16)
    tt = tfull.astype(np.uint8).reshape(R0, R1, n)
    stats = dict(samples.stats)
    stats.update({"nodes": n, "bytes_per_texel": 3 * n,
                  "storage_bits": int(zz.size) * 24,
                  "compressed_nonempty": int((zz[..., 0] != DSM_DEPTH_EMPTY).sum())})
    return DeepShadowMap(z=zz, tau=tt, frustum=samples.frustum, stats=stats)


# ---- 查询 -----------------------------------------------------------------


def _bias_lsb(frame, fr, params: DSMParams, xp):
    """常数 + 斜率偏移（与 `shadow.query` 同一套八面体解码和 tan 表）。"""
    d = golden.unpack_gbuffer(xp.asarray(frame.gbuffer, dtype=xp.uint64))
    n9 = xp.asarray(d["normal"], dtype=xp.int64)
    h, w = n9.shape[:2]
    bias = xp.full((h, w), int(params.const_bias_lsb), dtype=xp.int64)
    if not params.slope:
        return bias
    from .shade import _normalize_normals
    flip = n9[..., 2] < 0
    nn = xp.where(flip[..., None], -n9, n9)
    n_q14 = _normalize_normals(nn, xp)
    wq = xp.asarray(fr.w_q12, dtype=xp.int64)
    dot_q16 = xp.right_shift(
        n_q14[..., 0] * wq[0] + n_q14[..., 1] * wq[1]
        + n_q14[..., 2] * wq[2], 10)
    ndl_q8 = xp.clip(xp.right_shift(dot_q16, 8), 0, 256)
    tan_q8 = xp.asarray(_shadow.TAN_LUT, dtype=xp.int64)[ndl_q8]
    return bias + xp.right_shift(tan_q8 * int(fr.texel_q12), 8)


def _light_coords(frame, cam_q12, fr, xp):
    """相机 G-buffer -> 光空间连续纹素坐标 (px_l,py_l,Q8) 与深度 zq。"""
    world, covered = _shadow.world_position(frame, cam_q12)
    px_l, py_l, zq = project_light(world, fr, xp)
    return px_l, py_l, zq, covered


def project_light(world, fr, xp=np):
    """世界坐标 (…,3) Q12 -> 光空间连续纹素坐标 (px_l, py_l, Q8) 与深度 zq。

    查询（`_light_coords`）和面片分块（`patch_light_bbox`）共用这一份变换。
    """
    world = world.astype(xp.int64) if world.dtype != xp.int64 else world
    uq = xp.asarray(fr.u_q12, dtype=xp.int64)
    vq = xp.asarray(fr.v_q12, dtype=xp.int64)
    wq = xp.asarray(fr.w_q12, dtype=xp.int64)
    su = xp.right_shift(world[..., 0] * uq[0] + world[..., 1] * uq[1]
                        + world[..., 2] * uq[2], 12)
    sv = xp.right_shift(world[..., 0] * vq[0] + world[..., 1] * vq[1]
                        + world[..., 2] * vq[2], 12)
    sw = xp.right_shift(world[..., 0] * wq[0] + world[..., 1] * wq[1]
                        + world[..., 2] * wq[2], 12)
    d_light = int(fr.dist_q12) - sw
    zq = d_light - int(fr.depth_base_q12)
    # 与 shadow.query 相同的投影（线性化 1/d，无除法）
    shifts = fr.texel_shift

    def to_texel(a):
        return xp.left_shift(a, -shifts) if shifts < 0 else xp.right_shift(a, shifts)

    corr_q16 = xp.right_shift((int(fr.dist_q12) + sw) * fr.inv_d_q48, 32)
    cx = (fr.res << 7)
    px_l = cx + xp.right_shift(to_texel(su - int(fr.uc_q12)) * corr_q16, 16)
    py_l = cx - xp.right_shift(to_texel(sv - int(fr.vc_q12)) * corr_q16, 16)
    return px_l, py_l, zq


def _eval_nodes(z_eval, idx, zmap, tmap, xp):
    """在每像素对应的纹素节点上求 τ（0..255）。"""
    n = int(zmap.shape[1])
    nz = zmap[idx]                       # (H,W,N)
    nt = tmap[idx]
    cmp = nz <= z_eval[..., None]
    seg = cmp.sum(-1) - 1
    seg_c = xp.clip(seg, 0, max(n - 2, 0))
    take = seg_c[..., None]
    z0 = xp.take_along_axis(nz, take, axis=-1)[..., 0]
    z1 = xp.take_along_axis(nz, take + 1, axis=-1)[..., 0] if n > 1 else z0
    t0 = xp.take_along_axis(nt, take, axis=-1)[..., 0]
    t1 = xp.take_along_axis(nt, take + 1, axis=-1)[..., 0] if n > 1 else t0
    tlast = nt[..., -1]
    dz = xp.clip(z1 - z0, 1, 65535)
    ridx = _recip_index(dz, xp)
    recip = xp.asarray(RECIP_Q24, dtype=xp.int64)[ridx]
    q = xp.clip(z_eval - z0, 0, 65535)
    frac = xp.minimum(xp.right_shift(q * recip, 8), 65536)   # Q24 -> Q16
    interp = t0 - xp.right_shift((t0 - t1) * frac, 16)
    seg = xp.maximum(seg, 0)
    out = xp.where(seg < n - 1, interp, tlast)
    return xp.where(cmp.any(-1), out, xp.int64(DSM_TAU_ONE))


def query(frame, cam_q12, dsm: DeepShadowMap, params: DSMParams | None = None):
    """相机 G-buffer -> 每像素可见性（Q8，0..256），与 M4.2 同刻度。

    返回 (vis_q8, hit)。`hit` 表示该像素是否落在 DSM 的覆盖范围内（调试用）。
    """
    params = params or DSMParams(nodes=dsm.nodes)
    fr = dsm.frustum
    xp = _xp.pick_arrs(frame.gbuffer)
    px_l, py_l, zq, covered = _light_coords(frame, cam_q12, fr, xp)
    bias = _bias_lsb(frame, fr, params, xp)
    z_eval = xp.asarray(zq, dtype=xp.int64) - bias
    res = int(fr.res)
    nz = xp.asarray(dsm.z, dtype=xp.int64).reshape(-1, dsm.nodes)
    nt = xp.asarray(dsm.tau, dtype=xp.int64).reshape(-1, dsm.nodes)
    hit = xp.zeros(px_l.shape, dtype=xp.bool_)
    acc = xp.zeros(px_l.shape, dtype=xp.int64)
    if bool(params.bilinear):
        qx = px_l - 128
        qy = py_l - 128
        x0 = xp.right_shift(qx, 8)
        y0 = xp.right_shift(qy, 8)
        fx = qx & 255
        fy = qy & 255
        for gx, wx in ((0, 256 - fx), (1, fx)):
            for gy, wy in ((0, 256 - fy), (1, fy)):
                tx = x0 + gx
                ty = y0 + gy
                inside = (tx >= 0) & (tx < res) & (ty >= 0) & (ty < res)
                hit = hit | inside
                xi = xp.clip(tx, 0, res - 1)
                yi = xp.clip(ty, 0, res - 1)
                tau = _eval_nodes(z_eval, yi * res + xi, nz, nt, xp)
                acc = acc + tau * (wx * wy)
        # 255·65536 -> 256；257/2^24 = 1/65280 ≈ 1/255
        vis = xp.right_shift(acc * 257 + (1 << 23), 24)
    else:
        xi = xp.clip(xp.right_shift(px_l, 8), 0, res - 1)
        yi = xp.clip(xp.right_shift(py_l, 8), 0, res - 1)
        hit = (px_l >= 0) & (px_l < res * 256) & (py_l >= 0) & (py_l < res * 256)
        vis = _eval_nodes(z_eval, yi * res + xi, nz, nt, xp)
        vis = xp.right_shift(vis * 257 + 128, 8)
    vis = xp.where(covered & hit, vis, xp.int64(256))
    return vis, hit


def to_u8(vis_q8) -> np.ndarray:
    """Q8 可见性 -> 8 位（只给画图和统计用）。"""
    v = np.asarray(vis_q8, dtype=np.int64)
    return ((v * 255 + 128) >> 8).astype(np.uint8)
