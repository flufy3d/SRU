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
                        alpha_map=None) -> LightSamples:
    """光源通道：细网格上跑一遍填充，把写入流按子样本分桶、每个子样本留 K 层。

    `g_px` 是**细网格**的切分间距；默认 `16×subsample`，物理间距与 M4.2 的
    1024²/g=16 相同。只在 `fill.prepare` / `fill._fill_quads` 上调参数，
    没有改填充逻辑。
    """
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
    M = R0 * R1
    zs3 = z.reshape(M, S, K)
    as3 = a.reshape(M, S, K)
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
    zz = node_z.reshape(R0, R1, n).astype(np.uint16)
    tt = node_t.astype(np.uint8).reshape(R0, R1, n)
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
    return px_l, py_l, zq, covered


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
