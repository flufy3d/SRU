"""M2.53/M2.55：每片贴图等级只由**该片自己**决定（`--level-rule intrinsic`）。

老规则（`compile.visible_levels`）把控制笼在三个胸像/脸部/全身镜头里渲染一遍，按
每片可见像素包围盒的边长定等级，再乘一张按零件类别名写的下限表。它的等级取决于
别的零件挡不挡它，所以任何减点配置都会让没减过的零件等级跳档（M2.52 4.5 节：
摇摆束 +17、丝带 +19 个孤立色点，两者根本没减点）。本模块给出替代规则。

M2.55 起（内容自己决定，密度参数不再参与等级）：

    L_tex     = 原贴图在这片上覆盖的纹素数上限（uv 面积 × 贴图分辨率）
    L_ref     = min(L_tex, max_level)          ← 只由内容与贴图决定，与片尺寸无关
    L_color   = 从 L_ref 往下试，取「重建误差仍在阈值内」的最低档
    L_disp    = 16×16 位移试点场的同一种内容自适应（阈值按 mm，从高往低试）
    L_color'  = bake._smooth_levels(L_color)（单元内相邻片差 ≤ 一档，只升不降）

M2.58 起格式 0.5.0 的两张等级表分开：位移用 L_disp、颜色/alpha 用 L_color'，
**不再取 max**（M2.55 3.2 节：共用一张表时颜色要 32 的片把位移也按 32 存，
这是文件字节的唯一瓶颈）。颜色表另有一个全局下限 `color_min_level`（默认 16，
只对「不是常数色」的片）：内容判据的阈值是 1 个 RGB565 步，而验收比的是渲染图
对旧规则的 2% 带，平坦片（脸皮一类）的基线只有 ~1.4 灰度级，没有下限时
1–8 级的片会把脸部顶到 +2.9%（M2.58 D1 实测）。

M2.53 用「尺寸等级 × 全局密度」给颜色参考封顶，结果小而有细节的片（虹膜 8 mm、
睫毛、嘴唇、脸皮上的小片）拿不到原贴图的 32，脸部验收镜头颜色比旧规则差 4.9%
（M2.55 B 的逐像素归因：92.6% 的正增量来自 32→16 的片，虹膜一片就占 35%）。
M2.55 把参考等级改成「贴图纹素数上限」，片尺寸与全局密度不再进规则。

所有输入都是该片自己的 16 个控制点、该片对应的原贴图区域与位移试点场，不出现
零件名、类别名、分量号，也不看别的零件挡不挡它。改一个单元的笼不会影响别的单元
（`_smooth_levels` 只在同一单元的相邻片之间配对）。

阈值单位：RGB565 一个量化步 ≈ 255/31 = 8.23 个灰度级（R/B 5 位）；默认
`content_max = 8.0`（约 1 步）、`content_rms = 4.0`（约 0.5 步）。位移阈值单位 mm。
位移等级允许随 `--disp-edge` 变（zero / shared 的试点场不同）：要求的不变性只是
「改一个单元的笼，别的单元的等级不变」，不是「两种位移模式下等级相同」。
"""

from __future__ import annotations

import numpy as np

LEVEL_MAX = 32
RGB565_STEP = 255.0 / 31.0

# 内容自适应默认参数（全局，只有这几个阈值是真正的旋钮）。
DEFAULTS = {
    # M2.55：density / disp_density 不再参与等级（保留键只为读旧的统计/CLI 兼容）。
    "density": 1.0,          # 已不使用（M2.55 起颜色参考 = 贴图纹素数上限）
    "disp_density": None,    # 已不使用（M2.55 起位移等级 = 试点场内容自适应）
    "content_max": 8.0,      # RGB565 最大通道误差上限（灰度级）
    "content_rms": 4.0,      # 三通道 RMS 误差上限（灰度级）
    # M2.58：**颜色等级下限**（只对「不是常数色」的片生效）。内容判据的阈值是
    # 「1 个 RGB565 步」，但验收比的是渲染图对旧规则的 2% 带（脸皮这类平坦片的
    # 基线误差只有 ~1.4 灰度级）。实测（D1）内容判据把 1 896 片降到 1–8 级，
    # 脸部 +2.9%、嘴部近景 +5.8%，其中 32→2/4 的脸皮片贡献 2.8 万的正增量。
    # 给「颜色不是常数」的片一个全局下限 16（常数片本来就只存 1 个颜色，不受影响），
    # 代价约 0.2 MB，把颜色拉回 M2.55 推荐组的水平。
    "color_min_level": 16,
    "disp_max_mm": 0.02,     # 位移场**分位数**误差上限（mm，95 分位）
    "disp_rms_mm": 0.006,    # 位移场 RMS 误差上限（mm）
    # M2.58：位移判据从「最大纹素」改成分位数 + 最大值的宽限。M2.55 实测
    # 0.02 mm 的纯 max 判据下 96% 的片停在 16 级——16×16 试点场里的个别纹素
    # （射线命中/未命中、真实高频细节）就把整片顶住。改成「95 分位 ≤ 阈值 且
    # 最大 ≤ 4×阈值」后，平坦片能落到 2–8，尖刺仍被最大值那一项挡住。
    "disp_quantile": 95.0,
    "disp_max_factor": 4.0,
    "max_level": LEVEL_MAX,
    "texel_slack": 4.0,      # uv 密度估计的松弛：宁可高估纹素数（更安全）
}


def _bernstein(n: int) -> np.ndarray:
    t = np.linspace(0.0, 1.0, int(n))
    return np.stack([(1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t ** 3],
                    axis=1)


def patch_arc_lengths(C, n: int = 12):
    """每片两个参数方向的弧长（mm），按该方向的 4 条等参线取最大值。

    `C` 是 (P,4,4,3) 的 Bézier 控制点（`stencil.patch_control_points`），坐标单位
    是米（资产/控制笼的约定），返回 mm。全部用弦长和近似：n=12 时对 1 mm 级的片
    误差 < 0.5%。只读该片自己的控制点。
    """
    C = np.asarray(C, dtype=np.float64).reshape(-1, 4, 4, 3)
    B = _bernstein(n)
    # 沿第一个下标（u）变化，第二个下标固定为 4 条控制行
    Su = np.einsum("ti,pijk->ptjk", B, C)         # (P,n,4,3)
    du = np.linalg.norm(np.diff(Su, axis=1), axis=-1).sum(axis=1)   # (P,4)
    au = du.max(axis=1)
    # 沿第二个下标（v）变化，第一个下标固定为 4 条控制列
    Sv = np.einsum("sj,pijk->psik", B, C)         # (P,n,4,3)
    dv = np.linalg.norm(np.diff(Sv, axis=1), axis=-1).sum(axis=1)
    av = dv.max(axis=1)
    return au * 1000.0, av * 1000.0


def next_pow2_level(need, max_level: int = LEVEL_MAX) -> np.ndarray:
    """最小的 2 的幂 ≥ need（need ≤ 1 时给 1），夹在 [1, max_level]。"""
    need = np.maximum(np.asarray(need, dtype=np.float64), 1.0)
    k = np.ceil(np.log2(need)).astype(np.int64)
    return np.clip(np.left_shift(1, k), 1, int(max_level)).astype(np.int64)


def size_levels(C, density: float, max_level: int = LEVEL_MAX) -> np.ndarray:
    """按「两个方向弧长 × 全局目标纹素密度」定等级。

    M2.55 起 intrinsic 规则**不再使用**它（颜色参考 = 贴图纹素数上限，位移等级 =
    试点场内容自适应）；保留给旧的诊断脚本与 `compile` 的默认占位值。
    """
    au, av = patch_arc_lengths(C)
    return next_pow2_level(float(density) * np.maximum(au, av), max_level)


def reference_level(cap: np.ndarray, max_level: int = LEVEL_MAX) -> np.ndarray:
    """颜色内容参考的等级：`min(贴图纹素数上限, max_level)`。

    M2.55 的关键改动：**不再**与片的尺寸等级取 min。小片（虹膜、睫毛、嘴唇上的
    小片）在贴图上覆盖的纹素数可能不比大片少，内容该拿 32 就拿 32；密度参数与
    片尺寸都不进这个式子。
    """
    cap = np.asarray(cap, np.int64)
    return np.clip(cap, 1, int(max_level)).astype(np.int64)


def texel_cap_level(au_mm, av_mm, uv_area_per_mm2, tex_w: int, tex_h: int,
                    max_level: int = LEVEL_MAX, slack: float = 4.0) -> np.ndarray:
    """原贴图在这片上能提供的纹素数上限（只依赖该片的尺寸与该单元贴图）。

    uv 面积 ≈ 片面积（用两个方向的弧长之积近似，偏大 ⇒ 偏安全）× 该单元
    「uv 面积 / 三维面积」的中位比例；`slack` 再给一层余量（uv 畸变、跨接缝）。
    没有贴图的单元（1×1 常数色）自然落到等级 1。
    """
    texels = (np.asarray(au_mm, np.float64) * np.asarray(av_mm, np.float64)
              * float(uv_area_per_mm2) * max(int(tex_w), 1) * max(int(tex_h), 1)
              * float(slack))
    return next_pow2_level(np.sqrt(np.maximum(texels, 1.0)), max_level)


def _box_downsample(a: np.ndarray, f: int) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    f = int(f)
    if f <= 1:
        return a.copy()
    h, w = a.shape[:2]
    if a.ndim == 2:
        return a.reshape(h // f, f, w // f, f).mean(axis=(1, 3))
    return a.reshape(h // f, f, w // f, f, a.shape[2]).mean(axis=(1, 3))


def _bilinear_upsample(a: np.ndarray, L: int) -> np.ndarray:
    """(n,n[,c]) 双线性放大到 L×L（与渲染器的双线性取样同一种插值）。"""
    a = np.asarray(a, dtype=np.float64)
    n = int(a.shape[0])
    L = int(L)
    if n == L:
        return a.copy()
    x = np.linspace(0.0, n - 1.0, L)
    x0 = np.floor(x).astype(np.int64)
    x1 = np.minimum(x0 + 1, n - 1)
    fx = x - x0
    if a.ndim == 2:
        tmp = a[x0] * (1 - fx)[:, None] + a[x1] * fx[:, None]
        return tmp[:, x0] * (1 - fx)[None, :] + tmp[:, x1] * fx[None, :]
    tmp = a[x0] * (1 - fx)[:, None, None] + a[x1] * fx[:, None, None]
    return tmp[:, x0] * (1 - fx)[None, :, None] + tmp[:, x1] * fx[None, :, None]


def content_level(ref, max_err: float, rms_err: float, min_level: int = 1) -> int:
    """把最高等级烘出来的颜色当参考，取「重建误差仍在阈值内的最低等级」。

    从 `L0/2` 起逐个降档：把参考图箱式降采样到 L，再双线性放大回 L0，比较最大
    通道误差与 RMS。第一个不满足阈值的档位就停（不再往下试），所以结果是
    「从高往低连续可接受」的最低档。
    """
    ref = np.asarray(ref, dtype=np.float64)
    L0 = int(ref.shape[0])
    best = L0
    L = L0
    while L > int(min_level):
        L = L // 2
        if L < 1:
            break
        down = _box_downsample(ref, L0 // L)
        up = _bilinear_upsample(down, L0)
        d = np.abs(up - ref)
        if float(d.max()) <= float(max_err) and float(np.sqrt((d * d).mean())) <= float(rms_err):
            best = L
        else:
            break
    return int(best)


def disp_content_level(d_mm, max_err_mm: float, rms_err_mm: float,
                       max_level: int = 16, quantile: float = 95.0,
                       max_factor: float = 4.0) -> int:
    """位移场的内容自适应：参考 = 现有的 16×16 试点场（放大到 L 再渲染）。

    等级 > 16 时位移并没有更多原始信息（`bake_asset` 一直是从 16×16 试点场放大到
    L 的），所以这里只在 {16,8,4,2,1} 里挑。返回 1 表示整片位移可以存常数。

    M2.58 的判据（三组都满足才降档）：

      - `quantile` 分位的 |重建误差| ≤ `max_err_mm`（默认 95 分位 ≤ 0.02 mm）；
      - 最大 |重建误差| ≤ `max_factor × max_err_mm`（默认 4×，只放尖刺）；
      - RMS ≤ `rms_err_mm`。

    只要求「最大误差」时个别纹素（射线命中/未命中、真实高频细节）就把整片钉在
    16 级（M2.55：96% 的片留在 16）；分位数判据让平坦片真正降下来，`max_factor`
    仍挡住「降一档就多出很大的局部误差」的情况。
    """
    d = np.asarray(d_mm, dtype=np.float64)
    if d.ndim != 2 or not np.isfinite(d).all():
        return int(max_level)
    if float(np.max(np.abs(d))) <= 1e-9:
        return 1
    L0 = int(d.shape[0])
    best = min(int(max_level), L0)
    L = best
    q = float(np.clip(quantile, 0.0, 100.0))
    max_lim = float(max_err_mm) * float(max_factor)
    while L > 1:
        L = L // 2
        down = _box_downsample(d, L0 // L)
        up = _bilinear_upsample(down, L0)
        e = np.abs(up - d)
        if (float(np.percentile(e, q)) <= float(max_err_mm)
                and float(e.max()) <= max_lim
                and float(np.sqrt((e * e).mean())) <= float(rms_err_mm)):
            best = L
        else:
            break
    return int(best)
