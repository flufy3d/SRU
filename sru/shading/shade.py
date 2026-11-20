"""M4.1 材质着色电路的软件模型（固定功能、全整数、逐像素）。

这一段在 G-buffer 之后，完全不碰 `golden` / `fill` / `stitch` / `normal` / `patch`
的可见性与填充。输入是金模型已有的 64 位 G-buffer（深度 16 位、八面体法线
9+9 位、面片号 14 位、u/v 各 8 位）、烘焙色贴图（RGB565）和每片的材质号；
输出 8 位 sRGB。每帧可变的是相机和灯光；材质参数是一张小表（每类一行）。

## 数学

按 three-vrm 3.5.5 的 MToon 着色实现（`vrm-viewer/node_modules/@pixiv/three-vrm/
lib/three-vrm.module.js`，`RE_Direct_MToon` / `getShading` / `getDiffuse` / rim 段）
和 VRMC_materials_mtoon 1.0 规范，在线性光空间里：

    shading_i = clamp((N·L_i + shift + 1 - toony) / (2 - 2·toony), 0, 1)
    k_i       = shade_mul + (1 - shade_mul) · shading_i        （逐通道）
    col_lin   = albedo_lin · ( Σ_i k_i · (light_lin_i · intensity_i / π)
                               + hemi_lin(N) / π )
    col_lin  += rim_color · (1 - N·V + lift)^power · rim_mix
    col_lin  += emissive
    out        = sRGB(clamp(col_lin, 0, 1))

`shade_mul` 是 MToon 的 `shadeColor / diffuseColor`（线性空间）。溟月所有材质的
`shadeMultiplyTexture` 与底色贴图是同一张，所以 `shade_mul` 就是
`shadeColorFactor / baseColorFactor`，逐通道一个常数；不需要第二张烘焙贴图。
别的模型两张贴图不同时这里退化成系数近似（结果文档记代价）。

`getShading` 里的 `shadow` 取 1（M4.2/M4.3 才做阴影）；查看器没有开阴影贴图。

## 定点格式（每个运算的位宽 / 舍入）

- 法线：G-buffer 八面体 9 位，解码到 [-255,255]；用 `normal._rsqrt_unit`
  归一化成 Q1.14（两次牛顿迭代，和 `normal_from_tangents` 同一套整数）。
  双面材质在 `n_z < 0` 时整体取反（与 `DOUBLE_SIDED` 的 `normal *= faceDirection` 同义）。
- 光方向：Q1.14 单位向量（每帧可变，由主机端浮点算好后下发；这里只收整数）。
- N·L：Q28（Q14·Q14 三乘两加），右移 12 得 Q16，`1.0 = 65536`。
- toony / shift：Q16（`round(x·65536)`）。分母 `span = (2-2·toony)·65536`。
  运行时不做除法：表里存 `inv = round(2^32 / span)`，
  `shading_q8 = clip(((dot_q16 - a_q16) · inv) >> 24, 0, 256)`，
  `a_q16 = round((toony - 1 - shift)·65536)`。乘积上限 2^32，int64 不溢出。
- 阴影色比 `shade_mul`：Q8（`round(256·ratio)`，0..256）。
- 灯光权重：Q12（线性颜色 × 强度 / π，`1.0 = 4096`；三盏方向光 + 半球光）。
- 半球光：`t_q8 = clip(128 + (N·L_hemi Q16 >> 9), 0, 256)`（`65536/128 = 512`
  正好是 2^9，所以这一步没有除法误差，只有右移的 floor）。
- 颜色：RGB565 解码成 8 位 sRGB；查 256 项 sRGB→线性 Q16 表（4 Kbit）。
  线性颜色 Q16，乘 Q12 权重后右移 12；三项方向光 + 半球逐通道相加，
  clip 到 0..65535。
- 线性→sRGB：256 项 Q8 表 + 8 位小数线性插值（2 Kbit），
  `out = (lut[i]·(256-f) + lut[i+1]·f + 128) >> 8`，最大误差 1 个 8 位级。
- 边缘光：`dotNV_q8 = (N·V Q28) >> 20`；`t = clip(256 - dotNV_q8 + lift_q8, 0, 256)`；
  `t^p` 用 p-1 次 Q8 乘法（`(a·b)>>8`），p 取整并夹到 1..8。
  rim 颜色 Q12，`rim_lin_q16 = (rim_color_q12 · tpow_q8) << 4 >> 8`。
- 描边：屏幕空间 3×3（只比较右/下邻居并给两侧打标）。深度 Q12：
  `|Δd| > max(16, (d·tol_q8)>>8)`；法线 `dot(N,N') Q8 < cos_q8`（默认 128 = 60°）。
  这两个阈值是全局定点常数（`OUTLINE_DEPTH_TOL_Q8=6`, `OUTLINE_NORMAL_COS_Q8=128`）。
  描边宽度只支持 1 像素（MToon 的 outlineWidthFactor 只用来开关）。
- 自发光：Q12 线性，加到线性颜色上。
- 眼睛 / 自发光不受光照：材质表里的 `unlit` 位；置位时输出底色 + 自发光。

## 运算量与流水线

每像素（覆盖像素、三盏方向光 + 半球光 + 边缘光 + 描边检测）：
- 乘法约 61 次：法线归一化 12、三个 N·L 9、三条 shading 3、k 3、灯光权重 12、
  半球 5、底色 × 光照 3、rim 6、线性→sRGB 插值 6、描边法线点积 3（近似）；
- 加法/比较约 38 次；查表 8 次（3 次 sRGB→线性、3 次线性→sRGB 各 2 个表项、
  2 次描边？描边无表）。
- 行缓冲：3 行 × 800 像素 ×（深度 16 位 + 法线 18 位 + 材质 8 位）≈ 12.6 KB；
  边缘检测需要上一行、当前行、下一行。
- 流水线级数估计 19 级：G-buffer 解包 / 颜色双线性 / sRGB→线性 / 八面体解码 /
  法线归一化 / 4 路点积 / 三条 toon 阶跃 / 阴影色插值 / 灯光权重 / 求和 /
  半球混合 / 底色乘 / rim 点积 / rim 幂 / rim 加 / 自发光 / 深度边 / 法线边 /
  线性→sRGB / 描边选择（后两级与前面部分并行，按最长路径算 19）。

不引入通用可编程着色器：只有这几段固定运算和一张按材质号索引的参数表。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ..core import golden
from ..core import xp as _xp
from ..core import normal as _normal

# ---- 定点常数 -------------------------------------------------------------

DOT_ONE = 1 << 16          # Q16 的 1.0
NORM_ONE = 1 << 14         # Q1.14 的 1.0
COL_ONE = 1 << 12          # Q12 权重 / 颜色的 1.0
RIM_POWER_MAX = 8
OUTLINE_DEPTH_TOL_Q8 = 6   # 深度相对阈值：6/256 ≈ 2.3%
OUTLINE_NORMAL_COS_Q8 = 128  # cos 60°

FLAG_UNLIT = 1 << 0
FLAG_RIM = 1 << 1
FLAG_OUTLINE = 1 << 2
FLAG_SHADE_MAP_APPROX = 1 << 3
FLAG_UV_ANIM = 1 << 4
FLAG_ALPHA_BLEND = 1 << 5     # M4.4：BLEND 用随机覆盖近似（MASK 不用这个位）

CLASS_SKIN, CLASS_HAIR, CLASS_EYE, CLASS_CLOTH, CLASS_OTHER = range(5)
CLASS_NAMES = ("skin", "hair", "eye", "cloth", "other")

# M4.4：glTF / VRM 的 alphaMode -> 运行时整数。
ALPHA_OPAQUE, ALPHA_MASK, ALPHA_BLEND = 0, 1, 2
ALPHA_MODE_NAMES = ("OPAQUE", "MASK", "BLEND")

# M4.3：每类材质的「阴影不透明度」默认值（0..255，255 = 不透明）。
# 头发/睫毛/眉毛是实心发片，真实发束内部有纤维间隙；0.85 让一层完全覆盖的
# 发片透 0.15，十层叠起来接近全挡，影子才有层次。皮肤、眼睛、布料是不透明
# 大面，保持 255。这是按**归类**给的默认值，不按零件名；换模型同样适用。
SHADOW_ALPHA_HAIR_Q8 = 217          # 0.85
SHADOW_ALPHA_BY_CLASS = (255, SHADOW_ALPHA_HAIR_Q8, 255, 255, 255)


def _to_linear(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _srgb_to_linear_lut() -> np.ndarray:
    """256 项 sRGB(8位) -> 线性 Q16（离线常数，运行时只查表）。"""
    x = np.arange(256, dtype=np.float64) / 255.0
    return np.clip(np.rint(_to_linear(x) * 65536.0), 0, 65535).astype(np.int64)


def _linear_to_srgb_lut() -> np.ndarray:
    """256+1 项 线性 -> sRGB(8位) 表（离线常数）。输入 Q16 用 i>>8 索引。"""
    x = np.arange(257, dtype=np.float64) / 256.0
    y = np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1.0 / 2.4) - 0.055)
    return np.clip(np.rint(y * 255.0), 0, 255).astype(np.int64)


_SRGB_TO_LIN = _srgb_to_linear_lut()
_LIN_TO_SRGB = _linear_to_srgb_lut()


# ---- 材质参数表 -----------------------------------------------------------


def runtime_params(row: dict) -> dict:
    """MToon 浮点参数 -> 运行时定点参数（离线转换，可在资产编译时调用）。"""
    mt = dict(row.get("mtoon") or {})
    bcf = [float(x) for x in (list(mt.get("base_color_factor") or [1, 1, 1]) + [1, 1, 1])[:3]]
    scf = [float(x) for x in (list(mt.get("shade_color_factor") or [0.5, 0.5, 0.5])
                              + [0.5, 0.5, 0.5])[:3]]
    ratio = mt.get("shade_over_base_linear")
    if not ratio or len(ratio) != 3:
        ratio = [(scf[k] / bcf[k]) if abs(bcf[k]) > 1e-8 else 0.0 for k in range(3)]
    shade_mul = [int(np.clip(np.rint(float(x) * 256.0), 0, 256)) for x in ratio]
    toony = float(np.clip(mt.get("shading_toony", 0.9), 0.0, 0.999))
    shift = float(np.clip(mt.get("shading_shift", 0.0), -1.0, 1.0))
    a_q16 = int(np.rint((toony - 1.0 - shift) * DOT_ONE))
    span = max(1, int(np.rint((2.0 - 2.0 * toony) * DOT_ONE)))
    inv = int(np.rint((1 << 32) / span))
    rim = [int(np.clip(np.rint(float(x) * COL_ONE), 0, COL_ONE))
           for x in (list(mt.get("rim_color") or [0, 0, 0]) + [0, 0, 0])[:3]]
    rim_power = int(np.clip(round(float(mt.get("rim_fresnel_power", 5.0))),
                            1, RIM_POWER_MAX))
    rim_lift = int(np.clip(np.rint(float(mt.get("rim_lift", 0.0)) * 256.0), 0, 512))
    rim_mix = int(np.clip(np.rint(float(mt.get("rim_lighting_mix", 1.0)) * 256.0), 0, 256))
    ol = [int(np.clip(np.rint(float(x) * COL_ONE), 0, COL_ONE))
          for x in (list(mt.get("outline_color") or [0, 0, 0]) + [0, 0, 0])[:3]]
    ol_mix = int(np.clip(np.rint(float(mt.get("outline_lighting_mix", 1.0)) * 256.0),
                         0, 256))
    ol_on = (float(mt.get("outline_width", 0.0)) > 0.0
             and str(mt.get("outline_width_mode", "none")) != "none")
    emis = [int(np.clip(np.rint(float(x) * float(mt.get("emissive_strength", 1.0))
                                * COL_ONE), 0, COL_ONE))
            for x in (list(mt.get("emissive_factor") or [0, 0, 0]) + [0, 0, 0])[:3]]
    cls_name = str(row.get("shade_class") or "other")
    cls = CLASS_NAMES.index(cls_name) if cls_name in CLASS_NAMES else CLASS_OTHER
    # M4.4：alphaMode / alphaCutoff。OPAQUE 的资产默认忽略贴图 alpha（与 M4.1 相同）；
    # MASK 用固定阈值；BLEND 在渲染侧用随机覆盖近似。
    am = str(mt.get("alpha_mode") or "OPAQUE").upper()
    alpha_mode = {"OPAQUE": ALPHA_OPAQUE, "MASK": ALPHA_MASK,
                  "BLEND": ALPHA_BLEND}.get(am, ALPHA_OPAQUE)
    cutoff = mt.get("alpha_cutoff", 0.5)
    cutoff = 0.5 if cutoff is None else float(cutoff)
    alpha_cutoff_q8 = int(np.clip(np.rint(cutoff * 256.0), 0, 256))
    # 眼睛不受光照（M4.1 任务要求）；自发光很强也按不受光照处理。
    unlit = (cls == CLASS_EYE) or (max(emis) * 2 >= COL_ONE)
    rim_on = max(rim) > 0
    shade_approx = bool(mt.get("shade_is_base_texture") is False)
    uv = mt.get("uv_animation") or {}
    uv_on = any(abs(float(v)) > 0 for v in uv.values())
    flags = ((FLAG_UNLIT if unlit else 0) | (FLAG_RIM if rim_on else 0)
             | (FLAG_OUTLINE if ol_on else 0)
             | (FLAG_SHADE_MAP_APPROX if shade_approx else 0)
             | (FLAG_UV_ANIM if uv_on else 0)
             | (FLAG_ALPHA_BLEND if alpha_mode == ALPHA_BLEND else 0))
    return {
        "class_id": int(cls),
        "flags": int(flags),
        "alpha_mode": int(alpha_mode),
        "alpha_cutoff_q8": int(alpha_cutoff_q8),
        "shadow_alpha_q8": int(SHADOW_ALPHA_BY_CLASS[cls]),
        "shade_mul_q8": shade_mul,
        "shading_a_q16": a_q16,
        "shading_inv": inv,
        "rim_color_q12": rim,
        "rim_power": rim_power,
        "rim_lift_q8": rim_lift,
        "rim_mix_q8": rim_mix,
        "outline_color_q12": ol,
        "outline_mix_q8": ol_mix,
        "emissive_q12": emis,
    }


@dataclass
class ShadeTable:
    """一张小参数表：每行一个材质号。数组在第一次用时上传显卡。"""

    rows: list[dict]
    name: str = "materials"
    _dev: dict = field(default_factory=dict, repr=False)

    @classmethod
    def from_materials(cls, materials: list[dict], name: str = "materials") -> "ShadeTable":
        rows = []
        for m in materials:
            m = dict(m)
            if "mtoon" in m:
                m["runtime"] = m.get("runtime") or runtime_params(m)
            rows.append(m)
        return cls(rows=rows, name=name)

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def has_table(self) -> bool:
        # 旧资产的 MATERIAL 只有 {"category", "color"}，没有 MToon 参数；这时
        # 必须回退到平光，而不是把默认白材质当成真的参数。
        return bool(self.rows and all(("runtime" in r or "mtoon" in r)
                                      for r in self.rows))

    def arrays(self, xp=None) -> dict:
        xp = xp or _xp.xp
        if xp is np:
            if "cpu" not in self._dev:
                self._dev["cpu"] = self._build(np)
            return self._dev["cpu"]
        key = "cuda"
        if key not in self._dev:
            self._dev[key] = self._build(xp)
        return self._dev[key]

    def _build(self, xp) -> dict:
        n = len(self.rows)
        rt = [r["runtime"] for r in self.rows]

        def col(key):
            return xp.asarray([r[key] for r in rt], dtype=xp.int64)

        return {
            "class_id": xp.asarray([r["class_id"] for r in rt], dtype=xp.int64),
            "alpha_mode": xp.asarray(
                [int(r.get("alpha_mode", ALPHA_OPAQUE)) for r in rt], dtype=xp.int64),
            "alpha_cutoff": xp.asarray(
                [int(r.get("alpha_cutoff_q8", 128)) for r in rt], dtype=xp.int64),
            "shadow_alpha": xp.asarray(
                [(r.get("shadow_alpha_q8")
                  if r.get("shadow_alpha_q8") is not None
                  else SHADOW_ALPHA_BY_CLASS[int(r["class_id"])]) for r in rt],
                dtype=xp.int64),
            "flags": xp.asarray([r["flags"] for r in rt], dtype=xp.int64),
            "shade_mul": xp.asarray([r["shade_mul_q8"] for r in rt], dtype=xp.int64),
            "a_q16": xp.asarray([r["shading_a_q16"] for r in rt], dtype=xp.int64),
            "inv": xp.asarray([r["shading_inv"] for r in rt], dtype=xp.int64),
            "rim_color": xp.asarray([r["rim_color_q12"] for r in rt], dtype=xp.int64),
            "rim_power": xp.asarray([r["rim_power"] for r in rt], dtype=xp.int64),
            "rim_lift": xp.asarray([r["rim_lift_q8"] for r in rt], dtype=xp.int64),
            "rim_mix": xp.asarray([r["rim_mix_q8"] for r in rt], dtype=xp.int64),
            "outline_color": xp.asarray([r["outline_color_q12"] for r in rt],
                                        dtype=xp.int64),
            "outline_mix": xp.asarray([r["outline_mix_q8"] for r in rt],
                                      dtype=xp.int64),
            "emissive": xp.asarray([r["emissive_q12"] for r in rt], dtype=xp.int64),
        }


# ---- 灯光 -----------------------------------------------------------------


def _viewer_color(hex_rgb: tuple[int, int, int]) -> np.ndarray:
    return _to_linear(np.asarray(hex_rgb, dtype=np.float64) / 255.0)


@dataclass
class Lights:
    """每帧灯光（整数）。三盏方向光 + 一盏半球光，对应查看器 main.js。"""

    dirs_q14: np.ndarray        # (3,3) 视图空间 Q1.14
    weights_q12: np.ndarray     # (3,3) 线性颜色 × 强度 / π，Q12
    hemi_dir_q14: np.ndarray    # (3,) 视图空间 Q1.14
    hemi_sky_q12: np.ndarray    # (3,)
    hemi_ground_q12: np.ndarray  # (3,)

    def arrays(self, xp) -> dict:
        return {k: xp.asarray(v, dtype=xp.int64) for k, v in (
            ("dirs", self.dirs_q14), ("weights", self.weights_q12),
            ("hemi_dir", self.hemi_dir_q14), ("hemi_sky", self.hemi_sky_q12),
            ("hemi_ground", self.hemi_ground_q12))}


# 查看器 `vrm-viewer/src/main.js` 的灯光（2026-11-18 读到的值）。
# 方向是 Three 的 DirectionalLight position - target(0,0,0)，世界空间。
VIEWER_LIGHT_POS = ((1.4, 2.8, 3.2), (-2.6, 1.4, 2.0), (0.4, 2.2, -2.8))
VIEWER_LIGHT_COLOR = ((255, 255, 255), (0x9E, 0xD8, 0xFF), (0xFF, 0xB7, 0xE0))
VIEWER_LIGHT_INTENSITY = (2.2, 1.1, 1.25)
VIEWER_HEMI_SKY = (0xEA, 0xF8, 0xFF)
VIEWER_HEMI_GROUND = (0x2A, 0x20, 0x38)
VIEWER_HEMI_INTENSITY = 1.7


def _normalize_q14(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    return np.rint(v / (n if n > 0 else 1.0) * NORM_ONE).astype(np.int64)


def key_direction(yaw_deg: float = 0.0, pitch_deg: float = 0.0) -> np.ndarray:
    """世界空间的 key 光方向（表面 -> 光源），单位向量（浮点，主机端）。

    `yaw_deg` 绕世界 Y 轴、`pitch_deg` 再绕世界 X 轴转 key 光位置，与查看器
    `?lightyaw=` / `?lightpitch=` 和 M4.2/M4.3 的扫描同一套公式（先 Y 后 X）。
    `viewer_lights` 的光向、`sru.shading.shadow.fit_light_camera` 的光源相机都用它。
    """
    p = np.asarray(VIEWER_LIGHT_POS[0], dtype=np.float64)
    p = p / np.linalg.norm(p)
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    rot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    cp, sp = np.cos(np.radians(pitch_deg)), np.sin(np.radians(pitch_deg))
    rot_p = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
    return rot_p @ (rot @ p)


def viewer_lights(view_q12: np.ndarray, yaw_deg: float = 0.0,
                  pitch_deg: float = 0.0) -> Lights:
    """查看器灯光 -> 视图空间整数灯光。

    `yaw_deg` 只把 **key 光** 绕世界 Y 轴转（查看器的 `?lightyaw=` 参数同一规则），
    用来验证明暗交界跟着光走；fill/rim 与半球光不转。三盏一起转会互相抵消，
    画面几乎不变（实测四个角度平均只差 0.9–1.7），所以扫描只转 key。
    `pitch_deg` 是在 yaw 之后绕世界 X 轴转同一个位置（M4.2 的俯仰扫描，查看器
    `?lightpitch=`）；默认 0 时与之前逐位相同。
    """
    view = np.asarray(view_q12, dtype=np.float64)[:3, :3] / float(1 << 12)
    dirs, weights = [], []
    for li, (pos, col, inten) in enumerate(zip(VIEWER_LIGHT_POS, VIEWER_LIGHT_COLOR,
                                               VIEWER_LIGHT_INTENSITY)):
        if li == 0:
            p = key_direction(yaw_deg, pitch_deg)
        else:
            p = np.asarray(pos, dtype=np.float64)
            p = p / np.linalg.norm(p)
        dirs.append(_normalize_q14(view @ p))
        weights.append(np.clip(np.rint(_viewer_color(col) * float(inten) / np.pi
                                       * COL_ONE), 0, 1 << 20).astype(np.int64))
    hemi_dir = _normalize_q14(view @ np.array([0.0, 1.0, 0.0]))
    sky = np.clip(np.rint(_viewer_color(VIEWER_HEMI_SKY) * VIEWER_HEMI_INTENSITY
                          / np.pi * COL_ONE), 0, 1 << 20).astype(np.int64)
    ground = np.clip(np.rint(_viewer_color(VIEWER_HEMI_GROUND)
                             * VIEWER_HEMI_INTENSITY / np.pi * COL_ONE),
                     0, 1 << 20).astype(np.int64)
    return Lights(dirs_q14=np.stack(dirs), weights_q12=np.stack(weights),
                  hemi_dir_q14=hemi_dir, hemi_sky_q12=sky,
                  hemi_ground_q12=ground)


# ---- 每个像素的固定运算 ---------------------------------------------------


def _normalize_comp(comp, xp):
    """任意尺度的整数向量 -> Q1.14 单位向量。

    `normal._rsqrt_unit` 的指数处理只对 |x| >= 2^24 的 mag2 成立（它是给
    `normal_from_tangents` 的块浮点叉积用的）。这里先把三个分量左移 8 位
    （mag2 放大 2^16），保证 9 位法线（mag2 >= 2^14）和 Q12 视图位置都在
    有效范围内；输出仍是 Q1.14。
    """
    c8 = [xp.left_shift(c, 8) for c in comp]
    mag2 = c8[0] * c8[0] + c8[1] * c8[1] + c8[2] * c8[2]
    y, s = _normal._rsqrt_unit(mag2.reshape(-1), xp)
    y = y.reshape(mag2.shape)
    s = s.reshape(mag2.shape)
    den = xp.maximum(s - 14, 1)
    half = xp.left_shift(xp.ones_like(den), den - 1)
    out = []
    for c in c8:
        num = c * y
        sign = xp.sign(num).astype(xp.int64)
        out.append(xp.where(mag2 > 0,
                            xp.right_shift(num + sign * half, den),
                            xp.int64(0)))
    return xp.stack(out, axis=-1)


def _normalize_normals(n9, xp):
    """9 位八面体解码向量 -> Q1.14 单位法线（整数牛顿迭代）。"""
    return _normalize_comp((n9[..., 0], n9[..., 1], n9[..., 2]), xp)


def _shading_q8(dot_q16, a_q16, inv, xp):
    """MToon 的 linearstep，Q16 输入、Q8 输出（0..256）。"""
    x = dot_q16 - a_q16
    v = xp.right_shift(x * inv, 24)
    return xp.clip(v, 0, 256)


def _linear_to_srgb(col_q16, xp, lut):
    i = xp.clip(col_q16, 0, 65535) >> 8
    f = xp.clip(col_q16, 0, 65535) & 255
    a = lut[i]
    b = lut[xp.minimum(i + 1, 256)]
    return xp.right_shift(a * (256 - f) + b * f + 128, 8)


def _edges(depth_q12, n_q14, covered, xp):
    """3×3 邻域的深度/法线不连续（只比较右、下邻居，两侧都打标）。"""
    h, w = depth_q12.shape
    edge = xp.zeros((h, w), dtype=xp.bool_)
    tol = xp.maximum(xp.int64(16),
                     xp.right_shift(depth_q12 * OUTLINE_DEPTH_TOL_Q8, 8))
    for axis in (0, 1):
        if axis == 1:
            d0, d1 = depth_q12[:, :-1], depth_q12[:, 1:]
            n0, n1 = n_q14[:, :-1], n_q14[:, 1:]
            c0, c1 = covered[:, :-1], covered[:, 1:]
        else:
            d0, d1 = depth_q12[:-1, :], depth_q12[1:, :]
            n0, n1 = n_q14[:-1, :], n_q14[1:, :]
            c0, c1 = covered[:-1, :], covered[1:, :]
        both = c0 & c1
        dot_q8 = xp.right_shift(
            n0[..., 0] * n1[..., 0] + n0[..., 1] * n1[..., 1]
            + n0[..., 2] * n1[..., 2], 20)
        diff = xp.abs(d0 - d1)
        e = both & ((diff > tol[:-1, :] if axis == 0 else diff > tol[:, :-1])
                    | (dot_q8 < OUTLINE_NORMAL_COS_Q8))
        # 轮廓：一侧覆盖、另一侧没有
        sil = c0 & (~c1)
        e = e | sil
        if axis == 1:
            edge[:, :-1] = edge[:, :-1] | e
            edge[:, 1:] = edge[:, 1:] | e
        else:
            edge[:-1, :] = edge[:-1, :] | e
            edge[1:, :] = edge[1:, :] | e
    return edge & covered


def _shade_core(frame, color_map, table: ShadeTable, patch_material,
                lights: Lights, camera, unlit_eyes: bool, do_outline: bool,
                background: int, xp, shadow=None, shadow_light: int = 0):
    gb = frame.gbuffer
    d = golden.unpack_gbuffer(gb)
    depth16 = xp.asarray(d["depth"], dtype=xp.int64)
    depth_q12 = depth16 << 4
    covered = xp.asarray(frame.depth != -1)
    pid = xp.asarray(d["patch_id"], dtype=xp.int64)
    n9 = xp.asarray(d["normal"], dtype=xp.int64)
    # 颜色模式（填充阶段已把 RGB565 写进 G-buffer 低 16 位）：直接拆，不再读贴图；
    # 参数模式仍按 (patch_id, u8, v8) 采样。
    color_bound = bool(getattr(frame, "color_bound", False))

    h, w = depth16.shape
    pmat = xp.asarray(patch_material, dtype=xp.int64).reshape(-1)
    mat = pmat[xp.clip(pid, 0, max(int(pmat.shape[0]) - 1, 0))]
    mat = xp.where(covered, mat, xp.int64(0))

    # 底色：RGB565（颜色模式直接取 G-buffer 的低 16 位；参数模式双线性采样）
    if color_bound:
        rgb565 = xp.asarray(d["rgb565"], dtype=xp.int64)
        r5 = (rgb565 >> 11) & 31
        g6 = (rgb565 >> 5) & 63
        b5 = rgb565 & 31
    else:
        u8 = xp.asarray(d["u"], dtype=xp.int64)
        v8 = xp.asarray(d["v"], dtype=xp.int64)
        r5, g6, b5 = golden.sample_patch_map_565(color_map, pid, u8, v8)
    r8 = (r5 << 3) | (r5 >> 2)
    g8 = (g6 << 2) | (g6 >> 4)
    b8 = (b5 << 3) | (b5 >> 2)
    lut_in = xp.asarray(_SRGB_TO_LIN, dtype=xp.int64)
    alb = xp.stack([lut_in[r8], lut_in[g8], lut_in[b8]], axis=-1)  # Q16

    # 法线（G-buffer 的 9 位八面体）
    flip = n9[..., 2] < 0
    n9 = xp.where(flip[..., None], -n9, n9)
    n_q14 = _normalize_normals(n9, xp)

    arr = table.arrays(xp)
    cls = arr["class_id"][mat]
    flags = arr["flags"][mat]
    unlit = (flags & FLAG_UNLIT) != 0
    if not unlit_eyes:
        unlit = unlit & (cls != CLASS_EYE)

    light_dir = xp.asarray(lights.dirs_q14, dtype=xp.int64)       # (3,3)
    light_w = xp.asarray(lights.weights_q12, dtype=xp.int64)      # (3,3)
    shade_mul = arr["shade_mul"][mat]                              # (H,W,3) Q8
    a_q16 = arr["a_q16"][mat]
    inv = arr["inv"][mat]

    direct = xp.zeros_like(alb)
    for li in range(light_dir.shape[0]):
        dl = light_dir[li]
        dot_q16 = xp.right_shift(
            n_q14[..., 0] * dl[0] + n_q14[..., 1] * dl[1]
            + n_q14[..., 2] * dl[2], 12)
        sh = _shading_q8(dot_q16, a_q16, inv, xp)                  # Q8
        if shadow is not None and li == int(shadow_light):
            # MToon：shadow 乘在 **toon 阶跃** 上（`getShading` 里 `shading *= shadow`），
            # 不是乘在灯光颜色上。Q8×Q8 -> Q8，shadow=256 时逐位不变。
            sh = xp.right_shift(sh * shadow, 8)
        k = shade_mul + xp.right_shift((256 - shade_mul) * sh[..., None], 8)
        wgt = light_w[li]
        direct = direct + xp.right_shift(k * wgt, 8)               # Q12
    # 半球光：不参与阴影色混合（MToon 的 indirect diffuse 只用 diffuseColor）
    hd = xp.asarray(lights.hemi_dir_q14, dtype=xp.int64)
    hemi_dot = xp.right_shift(
        n_q14[..., 0] * hd[0] + n_q14[..., 1] * hd[1]
        + n_q14[..., 2] * hd[2], 12)
    t = xp.clip(128 + xp.right_shift(hemi_dot, 9), 0, 256)          # Q8
    sky = xp.asarray(lights.hemi_sky_q12, dtype=xp.int64)
    ground = xp.asarray(lights.hemi_ground_q12, dtype=xp.int64)
    hemi = ground + xp.right_shift((sky - ground) * t[..., None], 8)
    total = direct + hemi
    lit = xp.right_shift(alb * total, 12)
    lin = xp.where(unlit[..., None], alb, lit)

    # 自发光（表里是 Q12 线性；lin 是 Q16）
    emis = arr["emissive"][mat]
    lin = lin + (emis << 4)

    # 边缘光：pow(1 - N·V + lift, power)
    rim_on = (flags & FLAG_RIM) != 0
    if bool(xp.any(rim_on)):
        # 视图空间位置 -> V（Q1.14）
        px = xp.broadcast_to(xp.arange(w, dtype=xp.int64)[None, :], (h, w))
        py = xp.broadcast_to(xp.arange(h, dtype=xp.int64)[:, None], (h, w))
        focal = max(int(getattr(camera, "focal", 1)), 1)
        inv2f_q16 = int(round((1 << 16) / (2.0 * focal)))
        dx = (2 * px + 1 - w) * depth_q12
        dy = -(2 * py + 1 - h) * depth_q12
        pos = xp.stack([xp.right_shift(dx * inv2f_q16, 16),
                        xp.right_shift(dy * inv2f_q16, 16),
                        -depth_q12], axis=-1)
        # vViewPosition 是「表面 -> 相机」，pos 是「相机 -> 表面」，取反。
        v_q14 = _normalize_comp([-pos[..., 0], -pos[..., 1], -pos[..., 2]], xp)
        dotnv = xp.right_shift(
            n_q14[..., 0] * v_q14[..., 0] + n_q14[..., 1] * v_q14[..., 1]
            + n_q14[..., 2] * v_q14[..., 2], 20)                   # Q8
        lift = arr["rim_lift"][mat]
        tt = xp.clip(256 - dotnv + lift, 0, 256)
        p = arr["rim_power"][mat]
        tpow = tt
        for _ in range(RIM_POWER_MAX - 1):
            tpow = xp.where(p > (_ + 1), xp.right_shift(tpow * tt, 8), tpow)
        rim_col = arr["rim_color"][mat]                            # Q12
        rim_lin = xp.right_shift(rim_col * tpow[..., None], 8) << 4  # Q16
        # rimMix = mix(1, Σ 灯光/π, rimLightingMixFactor)，Q8
        rim_mix = 256 + xp.right_shift(
            arr["rim_mix"][mat][..., None] * (total - COL_ONE), 12)
        lin = lin + xp.where(rim_on[..., None],
                             xp.right_shift(rim_lin * rim_mix, 8),
                             xp.int64(0))

    out = _linear_to_srgb(lin, xp, xp.asarray(_LIN_TO_SRGB, dtype=xp.int64))
    out = xp.where(covered[..., None], out, xp.int64(background))

    stroke = xp.zeros((h, w), dtype=xp.bool_)
    if do_outline:
        ol_on = ((flags & FLAG_OUTLINE) != 0) & covered
        if bool(xp.any(ol_on)):
            edge = _edges(depth_q12, n_q14, covered, xp)
            stroke = edge & ol_on
            # 描边色：outlineColor * mix(1, 当前线性色, outlineLightingMix)
            # mixed_q12 = 1 + mix*(base_q16 - 1)；outline_q16 = color_q12*mixed_q12>>8
            ol_col = arr["outline_color"][mat]
            ol_mix = arr["outline_mix"][mat]
            mixed = COL_ONE + xp.right_shift(
                (lin - DOT_ONE) * ol_mix[..., None], 12)
            col = xp.right_shift(ol_col * mixed, 8)
            ol_rgb = _linear_to_srgb(col, xp, xp.asarray(_LIN_TO_SRGB, dtype=xp.int64))
            out = xp.where(stroke[..., None], ol_rgb, out)
    return out.astype(xp.uint8), stroke


def shade(frame, color_map, table: Optional[ShadeTable], patch_material,
          lights: Lights, camera, *, unlit_eyes: bool = False,
          outline: bool = True, background: int = 235,
          shadow=None, shadow_light: int = 0, return_stroke: bool = False):
    """G-buffer -> 8 位 RGB。没有材质表时走旧的平光路径（逐位相同）。

    `shadow` 是 M4.2 的可见性，Q8（0..256，`sru.shading.shadow.query` 的输出），形状
    (H, W)；`shadow=None`（默认）时与 M4.1 逐位相同。只有 `shadow_light` 那一盏
    方向光（默认 0 = key）受它影响，乘在 toon 阶跃上（见 `_shade_core`）。
    返回 (rgb, stroke)；`return_stroke=False` 时只返回 rgb。
    """
    if table is None or not table.has_table or patch_material is None:
        rgb = flat_image(frame, color_map)
        if return_stroke:
            return rgb, np.zeros(rgb.shape[:2], dtype=bool)
        return rgb
    xp = _xp.pick_arrs(frame.gbuffer, color_map, patch_material)
    sh = None if shadow is None else xp.asarray(shadow, dtype=xp.int64)
    rgb, stroke = _shade_core(frame, color_map, table, patch_material, lights,
                              camera, bool(unlit_eyes), bool(outline),
                              int(background), xp, shadow=sh,
                              shadow_light=int(shadow_light))
    rgb = _xp.asnumpy(rgb)
    stroke = _xp.asnumpy(stroke)
    return (rgb, stroke) if return_stroke else rgb


def table_from_asset(asset) -> Optional[ShadeTable]:
    """资产 -> 参数表；旧资产（MATERIAL 只有 category/color）返回 None（平光）。"""
    mats = list(getattr(asset, "materials", []) or [])
    if not mats:
        return None
    if not all(("mtoon" in m or "runtime" in m) for m in mats if isinstance(m, dict)):
        return None
    return ShadeTable.from_materials(mats)


def flat_image(frame, color_map):
    """旧的「烘焙色 × ambient=255 平光」——没有材质表时的回退，调用金模型同一条路径。"""
    rgb, keep = golden.deferred_color(frame, color_map=color_map, ambient=255,
                                      diffuse=0)
    img = np.full(rgb.shape, 235, np.uint8)
    img[keep] = np.asarray(rgb, np.uint8)[keep]
    return img
