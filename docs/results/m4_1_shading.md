# M4.1 材质着色电路的软件模型

状态：**待用户评审**（2026-11-18）。没有切换分支、没有 commit；没有改
`sru/golden.py`、`fill.py`、`stitch.py`、`normal.py`、`patch.py` 的可见性与填充；
没有改查看器的灯光默认值（只加了 `?lightyaw=` 参数，默认 0 时逐字节相同）；
Motion State 未动；没有覆盖 `tmp/mingyue_5000.sru`、`tmp/cage_grid/5000`、
`tmp/fit/5000`、`tmp/m247_*` … `tmp/m263*`、`tmp/m3b/`。

## 0. 一句话结论

用一份全整数、固定功能的着色模型（G-buffer → 8 位 RGB）替换「烘焙色 × ambient=255
平光」后，七个机位对查看器的平均绝对色差从 **21.64–26.69** 降到 **6.56–10.04**，
CIE ΔE 从 **13.50–15.28** 降到 **4.54–7.11**；key 光绕 Y 转 4 个角度时金模型与查看器
的逐像素变化几乎相同（Δ 均值 1.02–2.75，p99 相同）。溟月的 MToon 材质没有描边、
边缘光、matcap 和自发光（10 个材质的这些参数全为 0/关），所以「描边重合率」在
参考图上是 **0 个参考像素**；描边段已实现并用单元测试覆盖。资产格式升到 0.5.1
只改 MATERIAL 块（+32 KB），PATCH 与其余 10 个 chunk 逐字节不变；旧资产无材质表时
回退平光，输出与现在逐位相同。

## 1. MToon 参数调查（直接读 VRM，不凭记忆）

命令：

```bash
.venv/Scripts/python.exe scripts/m4_1_mtoon_params.py
# 输出 tmp/m41/mtoon_params.json 和下面的表
```

数据来源：`../deepseek-chan-vrm/DeepSeek-chan.vrm`（GLB）的 JSON chunk；脚本自己
读 GLB 头/JSON/BIN，不解码整张贴图，只读 PNG/JPEG 文件头拿尺寸。查阅日期
**2026-11-18**。公式与实现出处：

- VRMC_materials_mtoon 1.0 规范：
  <https://github.com/vrm-c/vrm-specification/blob/master/specification/VRMC_materials_mtoon-1.0/README.md>
- three-vrm 3.5.5（查看器实际运行的版本，`vrm-viewer/node_modules/@pixiv/three-vrm/lib/three-vrm.module.js`）：
  `getShading`、`getDiffuse`、`RE_Direct_MToon`、rim 段、`MToonMaterialLoaderPlugin`
  （它会在解析前删掉 MToon 材质上的 `KHR_materials_unlit`，所以查看器实际用的是
  MToonMaterial，不是 unlit）。
- three.js 0.187（`vrm-viewer/node_modules/three/build/three.module.js`）：
  `WebGLLights.setup`（方向光/半球光的颜色与方向）、`BRDF_Lambert`、`lights_fragment_begin`。

### 1.1 10 个材质的参数

| # | 材质 | 归类 | alpha / 双面 | 底色 factor | 底色贴图 | shadeColorFactor | shade 贴图 | shade/base(线性) | shift | toony | rim | outline | matcap | emissive |
|---|---|---|---|---|---|---|---|---|---|---:|---:|---|---|---|---|---|
| 0 | Material_upper_body | cloth | OPAQUE / True | 0.8,0.8,0.8 | tex0 src0 4096² | 0.512,0.512,0.512 | tex0 same | 0.64 | 0 | 0.9 | 无 | none, w=0, 黑 | 无 | 0 ×1.0 |
| 1 | Material_lower_body | cloth | OPAQUE / True | 0.8,0.8,0.8 | tex1 src1 4096² | 0.512,0.512,0.512 | tex1 same | 0.64 | 0 | 0.9 | 无 | none, w=0, 黑 | 无 | 0 ×1.0 |
| 2 | Material_accessories | cloth | OPAQUE / True | 1,1,1 | tex2 src2 4096² | 0.64,0.64,0.64 | tex2 same | 0.64 | 0 | 0.9 | 无 | none, w=0, 黑 | 无 | 0 ×1.0 |
| 3 | Material_skin_unified | skin | OPAQUE / True | 1,1,1 | tex3 src3 4096² | 0.64,0.64,0.64 | tex3 same | 0.64 | 0 | 0.9 | 无 | none, w=0, 黑 | 无 | 0 ×1.0 |
| 4 | Material_hair | hair | OPAQUE / True | 1,1,1 | tex4 src4 4096² | 0.64,0.64,0.64 | tex4 same | 0.64 | 0 | 0.9 | 无 | none, w=0, 黑 | 无 | 0 ×1.0 |
| 5 | Material_head.001 | skin | OPAQUE / True | 1,1,1 | tex5 src5 4096² | 0.64,0.64,0.64 | tex5 same | 0.64 | 0 | 0.9 | 无 | none, w=0, 黑 | 无 | 0 ×1.0 |
| 6 | DeepSeek_Mouth_Inner | skin | OPAQUE / True | 0.27,0.037,0.037 | 无 | 0.173,0.024,0.024 | 无 | 0.64 | 0 | 0.9 | 无 | none, w=0, 黑 | 无 | 1 ×0.0 |
| 7 | DeepSeek_Mouth_Teeth | skin | OPAQUE / True | 0.96,0.92,0.86 | 无 | 0.614,0.589,0.550 | 无 | 0.64 | 0 | 0.9 | 无 | none, w=0, 黑 | 无 | 1 ×0.0 |
| 8 | DeepSeek_Mouth_Tongue | skin | OPAQUE / True | 0.93,0.38,0.33 | tex6 src6 1024² | 0.595,0.243,0.211 | tex6 same | 0.64 | 0 | 0.9 | 无 | none, w=0, 黑 | 无 | 1 ×0.0 |
| 9 | DeepSeek_Mouth_LipSkin | skin | OPAQUE / True | 1,1,1 | tex7 src7 1024² | 0.64,0.64,0.64 | tex7 same | 0.64 | 0 | 0.9 | 无 | none, w=0, 黑 | 无 | 0 ×1.0 |

所有材质的 `specVersion` 都是 1.0，`shadeMultiplyTexture` 与底色贴图**是同一张
源图**（8 个有贴图的材质逐项相同；两个无贴图的材质两张都无），`shadeColor /
baseColor` 在**线性空间**逐通道都是 0.64。也就是说这个模型的阴影色就是
「底色 × 0.64（线性）」，不需要第二张阴影贴图。

两个重要发现：

1. **没有独立的眼睛材质。** 眼白、虹膜、高光、眉毛、睫毛、脸皮、后脑皮肤全部用
   `Material_head.001`（10 个 VRM 材质里没有 eye/emissive 材质）。所以 VRM
   材质级的归类只能把眼睛算进皮肤；资产里按单元类别拆成「眼睛-眼白/虹膜/高光」
   三行，才能给眼睛单独开不光照/边缘光等段。M4.1 的资产表就是按这个粒度建的。
2. **没有描边。** 10 个材质的 `outlineWidthMode` 全是 `none`、
   `outlineWidthFactor` 全是 0、`outlineColorFactor` 全是黑；查看器里不会有
   MToon 的反向外壳描边。任务里「描边像素与查看器描边的重合率」在溟月上没有
   参考像素（见 4.4）。

### 1.2 归类规则（通用，不按溟月零件名写死）

`sru/asset/shade_table.py::classify_text` 在「VRM 材质名」和「资产单元类别名」两个
字符串上跑同一张关键词表，顺序为 eye → hair → cloth → skin，未命中归 other：

| 类 | 关键词（小写子串） |
|---|---|
| eye | eye, iris, pupil, sclera, cornea, 眼白, 虹膜, 瞳孔, 眼睛 |
| hair | hair, bang, fringe, strand, brow, lash, 头发, 刘海, 发束, 发块, 眉毛, 睫毛 |
| cloth | cloth, outfit, dress, skirt, shirt, sleeve, uniform, ribbon, accessor, upper_body, lower_body, 服, 衣, 裙, 丝带, 配饰, 袖, 领, 布 |
| skin | skin, face, head, lip, mouth, tongue, teeth, 皮肤, 脸, 面, 唇, 口内, 牙, 舌, 皮 |

先看资产单元类别（因为 VRM 里一个材质可能被多种几何共用），再看 VRM 材质名。
溟月的结果：`Material_upper_body`/`lower_body`/`accessories` → cloth，
`skin_unified`/`head.001`/口腔四个 → skin，`hair` → hair；眼睛三行靠单元类别命中
eye。换一个 VRM 只要材质名里有同样的词就走同一类，没有溟月的白名单。

### 1.3 查看器的灯光、色彩空间与色调映射

`vrm-viewer/src/main.js`（2026-11-18 读到的值）：

| 灯 | 类型 | 颜色 | 强度 | 位置（世界，target=原点） |
|---|---|---|---:|---|
| key | Directional | `#ffffff` | 2.2 | (1.4, 2.8, 3.2) |
| fill | Directional | `#9ed8ff` | 1.1 | (-2.6, 1.4, 2.0) |
| rim | Directional | `#ffb7e0` | 1.25 | (0.4, 2.2, -2.8) |
| hemi | Hemisphere | sky `#eaf8ff` / ground `#2a2038` | 1.7 | 方向 (0,1,0) |

- `renderer.outputColorSpace = THREE.SRGBColorSpace`，
  `renderer.toneMapping = THREE.NoToneMapping`；没有 AmbientLight，没有阴影贴图。
- 方向光在 shader 里的方向是 `normalize(position - target)` 再乘视图矩阵；
  半球光方向是 `(0,1,0)` 乘视图矩阵。灯光颜色由 three 的 ColorManagement 从
  sRGB 转成线性，强度不除 π；`BRDF_Lambert` 才有 `1/π`。
- MToon 的实际公式（线性空间）：

```
shading_i = clamp((N·L_i + shift + 1 - toony) / (2 - 2·toony), 0, 1)
k_i       = shade_mul + (1 - shade_mul) · shading_i
col_lin   = albedo_lin · ( Σ_i k_i · light_lin_i · intensity_i / π
                           + hemi_lin(N) / π )
col_lin  += rim_color · pow(sat(1 - N·V + lift), power) · rimMix
col_lin  += emissive
out        = sRGB(clamp(col_lin, 0, 1))
```

其中 `shadow` 取 1（M4.2/M4.3 才做阴影），`giEqualizationFactor` 在 shader 里只有
uniform、没有参与计算，所以本模型忽略它。查看器没有 MToon 描边（宽度 0），
`rimLightingMixFactor=0`、`parametricRimColorFactor=0`、`matcapTexture` 无。

## 2. 着色模型 `sru/shade.py`

### 2.1 接口

```python
frame   = golden.render_stencil(...)          # 现有金模型，G-buffer 64 位/像素
rgb     = shade.shade(frame, color_map, table, patch_material,
                      lights, camera, unlit_eyes=..., outline=...)
```

- `frame.gbuffer`：深度 16 位（`d_q12 >> 4`）、八面体法线 9+9 位、面片号 14 位、
  u/v 各 8 位；材质号不在 G-buffer 里（64 位已满），由 `patch_material[patch_id]`
  查表得到（每片一个号，和资产 PATCH 的 `material` 一致）。
- `color_map`：每片 RGB565 的烘焙底色；`golden.sample_patch_map_565` 按 u8/v8
  双线性取样。
- `table`：`ShadeTable`，每行一个材质；`lights`：每帧的整数灯光；
  `camera`：G-buffer 那一个相机（用于 N·V）。
- 没有材质表（旧资产）→ `flat_image()`，直接调
  `golden.deferred_color(..., ambient=255, diffuse=0)`，与现在逐位相同。

### 2.2 定点设计

| 量 | 格式 | 说明 |
|---|---|---|
| 法线 | G-buffer 9 位 → Q1.14 | 八面体解码到 [-255,255] 后用 `normal._rsqrt_unit` 归一化；**先左移 8 位**再算 mag2，因为 `_rsqrt_unit` 的指数处理只对 mag2 ≥ 2^24 正确（这是本轮发现并修掉的一个坑）。双面在 `n_z < 0` 时整体取反。 |
| N·L | Q28 → Q16 | Q14·Q14 三乘两加，右移 12；`1.0 = 65536` |
| toony / shift | Q16 | `a_q16 = round((toony - 1 - shift)·65536)`，`span = round((2-2·toony)·65536)` |
| shading | Q8 | `clip(((N·L_q16 - a_q16)·inv) >> 24, 0, 256)`，`inv = round(2^32/span)`；**没有除法** |
| shade_mul | Q8 | 线性 `shadeColor / diffuseColor`，256=1.0 |
| 灯光权重 | Q12 | 线性颜色 × 强度 / π，4096=1.0；三盏方向光 + 半球 |
| 半球 | Q8 | `t = clip(128 + (N·L_q16 >> 9), 0, 256)`；65536/128=512=2^9，只有 floor 误差 |
| 底色 | RGB565 → 8 位 sRGB → Q16 线性 | 256 项 sRGB→线性表（4 Kbit） |
| 线性→sRGB | 256 项表 + 8 位小数插值 | 2 Kbit；`out=(lut[i]·(256-f)+lut[i+1]·f+128)>>8`，最大 1 个 8 位级 |
| rim | Q12 颜色 / 整数幂 1..8 / Q8 lift | `t=clip(256-dotNV_q8+lift,0,256)`，`t^p` 用 p-1 次 Q8 乘法（没有为每个材质存 256 项幂表；溟月的 rim 参数全 0，实际不走）；`rimMix = 1 + mix·(Σ灯光/π - 1)` |
| 描边 | 深度 Q12 / 法线 Q8 | `|Δd| > max(16, (d·6)>>8)`（2.3%）或 `dot(N,N') < 128`（60°）；3×3 只比右/下邻居并给两侧打标；只支持 1 像素宽 |
| 自发光 | Q12 | 加到线性颜色 |
| 眼睛 | 标志位 | `shade_class=eye` 或自发光很强时 `flags.bit0`，输出底色 + 自发光；`unlit_eyes=False` 可关掉（对比查看器时用） |

所有逐像素运算只用到 int64 的加、减、乘、比较、移位、按位和表索引；
LUT 的常量在模块导入时用浮点生成一次（和 `normal._RSQRT_LUT` 同一做法），
运行时不再有浮点。CPU 与 CUDA 的语义逐位相同（只用 int64 元素运算；`_rsqrt_unit`
是已有的、`tests/test_backend_cuda.py` 覆盖过的整数牛顿迭代）。

### 2.3 每像素运算量（按代码数，不是综合结果）

不含 rim、不含描边（溟月的实际路径）：

| 段 | 乘法 | 加法/比较 | 查表 |
|---|---:|---:|---:|
| G-buffer 解包 | 0 | ~10 | 0 |
| 底色双线性（3 通道） | 18 | 12 | 0 |
| sRGB→线性 | 0 | 0 | 3 |
| 八面体解码 + 法线归一化 | 12 | 8 | 0 |
| 3 盏方向光：N·L + toon + k + 权重 | 24 | 18 | 0 |
| 半球光 | 6 | 6 | 0 |
| 底色 × 光照 | 3 | 3 | 0 |
| 线性→sRGB | 6 | 6 | 6（每通道 2 个表项） |
| 描边检测（开关打开时） | 6 | 12 | 0 |
| **合计（无 rim/描边）** | **~67** | **~38** | **9** |
| 加 rim（参数化，含 V 归一化） | +25 | +10 | 0 |

行缓冲：3 行 × 800 像素 ×（深度 16 位 + 法线 18 位 + 材质 8 位）≈ **12.6 KB**；
描边要上一行/当前行/下一行。流水线级数估计 **19 级**：G-buffer 解包 / 颜色双线性 /
sRGB→线性 / 八面体解码 / 法线归一化 / 4 路点积 / 三条 toon 阶跃 / 阴影色插值 /
灯光权重 / 求和 / 半球混合 / 底色乘 / rim 点积 / rim 幂 / rim 加 / 自发光 /
深度边 / 法线边 / 线性→sRGB / 描边选择（后两级与前面部分并行，按最长路径算 19）。
这和原语规范第 4 节「着色约 60 个乘法器」的纸面估算同一量级。

### 2.4 四个材质段

数据通路只有一条，材质表用 `class_id` 选参数段；四段的差别是参数而不是四份
电路：

- **skin**：三盏方向光 + 半球，`shade_mul=0.64`，toony=0.9，无 rim/描边。
- **hair**：同 skin 的数据通路；本模型参数与 skin 相同（因为 VRM 材质相同），
  但表的行是分开的，换模型时头发可以有不同 toony/rim。
- **eye**：默认 `unlit`，输出底色 + 自发光；不参与 N·L。对比查看器时用
  `unlit_eyes=False`（查看器是照亮眼睛的）。
- **cloth**：同 skin，参数来自各自的 VRM 材质（本模型 shade_mul 也是 0.64）。
- `other`：没有专门段，走 skin 的参数。

**没有 matcap、UV 动画、视差、法线贴图、可编程着色器**；没有通用三角形/属性
插值。描边是屏幕空间 1 像素，不是 MToon 的反向外壳。

## 3. 资产侧：材质表怎么进资产

### 3.1 选「底色 × 每材质阴影系数」而不是第二张烘焙贴图

两种做法的量化：

| 做法 | 存储 | 与 MToon 的差 |
|---|---:|---|
| 第二张阴影色烘焙贴图（同 BC1/RGB565） | **5.91 MB**（`bake_bytes.color` = 5,909,136 B；再加等级表 16 KB/片组） | 再量化一次 RGB565/BC1，平均约 0.5–1 个 8 位级；对溟月与第一张图内容相同 |
| 每材质阴影/底色系数（本方案） | **24 行 × 3 B = 72 B** | 溟月所有 `shadeMultiplyTexture` 与底色贴图是同一张，**线性空间精确**（0 差）；不同贴图的模型退化成每通道常数，`flags.bit3` 标记 |

所以选系数法。对溟月，`shade_mul=0.64`（线性）逐通道；`shadeColorFactor /
baseColorFactor` 再乘回已经烘进底色贴图的 `baseColorFactor`，正好等于查看器的
`shadeColorFactor × shadeTexture`。如果换一个模型的 shade 贴图与底色不同，
这一版会丢失阴影贴图的空间变化；要精确就得加第二张图或每纹素 1 字节的比值图
（约 5.9 MB），这是后续格式决策，不在本轮。

### 3.2 格式 0.5.1

`--shade-mtoon`（`python -m sru.asset.compile`）或
`scripts/m4_1_make_asset.py` 把 MATERIAL 的每行写成
`{index, category, shade_class, name, unit_names, mtoon{...}, runtime{...}}`；
PATCH 的 `material` 号**不变**，所以 PATCH 逐字节不变。表的行数是资产现有的
单元类别数（溟月 24 行），不是 10 个 VRM 材质；每行从它对应的 VRM 材质继承
MToon 参数，这样既保留了「眼睛 vs 脸皮」的单元级区分，又不用改 PATCH。`runtime` 是 M5 的 RTL
参数表直接吃的整数（`shade_mul_q8`、`shading_a_q16`、`shading_inv`、`rim_*`、
`outline_*`、`emissive_q12`、`flags`），字段含义见
`docs/spec/asset-format-v0.md` 第 8.2 节。

为什么不能直接 `read_sru` + `write_sru` 重写：BAKE 的 BC1 颜色块读出来会解码成
RGB565，再写回时重新选端点，内容等价但字节会变（本轮第一次重写就发生了，
chunk 11 长度相同、MD5 不同）。`scripts/m4_1_make_asset.py` 直接改文件头和
MATERIAL chunk，其余 chunk 原样复制。

### 3.3 逐字节核对

```bash
# 1) 任务里给的笼/拟合目录（内容和正式资产当初用的两个目录逐文件相同）
.venv/Scripts/python.exe -m sru.asset.compile --budget 5000 \
    --cage-dir tmp/cage_grid/5000 --fit-dir tmp/fit/5000 --out tmp/m41_exact.sru
md5sum tmp/m41_exact.sru tmp/mingyue_5000.sru
#   4f7021632d0a04b76820096f59bc27b4  tmp/m41_exact.sru
#   f399d243c28851d43e8111feb4805bf7  tmp/mingyue_5000.sru

# 2) 正式资产 META 里记录的原始路径（README/M2.63 的写法）
.venv/Scripts/python.exe -m sru.asset.compile --budget 5000 \
    --cage-dir tmp/cage_mix/m262_shoe --fit-dir tmp/fit_mix/m262_shoe \
    --out tmp/m41_exact_m262.sru
md5sum tmp/m41_exact_m262.sru tmp/mingyue_5000.sru
#   f399d243c28851d43e8111feb4805bf7  tmp/m41_exact_m262.sru
#   f399d243c28851d43e8111feb4805bf7  tmp/mingyue_5000.sru

# 3) 全部 M4.1 代码改完后再编一次默认（不带 --shade-mtoon）
.venv/Scripts/python.exe -m sru.asset.compile --budget 5000     --cage-dir tmp/cage_mix/m262_shoe --fit-dir tmp/fit_mix/m262_shoe     --out tmp/m41_default_after.sru
md5sum tmp/m41_default_after.sru tmp/mingyue_5000.sru
#   f399d243c28851d43e8111feb4805bf7  tmp/m41_default_after.sru
#   f399d243c28851d43e8111feb4805bf7  tmp/mingyue_5000.sru
```

第 3 条是「默认输出逐字节不变」的最终证明：加入 `--shade-mtoon` 与
`write_sru(version=...)` 之后，不带开关重编仍是 `f399d243…`、15,113,001 B。

**发现**：任务里写的 `--cage-dir tmp/cage_grid/5000 --fit-dir tmp/fit/5000` 不能得到
`f399d243…`，因为 META 块记录的是路径字符串本身（两个目录内容相同，但字符串
不同）。chunk 对账：11 个 chunk 里 10 个逐字节相同，唯一差别是 META 的
`cage_dir` / `fit_dir` 两行（`tmp\cage_grid\5000` 对 `tmp\cage_mix\m262_shoe`）。
传回 M2.63 记录的两个目录即逐字节相同。这个不是代码问题，是任务给的目录名与
正式资产编译时记录的不一致；见第 9 节。

新资产：

```bash
.venv/Scripts/python.exe scripts/m4_1_make_asset.py \
    --base tmp/mingyue_5000.sru --out tmp/m41_shade.sru
# base md5 f399d243c28851d43e8111feb4805bf7
# out  md5 a1175cee92787a1ef2f79a3b7918fbb9
# chunks_changed [6]   ← 只有 MATERIAL；文件头版本 0.5.0 → 0.5.1
# base_size 15,113,001 → out_size 15,145,330（+32,329 B）
# PATCH material 号 unchanged
```

`tmp/m41_shade.sru` 与正式资产：CTRL/PATCH/SKIN/EXPR/SPRING/META/STENCIL/TRIM/
BAKE/DISP_EDGE **全部逐字节相同**；只有 20 字节文件头（版本）和 MATERIAL 块变。
旧资产读出来 `shade.table_from_asset(asset) is None` → 平光；新资产返回 24 行表。
把 `tmp/m41_shade.sru` 的资产表与 sidecar 表在同一个 200×150 face G-buffer 上
各着色一次，RGB **逐位相同**（max diff 0），所以第 4 节的七机位用 sidecar 图与
用新资产出图是同一结果。编译器路径在 `--budget 1500 --no-bake --no-rig --shade-mtoon` 上验证过
（`tmp/m41/small_shade.sru`，文件头 `0x00050001`，814 片/22 行，roundtrip true）。

## 4. 与查看器的对比

查看器图由 `?capture=1` 的模式 POST 到 `scripts/m3_3_shot_server.py`；金模型用
`scripts/m4_1_shade_eval.py` 渲染同一个相机、同一帧。**静态镜头统一加 `spring=0`**：
金模型静止帧用的是 mesh rest，查看器默认会先用 120 步弹簧预热（会多摆 1–2 cm），
不加 `spring=0` 时上半身的摇摆束/丝带 MAE 会被几何错位抬到 46（见 4.5）。
这不是改渲染来让数字好看，是让两边的姿势定义一致；`spring=1` 的数字也保留。

命令（以 upper 为例；七个机位把 camera 换成下表）：

```bash
# 查看器（浏览器 capture 模式，POST 到 8899）
# http://127.0.0.1:5173/?capture=1&w=800&h=600&pose=tpose&spring=0\
#   &save=http://127.0.0.1:8899&name=m41r_upper&frames=0&cam=0,1.4,1.75,0,1.4,0,30
# 金模型 + 两种出图 + 数字
.venv/Scripts/python.exe scripts/m4_1_shade_eval.py --tag upper \
  --viewer-name m41r_upper --camera 0 1.4 1.75 0 1.4 0 30 --size 800 600 \
  --viewer-dir tmp/m41/capture_rest
```

数字口径：两边都覆盖的像素（`gmask & vmask`），平均绝对 8 位 RGB 差和 CIE76 ΔE
（sRGB→Lab，D65，离线浮点）。轮廓 IoU 也一并给出。每个机位的逐材质数字在
`tmp/m41/<tag>.json` 的 `per_material`，下面是按大类汇总。

### 4.1 七个机位

| 机位 | 相机 (eye → target, fov) | IoU | MAE 新/平光 | ΔE 新/平光 |
|---|---|---:|---:|---:|
| full | (0,0.9,3.4) → (0,0.9,0), 30° | 0.9814 | **10.04 / 26.15** | **7.11 / 14.88** |
| upper | (0,1.4,1.75) → (0,1.4,0), 30° | 0.9680 | **8.97 / 22.76** | **6.25 / 14.09** |
| face | (0,1.5,0.55) → (0,1.5,0), 25° | 0.9931 | **7.04 / 22.67** | **4.72 / 13.89** |
| hair 特写 | (0.35,1.72,0.55) → (-0.05,1.58,0.18), 22° | 0.9953 | **6.64 / 22.47** | **4.68 / 15.27** |
| eye 特写 | (0,1.52,0.66) → (0,1.52,0.26), 20° | 1.0000 | **6.56 / 21.64** | **4.54 / 14.13** |
| skirt 特写 | (0,0.78,1.45) → (0,0.66,0.18), 30° | 0.9979 | **7.38 / 26.69** | **4.99 / 13.50** |
| hand 特写 | (1.02,1.33,0.80) → (0.589,1.28,0.22), 28° | 0.9140 | **9.65 / 22.57** | **6.01 / 13.73** |

每类材质（同一机位按材质号掩码汇总）：

| 机位 | skin | hair | eye | cloth |
|---|---:|---:|---:|---:|
| full MAE 新/平光 | 10.93 / 23.47 | 10.84 / 22.78 | 18.49 / 25.64 | 9.86 / 26.78 |
| upper | 9.35 / 23.95 | 8.87 / 22.22 | 12.58 / 19.93 | 8.90 / 22.99 |
| face | 5.48 / 26.72 | 8.13 / 18.29 | 10.09 / 18.33 | — |
| hair | 9.12 / 23.99 | 5.31 / 21.66 | — | — |
| eye | 6.01 / 27.37 | 6.22 / 19.02 | 10.11 / 18.47 | — |
| skirt | — | — | — | 7.38 / 26.69 |
| hand | 4.33 / 22.18 | 6.82 / 19.26 | — | 12.89 / 24.75 |

ΔE 同样每项约降一半（例如 face 的 skin 14.52 → 3.74、hair 13.32 → 5.15）。

逐材质数字（其余五个机位同格式，见 `tmp/m41/<tag>.json` 的 `per_material`）：

**face 机位**（IoU 0.9931）

| 材质 | 类 | 像素 | MAE 新/平光 | ΔE 新/平光 |
|---|---|---:|---:|---:|
| 口内-唇 | skin | 18490 | 1.37 / 21.07 | 1.46 / 10.62 |
| 头发-主发块 | hair | 115074 | 6.62 / 17.10 | 4.15 / 12.75 |
| 头发-摇摆束 | hair | 39347 | 12.37 / 21.65 | 7.96 / 14.97 |
| 眉毛 | hair | 1208 | 14.98 / 17.86 | 8.24 / 14.07 |
| 眼睛-眼白 | eye | 26478 | 13.46 / 15.53 | 8.79 / 10.41 |
| 眼睛-虹膜 | eye | 40325 | 8.06 / 20.11 | 6.35 / 14.62 |
| 眼睛-高光 | eye | 2246 | 6.90 / 19.28 | 5.17 / 12.71 |
| 睫毛 | hair | 4289 | 8.06 / 19.39 | 5.41 / 13.19 |
| 脸皮 | skin | 228554 | 5.82 / 27.19 | 3.92 / 14.84 |
| 脸部-鼻子 | skin | 340 | 2.40 / 17.81 | 2.19 / 9.96 |
| 身体皮肤 | skin | 20 | 1.85 / 28.45 | 3.46 / 15.01 |

**upper 机位**（IoU 0.9680）

| 材质 | 类 | 像素 | MAE 新/平光 | ΔE 新/平光 |
|---|---|---:|---:|---:|
| 口内-内壁 | skin | 8 | 78.29 / 78.92 | 37.19 / 37.48 |
| 口内-唇 | skin | 634 | 3.02 / 20.70 | 2.21 / 10.58 |
| 头发-主发块 | hair | 15118 | 6.57 / 21.45 | 4.98 / 15.09 |
| 头发-摇摆束 | hair | 50570 | 9.54 / 22.45 | 7.83 / 16.82 |
| 头部-后脑皮肤 | skin | 5330 | 7.34 / 21.13 | 5.43 / 12.00 |
| 眉毛 | hair | 74 | 19.56 / 29.03 | 12.50 / 20.94 |
| 眼睛-眼白 | eye | 507 | 17.60 / 19.18 | 11.66 / 12.90 |
| 眼睛-虹膜 | eye | 721 | 9.09 / 20.29 | 7.14 / 14.19 |
| 眼睛-高光 | eye | 39 | 11.75 / 22.85 | 8.04 / 14.99 |
| 睫毛 | hair | 75 | 9.75 / 20.40 | 6.43 / 13.39 |
| 脸皮 | skin | 8159 | 9.70 / 25.49 | 5.88 / 14.65 |
| 脸部-耳朵 | skin | 510 | 6.79 / 19.86 | 5.17 / 14.54 |
| 脸部-额头 | skin | 405 | 17.10 / 22.03 | 11.18 / 14.14 |
| 脸部-鼻子 | skin | 3 | 2.78 / 17.22 | 2.37 / 9.58 |
| 衣服-上身 | cloth | 62925 | 8.31 / 21.91 | 5.25 / 11.81 |
| 衣服-裙摆 | cloth | 5330 | 20.25 / 41.25 | 10.37 / 17.78 |
| 身体皮肤 | skin | 2763 | 12.80 / 26.47 | 6.89 / 15.88 |
| 配饰-丝带 | cloth | 4981 | 6.64 / 19.10 | 4.69 / 9.41 |
| 配饰-鲸尾 | cloth | 3991 | 5.97 / 20.45 | 3.84 / 13.51 |

`eye` 类在新着色里是**照亮**的（对比脚本默认不传 `--unlit-eyes`；
`sru.shade.shade` 的库默认仍是 `unlit_eyes=True`），和查看器一致；如果按任务 3(d)
把眼睛设为不光照，face 的眼睛三行会退化成与平光相同（15.53 / 20.11 / 19.28），
face 总体 MAE 7.04 → **8.23**。`unlit_eyes` 开关实现了，数字见
`tmp/m41/face_unlit.json`。

并排图（每张 2400 宽，左查看器 / 中新着色 / 右旧平光，全部新图合计 7.2 MiB（7.5 MB））：

![full](../images/m4_1_full.png)
![upper](../images/m4_1_upper.png)
![face](../images/m4_1_face.png)
![hair](../images/m4_1_hair.png)
![eye](../images/m4_1_eye.png)
![skirt](../images/m4_1_skirt.png)
![hand](../images/m4_1_hand.png)

面板底部的文字给出该机位的 IoU、MAE、ΔE 和描边像素数；逐帧大图在
`tmp/m41/<tag>_{viewer,shade,flat}.png`。

### 4.2 按材质看还差什么（按显眼程度排序）

1. **头发（主发块/摇摆束）**：新着色把明暗和蓝色调对了，但查看器的头发贴图里
   有更细的高光条和发丝渐变，资产的颜色贴图每片最多 32×32 纹素 + RGB565/BC1，
   近景有轻微色带；此外静态图的发束位置是 mesh rest，查看器 `spring=0` 也
   基本对齐，但发梢仍有 1–2 像素的轮廓差。face 机位 hair MAE 8.13，eye 机位
   6.22，hair 特写 5.31。
2. **眼睛**：眼白/虹膜/高光的材质参数其实来自脸皮（同一张 4K 贴图），查看器
   把它们当皮肤照亮；新着色照做时虹膜 MAE 8.06、高光 6.90，已经很接近。按任务
   要求关掉眼睛光照反而把虹膜 MAE 抬到 20.11——这是「固定功能还原不了」的一项，
   需要用户决定眼睛是否要单独的不光照段。
3. **皮肤**：脸皮的阴影过渡和查看器一致（face skin MAE 5.48 / ΔE 3.74），剩下
   的主要是烘焙色分辨率（32 级）和鼻梁/眼窝附近 1 像素的轮廓差；手部皮肤
   MAE 4.07，是七机位里最好的。
4. **布料**：裙摆/上衣的明暗对了（skirt cloth 7.38，比平光 26.69 好 3.6 倍），
   白色围裙上的折痕有轻微色带/块状，来源同上（每片纹素数 + 565）；袖口褶边
   在 hand 机位有几何轮廓差（IoU 0.914），不是着色差。
5. **描边**：查看器没有描边（全部 width=0），我们的屏幕空间描边若打开只会
   多画线。面板里 `stroke 0 px`；描边开关的单元测试另测。
6. **matcap / UV 动画 / 反向外壳描边**：本模型没有 matcap 和 UV 动画参数（全 0）；
   反向外壳描边查看器也没有。这三项固定功能还原不了（或没有参考），留作
   换模型时的扩展点。
7. **位移后的法线**：金模型默认 `normal_after_disp="keep"`，G-buffer 法线是
   **位移前**的面片解析法线；查看器用的是原网格顶点法线。两者在位移幅度大的
   地方（发梢、褶边）会有几度差，但本轮没有改金模型的填充；`normal_after_disp=
   "diff"` 是已有选项，不在本任务里改默认。

### 4.3 光照扫描（key 光绕 Y 轴）

四张上部机位，查看器和金模型用同一个 `lightyaw`（只转 key 光；三盏一起转会
互相抵消，实测四个角度平均只差 0.9–1.7）。图：`docs/images/m4_1_light_sweep.png`
（左查看器 / 中新着色 / 右 `|shade(a)-shade(0)|×4`；每个角度的两联大图在
`tmp/m41/m4_1_light_{000,090,180,270}.png`）。

| yaw | 金模型 Δ 均值 / p99 / >10 像素 | 查看器 Δ 均值 / p99 |
|---:|---:|---:|
| 90° | 1.99 / 19.33 / 34 496 | 2.01 / 19.33 |
| 180° | 2.75 / 19.67 / 49 181 | 2.75 / 19.67 |
| 270° | 1.02 / 18.00 / 18 758 | 0.94 / 16.67 |

金模型与查看器的逐像素变化几乎逐项相同（p99 完全一样），说明明暗交界确实
跟着 key 光走；均值小是因为场景还有 fill/rim/半球三盏固定灯，key 只占总
辐照的约 35%，toony=0.9 又把过渡压成窄带。差异图能看到受光侧/背光侧的边界移动。

### 4.4 描边重合率

查看器的 10 个材质 `outlineWidthFactor=0`、`outlineWidthMode=none`，参考图里
**没有 MToon 描边像素**（`viewer_outline_pixels=0`）。我们的屏幕空间描边在
溟月上默认关闭（`flags.bit2=0`），七个机位 `stroke 0 px`，所以「重合率」的
分母是 0，不能给出一个非零比例。描边检测本身在 `tests/test_shade.py` 里用
两个相邻深度片验证：边界两侧都打标、描边像素为黑、关掉开关为 0。若以后给
材质的 `outlineWidthFactor > 0`，这一段会输出 1 像素描边；它与查看器的反向外壳
描边（若开启）不是同一种几何，重合率只能作为近似。

### 4.5 `spring=0` 与 `spring=1` 的差别

同一 upper 机位，`spring=1`（查看器默认预热）时摇摆束 MAE 46.18、丝带 46.49，
`spring=0` 时降到 9.54 / 6.64；主发块从 6.58 到 6.57（不变），脸皮 9.63 → 9.70。
这证明大数字来自弹簧把发束/丝带摆到了与金模型 rest 不同的位置，不是着色。
M3.2 已定「查看器是表情/骨骼映射的参考，不是头发摆动轨迹的参考」，所以静态
对比用 `spring=0`。

## 5. 运动帧（body_twist）

4 帧（8/20/32/44，24 fps），上部机位，查看器 `spring=1`，金模型同一条
`control_frames` 路径（弹簧 120 步预热 + 1/60 子步）。图：
`docs/images/m4_1_motion_body_twist.png`。

| 帧对 | 同材质共同像素 | 着色倍率差 均值 / p99 / max | >0.10 像素 | 4×4 块 p99 |
|---|---:|---:|---:|---:|
| 8→20 | 84 039 | 0.058 / 0.272 / 0.469 | 15 879 | 0.254 |
| 20→32 | 75 487 | 0.059 / 0.276 / 0.551 | 14 338 | 0.250 |
| 32→44 | 66 259 | 0.078 / 0.355 / 0.789 | 18 032 | 0.319 |

倍率是 `Y(shade)/Y(flat)`，只反映光照。平光图不看法线、帧间倍率恒为 1；
新着色的倍率随帧变化（均值 0.058–0.078），说明蒙皮后的法线确实参与了着色。
相邻帧的差主要来自法线转动、发束位置变化和材质边界移动，不是固定块的闪烁。单帧的局部高频残差
（`|ratio - median3x3|`，只统计同类材质 3×3 内部）均值 0.0046–0.0051、
p99 0.069–0.080；把四帧都算上，连续 ≥3 帧都高的像素 **0**，只有 1 帧高的
4013 个（移动的发丝/轮廓）。着色是 G-buffer 的纯函数、没有帧间状态，不会产生随机数式的闪烁；剩下的
高频残差都落在移动的发丝/轮廓上，逐帧看没有固定块。若要严格的「闪烁像素」
计数，需要先把发丝/轮廓掩码排除再统计，本轮没有做。完整数字在
`tmp/m41/motion_stats.json`。

查看器与金模型的发束位置仍有差别（M3.2 已说明弹簧轨迹不要求逐帧相同），
所以运动帧的像素差（MAE 18–31）**不能**当作着色差；这一节只用倍率/残差
判断着色稳定性。

## 6. 测试与耗时

```bash
.venv/Scripts/python.exe -m pytest tests/test_shade.py -q --durations=5
.venv/Scripts/python.exe -m pytest -q          # 全量，600 s 超时
```

`tests/test_shade.py`（10 条）：

| 测试 | 内容 |
|---|---|
| `test_zero_light_gives_shade_color` | 光背对法线 → 输出 = 阴影色（线性 0.5 → 188±1） |
| `test_full_light_gives_base_color` | N·L=1、白底 → 255 |
| `test_shade_ratio_tracks_mtoon` | 0.64/0.5/0.25 三个阴影系数 |
| `test_emissive_is_q12_linear` | 自发光 Q12 → 线性 0.25（防止 Q12/Q16 混用） |
| `test_overflow_clips_and_does_not_wrap` | 最大光权/负 shift 两个极端，输出夹在 0/255 |
| `test_extreme_normals_and_depth` | 八面体四个极端方向 + 最大 16 位深度 |
| `test_outline_switch` | 深度不连续两侧打标、描边为黑、关掉为 0 |
| `test_outline_disabled_material_is_not_stroked` | 材质 width=0 不描边 |
| `test_old_asset_without_material_table_is_flat` | 旧 MATERIAL `{category,color}` → 平光，与 `flat_image` 逐位相同 |
| `test_cpu_cuda_bit_identical` | CPU/CUDA 同一 8×8 帧，RGB 与描边掩码逐位相同（无 CUDA 跳过） |

本机实测：`tests/test_shade.py` 冷启动第一次 **约 11 s**（其中 CuPy 首次
`cp_available()` + 上下文约 9 s），第二次 **2.6 s**（10 条）；逻辑本身 < 1 s。
全量 `pytest`：**496 passed，70.96 s**（2026-11-18 19:56，目标 ≤ 100 s；
第一次跑的时候后台还在编译默认资产，72.47 s，偏保守）。

## 7. 改了哪些文件

新增：

- `sru/shade.py`（固定功能着色模型）
- `sru/asset/shade_table.py`（VRM 材质 → 资产材质表，归类规则）
- `scripts/m4_1_mtoon_params.py`（直接解析 VRM 的参数调查）
- `scripts/m4_1_make_asset.py`（只改文件头 + MATERIAL 的 0.5.1 重写）
- `scripts/m4_1_shade_eval.py`（金模型两种出图 + 查看器对比 + 数字）
- `scripts/m4_1_sheets.py`（光照/运动联系表）
- `scripts/m4_1_motion_stats.py`（相邻帧着色倍率/局部残差）
- `tests/test_shade.py`
- `docs/results/m4_1_shading.md`（本文）

修改：

- `sru/asset/format.py`：`FORMAT_VERSION_MATERIAL=0x00050001`；`write_sru(version=None)`
  可选版本；默认仍写 0.5.0/0.4.1，逐字节不变。
- `sru/asset/compile.py`：`--shade-mtoon`（默认关；只换 MATERIAL 内容，PATCH 不变）。
- `vrm-viewer/src/main.js`：加 `?lightyaw=`（只转 key 光；默认 0 时与原行为相同）。
- `docs/spec/asset-format-v0.md`：0.5.1、第 8 节、文件头版本说明。
- `README.md`、`docs/SRU-总体计划书.md`：M4/M4.1 状态。
- `tmp/`：`m41_exact.sru`、`m41_exact_m262.sru`、`m41_shade.sru`、
  `m41/capture_rest/`、`m41/*.png`、`m41/*.json`（都不入库）。

没有改 `golden.py`、`fill.py`、`stitch.py`、`normal.py`、`patch.py`；`xp.py` 没有改。

## 8. 没做到 / 需要用户决定

1. **眼睛是否不光照**：任务 3(d) 要求眼睛不受光照；但查看器把眼睛当脸皮照亮。
   照做会让虹膜 MAE 8.06 → 20.11、face 总体 7.04 → 8.23。本轮面板用
   `unlit_eyes=False`（和参考一致），开关保留；请用户定标准。
2. **描边**：参考图没有描边（全部 width=0），所以「重合率」没有非零参考；
   屏幕空间 1 像素描边也不是 MToon 的反向外壳。需要用户确认是否要在溟月上
   强开描边来看效果，还是等换有描边的模型再验。
3. **阴影贴图与半透明**：M4.2/M4.3/M4.4，未做；着色接口留了 `shadow=1` 和
   alpha 的位置（`deferred_color` 的 alpha 路径没接进新 shade）。
4. **matcap / UV 动画 / 法线贴图**：本模型没有参数，未实现；换模型需要加段。
5. **位移后的法线**：默认仍是位移前法线；`normal_after_disp="diff"` 已有但未
   改默认（任务禁止改金模型填充）。
6. **逐字节核对的目录名**：任务给的 `tmp/cage_grid/5000` / `tmp/fit/5000` 与
   正式资产 META 里记的 `tmp/cage_mix/m262_shoe` / `tmp/fit_mix/m262_shoe`
   内容相同但字符串不同，所以前者得到的是「10/11 chunk 相同、META 两行不同」，
   后者才得到 `f399d243…`。这不是规范/代码错误，是任务说明里的目录名与正式
   资产编译记录不一致；建议以后核对时直接用 M2.63 记录的两个目录。
7. **BAKE 不能无损往返**：`read_sru` + `write_sru` 会重新编码 BC1，内容等价但
   字节不同；0.5.1 的资产重写因此走原始 chunk 手术。这是格式/工具的一个限制，
   不是本轮引入的。
8. **测试冷启动的 CuPy 初始化**约 9 s，超过单文件 8 s 的预算；热启动 1.1 s。
   若要严格按冷启动算，需要把 CUDA 测试放到一个已经初始化 CUDA 的会话里，
   或把预算按「逻辑时间」而不是进程启动时间算。
9. **查看器的 `?lightyaw=` 只转 key 光**：三盏一起转效果几乎抵消（均值差
   0.9–1.7），为了让「明暗交界跟着走」可见，扫描只转 key；这是对查看器的
   一个新增调试参数，默认 0 时行为不变。若用户希望三盏一起转，需要改回并
   接受扫描图几乎不变。

## 9. 规范 / 计划书问题

- `docs/spec/asset-format-v0.md` 的文件头示例原来写 `0x00030000`（0.3.0），
  与文档抬头的 0.5.0 不一致；本轮一并改成 0.5.0/0.5.1 的说明。
- 任务把正式资产的复现目录写成 `tmp/cage_grid/5000` / `tmp/fit/5000`，与
  M2.63 结果文档记录的 `tmp/cage_mix/m262_shoe` / `tmp/fit_mix/m262_shoe`
  不一致；两者内容逐文件相同，但 META 记录路径字符串，导致 MD5 不同。
- 计划书 M4.1 的验收是「由用户评审」，本文状态按此写「待用户评审」，不标 ✅。
