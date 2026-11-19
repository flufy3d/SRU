# M4.4 半透明（贴图 alpha 的随机覆盖）

状态：**实现与数字完成，待用户看图验收**（2026-11-19）。没有切换分支、没有 commit。
`docs/spec/asset-format-v0.md` 升到 **0.5.2**；不带新开关的默认编译输出逐字节不变
（见第 4.5 节）。溟月的正式资产上没有 alpha 部件（第 1 节），所以验收对象是一个
程序生成的 MASK / BLEND 测试资产；外部 CC0 模型 Vita 已下载并清点，但仓库现有的
编译入口编不了它（第 1.4 节）。

## 0. 一句话结论

溟月 8 张贴图的 alpha **全部是 255**、10 个材质全是 OPAQUE，查看器在 OPAQUE 下也
把 alpha 强制成 1，所以 M4.4 在溟月上**没有验收对象**；在合成的 MASK/BLEND 资产上，
逐片段的 `alpha 与 8×8 Bayer 阈值比较` 让 alpha=0.5 的区域覆盖率 **0.50005**
（2×2 / 4×4 块平均与理想 50% 混合的误差 **0.00**，1× 噪点 MAE **40.2/255**），
静止画面两帧 **0** 个翻转像素，相机绕行 8 帧的翻转：均匀 BLEND **0%**、
平滑渐变 **0.45%**、MASK 圆边 **5.9%**，高频 4–8 纹素镂空最差 **11–23%**
（同区域忽略 alpha 的几何翻转 ≤0.01%）；带 alpha 的部件在灰板上投出的影子
透光率均值 **0.775 对 0.699**（忽略 alpha），镂空处投出对应的花纹影子。

## 1. 调查：溟月到底有没有 alpha 部件

### 1.1 贴图的 alpha 通道

命令（直接读 VRM 的 GLB，不凭记忆）：

```bash
.venv/Scripts/python.exe -c "... load_vrm('../deepseek-chan-vrm/DeepSeek-chan.vrm') ..."
```

| 贴图 | 格式 | 尺寸 | alpha 通道 | alpha<255 的纹素 | 比例 |
|---:|---|---:|---|---:|---:|
| 0 | JPEG RGB | 4096² | 无 | 0 / 16 777 216 | 0 |
| 1 | JPEG RGB | 4096² | 无 | 0 / 16 777 216 | 0 |
| 2 | JPEG RGB | 4096² | 无 | 0 / 16 777 216 | 0 |
| 3 | PNG RGB | 4096² | 无（解码成 RGBA 后全 255） | 0 / 16 777 216 | 0 |
| 4 | JPEG RGB | 4096² | 无 | 0 / 16 777 216 | 0 |
| 5 | JPEG RGB | 4096² | 无 | 0 / 16 777 216 | 0 |
| 6 | PNG RGBA | 1024² | 有，全 255 | 0 / 1 048 576 | 0 |
| 7 | PNG RGBA | 1024² | 有，全 255 | 0 / 1 048 576 | 0 |

**全部 8 张、每个纹素的 alpha 都是 255**（不是「大部分 255」：`np.unique` 只有
255 一个值）。所以「alpha<255 的纹素分布在哪些材质 / UV 区域」这一项没有可列的
分布：8 张全部为 0，所有材质的 UV 区域都是全不透明。`docs/results/m2_1_vrm_inventory.md` 第 6 节末尾那句「贴图 alpha 仅
部分 PNG 含非平凡 alpha」**是错的**，以本节实测为准；M2.1 的「带 alpha」列本身是
「否」，与该句自相矛盾。

资产 BAKE 块（`tmp/m41_shade.sru`，format 0.5.1）：16 128 片、11 826 198 个
alpha 纹素，**全部 255**；`bake_flags` 的 alpha 常数位 16 128/16 128 全置。
所以连「片外覆盖」造成的 0 都没有（溟月的烘焙 alpha 常量是 255）。

### 1.2 查看器在 OPAQUE 下是否忽略 alpha

三条源码证据（three-vrm 3.5.5 / three.js 0.187，`vrm-viewer/node_modules/`）：

1. `three/examples/jsm/loaders/GLTFLoader.js` 第 3751–3769 行：`alphaMode` 默认
   `OPAQUE`；`BLEND` 才 `materialParams.transparent = true` 且 `depthWrite=false`；
   `MASK` 才设 `alphaTest = alphaCutoff ?? 0.5`；OPAQUE 两者都不设。
2. `three/build/three.module.js` 第 6715 行：不透明材质才加 `#define OPAQUE`；
   MToon 片元着色器（three-vrm 第 3317 行）末尾有
   `#ifdef OPAQUE diffuseColor.a = 1.0; #endif`。
3. 因此 OPAQUE 下**贴图 alpha 不参与任何输出**（既不 discard 也不混合）。
   three-vrm 的 `MToonMaterialLoaderPlugin` 只把 `VRMC_materials_mtoon` 的参数
   挂到 GLTFLoader 建好的材质上，不覆盖 alphaMode 的处理。

结论：**是的，OPAQUE 下查看器完全忽略 alpha**；MASK 是 `alpha<cutoff` 直接丢弃；
BLEND 是真混合（排序 + 不做深度写）。我们的 M4.4 只近似后两者。

### 1.3 溟月有没有「本该半透明」的部件

有，但它们都是**几何或画进贴图的颜色**，不是 alpha：

| 部件 | 资产里的单元类别（材质行） | 表现方式 |
|---|---|---|
| 睫毛 | `睫毛`（hair，2 个单元 xneg/xpos） | 独立几何，实心发片 |
| 眉毛 | `眉毛`（hair，2 个单元） | 独立几何，实心 |
| 眼睛高光 | `眼睛-高光`（eye，2 个单元） | 独立几何 + 眼睛贴图里画的高光 |
| 发梢/发束 | `头发-主发块` + 57 条 `头发-摇摆束` | 实心发片几何，没有透明卡 |
| 蕾丝/褶边 | `衣服-上身`、`衣服-下身/裙摆`、`配饰-丝带` | 建模出的褶边和镂空几何 |
| 眼白/虹膜/眼线 | `眼睛-眼白`、`眼睛-虹膜`（eye） | 几何 + 贴图颜色，alpha=255 |

资产 24 行材质里 alpha_mode 全缺（0.5.1 没有这个键），但 10 个 VRM 材质全是
OPAQUE、所有贴图 alpha=255，所以按哪一边都是全不透明。**溟月没有任何带 alpha 的
部件，也没有因 alpha 产生的边缘**。M4.4 在她身上无法验收「带 alpha 的部件边缘
无明显噪点闪烁」。

### 1.4 测试模型：外部 CC0 模型清点 + 为什么最终用合成资产

**下载**（只放在仓库外，未提交）：

- 文件 `D:/Projects/models-public/vroid-cc0-vita/Vita.vrm`
- 来源 <https://raw.githubusercontent.com/madjin/vrm-samples/master/vroid/beta/Vita.vrm>
  （VRoid β 版 AvatarSample_3 的 VRM 1.0 转换，VRoid 官方 CC0；
  <https://vroid.pixiv.help/hc/en-us/articles/4402614652569>；
  <https://creativecommons.org/publicdomain/zero/1.0/>）
- 查阅/下载日期 **2026-11-19**；大小 14 359 044 B；
  SHA-256 `f2bf78f28a24e2f75f5ca0b6c3b646654c394e4b03592dfaa0d0633ef0972b4d`
  （与第三方 Dusk Docs 记录的 Vita 源文件哈希一致）。

清点结果（`sru.asset.vrm.load_vrm`）：16 个材质、28 张贴图，**6 个 BLEND**
（眼线、睫毛、眉毛、眼睛高光、眼部附加、后发）、**7 个 MASK**（虹膜、身体皮肤、上衣、鞋、
三束头发）、3 个 OPAQUE；贴图里 10 张有 alpha<255（材质实际用到的：眼线 94.7%、睫毛
99.5%、眉毛 96.7%、虹膜 81.9%、高光 99.5%、眼部附加 95.8%、后发 51.4%、
上衣 79.0%、鞋 45.2%）。从 alpha 语义看它是理想的测试模型。

**为什么没有用它出图**：仓库现有的编译入口只有两条——
`python -m sru.asset.compile` 吃 `tmp/cage_grid/<budget>` 的**人工/离线建好的控制笼**
（溟月的笼是 M2.3 用 Blender + 四边化流程建的），`sru.asset.generic` 只吃**单材质
OBJ + 一张贴图**。Vita 是 VRM 0.x（`VRM` 扩展而不是 `VRMC_vrm`），没有笼，也没有
VRM 1.0 的 humanoid 表；要在本轮 4 小时内给它建 16 个材质的笼、做 0.x 材质映射，
不现实。按任务给的兜底条款（「只有确实找不到可用模型时，才用程序生成的测试
资产」），本轮用 `sru.asset.alpha_demo` 生成 6×2 面片 + 灰板的资产做数值验收；
Vita 的清点结果用来确认 alphaMode/cutoff/BLEND 的语义与溟月确实没有 alpha。
**这不等于「找不到带 alpha 的模型」——模型找到了，是编译入口不支持它**。这一点
列进第 6 节请用户定。

## 2. 设计（先写再动手）

### 2.1 资产侧：alpha 存几位、放哪里

BAKE 块从 0.3.0 起就有 `alpha_bits=8` 和每纹素的 `alpha[Lc*Lc]`，但 0.5.1 以前
**只有 OPAQUE 才写常数 255，非 OPAQUE 写的是「几何命中 mask」**（
`bake.py` 旧代码：`a16 = where(hit16[p],255,0)`），贴图 alpha 根本没进资产。
M4.4 改成：

- OPAQUE：仍写常数 255（字节与 0.5.1 逐位相同）；
- MASK / BLEND：`alpha = 贴图 alpha（双线性）× 片内覆盖`，1 B/纹素；整片 255
  时按常数片省略；
- 材质表 `runtime` 增加 `alpha_mode`（0/1/2）和 `alpha_cutoff_q8`（0..256）。

位宽量化（同一块 64² 测试片，逐像素比较 8 位结果；BLEND 均匀 0.5）：

| 每纹素 | 均匀 0.5 的覆盖率 | 均匀 0.5 的 MAE | 渐变 MAE | 镂空 MAE | 存储（非常数片） | 结论 |
|---:|---:|---:|---:|---:|---:|---|
| 1 位（镂空） | **1.000**（阈值后变全不透） | 40.15 | 24.77 | 19.45 | 1/8 B | 只够 MASK；BLEND 不可用 |
| 4 位 | 0.532（+3.2 pt） | 2.56 | 1.18 | 1.30 | 1/2 B | 省一半，渐变有 16 级台阶 |
| **8 位（选）** | **0.500** | **0** | **0** | **0** | **1 B** | 与既有 `alpha_bits=8` 一致 |

1 位把 0.5 直接推到 1.0（全不透），渐变/镂空的覆盖率虽然碰巧接近 0.5，但空间
位置全错（MAE 20–25）。4 位的平均覆盖偏差 3.2 个百分点、逐像素 2.6/255；在
2×2/4×4 平均后仍会看到 16 级的台阶。8 位让 8×8 有序抖动的每个阈值都能用上，
2×2 平均精确（4.2 节），选 8 位。

示例资产 36 片 / 64²：全部存要 147 456 B，实际 **40 960 B**（10 个非常数片），
省 72%；溟月 16 128 片全常数，**0 B**。格式版本 **0.5.2**（0.5.1 只加 MATERIAL
JSON 内容，块布局不变），旧资产缺 `alpha_mode` 时按 OPAQUE，输出逐位不变。

### 2.2 渲染侧：alpha 从哪里来、阈值怎么定

填充单元现有的接口只有一路「可选标量」`prep.va`（逐顶点，`alpha_map` 的旧路径，
M2.5 用来做裁剪），逐片段拿不到贴图。M4.4 加一个**默认关闭**的
`alpha_test` 入口（`fill.prepare` / `golden.render_stencil` 各多一个关键字）：

- `alpha_test = {map (P,S,S) 0..255, mode (P,), cutoff (P,), space}`；
- `fill._fill_quads` 在算出每片段的 `(patch,u,v)` 后，直接按 (patch,u,v) 双线性
  查 alpha（`_sample_alpha_frag`，与颜色同一个取样约定），不经过 G-buffer；
- 逐像素判定：
  - OPAQUE：全留（不查 alpha，与 M4.1 完全一样）；
  - MASK：`alpha8 >= cutoff_q8`（cutoff 0.5 → 128，边界 127 丢、128 留）；
  - BLEND：`alpha8 > Bayer8[(y&7),(x&7)]`（阈值 2..254，8×8 有序抖动）；
- `alpha_test=None`（默认）时这条分支完全不执行，旧的顶点裁剪路径也没动。

**为什么用逐片段查表而不是逐顶点**：4 纹素（约 4/64 片 = 6%）的镂空在逐顶点
（切分间距约 4 像素）下会被低通掉；逐片段查表能看到 1 个纹素的边，代价是一次
双线性取样（4 读 + 6 乘 + 3 加）。它是「按 (patch,u,v) 查贴图」，不是给填充加
通用属性插值器；输入仍是切分网格上的微四边形和缝合扇形。

**抖动方案**：8×8 Bayer（64 个阈值，Q8 = 4B+2），**屏幕空间固定**，不随帧变化，
不做时间累积（没有 TAA）。对照实现了一个参数域版本（UV 空间，图案跟着表面走）：

| 相机绕行 8 帧，相邻帧翻转像素比例（>12/255） | 屏幕空间（选） | UV 空间 | 同区域忽略 alpha |
|---|---:|---:|---:|
| BLEND 均匀 0.5 | **0.00%** | 21.5% | 0.00% |
| BLEND 平滑渐变 | **0.45%** | 14.3% | 0.00% |
| BLEND 8 纹素镂空 | **11.18%** | 22.1% | 0.01% |
| MASK 圆边 | 5.91% | 5.91% | 0.05% |
| MASK 4 纹素镂空 | 22.57% | 22.57% | 0.00% |
| OPAQUE 对照片 | 0.00% | 0.00% | 2.41%（整帧几何） |

屏幕空间在均匀/渐变 BLEND 上明显更好（图案不动，物体从下面滑过）；UV 空间让
图案跟着表面走，静止画面也稳定，但相机一动每个屏幕像素都在换图案。MASK 两列
没有抖动，两者相同；它的翻转是镂空纹理随几何移动，不是抖动噪点。结论：**选
屏幕空间 8×8 Bayer**，4×4 会在 2×2 块内只剩 4 个阈值、均匀 0.5 的 2×2 平均不再
精确，8×8 正好让每个 2×2 块都有两个低/两个高阈值。**没有选蓝噪声**：64×64 的
蓝噪声表（4 KB）频谱更好、没有 Bayer 的规则网格感，但它不保证 2×2/4×4 块平均
精确，而且同样不做时间累积时 1× 仍是二值噪点；本轮只把 Bayer 做成可选 8×8，
蓝噪声留作后续（需要一张 4 KB 的表和一次查表，硬件代价与 Bayer 相同）。

**与查看器真混合的差别**：查看器 BLEND 是排序后的逐像素颜色混合（`src*a +
dst*(1-a)`，不写深度）；我们是「保留/丢弃」的随机覆盖，没有排序、没有半透明
写入，颜色要么是前景要么是背景。差别在：1) 1× 看有 8×8 抖动噪点（均匀 0.5 的
MAE 40/255），2×2 平均后与真混合的误差 0（见 4.2）；2) 多层 BLEND 重叠时我们
只保留最近的一层（Z 缓冲裁决），真混合会把几层颜色叠起来；3) 细于 1 像素的
BLEND 边会被随机丢掉一部分像素。这些都在第 6 节列为限制。

### 2.3 阴影侧：贴图 alpha × 材质阴影不透明度

M4.3 的接口是「每片的 `patch_alpha`」；M4.4 把它换成**每个光源子样本**的
`贴图 alpha × shadow_alpha_q8`：`sru/dsm.py::_layers_per_cell` 现在按每个写入的
`(patch,u,v)` 查 alpha（`sample_patch_map_q8`，u/v 取 G-buffer 同一约定），
再乘材质的 `shadow_alpha_q8`（头发 0.85）。光源通道的填充、分桶、压缩、查询
都没改，也没有给填充单元加 alpha 测试（否则 MASK 的洞会连影子一起消失）。
`alpha_map=None` 时逐位不变；溟月的 alpha 全 255，乘法结果仍是原值。

### 2.4 硬件代价（按代码数）

| 项 | 代价 |
|---|---|
| 每片段（只在 MASK/BLEND 片） | alpha 双线性：4 次读 + 6 乘 + 3 加 + 2 移位；1 次比较（BLEND 再加 2 次 AND + 1 次 8×8 表索引） |
| 贴图存储 | 1 B/纹素（8 位），常数片 0；示例 36 片 40 960 B；溟月 0 B |
| 填充吞吐（软件实测） | 800×400 的同一帧：不开 alpha 0.388 s，开 0.595 s（+53%）；这是 numpy gather 的开销，不是硬件周期；只有 alpha 片付这份钱 |
| 着色 / G-buffer | 不变（alpha 不进 G-buffer，不占那 64 位） |
| 阴影 | 每写入一次额外的 (patch,u,v) 查表；DSM 的节点数、存储、查询不变 |

## 3. 实现（改了哪些文件）

新增：

- `sru/asset/alpha_demo.py`：合成测试资产（6×2 面片 + 后方灰板；MASK 三列：
  圆孔、4 纹素镂空、全不透明；BLEND 三列：0.5、渐变、64/192 镂空）。
- `sru/lighting.py`：`render_lit` 统一入口 + `alpha_patch_arrays`；alpha 默认
  按材质表自动开（全 OPAQUE 时不建 `alpha_test`）。
- `scripts/m4_4_alpha.py`：写/读资产、出图、噪点、闪烁、影子、溟月与正式资产核对。
- `tests/test_alpha.py`：7 条（3.45 s）。
- `docs/images/m4_4_demo.png`、`m4_4_noise.png`、`m4_4_shadow.png`、
  `m4_4_flicker.png`、`docs/results/m4_4_alpha.md`（本文）。

修改：

- `sru/fill.py`：`BAYER8_Q8`、`_sample_alpha_frag`、`_alpha_keep`；
  `prepare(alpha_test=None)`；`_fill_quads` 的片段过滤。**默认 None，旧路径
  逐位不变**（`tests/test_golden*.py`、`test_asset_bake.py`、`test_dsm.py` 全过；
  `render_lit` 不开 alpha / 溟月全 OPAQUE 时 400×300 同一帧逐位相同；默认重编
  正式资产 MD5 仍是 `f399d243…`）。
- `sru/golden.py`：`render` / `render_stencil` / `_render_microquad` /
  `_render_integer` 透传 `alpha_test=None`。
- `sru/dsm.py`：`_layers_per_cell` 按写入 (u,v) 查 alpha 并乘 `shadow_alpha`，
  默认为 None；`build_light_samples` 不再把 `alpha_map` 传给光源填充的裁剪。
- `sru/shade.py`：`alpha_mode` / `alpha_cutoff_q8` 运行时字段、`FLAG_ALPHA_BLEND`、
  `key_direction`（A 段）。
- `sru/asset/shade_table.py`：`mtoon.alpha_cutoff`。
- `sru/asset/bake.py`：非 OPAQUE 的 alpha 改成「贴图 alpha × 覆盖」。
- `sru/asset/format.py` / `compile.py`：0.5.2 版本号与写出。
- `sru/dsm.py` 默认 N=8、`scripts/m3_3_render_clip.py --lit`（A 段）。
- `docs/spec/asset-format-v0.md`：8.3 节（0.5.2 alpha）。
- `README.md`、`docs/SRU-总体计划书.md`（M4.4 行、G4 材料清单）。

没有改：查看器（一行没动，连默认关闭的 URL 开关都没加）、Motion State、
`fill`/`golden` 的旧路径（`alpha_test=None` 与 `alpha_map=None` 时逐位不变）、
M4.1/M4.2/M4.3 的默认输出。

## 4. 实测

复现：

```bash
.venv/Scripts/python.exe scripts/m4_4_alpha.py          # 全部数字与图
.venv/Scripts/python.exe -m pytest tests/test_alpha.py -q
.venv/Scripts/python.exe -m sru.asset.compile --budget 5000 \
  --cage-dir tmp/cage_mix/m262_shoe --fit-dir tmp/fit_mix/m262_shoe \
  --out tmp/m44/recomp_default.sru                     # 正式资产默认重编
```

### 4.1 合成资产的画面

- 联系表 `docs/images/m4_4_demo.png`（2100 宽）：**随机覆盖 | 忽略 alpha | 随机覆盖 + 影子（只留主光）**。
  左三列 MASK、右三列 BLEND，后面一块灰板接影。
- 覆盖像素统计（800×400、alpha 开、无灰板）：MASK 圆孔 3882/10041（38.7%）、
  MASK 4 纹素镂空 4753/10920（43.5%）、MASK 全不透明 11025/11025；BLEND 均匀
  0.5 **5513/11025（50.0%）**、BLEND 渐变 5421/10920（49.6%）、BLEND 64/192
  镂空 5040/10042（50.2%）。
- 资产往返：`tmp/m44/alpha_demo.sru` 348 272 B；读回后 `dense_maps` 的
  color / alpha 与写前 **逐位相同**（`chunks_match_colors/alpha = true`）。

### 4.2 噪点：静止画面

均匀 BLEND alpha=0.5、同一光照，理想值 = `0.5 × 不透明颜色 + 0.5 × 背景`：

| 口径 | 与理想的 MAE（0..255） |
|---|---:|
| 1×（逐像素） | **40.17** |
| 2×2 块平均 | **0.00** |
| 4×4 块平均 | **0.00** |
| 覆盖率 | **0.50005** |

图 `docs/images/m4_4_noise.png`（1× / 2×2 / 4×4 放大）：1× 是规则的洋红/白
棋盘，2×2 与 4×4 平均后是均匀色。**结论：静止画面能看到抖动图案（1× MAE
16%），2×2 / 4×4 平均后与真混合完全一致**。这是有序抖动可预测的性质（每个
2×2 块恰好两个低阈值、两个高阈值），也是选 8×8 而不是 4×4 的原因。

### 4.3 闪烁：相机绕行 8 帧

相机绕 Y 轴 −14°→+14°，每帧 4°，取相邻帧在同一片区域（两帧都覆盖）里
RGB 最大通道差 >12/255 的像素比例：

| 区域 | 屏幕空间 8×8（选） | UV 空间 | 同区域忽略 alpha |
|---|---:|---:|---:|
| BLEND 均匀 0.5 | **0.00%** | 21.53% | 0.00% |
| BLEND 平滑渐变 | **0.45%** | 14.28% | 0.00% |
| BLEND 8 纹素镂空 | **11.18%** | 22.10% | 0.01% |
| MASK 圆边 | 5.91% | 5.91% | 0.05% |
| MASK 4 纹素镂空 | 22.57% | 22.57% | 0.00% |
| OPAQUE 对照片 | **0.00%** | 0.00% | — |
| 静止相机两帧 | **0.00%** | 0.00% | — |

- 屏幕空间图案在**均匀 alpha** 上完全不闪（图案固定、覆盖固定）；这正是选它的
  理由。UV 空间在均匀 alpha 上也闪 21.5%，因为它把图案绑在表面上，相机一动每个
  屏幕像素都在换图案。
- 平滑渐变 BLEND 只有 0.45%，MASK 圆边 5.9%——后者是一条硬边在动，相邻帧本来
  就会换像素，不是「噪点沸腾」。
- 高频 4–8 纹素镂空（最差情况）11–23%，这是欠采样（每纹素约 0.5–1 屏幕像素时
  的几何/alpha 混叠），不是抖动本身；同区域忽略 alpha 只有 ≤0.01%，说明翻转
  由 alpha 图案造成。
- 图 `docs/images/m4_4_flicker.png`、GIF `tmp/m44/m4_4_flicker.gif`（8 帧）。

### 4.4 带 alpha 部件的影子（深度阴影）

灰板（z=−0.70）接影，key 光俯仰 +30°，DSM 512²、2×2 子样本、N=8：

| | 带 alpha | 忽略 alpha |
|---|---:|---:|
| 灰板受影像素（vis<200） | 45 998 | 45 580 |
| 灰板平均可见性 | **0.7752** | 0.6992 |
| 最小可见性 | 0 | 0 |

带 alpha 的平均透光率更高（更多光从镂空/半透明处穿过），最小值 0（完全挡住的
地方仍然全黑）。图 `docs/images/m4_4_shadow.png` 的左栏能看到：圆孔投出两个
暗圆、4 纹素镂空投出棋盘影、BLEND 列投出较淡/带花纹的影；右栏忽略 alpha 时
是一整块矩形硬影。**影子接上了，并且是有层次的贴图影子。**

### 4.5 溟月与正式资产：逐位 / 逐字节不变

| 检查 | 结果 |
|---|---|
| `tmp/m41_shade.sru` 按面片展开的 alphaMode 计数（OPAQUE/MASK/BLEND） | `[16128, 0, 0]`（全部 OPAQUE） |
| 同一帧开 M4.4（`alpha=True`）对不开（`alpha=False`） | **逐位相同**（400×300 脸部机位） |
| alpha 贴图 | 全部 255（`alpha_map_all_255=true`） |
| `tmp/mingyue_5000.sru` MD5 | **f399d243c28851d43e8111feb4805bf7**（任务给的期望值） |
| 默认重编 `tmp/m44/recomp_default.sru` MD5 | **f399d243c28851d43e8111feb4805bf7**（11:34 那次，改动前） |
| 默认重编 `tmp/m44/recomp_default2.sru` MD5 | **f399d243c28851d43e8111feb4805bf7**（12:13 那次，**最终代码**，同样 15 113 001 B） |

默认重编命令见第 4 节开头，用任务指定的 `--cage-dir tmp/cage_mix/m262_shoe
--fit-dir tmp/fit_mix/m262_shoe`，不带 `--shade-mtoon`。这证明 0.5.2 的 alpha
改动没有碰默认资产。

### 4.6 逐张看图的问题清单（按显眼程度）

1. **1× 的 50% 抖动图案很明显**（`m4_4_noise.png` 左栏）：均匀 BLEND 的纯色区
   像 1 像素棋盘。2×2 / 4×4 平均后完全均匀，说明是「有序抖动」不是随机噪点；
   但在 1:1 看仍然显眼。要消掉只能做时间累积（TAA）、蓝噪声 + 更高分辨率，或
   真的排序混合。**这是当前方案最显眼的问题。**
2. **高频镂空在运动中闪**：8 纹素 BLEND 11.2%、4 纹素 MASK 22.6%（4°/帧）。
   真实睫毛/虹膜/发梢的 alpha 边比这个测试图案粗，应该低得多；但本轮没有真实
   模型的画面，无法给出真实数字（见第 6 节）。
3. **MASK 边是硬的**：`m4_4_demo.png` 左栏的圆孔边缘是 0/255 的硬边（cutoff
   本来就是硬边），没有抗锯齿；MASK 的验收只要求不闪，不要求软边。
4. **BLEND 只有一层**：多层 BLEND 重叠时只保留最近的一层（Z 缓冲），颜色不会
   叠加；测试资产只有一层，看不出这个问题。
5. **影子图偏暗**：只留主光时灰板本身很暗，影子的层次要靠亮度差看；正常三灯
   下影子更淡（与 M4.2/M4.3 的观感一致）。
6. **合成资产的形状很简单**：6×2 个面片的平面，没有曲率、没有自遮挡；它验证
   的是 alpha 存法、覆盖、抖动、闪烁和影子通路，不是「溟月级」的画面。

## 5. 测试与全量

```bash
.venv/Scripts/python.exe -m pytest tests/test_alpha.py -q
# 7 passed in 3.45 s
```

| 测试 | 内容 |
|---|---|
| `test_alpha_zero_not_written_and_255_is_identity` | alpha=0 整片不写；alpha=255 与不开 alpha 逐位相同 |
| `test_mask_cutoff_boundary` | MASK：127 丢、128 留（cutoff 0.5） |
| `test_blend_half_coverage` | BLEND 均匀 0.5 的覆盖率 0.5±0.03；同输入两次逐位相同 |
| `test_old_asset_without_alpha_mode_is_opaque` | 旧材质表（没有 alpha_mode）等同全不透明 |
| `test_alpha_zero_casts_no_shadow` | alpha=0 的部件不写入、也不给 DSM 不透明度；灰板可见性 >250/256 |
| `test_bake_patch_returns_texture_alpha` | 烘焙低层 alpha 来自贴图（100），不是命中 mask |
| `test_cpu_cuda_bit_identical` | 相机通道 + alpha 判定 CPU/CUDA 逐位相同（无 CUDA 跳过） |

全量 `pytest`：见第 7 节（收尾跑一次，超时 600 s）。

## 6. 没做到 / 需要用户决定

1. **没有真实模型的「查看器 | 金模型随机覆盖 | 金模型忽略 alpha」三联**。Vita
   （CC0）已下载并确认有 6 个 BLEND + 7 个 MASK，但现有编译入口编不了它：
   `compile` 要预先建好的控制笼（溟月的笼是 Blender 四边化流程的产物），
   `generic` 只支持单材质 OBJ。本轮用合成资产的「金模型随机覆盖 | 忽略 alpha |
   带影子」三联代替。**请用户定**：(a) 接受合成资产的验收；(b) 给 Vita 建笼并
   把 VRM 0.x 材质映射进编译器（估计 1–2 天，另开任务）；(c) 提供另一个已有
   `.sru` 资产的带 alpha 模型。
2. **BLEND 不是真混合**：只做随机覆盖，不支持排序、多层颜色叠加、逐像素 α 混合。
   与查看器的差别在 2.2 节写明。要真混合需要每像素多层的颜色/α 缓冲，超出
   「填充单元只接受微四边形」的约束。
3. **1× 抖动噪点**：均匀 0.5 的 MAE 40/255，2×2/4×4 平均为 0。静止画面能看见
   1 像素棋盘。要压下去需要 TAA 或多帧累积（本轮没有），或蓝噪声 + 更高分辨率
   （只是改变图案，不能消掉 1× 的二值性）。
4. **真实 alpha 细节的验证缺失**：测试资产的镂空是 4/8 纹素，真实睫毛/虹膜的
   alpha 边没有跑过；MASK 的高频翻转 22.6% 是刻意的最差情况。
5. **资产侧只验证到 BAKE 低层与手工资产**：`test_bake_patch_returns_texture_alpha`
   验证 `bake_patch` 会返回贴图 alpha，`bake_asset` 的非 OPAQUE 分支（4.5 节的
   覆盖率相乘）没有在真实 VRM 上跑过（因为没有可编译的 alpha 模型）。溟月全是
   OPAQUE，默认资产逐字节相同已核对。
6. **硬件代价是软件实测 + 纸面**：每片段 4 读 + 3 乘 + 3 加 + 1 比较；填充吞吐
   在 numpy 上 +53%（同一帧 0.388→0.595 s），真实 RTL 周期要等 M5。
7. **没有改查看器**：连默认关闭的 URL 开关都没加（本轮不需要看图对比）；
   查看器的默认渲染路径一行没动。

## 7. 全量测试

```bash
.venv/Scripts/python.exe -m pytest -q --durations=10
# 524 passed in 67.32 s（同一天的三次：80.51 / 73.52 / 67.32 s）
```

目标 ≤100 s 达到；最慢的是 `test_torus_hole_rate` setup 9.71 s、
`test_m2_59_quadriflow` 7.42 s，与 M4.4 无关。`tests/test_alpha.py` 单独
**7 passed / 3.45 s**；`tests/test_lighting.py`（A 段）5 passed / 0.82 s。

## 8. 引用

- glTF 2.0 `alphaMode` / `alphaCutoff`：
  <https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#material-alpha-mode>，
  查阅日期 2026-11-19。
- three.js `GLTFLoader.js` 第 3751–3769 行；`three.module.js` 第 6715 行；
  three-vrm 3.5.5 `three-vrm.module.js` 第 3317 行（MToon 片元着色器
  `#ifdef OPAQUE diffuseColor.a = 1.0`）。查阅日期 2026-11-19。
- VRoid CC0 模型 Vita：见 1.4 节的 URL 与 SHA-256，查阅日期 2026-11-19。
- 8×8 有序抖动（Bayer）：标准 Bayer 矩阵；本实现阈值 `Q8 = 4B+2`，屏幕空间。
