# 原语与金模型

定位：`sru/core/` 是 RTL 的唯一对照。所有对应硬件的运算只用整数、移位、加法、乘法，
位宽与舍入写在代码注释和 [`spec/fixed-point-v0.md`](spec/fixed-point-v0.md) 里。
浮点只出现在 `sru/scene/`（浮点参考、参考光栅）和离线编译器中。

## 1. 原语：双三次面片加位移

一个面片是双三次 Bézier/B 样条曲面片，先切成采样点，再沿法线加一个标量位移：

```text
X(u,v) = Σ_{i,j} B_i(u) B_j(v) C_ij          （Bézier 或 B 样条，同一套切分）
P(u,v) = X(u,v) + d(u,v) · n(u,v)            （正式资产：d 来自位移贴图或公共边样本）
```

控制点 `C_ij` 不单独存储：每个四边面由 16 个控制点导出，而它们是控制笼顶点经**固定系数模板**的
线性组合（Loop–Schaefer 几何面片模板，见 [asset-compiler](asset-compiler.md)）。
这是「控制点少」这条优势的来源：运行时每帧更新的只有笼顶点。

规范基线是 [`spec/primitive-fd-bicubic-v0.md`](spec/primitive-fd-bicubic-v0.md) 0.7.0；
G-buffer 布局见 [`spec/gbuffer-v0.md`](spec/gbuffer-v0.md)。

![茶壶：第一个全定点渲染](images/teapot.png)

## 2. 定点格式与位宽

完整表在 [`spec/fixed-point-v0.md`](spec/fixed-point-v0.md)；要点：

| 量 | 位宽 / 小数位 | 舍入 |
|---|---|---|
| 世界/视图控制点 | 32 / Q12 | 离线最近 |
| 焦距 | 32 / Q0 | 最近（像素） |
| 切分输出 `pts_i` | int64（超 63 位回退 bigint）；`fd_scale = 36·2^(3ku+3kv)` | 无舍入 |
| 切分幂次 `ku, kv` | 4 位 | 向上取整 log2 |
| 截短视图坐标、深度 | 32 / Q16 | `round_div` |
| 倒数单元输入 | ≤28 / Q16 | — |
| 倒数尾数 | 24 / Q23（LUT 2⁸ 项、10 位表项 + 2 次牛顿） | 向下取整，相对误差上界 2⁻²² |
| 亚像素坐标 | 32 / Q4 | floor + 半入 |
| 深度图 | 32 / Q16 | 最近者胜 |
| 模板累加 / Bézier 控制点 | ~52（int64）/ 32，均 Q12 | 一次 `round_div(acc, 2^14)` |
| 切分寄存器 | 实测 ≤48 位（茶壶 47、圆环 44、上半身 48） | — |

`sru/core/golden.py` 和 `sru/core/fill.py` 进 AST 无浮点检查；CUDA 后端在元素运算层面与 CPU
逐位相同（`tests/test_backend_cuda.py`，无卡时整文件跳过）。

## 3. 前向差分切分

不逐点求多项式，而是用前向差分：一次算出起点与一、二、三阶差分，之后每步只做加法。
切分幂次按「屏幕投影长度 / 目标间距」向上取整，双层差分分别沿 u、v 推进。
茶壶 32 片、圆环 1152 片都走同一条路径；`--golden` 与多项式精确值逐位相等，
亚像素坐标对有理数参考的最大误差 0.500 亚像素单位（0.0313 像素，< 1/16 像素）。
两次运行逐字节一致，面片顺序置换后结果一致。

为什么自研切分而不是细分曲面：硬件上只需要加法器，不需要除法器或通用求值器；
切分间距可以直接由屏幕度量决定（见第 5 节）。

![茶壶特写：切分间距与孔洞](images/teapot_closeup.png)

## 4. 投影、z-buffer、G-buffer、法线

- **投影**：深度 `d` 是沿视轴的 Q16 距离；`1/d` 由「LUT + 2 次牛顿」的倒数单元给出，
  **没有除法器**。像素坐标 = `focal · x / d` 的整数形式。
- **z-buffer**：裁决规则「深度严格更小者胜，相等先到者胜」。`sru/core/zbuffer.py` 是
  读-改-写周期模型：读延迟 2 拍时，前递深度 D=0 会产生 333 个错误像素，D≥1 与排序写入逐位一致。
  同像素连续命中在点采样下 31–40%，在微四边形下只有 0–2%（写入本身少 3–5 倍）。
- **G-buffer**：64 位/像素 = 深度 16 + 八面体法线 2×9 + patch_id 14 + u/v 各 8。
  480 000 像素 = 30.7 Mb。patch_id 14 位对应 16 384 片上限。
- **法线**：由切分器的差分寄存器在采样点发射时求切向量，再叉积、块浮点（16 位有效位）+
  256 项 `rsqrt` 表归一化，随 z-buffer 胜出写入 G-buffer。整帧定点法线对浮点参考最大夹角
  0.0030°；G-buffer 解码后最大 0.466°（八面体 9 位往返最大 0.703°）。
- **剔除**：背面剔除在溟月上不可用（10 个材质全双面），默认关。四边形级 Hi-Z 默认开
  （`cull_hiz=None` 时微四边形即打开），茶壶/圆环/上半身逐位相同，写入省 24–41%。
  单遍增量模型（硬件可实现）已实现但默认关：2026-11-20 裁决改为与顺序无关后，200×150 茶壶与
  800×600 茶壶/圆环的深度图与 G-buffer 都与不剔除逐位相同（第 10 节）。两遍预言式模型的周期数字偏乐观。

![茶壶法线可视化](images/teapot_normal.png)

![圆环延迟着色（单光源 Lambert，M1.4）](images/torus_shaded.png)

## 5. 可见性一级：微四边形填充与缝合

切分间距放大到约 **4 像素**（`g=4`）。相邻 2×2 个采样点构成一个微四边形；像素中心落在四边形内
即写入，深度、u、v、法线按四边形内插值（规则 C）。相邻子片切分幂次不同时，公共边取**较细一侧**
的采样，粗侧补三角扇形缝合（`qpad=1`），不移动顶点、不重采样。默认不外扩；
只对投影后长短边比 < 1/64 的细窄四边形有一个默认关闭的外扩旋钮。

**为什么不是点采样。** 点采样下「孔洞率 < 0.1%」与「每被覆盖像素 ≤8 个采样」不能同时满足：
溟月上半身要 342 万采样点、2 条采样流水线，轮廓还会外胖半个像素。微四边形把上半身降到
6.4 万采样点（53 倍），同时过孔洞线。**为什么公共边要缝合而不是各画各的**：两侧幂次不同，
粗侧的采样点间距大于 1 像素，不补扇形就会留下亚像素缝（脸皮曾出现单像素深红裂缝）。
**为什么填充单元只接受四边形和扇形**：这是切分网格的固定拓扑；接受任意三角形就等于通用光栅器，
超出本方案范围。

验收口径（2026-11-14 已定）：(a) 内部孔洞率（不含参考轮廓一圈）< 0.05%；
(b) 轮廓相对像素中心参考帧的平均有符号偏移 ≤ 0.25 像素。原口径总孔洞率继续报告，不作过线条件。

| 场景（800×600，g=4） | 内部+轮廓孔洞 | 多涂 | 每覆盖像素写入 | 周期 | 单元 |
|---|---:|---:|---:|---:|---:|
| 茶壶 | 0.168% | 0.014% | 2.11 | 0.65 M | 1 |
| 圆环 | 0.043% | — | 2.01 | 1.12 M | 1 |
| 溟月上半身（主验收镜头） | 0.087% | 0.059% | 2.96 | 2.10 M | 1 |
| 溟月脸部特写 | 0.000% | — | — | 4.35 M | 2（+平直法线可 1） |
| 溟月全身远景 | 0.575% | — | — | — | — |

茶壶要 g=3（0.093%）才过 0.1%；全身要 g=2 加细窄外扩（0.120%）或更细。这是已知遗留。

![圆环孔洞掩码](images/torus_holes.png)

![微四边形与缝合的轮廓曲线](images/microquad_curves.png)

![上半身内部孔洞掩码](images/microquad_interior_holes.png)

## 6. 批处理与 CUDA 后端

- **批处理**：`fill.prepare` 的自适应拆分按层整批、`stitch.build` 整数组化、
  `golden.build_stencil_terms` 按资产对象缓存。溟月胸像 400×300 单帧 **9.42 s → 1.67 s（5.6×）**，
  三个机位的 18 个数组逐位不变。
- **CUDA**：默认与基准都是 CPU/numpy；`SRU_BACKEND=cuda` 或
  `from sru.core import xp; xp.set_backend('cuda')` 才启用。搬到显卡的是整批数组运算
  （模板乘加、投影/法线/位移采样、填充、z-buffer 裁决、G-buffer 打包、延迟着色）；
  逐面片控制流、切分递推、缝合的逐边配对仍在 CPU。溟月三机位单帧
  **1.68 / 6.05 / 1.83 s → 0.71 / 0.72 / 0.95 s**，18 个数组逐位相同。
  400×300 片段用 4 进程 CPU（28.3 s）仍快于单进程 GPU（34.7 s），瓶颈是内存带宽与串行模拟。

当前软件速度（800×600，CPU）：茶壶 microquad 约 0.8 s、圆环 2.0 s、上半身 4.2 s；
STL/资产编译与阴影不在此列。`python -m sru.cli.render --scene teapot` 在 2026-11-19 实测
126 880 采样点 / 63 804 覆盖像素，圆环 3 478 912 / 248 972。

## 7. 怎么运行

```bash
# 金模型出图（默认微四边形、g=4、插值法线）
.venv/Scripts/python.exe -X utf8 -m sru.cli.render --scene teapot --out tmp/teapot.png
.venv/Scripts/python.exe -X utf8 -m sru.cli.render --scene torus  --out tmp/torus.png

# 法线 / 深度 / 着色视图
.venv/Scripts/python.exe -X utf8 -m sru.cli.render --scene teapot --golden --view normal --out tmp/teapot_normal.png
.venv/Scripts/python.exe -X utf8 -m sru.cli.render --scene torus  --golden --view shade  --out tmp/torus_shade.png

# 资产出图（需要 .sru）
.venv/Scripts/python.exe -X utf8 -m sru.cli.render --asset tmp/mingyue_5000.sru --preset upper --out tmp/upper.png
```

`--golden` 走全整数通路（不传时也默认走金模型；参数见 `--help`）。
渲染一帧资产时，位移与贴图由 `sru/asset/textures.py::render_kwargs` 接到 `fill`/`golden`。

## 8. 已知限制

- 茶壶与全身远景的孔洞率仍高于 0.1%（0.168% / 0.575%）；弦高准则未解决它，
  实际靠减小 g 或细窄外扩。脸部仍要两条填充单元（除非接受平直法线）。
- 单遍增量 Hi-Z 的 G-buffer 差异已由 0.7.0 的裁决规则消除（第 10 节）；默认仍关，
  因为周期数字里的 Hi-Z 节省是两遍预言式，硬件拿不到。
- G-buffer 只有 16 位深度，阴影查询需要反投影；没有世界坐标缓冲。

## 9. 试过但没采用的路线

- **点采样可见性**：吞吐与孔洞率不能同时满足，已由微四边形填充取代（第 5 节）。
- **通用三角形光栅化**：填充单元保持四边形/扇形固定拓扑，不接受任意三角形。
- **背面剔除**：溟月材质全双面；茶壶非闭合，判据不保守，默认关。
- **两遍预言式 Hi-Z 作为硬件方案**：需要深度预渲染，硬件拿不到那份节省，只留作分析对照。
- **平直法线换一条填充单元**：法线误差从 0.115° 升到约 0.58°，不作为默认。

历史细节（切分实验、密度扫描、Hi-Z 三轮修正、性能改造）见标签
`pre-refactor-2026-11-19` 里的 `m1_*.md`。

## 10. z-buffer 裁决与顺序无关（2026-11-20，已定事项第 34 条）

**结论。** 深度相等时的裁决从「先发射者胜」改为比较 64 位 G-buffer 字。处理顺序（面片提交顺序、
深度分桶的桶边界、单遍/两遍 Hi-Z、多条填充单元的并行写入）不再影响深度图与 G-buffer。

**规则。** 同一像素的两个片段 A、B：

1. Q16 深度小者胜。
2. 深度相等时，比较 64 位 G-buffer 字（`golden._pack_gbuffer` 打包的值，按无符号整数比较），小者胜。
3. 深度和字都相等时，两个片段在硬件可见的输出（深度图、G-buffer）上不可区分，谁胜都一样。
   金模型为了让调试字段（`sub_id`、Q16 的 u/v、Q1.14 法线、接缝标记）也是确定的，再按原来的
   （子片号 `sub`、局部序号 `loc`、数组顺序）取最小。这一步不是硬件契约。

「硬件键」= （Q16 深度，64 位字），所以每像素要存完整的 Q16 深度和 64 位字两项。

**改了哪些函数。**

- `sru/core/fill.py::_resolve`：CPU 路径先按 `(pixel, depth, seq)` 排序，只对「同一像素、深度并列最小且不止一条」的写入
  算 G-buffer 字，在并列组内按 `(word, seq)` 选赢家（茶壶整帧只有 2 个这样的像素，圆环 7 个）。比较字时键统一成 `uint64`——
  int64 与 uint64 混用会被 numpy 提升为 float64（53 位尾数），字只差几十也会被当成相等。
  GPU 路径在「每像素最小深度」之后、「最小子片号」之前插入「候选里取最小字」（没有 CuPy，未实测）。
- `sru/core/fill.py::_render_incremental`：按桶合并时维护运行中的 `word_buf`（uint64），
  深度相等时按字比较；掩码在更新 `depth_buf` / `word_buf` 之前算好。只对
  `flat == depth_buf` 的像素算 `word_new`（其余像素的字不参与裁决）。
- `sru/core/fill.py::_merge_into`：无调用方，删除。
- `sru/core/zbuffer.py::ZBufferModel`：载荷是整数时按键 `(depth, payload)` 裁决（载荷就是
  G-buffer 字）；载荷不是整数时保持原来的「相等保留当前值」。
- 点采样路径（`sru/core/golden.py::_render_integer` 与 `fill._resolve` 的 `rule="point"`）
  **仍是旧规则**「深度严格更小者胜、相等时先发射者胜」，只作历史对照，不做 RTL。

**运行命令。**

```bash
.venv/Scripts/python.exe -m pytest tests/test_zbuffer.py tests/test_fill_microquad.py tests/test_golden.py tests/test_cull.py -q
.venv/Scripts/python.exe -m pytest -q
```

**实测（2026-11-20，FPGA 机；当时机器上同时有 Quartus 编译和别的仿真在跑，耗时波动约 ±20%）。**

| 项 | 改前 | 改后 |
|---|---|---|
| 全量 pytest | 497 passed, 6 skipped, 61.19 s | 501 passed, 6 skipped, 61.42 s |
| 茶壶 800×600，`depth` 不同的像素 | — | 0 / 480 000 |
| 茶壶 800×600，`gbuffer` 不同的像素 | — | 1 / 480 000 |
| 圆环 800×600，`depth` 不同的像素 | — | 0 / 480 000 |
| 圆环 800×600，`gbuffer` 不同的像素 | — | 2 / 480 000 |
| 茶壶 800×600 每帧渲染（5 次取最小，改前改后交替跑两轮） | 1.43 / 1.40 s | 1.34 / 1.60 s |
| 圆环 800×600 每帧渲染（同上） | 2.81 / 2.97 s | 2.63 / 3.47 s |

3 个变化的像素逐个核对过：深度完全相同，新的字恰为该像素全部候选写入里的最小字（茶壶 1 个、
圆环 2 个，都是重合表面/缝合边上的并列写入）。其余 479 997 个像素逐位不变。

单遍增量 Hi-Z 与不剔除的差（800×600，`hiz_level="patch"`，茶壶/圆环）：深度图都是 0 个像素；
G-buffer 改前是 0 / 4 个像素，改后都是 0。新增测试锁定的就是这一点。

出图耗时改前改后的差别在测量噪声之内（上表两轮互有快慢）。第一版实现给每条写入都算字，整帧慢约 20%
（茶壶 1.10 → 1.33 s），改成只给并列像素算字后这部分开销消失。机器空闲时没有重测；茶壶「1 秒内」的参考速度当时测不出来。

**新增测试**（都在已有文件里）：

- `tests/test_zbuffer.py::test_zbuffer_model_tie_is_order_independent`：2000 条随机写入、16 个地址、
  4 个深度值、互不相同的随机整数载荷，5 种随机顺序跑 `read_latency=2, pipeline_stages=2,
  forward_depth=4`，结果全部相同且等于「每地址取 `(depth, payload)` 字典序最小」。
- `tests/test_fill_microquad.py::test_incremental_hiz_bitwise_matches_no_hiz`：茶壶 200×150，
  `hiz_mode="incremental", hiz_block=8` 与 `hiz_block=0` 的深度图、G-buffer 逐位相同。
- `tests/test_fill_microquad.py::test_microquad_patch_order_permutation_bitwise`：同一个面片提交两次（几何重合、片号不同），
  交换提交顺序，深度图、G-buffer 逐位相同（旧规则下 2116 个像素随顺序翻转）。
- `tests/test_fill_microquad.py::test_resolve_tie_picks_smallest_gbuffer_word`：4 条写入落在同一像素、
  同深度、字只差 1–4（只差 v8），4 种排列各调一次 `_resolve`，赢家都是最小字。这条同时锁住
  「键必须是全 uint64」：改回混合 dtype 时 float64 提升会把它变成按 `seq` 裁决，测试会失败。

**没做到的部分。**

- GPU 路径（`xp.minimum.at` 取最小 uint64 字）没有实测：这台机器没有 CuPy。CPU 与 GPU 的语义
  按同一套「深度 → 字 → (sub, loc)」写，但没有逐位对照数据。
- 点采样路径仍是旧规则，与 0.7.0 的硬件契约不一致，只作历史对照（`visibility="point"`）。
- 逐写算字让整帧慢约 20%；没有做「只给最小深度候选算字」之类的优化。



**验证时做的破坏实验（2026-11-20）。** 把 `_resolve` 退回「相等时先发射者胜」，`test_microquad_patch_order_permutation_bitwise` 与
`test_resolve_tie_picks_smallest_gbuffer_word` 失败；去掉 `ZBufferModel` 的载荷比较，`test_zbuffer_model_tie_is_order_independent` 失败。

## 11. 金模型里还在用浮点的两处（2026-11-20 记录，未改）

`AGENTS.md` 规定 `sru/` 里对应硬件的运算只用整数。写 RTL 接口时读到两处例外，结果是整数语义，但实现走了浮点：

- `sru/core/golden.py::view_transform` 的 CPU 路径：`np.rint(acc / 4096.0)`（半到偶）。`acc` 小于 2^53 时与整数版逐位相同；
  同一函数的 GPU 分支已经是纯整数写法。RTL 按「乘加后除以 2^12、半到偶舍入」做。
- `sru/core/golden.py::_estimate_lengths_batch`：用 `np.inf` 作可见包围盒最小 / 最大值的哨兵。

两处都没有改，等用户决定要不要改成纯整数（改了要重新核对基线）。

## 12. 颜色贴图在填充阶段采样（2026-11-20，已定事项第 40 条）

**结论。** 颜色贴图改到**填充阶段**按片段采样（RGB565 写进 G-buffer 原来 u8/v8 的低 16 位），
延迟着色不再逐像素随机读 DDR。实现完整、速度更快，但**没有满足「改前改后整帧颜色逐位相同」**：
溟月脸部机位 800×600 有 1 个像素因为深度并列的裁决键低 16 位从 u8v8 变成 RGB565 而换了赢家。
按原先的判定规则默认值先保持 `bind_color=False`；**用户看过这 1 个像素的结果后，于 2026-11-20 决定启用**：
`render_lit` 的默认值现在是 `bind_color=True`（颜色模式），`bind_color=False`（参数模式）保留给 RTL 的参数模式对拍。
启用后重测（800×600，`shadow=None`）：默认与参数模式的颜色图不同像素数 胸像 0 / 脸 1（像素 (676, 194)）/ 全身 0，深度图与 G-buffer 高 48 位都是 0；
渲染耗时（中位数，默认 / 参数模式）5.31 / 5.57 s、13.19 / 14.98 s、4.18 / 4.65 s。与查看器参考画面的对比没有重跑（这台机器上没有参考截图）。
规范在 [gbuffer-v0 0.2.0](spec/gbuffer-v0.md)。下文各处写「默认 `bind_color=False`」的地方是启用前的记录。

**两种模式。** 只差低 16 位，高 48 位（Q12 深度、八面体法线、片号）相同：

- 参数模式（默认，`bind_color=False`）：`(u8 << 8) | v8`，着色时按 (patch_id, u8, v8) 采样。
- 颜色模式（`bind_color=True`）：`(r5 << 11) | (g6 << 5) | b5`，填充阶段用参数模式下会写进去的
  同一组 (`patch_id`, `u8`, `v8`) 调 `sample_patch_map_565` 采样，着色时直接拆。

**改了哪些函数。**

- `sru/core/golden.py`：`_pack_gbuffer` 加 `rgb565`（低 16 位用它）；`unpack_gbuffer` 多返回
  `"rgb565"`（`"u"`、`"v"` 照旧按参数模式拆）；`deferred_color` 与 `_deferred_color_gpu` 在
  `frame.color_bound` 时从 G-buffer 低 16 位取色、`alpha_map` 分支的 u8/v8 改从 `frame.u/frame.v`
  （Q16）按同一公式算；`_render_microquad` / `render` / `render_stencil` / `_render_integer` 加
  `color_map` 一路传到 `fill.prepare`（点采样路径传了也忽略）；`GoldenFrame` 加 `color_bound`。
- `sru/core/fill.py`：`Prepared` 加 `color_map` 槽；`prepare(..., color_map=None)` 只存引用；
  `_resolve(..., color_map=None)` 在颜色模式下只给**并列**写入采样 RGB565 再算字（CPU 用
  `(pixel, depth)` 打包键的一次 argsort 找并列；GPU 给每像素最小深度的候选采样，结果相同）；
  `_pack_frame` 对每个被覆盖像素的赢家采样一次（采样次数与原来延迟着色时相同），帧的
  `color_bound` 由此决定；`_render_incremental` 的 `word_new` 同模式。
- `sru/shading/shade.py::_shade_core`：`color_bound` 时从低 16 位拆 r5/g6/b5，不再调
  `sample_patch_map_565`；否则原路径。
- `sru/shading/lighting.py::render_lit`：加 `bind_color: bool = False`；只有**相机通道**绑颜色，
  光源通道（单层 / DSM）始终是参数模式。`stats["color_bound"]` 记录这一帧用的模式。

**运行命令。**

```bash
.venv/Scripts/python.exe tmp/color_at_fill/baseline.py   # 改动前（1f98644），基线数据存 tmp/
.venv/Scripts/python.exe tmp/color_at_fill/after.py      # 改动后：逐位比较 + 测速
.venv/Scripts/python.exe -m pytest tests/test_gbuffer.py tests/test_shade.py \
    tests/test_lighting.py -q
```

**实测（2026-11-20，本机 CPU 后端，资产 `tmp/m41_shade.sru`，`shadow=None`，800×600）。**
「与改动前」的基线来自提交 `1f98644` 的代码（仓库的 `tmp/` 是指向主工作区的链接，
基线脚本按那边的同一个提交跑出来的）。

| 机位 | 颜色图 False vs True 不同像素 | 深度图 | G-buffer 高 48 位 | 与改动前：False | 与改动前：True |
|---|---|---|---|---|---|
| upper | 0 / 480 000 | 0 | 0 | 0 | 0 |
| face | **1** / 480 000 | 0 | 0 | 0 | **1** |
| full | 0 / 480 000 | 0 | 0 | 0 | 0 |

「渲染 + 着色」耗时（预热一次，两种模式交替跑 3 次取最小）：

| 机位 | 改动前 | `bind_color=False` | `bind_color=True` | True 比 False |
|---|---|---|---|---|
| upper | 5.48 s | 5.35 s | 4.86 s | −9.1% |
| face | 15.87 s | 15.23 s | 13.73 s | −9.9% |
| full | 4.84 s | 4.77 s | 4.43 s | −7.0% |

颜色模式更快：采样只做被覆盖像素（约 3 万～30 万个），而且省掉了着色阶段对整幅
H×W（48 万）的 pid/u8/v8 取数与 12 次纹素 gather（3 通道 × 4 角）。`False` 与改动前
的差别是测量噪声（两轮互有快慢，机器上还有别的负载）。

带默认深度阴影（`render_lit` 默认参数，DSM N=8、1024²、`refine_q4=80`）时的脸部机位：
颜色图 False vs True 不同 **1** 个像素（同一个像素），单次 `total_s` 23.59 s vs 21.46 s
（`camera_s` 14.57 → 13.02，`shade_s` 0.71 → 0.57）。

**那 1 个像素的原因（已核对，不是公式差异）。** 脸部机位 (676, 194)：两条写入的 Q16 深度都是
13972，片号都是 10083、子片号都是 1768，局部序号 53 与 54：

| 赢家 | u8 | v8 | 参数模式低 16 位 | 颜色模式低 16 位 |
|---|---|---|---|---|
| loc 53 | 88 | 59 | 22587 = 0x583B | 10506 = 0x290A |
| loc 54 | 106 | 53 | 27189 = 0x6A35 | 10505 = 0x2909 |

两条写入的高 48 位相同（`0x369D586E763`）。参数模式取低 16 位小的 loc 53（22587 < 27189），
颜色模式取低 16 位小的 loc 54（10505 < 10506）——RGB565 恰好小 1 个 5/6 位级，
赢家翻转，最终颜色 (45, 36, 96) vs (45, 36, 87)。深度并列时裁决键低 16 位的语义变了，
这是两种模式的固有差别；按用户规则**没有**为了凑 0 去改裁决规则或采样公式。
200×150 的脸部机位同样有 1 个这样的像素（(107, 30)，绿通道差 4）。

**新增测试**（都在已有文件里）：

- `tests/test_gbuffer.py::test_gbuffer_rgb565_roundtrip`：`_pack_gbuffer(..., rgb565=...)` 的低 16 位
  等于给的值，高 48 位与参数模式相同；`unpack_gbuffer` 给出 `"rgb565"`。
- `tests/test_gbuffer.py::test_color_mode_gbuffer_low16_is_sampled_rgb565`：茶壶 200×150 +
  随机 `(P,64,64)` RGB565 贴图，颜色模式的低 16 位等于对参数模式帧重算的 RGB565，
  深度图逐位相同（被覆盖且两种模式 patch_id/u/v 相同的像素 7635 个，排除 0 个）。
- `tests/test_gbuffer.py::test_color_mode_shade_matches_parameter_mode`：同一张贴图下
  `shade.shade` 对两种帧在这些像素上逐位相同。
- `tests/test_lighting.py::test_render_lit_defaults`：`bind_color` 默认 `False`。
- `tests/test_lighting.py::test_render_lit_bind_color_vs_parameter_mode`：`tmp/m41_shade.sru`
  脸部机位 200×150、`shadow=None`，颜色图不同像素 ≤ 1（实测 1，原因同上），深度图与
  G-buffer 高 48 位逐位相同。

验收：`tests/test_gbuffer.py tests/test_shade.py tests/test_lighting.py tests/test_fill_microquad.py
tests/test_zbuffer.py tests/test_golden.py` 62 passed / 2 skipped / 19.0 s；全量 `pytest` 583 passed /
23 skipped / 83.9 s；`tools.rtl_sim zbuf_small` 一致（参数模式的字没变）。

**没做到的部分。**

- 默认**没有启用**（判定规则要求三个机位都 0 个像素不同）。要用就显式
  `render_lit(..., bind_color=True)`；颜色模式的 RTL 也还没有（M5.3 之前再定）。
- GPU 路径（CuPy）没有实测：这台机器没有 CuPy。`deferred_color` 的 GPU 分支、
  `_shade_core` 的模式切换、`fill._resolve` 的 GPU 颜色模式都按 CPU 语义写，未逐位对照。
- `visibility="point"` 不接受绑定（传了忽略，`color_bound=False`），仍是历史对照路径。
- `_resolve` 找并列的一次 argsort 在颜色模式下多了一遍 O(n log n)；实测总时间仍是变快，
  但没有针对它做进一步优化。

## 13. 缝合的流式模型（2026-11-20）

**结论。** `sru/core/stitch_stream.py` 是缝合的硬件定义：按提交顺序一个子片一个子片处理，只用「离线邻接表 + 边缓冲」，
不用控制点数值全局配对。它补出的缝合三角形与整帧算法 `stitch.build` 是同一个集合，整帧 `depth` 与 `gbuffer` 逐位相同。
默认渲染路径仍然用 `stitch.build`；流式模型是缝合 RTL 的对拍对象。

**两个函数。**

- `edge_table(pc_all)`（离线）：每个原始面片 4 条边的边号、方向位，以及每个边号被几个面片用到。分组与方向直接取自 `stitch._canon_edges`。
- `build_stream(prep, table, capacity_vertices=None)`：一个接口片到达时，在缓冲里找同边号、别的原始面片的接口片（片内拆分线则是同一条线、另一侧的），
  逐个配对补扇形，然后把自己存进去；用到一条边的面片全部处理完时释放这条边。两片的参数用 `max(Ea, Eb)` 的分辨率比较，
  与整帧算法用整组最大值等价（所有量都是公因子 `2^(Dmax-D)` 的整数倍，向上取整的商不变）。

**运行命令。**

```bash
.venv/Scripts/python.exe -m pytest tests/test_stitch_stream.py -q
.venv/Scripts/python.exe tmp/stitch_stream/full.py     # 全尺寸七个场景 × 两种顺序（脚本不在仓库里）
```

**实测（2026-11-20，800×600）。** 14 格全部：三角形集合相同、`depth` 与 `gbuffer` 逐位相同。边缓冲峰值（同时打开的边 / 同时缓冲的边界顶点）：

| 场景 | 缝合三角形 | 自然顺序 | 按 `depth_bucket_order` 排序 |
|---|---:|---:|---:|
| 茶壶 | 415 | 11 / 274 | 20 / 422 |
| 圆环 | 332 | 52 / 234 | 92 / 342 |
| 近景茶壶 | 981 | 11 / 427 | 16 / 515 |
| 圆环（相机在环内） | 415 | 28 / 291 | 29 / 314 |
| 正式资产 胸像 | 3085 | 1107 / 3363 | 898 / 2902 |
| 正式资产 脸 | 9515 | 426 / 2735 | 256 / 1557 |
| 正式资产 全身 | 2908 | 1107 / 3333 | 1072 / 3516 |

片内拆分线另算：同时最多 10 条、861 个顶点（近景茶壶）。一条边上最多同时有 12 个接口片。

**没做到 / 要注意的。**

- **细侧的并列规则（2026-11-21 改）。** 两侧幂次相等时哪一侧算细侧，原来是「先到的一侧」。这条规则让结果依赖片内子片的处理顺序：
  金模型的拆分是广度优先，硬件前端是深度优先，同一面片内「谁先到」不一样。幂次相等的两片大小可以不同（例如 8 段的小片对 16 段的大片），
  公共点由各自的控制多边形求值，位置会差 1–2 个 Q4 单位，补出的三角形不退化。只把每个面片内部的子片倒序，旧规则下茶壶差 32 个三角形、近景茶壶差 456 个。
  现在的规则：片内拆分线上的配对取 `hi` 为真的一侧；面片边界上的配对仍取先到的一侧（面片的提交顺序在金模型与硬件里相同）。
  `stitch.build` 与 `stitch_stream` 两处同步改。改后四个机位片内倒序都差 0 个；三角形总数不变（415 / 332 / 981 / 415）；
  新旧规则的整帧差别是茶壶 3 个像素、圆环 0、近景茶壶 60、圆环内部 0。测试：`tests/test_stitch_stream.py::test_subpatch_order_does_not_change_triangles`。
  （本节早先写过「这条规则在全部 14 格里都不起作用」，那个结论是错的：当时的破坏实验只改了两处中的一处。）
- **片内子片顺序（2026-11-21 改成深度优先）。** `fill.prepare` 仍按层整批计算拆分，但被接受的子片在面片内的先后（`prep.subs` 的顺序、`sub` 编号、
  微四边形的发射顺序）改成硬件前端栈的深度优先顺序：只拆一个方向时先低半后高半；两个方向都拆时四个子片的先后是 (L,v0) (R,v1) (R,v0) (L,v1)
  （硬件带着 (L,v0) 往下走，其余三个按 (L,v1) (R,v0) (R,v1) 压栈、后进先出）。实现是给每个子片带一个路径键（每层 2 位访问序号，高位在前，最多 16 层），
  算完后按（面片的处理位置, 路径键）排序。原来是广度优先。改动前后的画面逐位相同：茶壶 / 圆环四个机位（带缝合与不带缝合）的深度与 G-buffer、
  正式资产三个机位的深度、G-buffer、颜色都没有变化；变的只是顺序本身，它是下面「先到的一侧」这类规则的基础。
  测试：`tests/test_rtl_split.py::test_prepare_subpatch_order_is_hardware_depth_first`；RTL 侧 `patch_split_*` 三个用例按顺序比较。
- **缝合三角形带哪个面片号（2026-11-21 改）。** 原来带细侧接口片的面片号，三个顶点的 u、v 各用各自面片的；跨面片的三角形因此把两个参数空间混在一起插值，
  而且硬件填充时细侧面片的贴图块可能早已换出。现在带**正在处理的面片**（一对接口片里后到的一侧）的面片号与子片号，来自先到一侧的顶点换算到它的参数空间：
  固定坐标是当前片那条边的 0 或 65536，沿边坐标 = 规范参数（按当前片的方向位取正或取补）左移到 Q16。实现在 `stitch.retarget_to_current`，
  换算过的顶点作为副本追加在 `prep` 顶点数组末尾（`prep.n_vertices` 仍是切分出的顶点数，副本数在 `prep.n_seam_vertices`）。片内拆分线两侧同属一个面片，不换算。
  深度不变；缝合像素的面片号 / u / v 变了，并且随提交顺序变。数字见 [rtl.md](rtl.md) 第 5 节。
  测试：`tests/test_stitch_stream.py::test_seam_triangles_use_current_patch`、`::test_seam_vertex_uv_matches_own_edge_vertex`，`tests/test_golden.py::test_golden_deterministic_and_order_independent`。
- **位移后公共边的属主（2026-11-21 改成先到的一侧）。** `fill._shared_edge_stitch_positions` 原来在每个公共点上取面片号最小的一侧算出的位置，
  现在取最先到达的顶点的：先比子片在 `prep.subs` 里的位置（面片按 `order`，片内深度优先），同一子片内比行优先的顶点序号。
  不传 `order` 时跨面片的属主仍是面片号最小的一侧，正式资产三个机位只有脸部变 6 个深度像素、1 个颜色像素；
  传 `golden.depth_bucket_order` 时与默认画面差 231–402 个颜色像素（差值大于 32 的 10–17 个）。数字与原因见 [rtl.md](rtl.md) 第 5 节。
  测试：`tests/test_bake_shared_edge.py::test_owner_is_first_arrived_patch`（把属主改回面片号最小会失败）。
  同日起「同一条边」按缝合的邻接表认（边界控制点的值相同，`stitch_stream.edge_table`），不再用 `disp_edge` 的拓扑边号；笼顶点仍按顶点号。
  正式资产三个机位只变 1 个像素，原因与数字见 [rtl.md](rtl.md) 第 5 节。
  只归并被两个及以上面片用到的边（只有一个面片用到的边上相邻子片的公共端点各算各的，正式资产上它们本来就逐位相同，画面不变）。
  同一件事的流式版本（硬件定义）在 `sru/core/owner_stream.py::fix_positions`，与本函数逐顶点相同。
- 被剔除的原始面片：模型在开始前就把它们对边的引用扣掉（用了整帧的 `prep.accepted`）。硬件要到处理那个面片时才知道它被剔除。
  这只影响边的释放时刻和缓冲峰值，不影响补出的三角形；RTL 的释放时刻会晚一些，峰值要在 RTL 里重新统计。
- 邻接表是按这一帧的控制点数值分的组。带动画时控制点每帧在变，邻接表要按拓扑离线定一次；
  「静止姿态下数值重合、但拓扑不相邻」的边（原语规范 14.9 第 3 条）在这种表里怎么处理还没定。
- 位置偏差等诊断统计（`common_dev_*`、`raise_power_*`）流式模型不出。

## 14. 帧周期模型（按 RTL 实测校准，2026-11-24，已定事项第 42 条）

**结论：`sru/core/cycle_model.py` 的排队模型对 6 个整帧的估算与 RTL 仿真相差 −2.1% 到 +4.4%，一帧估算约 2–3 秒。** 旧的纸面模型 `golden.frame_cycles`（顶点 1 + 四边形 12 + 写入 2）保留，但它没有前端，不再用来判断帧率。

运行：

    python -m tools.cycle_report --camera upper --lanes 4            # 机位 upper / full / face，路数 1 / 2 / 4
    python -m tools.cycle_report --camera face --lanes 4 --hiz off --qdepth 32

模型结构（按子片、按四边形推进的整数时间戳递推，常数集中在 `DEFAULT_PARAMS`，不按机位分别调）：

- 前端每个子片串行：收顶点（每顶点 1 拍）→ 角点表 12 拍 → 等缝合登记（68 拍 + 每个接口片顶点约 1.06 拍）→ 查边（每条 16 拍 + 每条应答 1 拍）→ 回放（每顶点 1 拍，四边形经 Hi-Z：开 4 拍 / 条、关 1 拍 / 条）→ 其它 3 拍；另有等上游一项。
- 四边形按 `sru_lane_map` 的规则进各路队列（默认深 8），队列满则回放被挡。每路服务时间 = 12 拍建立 + 每个候选像素 1 拍（多路时每片段再加 1 拍，共用 z-buffer 写口）。
- 位移装载与颜色装载共用 DDR 读口：一次只服务一条命令，每条固定往返 46 拍 + 4 拍 + 每字 1 拍。

与 RTL 的对照（2026-11-24；RTL 是 Questa 整帧仿真，测试平台反压 50%、DDR 模型为命令队列深 4、每条随机等 2–20 拍）：

| 帧 | 模型 | RTL | 误差 | 备注 |
|---|---:|---:|---:|---|
| 4 路胸像 | 2 923 523 | 2 957 204 | −1.1% | 用它定常数 |
| 4 路全身 | 3 578 383 | 3 426 947 | +4.4% | |
| 4 路脸 | 5 446 981 | 5 562 723 | −2.1% | |
| 单路胸像（Hi-Z 关） | 3 931 254 | 3 923 029 | +0.2% | |
| 2 路胸像 | 3 150 166 | 3 098 582 | +1.7% | 没参与校准；RTL 是 11-24 凌晨的代码（之后帧拍数 +0.2%） |
| 4 路脸（Hi-Z 关） | 6 822 867 | 6 825 539 | −0.04% | 没参与校准；RTL 是 11-23 的代码（之后脸部帧 −0.6%） |

前端各段每子片平均拍数，4 路胸像 / 全身 / 脸的误差：等缝合登记 +2.0% / +2.2% / −2.3%，查边 −0.1% / −0.1% / −0.5%，回放被挡 −6.9% / +5.3% / −2.0%。

已知偏差（代码里也有说明）：

- 「等上游」是降阶模型（每顶点固定速率），分不出位移装载在 DDR 上的排队：全身多估 5.6 拍 / 子片，单路胸像多估 12 拍 / 子片（同时回放被挡少估，整帧仍只差 0.2%）。
- 颜色装载等待只作诊断，不进总拍数：4 路胸像少估 12%–16%，单路多估 34%。
- Hi-Z 用金模型整帧重建的块表，比 RTL 边写边维护的表多剔 6%–26% 的四边形，偏乐观。
- 队列深度的敏感性在胸像上偏大：8 → 64 模型 −8.5%，RTL（11-23 的代码）−4.6%；全身、脸对得上。
- 帧首清空与帧末读出不计（远小于 1%）。

模型给出的两个结论（供以后做前端优化时参考，没有 RTL 对照）：

- 只让下一个子片的收顶点 / 角点表与当前子片的查边 / 回放重叠，整帧几乎不变（−0.05%）：收顶点提前结束后，「等缝合登记」从 57 拍涨到 80 拍，把省下的吃回去。
- 如果下一个子片的缝合登记也能与当前子片的查边 / 回放重叠，4 路胸像 292 万 → 213 万（−27%），这时填充成为瓶颈（回放被挡 48 → 111 拍 / 子片）。也就是说卡住前端的是「上一个子片登记完才能查边」这条依赖，不是搬顶点。

测试：`tests/test_cycle_model.py`（小场景的单调性与守恒；资产在时 4 路胸像落在 RTL 的 ±10% 内）。
