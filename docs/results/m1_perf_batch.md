# M1 性能：金模型单帧批处理（fill.prepare / stitch.build）

## 结论

把一帧里两段「逐面片 / 逐边」的 Python 循环改成跨面片的整批 numpy 数组运算后，
溟月胸像机位（400×300，`tmp/mingyue_5000.sru`，带贴图）单帧 **9.42 s → 1.67 s（5.6×）**，
三者截面图逐位不变：patch_id / depth / u / v / normal / gbuffer / color / keep 与全部
stats 都一致，全量测试 360 项通过（46.2 s）。金模型仍然只有整数运算。

| 项 | 改动 | 单帧耗时（胸像，3 次取小） | 逐位一致 |
|---|---|---|---|
| 1 | `golden.build_stencil_terms` 按资产对象缓存 | 0.826 s → 0（同进程第二次起） | ✅ |
| 2 | `fill.prepare` 自适应拆分改成按层整批 | 5.002 s → 0.555 s（−4.45 s） | ✅ |
| 3 | `stitch.build` / `_collect_pieces` 整数组化 | 2.403 s → 0.152 s（−2.25 s） | ✅ |
| 4 | `patch.dice_with_tangents` 的逐组小循环 | 未做（见「没做到的部分」） | — |

## 命令

```bash
# 逐位一致（3 个机位：胸像 400x300 / 脸部近景 480x480 / 全身 300x400，第 16 帧）
.venv/Scripts/python.exe -u scripts/tools/bitcmp.py D:/Projects/SRU/tmp/head_tree head    # 基准（已存在 tmp/bitcmp_head.npz）
.venv/Scripts/python.exe -u scripts/tools/bitcmp.py D:/Projects/SRU new
.venv/Scripts/python.exe -c "import numpy as np; a=np.load('tmp/bitcmp_head.npz'); b=np.load('tmp/bitcmp_new.npz'); print([k for k in a.files if not np.array_equal(a[k],b[k])])"

# 分阶段计时（无剖析器开销）
.venv/Scripts/python.exe -u scripts/tools/m1perf/prof.py 3

# 全字段 / 非模板路径 / 中间结果 / 弦高准则 对照（脚本在 tmp/m1perf/，不入库）
.venv/Scripts/python.exe -u scripts/tools/m1perf/cmp_full.py <root> <tag>      # 茶壶、圆环、溟月：depth/patch/u/v/normal/gbuffer/color + stats
.venv/Scripts/python.exe -u scripts/tools/m1perf/cmp_prep.py <root> <tag> <cam> # prepare+stitch 的 q0..q3/qpatch/qsub/qlocal/qseam/qpad、subs、缝合统计、seam_pairs
.venv/Scripts/python.exe -u scripts/tools/m1perf/cmp_chord.py <root> <tag>     # chord_px 路径

# 全量测试
.venv/Scripts/python.exe -m pytest -q
```

## 速度

`bitcmp.py` 每个机位渲染两遍、报告第二遍的秒数；改动前后各跑 3 次：

| 机位 | 改前（3 次） | 取小 | 改后（3 次） | 取小 |
|---|---|---|---|---|
| 胸像 400×300 | 9.53 / 9.42 / 9.73 | **9.42** | 1.67 / 1.67 / 1.68 | **1.67** |
| 脸部近景 480×480 | 7.52 / 8.09 / 8.34 | **7.52** | 6.34 / 6.55 / 6.47 | **6.34** |
| 全身 300×400 | 11.77 / 11.94 / 12.01 | **11.77** | 1.95 / 2.04 / 2.03 | **1.95** |

分阶段（胸像机位，`scripts/tools/m1perf/prof.py` 3 次取小，稳态 = 同进程第二帧起）：

| 阶段 | 改前 | 改后 | 变化 |
|---|---|---|---|
| stencil_terms | 0.826 | 0.000 | 缓存命中 |
| apply_stencils | 0.218 | 0.222 | — |
| **prepare** | **5.002** | **0.555** | −89% |
| **stitch** | **2.403** | **0.152** | −94% |
| render_prepared（填充+裁决+打包） | 0.755 | 0.738 | — |
| deferred_color | 0.055 | 0.050 | — |
| 合计 | 9.26 | **1.72** | −81% |

第一帧还要多付一次 `build_stencil_terms`（0.86 s，之后同进程内为 0；换资产/换进程要重算一次）。

脸部近景只快了 16%：那一帧 prepare+stitch 省下 0.60 s（0.782+0.255 → 0.419+0.017），
其余 6 s 在填充/裁决/打包（`render_prepared`），不在本次范围内。

## 做了什么

### 1. `golden.build_stencil_terms` 缓存（`sru/golden.py`）

结果只取决于资产里的四张模板表（邻域索引、行模板、行局部索引、权重），与相机、
控制点无关。按这四个对象的**身份**缓存（缓存持有它们并逐个校验 `is`，避免 id 被
回收复用后误命中），FIFO 上限 4 组。一帧 0.83 s 的纯整数整理降到 0。

### 2. `fill.prepare` 自适应拆分按层整批（`sru/fill.py`）

原来对每个面片单独推进 pending 队列：每轮只估计 1–4 片，一帧调用
`golden._estimate_k_batch` **10625 次**，时间几乎全是 numpy 小数组的调用开销。
现在把**同一层**（同一 BFS 轮次）里所有面片的待拆子片放进同一批：

- 估计（`_estimate_lengths`，即 `_estimate_k_batch(mode="maxadj", safety=1)`）、
  `_ks_from_lengths`、`_chord_k` 一帧只调 **2 次**（根层 + 第一层）；
- 密度/位宽判据（`split_*_density`、`split_*_bw`、`undersampled`、`bitwidth_splits`）
  逐条改成布尔数组运算，分支顺序与原实现逐条对应；
- 位宽判据 `patch.required_bits(ca,ku,kv) > 48` 改成一次整数比较：
  `required_bits` 的界是 `ca * coef(ku,kv)`，所以判据等价于
  `ca >= ceil(2^47 / coef)`。为此在 `sru/patch.py` 里把 `required_bits` 的系数抽成
  `required_bits_coef(ku,kv,basis)`（`required_bits` 本身改成 `ca*coef`，结果逐位不变），
  既去掉了上万次 Python 调用，也避免了批量乘法里 `ca*coef` 的溢出风险；
- 拆分：同一层里按「只拆 u / 只拆 v / 两个方向都拆」分三组，各调一次
  `patch.split_bezier_ctrl`（整批），再用 `键 = 层内元素序号*4 + 子片序号` 排回去，
  子片顺序与原实现完全一致（先 u 后 v；都拆时是 `(L,v0)(L,v1)(R,v0)(R,v1)`）。

**发射顺序**：ready 的生成顺序决定微四边形发射顺序，也就决定深度相等时的裁决。
每个子片带上是「第几个被处理的面片」（`ppos`），整批算完后对接受的子片按 `ppos`
做**稳定排序**——同一面片内的 pending 本来就是 BFS 序，因此这正好还原成逐面片推进
时的顺序。`sub_id`（同一面片内从 0 编号）在还原后按顺序重算，与旧值逐位相同。

其余随批处理一并去掉的逐面片开销：`ready` 的字典列表、`sub_counter`、
逐面片 `np.stack`，改为整数组（`r_pc/r_ku/r_kv/r_su/r_sv/r_iu/r_iv/r_pid/r_sub`）；
后面「切分+投影+法线」的分组循环直接对这些数组做花式索引。

### 3. `stitch.build` / `_collect_pieces` 整数组化（`sru/stitch.py`）

关键观察：公共边上的采样参数 `N[t]` 和顶点号 `V[t]` 都是**等差序列**
（步长 `2^(D-E)` 与 `nu1`/`1`，反向边整体反向），所以

- 每片不再建 `np.arange` 数组，只存 `(起点, 步长, 段数)`；
- 所有 `searchsorted`（一帧 13 万次）改成整数除法（`ceil((x-N0)/step)`）加端部夹取；
- 分组：边界组按**规范化控制点**（原序列与反序列中字典序较小者）分组，用
  `np.unique(axis=0)` 求等值类、再按数值字典序编号（与 Python 元组比较同序）；
  内部线组用 `(orig, axis, m, ss)` 打包成整数键升序。两类组都保持「E 组在前、
  按字典序；L 组在后」的迭代顺序；
- 配对、每个粗侧段的 `j0/j1/rail_len`、端点偏差统计、公共参数偏差直方图、
  扇形与末端角落三角形全部整批算，最后用 `lexsort(层内局部 k, 类型, 段序号)`
  把「每段 k 升序、角落紧跟该段扇形」的顺序排回来；
- `seam_pairs`、`raise_power_extra_*` 等统计同步向量化。

`sru/stitch.py` 今天刚修的「反向边参数顺序」(`nums = top - nums[::-1]`) 语义保留：
反向片子的 `N0 = top - (num0+n)*step`（仍升序），`V` 起点改成 `Vs+n*Vstep`、步长取负。
内部拆分层级线（L 组）没有「反向共享」概念，永远取正向 —— 这一条在验证时踩到了，
见下。

## 逐位一致（实测）

1. **`scripts/tools/bitcmp.py` 的 18 个数组全部 `np.array_equal`**（胸像 / 脸部近景 / 全身，
   patch_id、depth、u、v、rgb、keep）：`mismatch []`。
2. **补测的字段**（`scripts/tools/m1perf/cmp_full.py`）：`frame.normal`、`frame.gbuffer`、
   `frame.color`，以及 stats 里的 `writes` / `quads` / `subpatches` / `vertices` /
   `discarded` / `bitwidth_splits` / `k_histogram` / `hiz_*` / `hit_rate_*` 等全部一致
   （三个机位 + 茶壶 + 圆环，逐键比较 JSON，`diff {}`）。
3. **中间结果**（`scripts/tools/m1perf/cmp_prep.py`，三个机位各一份）：`prep.q0/q1/q2/q3`、
   `qpatch`、`qsub`、`qlocal`、`qseam`、`qpad`、`prep.subs`、`prep.seam_pairs`，
   以及 `prep.stitch`（`triangles`、`interfaces`、`degenerate`、`corner_triangles`、
   `common_dev_hist`、`endpoint_*`、`raise_power_*`）与 `prep.stats` 全部逐位相同。
4. **非模板路径**：茶壶（B 样条）与圆环的 depth / patch_id / u / v / normal / gbuffer
   一致；`chord_px` 分支（`_chord_k`）也一致。
5. 全量测试：**360 passed in 46.20s**（改动前 49–53 s）。

验证过程中被逐位对照抓到的三个批处理 bug（都已修）：
- `u1`/`v1` 边误用了 `at_lo` 判据（原实现的元组表里 `u1`/`v1` 的 `at_lo` 恒为 False），
  导致内部线被当成面片边界；
- 反向边界只反了 `N` 忘了反 `V`（顶点号序列），缝合连到错误的顶点；
- 内部拆分层级线（L 组）不该反转（原实现 `flip=False`），批处理里一度按边界控制点
  判了翻转。

## 没做到的部分 / 说明

- **第 4 项（`dice_with_tangents` 的小循环）没做。** 做完 1–3 之后它一帧
  `0.061–0.074 s`（9 个 (ku,kv) 组，每组 `(2^kv+1)×(2^ku+1)` 次顺序递推），约占
  单帧 4%；要再快得把前向差分的行/列递推改成整批扫描，收益小、风险大，按任务
  约定「做完 2 之后仍然显著才做」没动。
- `prepare` 里还剩两处逐面片的 Python 开销，各约 0.07 s/帧，未动：
  `_patch_edges`（`adjacent_power_diff_edges` 统计，14300 次元组构造）和
  `prep.subs` 的字典列表（`sru/stitch.py` 与历史脚本按字段名读取，保留接口）。
- `build_stencil_terms` 的缓存是**进程内**的：换资产对象、或新进程的第一帧仍要付
  0.83 s。没有做落盘缓存（那会引入资产身份/校验问题，不属于本任务）。
- 脸部近景的整体加速有限（16%），因为那一帧的时间在填充/裁决/打包（本次不改）。
- 规范/计划书没发现错误；本任务只在 `sru/fill.py`、`sru/stitch.py`、`sru/golden.py`、
  `sru/patch.py` 内改动，位宽（全 int64 中间量）、舍入方式、裁决顺序都没变，
  没有引入新依赖（`stitch.py` 仍然只 import numpy）。
- 没有新增测试：`tests/test_microquad.py::test_point_rule_matches_golden` 用 golden
  里**独立保留的逐面片拆分控制流**（`golden._render_integer`）逐位对照 fill 的
  depth/patch_id/u/v/subpatches/dicer_bits；缝合有三项专门测试（幂次不同、拆分层级
  不同、平面退化扇形）；茶壶/圆环/溟月的整帧逐位对照脚本放在 `tmp/m1perf/`（按约定
  实验脚本不入 `tests/`，但已在上面列出可复跑）。
