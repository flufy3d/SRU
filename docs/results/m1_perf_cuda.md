# M1 性能：可选的 CUDA（CuPy）后端（批处理改造之后）

## 一句话结论

批处理改造之后重新接上 CuPy 后端，**溟月三机位单帧 1.68 / 6.05 / 1.83 s → 0.71 / 0.72 / 0.95 s
（2.4× / 8.4× / 1.9×）**，逐位不变：第 16、45 帧三个机位的 18 个数组全部
`np.array_equal`，茶壶/圆环/溟月的 23 个全字段 + 全部 stats 也一致。加速集中在
填充 -> 裁决 -> 打包这条链（脸部近景 5.0 → 0.18 s）；`prepare` 与 `stitch` 仍是
Python 控制流为主，合计占 GPU 单帧的 60–70%，是现在的主要上限；400×300 片段用
4 进程 CPU（28.3 s）仍快于单进程 GPU（34.7 s），因为此刻瓶颈是内存带宽与串行模拟。

## 环境与安装（实测）

| 项 | 值 |
|---|---|
| GPU | RTX 5080 Laptop 16 GB（驱动 616.92，CUDA UMD 13.4） |
| CuPy | 14.2.0（`cupy-cuda13x`） |
| CUDA 运行时/头文件 | `[ctk]` extra 的 cuda-toolkit 13.5（nvrtc 13.5.37） |
| Python / numpy | 3.12.13 / 2.5.4 |

```bash
uv pip install --python .venv/Scripts/python.exe "cupy-cuda13x[ctk]"
# CUDA 12 驱动：cupy-cuda12x[ctk]。[ctk] 不能省：没有 CUDA 头文件时连 cp.arange 都会在 JIT 失败。
```

`requirements.txt` / `pyproject.toml` 里 CuPy 只作为可选依赖（`[project.optional-dependencies] cuda`），
默认安装不含它；没有 CuPy 或没有显卡时 `tests/test_backend_cuda.py` 整个文件 skip。

## 命令

```bash
# 逐位一致（3 机位，第 16 / 45 帧）。第 4 个参数 cuda 时脚本会 set_backend('cuda')
.venv/Scripts/python.exe -u scripts/tools/bitcmp.py   D:/Projects/SRU gpu cuda
.venv/Scripts/python.exe -u scripts/tools/bitcmp45.py D:/Projects/SRU gpu cuda
.venv/Scripts/python.exe -c "import numpy as np; a=np.load('tmp/bitcmp_head.npz'); b=np.load('tmp/bitcmp_gpu.npz'); print([k for k in a.files if not np.array_equal(a[k],b[k])])"

# 全字段 + stats（茶壶 / 圆环 / 溟月；第 3 个参数是后端）
.venv/Scripts/python.exe -u scripts/tools/cudab/cmp_full_be.py D:/Projects/SRU gpucheck_cpu cpu
.venv/Scripts/python.exe -u scripts/tools/cudab/cmp_full_be.py D:/Projects/SRU gpucheck_gpu cuda

# 速度：单帧（首帧 + 预热后 3 次）
.venv/Scripts/python.exe -u scripts/tools/cudab/bench.py cuda 0 3
.venv/Scripts/python.exe -u scripts/tools/cudab/bench.py cpu  0 3

# 分阶段（每个阶段前后 sync，含传输与启动开销）
.venv/Scripts/python.exe -u scripts/tools/cudab/prof.py 0 cuda 3
.venv/Scripts/python.exe -u scripts/tools/cudab/prof.py 0 cpu  3

# 30 帧 400×300 带贴图片段
.venv/Scripts/python.exe -u scripts/m3_3_render_clip.py --textured --frames 30 --workers 4 --no-video
.venv/Scripts/python.exe -u scripts/m3_3_render_clip.py --textured --frames 30 --workers 4 --backend cuda --no-video

# 全量测试（默认 CPU 后端）
.venv/Scripts/python.exe -m pytest -q
```

`tmp/cudab/` 里的脚本是本次实验用的，不入库（按约定实验脚本放 `tmp/`）。

## 速度

### 单帧（溟月 `tmp/mingyue_5000.sru`，第 16 帧，带贴图；`bench.py`）

| 机位 | CPU 改前 | CPU 改后（3 次） | GPU 预热后（3 次） | GPU 首帧 | GPU 加速 |
|---|---|---|---|---|---|
| 胸像 400×300 | 1.73 | 1.68（1.69/1.76/1.68） | **0.71**（0.71/0.75/0.73） | 2.13 | 2.4× |
| 脸部近景 480×480 | 6.45 | 6.05（6.48/6.29/6.05） | **0.72**（1.12/0.72/0.72） | 1.98 | 8.4× |
| 全身 300×400 | 1.97 | 1.83（1.93/1.98/1.83） | **0.95**（1.00/0.95/0.95） | 2.51 | 1.9× |

- CPU 改前是本次开工时用同一个 `scripts/tools/bitcmp.py` CPU 后端测的（1.73/6.45/1.97）。
  CPU 改后略快 2–6%，来自 `normal.py` 把 `_floor_log2` / 块浮点移位量改成整数位长
  （原来 63 次 `np.where` 循环），逐位结论不变。
- GPU 首帧包含约 0.9 GB 贴图（位移 + 颜色，各 469 MB）上传与内核编译；同进程之后
  贴图、模板表、LUT 都常住显存，不再传输。

### 分阶段（`prof.py`，每个阶段边界 `sync()`；稳态 3 次取小，秒）

胸像 400×300：

| 阶段 | CPU | GPU | 说明 |
|---|---|---|---|
| `apply_stencils` | 0.193 | **0.001** | 模板乘加 + 结果留在卡上 |
| **`prepare`** | 0.472 | **0.354** | 投影/法线/位移采样上卡；`dice_with_tangents`、分层控制流仍在 CPU |
| **`stitch.build`** | 0.141 | 0.139 | 没搬（见下） |
| `render_prepared` 合计 | 0.639 | **0.141** | |
| ├ 填充 `_fill_quads`（两遍 Hi-Z） | 0.444 | 0.102 | |
| ├ 裁决 `_resolve`（两遍） | 0.157 | 0.011 | GPU 用散射取最小，不用 unique |
| ├ `hiz_cull` | 0.012 | 0.014 | 只把第一遍深度取回一次做块表 |
| └ 打包 `_pack_frame`（G-buffer + 着色） | 0.017 | 0.012 | |
| `deferred_color` | 0.047 | **0.008** | 颜色贴图常住显存 |

脸部近景 480×480：

| 阶段 | CPU | GPU |
|---|---|---|
| `apply_stencils` | 0.137 | 0.001 |
| `prepare` | 0.213 | 0.398 |
| `stitch.build` | 0.011 | 0.014 |
| `render_prepared` 合计 | 4.996 | **0.177** |
| ├ `_fill_quads` | 3.827 | 0.119 |
| ├ `_resolve` | 1.034 | 0.022 |
| ├ `hiz_cull` | 0.017 | 0.017 |
| └ `_pack_frame` | 0.095 | 0.018 |
| `deferred_color` | 0.109 | 0.010 |

全身 300×400：

| 阶段 | CPU | GPU |
|---|---|---|
| `apply_stencils` | 0.144 | 0.001 |
| `prepare` | 0.596 | 0.467 |
| `stitch.build` | 0.192 | 0.188 |
| `render_prepared` 合计 | 0.759 | **0.193** |
| ├ `_fill_quads` | 0.543 | 0.150 |
| ├ `_resolve` | 0.171 | 0.012 |
| ├ `hiz_cull` | 0.018 | 0.018 |
| └ `_pack_frame` | 0.022 | 0.013 |
| `deferred_color` | 0.047 | 0.008 |

读法：

- **填充/裁决/打包**是这次真正赚到的：脸部近景那些 1.34 M 条写入、56440 个微四边形
  在 CPU 上 5 s，在 GPU 上 0.18 s。填充按 32768 个四边形一批提交（CPU 每批 8192），
  一次内核处理整批；CPU 上批大小只影响 Python 循环次数，裁决与发射顺序都由
  「像素 + 深度 + 发射序」决定，所以批大小不改变结果。
- **`prepare` 只快 20–25%**，脸部近景甚至持平：这段的主要开销是 `dice_with_tangents`
  的逐行前向差分（CPU，脸 0.07–0.11 s）、分层拆分控制流、以及每分组一次
  「上传控制点 -> 取回顶点」的往返（9 个 (ku,kv) 组 × 约 10 次同步）。要再快得把
  所有分组拼成一批做定点舍入/投影/法线/位移采样。
- **`stitch.build` 完全没搬**：它依赖 `np.unique(axis=0)` 与 `lexsort` 的分组编号/
  配对顺序，属于「语义要先逐位验证」的步骤，本任务按约定留在 CPU。它在胸像/全身
  是 0.14–0.19 s（GPU 单帧的 20%），脸部只有 0.01 s。

### 30 帧 400×300 带贴图片段（`scripts/m3_3_render_clip.py --textured --frames 30`）

新增 `--backend cpu|cuda`（默认 cpu）；cuda 时强制 `--workers 1`（多进程各自上传
约 1 GB 贴图会抢显存）。

| 方式 | 总秒数 | 序列墙钟 | 每帧渲染 | 说明 |
|---|---|---|---|---|
| CPU `--workers 4` | **28.3** | 28.3 | 3.28（4 进程平摊） | 每进程各持一份 0.9 GB 贴图，4 进程时单帧从 1.6 掉到 3.3（内存带宽） |
| CPU `--workers 1` | 54.7 | 54.1 | 1.62 | 单进程基准 |
| CUDA（单进程） | 34.7 | 33.8 | **0.86** | 首帧含上传；模拟（弹簧 + 控制点）串行约 3.4 s |

**GPU 在整段上输给 4 进程 CPU**：单进程 GPU 出图比单进程 CPU 快 1.58×（34.7 vs 54.7 s），
但 CPU 的 4 进程并行正好抵消了这一点还多出 20%。原因是这段片段的时间由两件事主宰：
渲染写入是**内存带宽型**（4 份进程比单卡更吃带宽，CPU 侧每帧从 1.6 涨到 3.3 s），
而弹簧模拟/控制点更新（每帧约 0.11 s）只能串行，GPU 后端不改变它。逐帧 400×300
的 GPU 渲染只有 0.86 s，剩下 0.25 s 是模拟与图像编码。

## 逐位一致（实测）

1. **`scripts/tools/bitcmp.py`（第 16 帧）与 `scripts/tools/bitcmp45.py`（第 45 帧）**：三个机位各
   patch_id / depth / u / v / rgb / keep 共 18 个数组，与基准
   `tmp/bitcmp_head.npz`、`tmp/bitcmp45_head.npz` 全部 `np.array_equal`：
   `diff []` / `diff []`。
2. **全字段对照**（`scripts/tools/cudab/cmp_full_be.py`，茶壶、圆环、溟月胸像）：
   `depth / patch_id / u / v / normal / gbuffer / color`（23 个数组）CPU 与 GPU
   逐位相同；`stats` 逐键相同（`writes`、`quads`、`subpatches`、`vertices`、
   `covered_pixels`、`seam_*`、`hiz_*`、`hit_rate_*`、`stencil_*` 等）。
   同一脚本的 CPU 输出与改动前的 `tmp/m1perf/cmp_head.npz` 也逐位相同，说明
   CPU 基准没被这次改动动过。
3. **裁决语义**：CPU 用 `lexsort((seq, depth, pixel))` + `unique` 取每像素首条；
   GPU 改为「按像素散射取最小深度 -> 最小子片号 -> 最小局部序号 -> 最早发射」。
   `np.lexsort((px,py,loc,sub))` 的主键是最后一个 `sub`，所以「先发射」在像素内是
   `(sub, loc)` 字典序——这一条第一版写反了，被全帧对照抓到（见下）。
   `tests/test_backend_cuda.py::test_resolve_matches_cpu_on_ties` 用大量并列写入
   单独锁定这一条。
4. **CuPy 语义验证**：`lexsort`（拼成 2×N / 4×N 的键矩阵，CuPy 的签名与 numpy
   不同）与 `minimum.at` 在 1.4 M 行含大量重复键的随机数据上与 numpy 逐位相同；
   `unique` 也试过（同样一致）但裁决不用它。int64 的负数整除、算术右移、
   int64 溢出回绕、uint64 打包移位都与 numpy 一致。
5. 全量测试：**365 passed in 50.72s**（360 + 本文件的 5 项），见下。

验证过程中被逐位对照抓到并修掉的问题：

- 裁决的并列顺序写反（先 `loc` 后 `sub`）；
- `_fill_quads` 里把顶点数组改名成 `vv` 与「插值后的 v」重名（CPU 路径也坏了，
  被溟月全帧对照当场抓到）；
- `normal.py` 的 LUT / `golden.reciprocal` 在「小 numpy 数组 + GPU 后端」时用了
  `device_const` 返回的显卡数组，numpy 与 cupy 混算。改成按数组所在后端取 LUT。

## 做了什么

### `sru/xp.py`（新的薄层，约 160 行）

- 默认 `xp is numpy`；`SRU_BACKEND=cuda` / `xp.set_backend("cuda")` 切换，不可用时
  抛错而不是静默降级。`pick(n)` / `pick_arrs(*a)` 按元素数（默认 20000）挑后端，
  `module_of(a)` 按现有数组的类型挑（跨阶段传递时用）。
- `device_const(obj, tag, arr)`：贴图、模板表、倒数/rsqrt LUT 按对象身份只上传一次。
- `asnumpy` / `asarray` / `sync` / `clear_cache`。

### 搬到显卡的部分

| 模块 | 内容 |
|---|---|
| `golden.apply_stencils` | 模板乘加（14300×16×K×3 的 gather + int64 加权和），结果留在卡上 |
| `golden.view_transform` | 控制点视图变换（整数矩阵乘 + 整数半到偶舍入，替掉浮点 `@`/`rint`） |
| `golden.reciprocal` / `project` / `_project_ctrl_points` / `_estimate_lengths_batch` | 倒数单元与投影（含每层整批的密度估计） |
| `normal.py` | 块浮点、rsqrt、法线、八面体编码/解码（LUT 常住显存） |
| `fill._round_div_half_even` / `_sample_attr_q16` | 定点舍入、位移贴图双线性采样 |
| `fill._fill_quads` 及其帮助函数 | 候选像素展开、边函数、重心插值、法线归一化（整批 32768 四边形） |
| `fill._resolve` | z-buffer 裁决（散射取最小；发射流用 `lexsort`，已验证） |
| `fill._block_max_depth` / `hiz_cull` | Hi-Z 块表（第一遍深度取回一次，剔除表在 CPU） |
| `fill._pack_frame` + `golden._pack_gbuffer` / `_shade_flat` | G-buffer 打包与 Lambert |
| `golden.deferred_color` + 贴图采样 | 每像素 4 次贴图 gather、RGB565 插值、alpha keep |

链路：`apply_stencils -> prepare`（每层取回 4 个小结果数组）`-> stitch`（CPU）
`-> render_prepared`（填充、裁决、Hi-Z、打包全程在卡上，两遍 Hi-Z 不下载中间帧）
`-> deferred_color`（贴图常住显存）-> 取回 rgb/keep。**单帧最后只下载一次**
帧缓冲（depth/patch/u/v/normal/sub/gbuffer/color/seam/emit）。

### CPU 路径

默认后端下 `xp is numpy`，每个热点函数里 CPU 分支与改动前逐条相同（只多一次
`is_gpu()` 或 `module_of()` 比较，纳秒级）。全量测试 44.5 s（改动前 44.5–46 s），
单帧 CPU 1.68/6.05/1.83 s（改前 1.73/6.45/1.97 s）。

## 没做到的部分 / 说明

按 GPU 单帧（胸像 0.71 s / 脸部 0.72 s / 全身 0.95 s）的比例：

1. **`stitch.build` 没搬**（胸像 0.139 s ≈ 20%，全身 0.188 s ≈ 20%）。它用
   `np.unique(axis=0)` 给边界分组编号、用 `lexsort` 排配对与扇形顺序；这些语义
   可以验证但工作量不小，收益只有五分之一，按约定留在 CPU。
2. **`prepare` 只搬了数值部分**（胸像 0.354 s ≈ 50%，全身 0.467 s ≈ 49%）：
   `dice_with_tangents` 的逐行前向差分、分层拆分控制流、`_patch_edges` 的 14300 次
   元组构造、`sub_id` 分组循环仍在 CPU；每个 (ku,kv) 组还有「上传控制点 -> 取回
   顶点」的往返（9 组 × 约 10 次同步）。把全部分组拼成一批可以把这部分再砍掉
   一半左右，本次没做。
3. **两遍 Hi-Z 之间取回一次深度**（H×W int64，胸像 0.96 MB）：为了让 `hiz_cull`
   完全复用原来的 CPU 实现（它含 `minimum.at` 散射与块表循环）。这点传输在
   0.01 s 量级。
4. **`hiz_mode="incremental"` 与 `rule="point"` 不搬**：单遍增量模式每桶一次
   内核启动（64 桶），小批反而慢；点采样没有填充成本。两者都在 `_fill_quads`
   里显式 `gpu=False` / 走 numpy 路径，结果与 CPU 逐位相同（默认配置用不到）。
5. **贴图上传**：位移 + 颜色合计约 0.9 GB，首帧 1.4 s 左右；只在进程内第一次
   用某份贴图时发生，片段渲染/多机位共享。没有做分块/压缩上传。
6. 只测了 RTX 5080 Laptop（16 GB）。填充批大小 32768 四边形是按这块卡的显存与
   启动开销选的；更小的卡上应调小 `SRU_GPU_MIN_QUADS` 或批大小。

## 全量测试

```
.venv/Scripts/python.exe -m pytest -q
365 passed in 50.72s       # 360 项原有 + tests/test_backend_cuda.py 的 5 项
```

`tests/test_backend_cuda.py`：没有 CuPy 或没有显卡时整个文件 skip；有显卡时用
160×120 茶壶（强制 `MIN_QUADS=0` 让填充走 GPU）做逐字段、颜色、写入流与 stats
对照，加一个「切回 cpu 不粘状态」和一个含大量并列的裁决对照，整文件 1.7 s。

## 复核与去留（2026-11-16）

独立复核：`scripts/tools/bitcmp.py` / `scripts/tools/bitcmp45.py` 的 CPU 与 CUDA 输出都与改动前基准逐位相同；单帧 GPU 0.66 / 0.65 / 0.89 秒，
CPU 1.69 / 6.44 / 1.85 秒；全量测试 365 项通过，52 秒。

整段 90 帧 400×300 带贴图片段（`expression_combo`）实测：CPU 4 进程 **62 秒**，GPU 单进程 **92 秒**（批处理和多进程之前是 875 秒）。
小分辨率片段用 CPU 多进程更快；近景和高分辨率单帧用显卡快 3–10 倍。

用户决定保留为可选后端，默认仍是 CPU。此后修改金模型时两条路径都要保持逐位一致。
