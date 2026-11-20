# RTL 与仿真

一句话：M5.0 仿真环境、M5.1 切分器已完成（2026-11-20），M5.2 进行中；本文记录 RTL 子系统的现状、每个子项从哪里取金模型、
以及写 RTL 要遵守的设计原则。RTL 的验收只有一条：仿真输出与金模型逐位一致（`AGENTS.md`）。
（2026-11-20 由原 `rtl-handoff.md` 第 5、8 节改写；该文件已删除，原文见 git 历史。）

相关文档：里程碑与验收见 [计划书](SRU-总体计划书.md) 第四节「M5 RTL 与仿真」；模块划分与编码约定见
`rtl/README.md`；板卡实测与预算见 [hardware-budget.md](hardware-budget.md)；环境与资产见 [setup.md](setup.md)。

## 1. 工具与板卡

- 仿真：Questa 2024.1（FPGA 机，`D:\questasim64_2024.1` 或环境变量 `QUESTA_ROOTDIR`）。计划书已定事项第 33 条的
  「用户自备商用仿真器」就是它。硬件实验室的 05、06 工程用它跑过批处理仿真（`vlib` / `vlog` / `vsim -c`）。
- 综合：Quartus Prime Pro 25.1，器件字符串 `10AXF40AA`（10AX115 级；不认时退回 `10AX115N4F40E3SG`）。
- 两个工具由用户安装维护，代理不安装、不升级。
- 板卡事实（时钟、DDR 接口、PR 区、外壳占用、速度等级、散热）见 [hardware-budget.md](hardware-budget.md) 第 1 节，
  来源是硬件实验室仓库 `../MS-FPGA1768-Hardware-Lab`，有冲突时以那边为准。

## 2. 各子项从哪里取金模型

| 子项 | 金模型入口 | 测试数据 | 要不要溟月资产 |
|---|---|---|---|
| M5.0 仿真环境 | — | 最小模块 | 不要 |
| M5.1 切分器 | 选切分幂次与拆分：`sru/core/fill.py::prepare`（内部的 `_ks_from_lengths` 与拆分循环）；面片设置与前向差分：`sru/core/patch.py`（基变换 `bspline_to_bezier_int`、差分初值 `fd_init_matrix`、`dice`、`dice_with_tangents`） | 茶壶、圆环（仓库内，`sru/scene/scenes.py`） | 不要 |
| M5.2 透视、填充与 z-buffer | `sru/core/golden.py`（`project`、`reciprocal`）、`sru/core/fill.py::render_prepared`（微四边形填充、裁决）、`sru/core/stitch.py`（缝合扇形）、`sru/core/zbuffer.py`（读-改-写与前递） | 同上 | 不要 |
| M5.2b 性能单元 | `sru/core/fill.py`（`bucket_of_patch`、`hiz_cull`）、`sru/core/golden.py`（`depth_bucket_order`、周期模型 `frame_cycles`） | 茶壶、圆环、溟月三机位 | 周期对比要 |
| M5.3 G-buffer 与延迟着色 | `sru/core/golden.py` 的 G-buffer 打包、`sru/core/normal.py`、`sru/shading/shade.py` | 茶壶 / 圆环；着色对拍用 `tmp/m41_shade.sru`，关闭阴影（已定事项第 37 条） | 着色部分要 |
| M5.4 贴图与 DDR | `sru/asset/textures.py::render_kwargs`（位移、颜色等级表）、`sru/asset/format.py` | `tmp/mingyue_5000.sru` | 要 |
| M5 之后：阴影 | `sru/shading/shadow.py`、`sru/shading/dsm.py`（默认按接收面分块，已定事项第 39 条）、`sru/shading/lighting.py` | 同上 | 要 |
| M5 之后：控制点更新 | `sru/rig/control_update.py`、`sru/rig/motion.py` | `tmp/m3_1_mingyue.sru`、正式资产 | 要 |

写 RTL 之前要先落地的金模型改动（各自单独提交，变了的基线如实写进 [golden-model.md](golden-model.md)）：

- 已定事项第 34 条：z-buffer 深度相等时的裁决与顺序无关。M5.0 之后、M5.2 之前（已完成，2026-11-20，见 golden-model.md）。
- 已定事项第 40 条：颜色贴图在填充阶段采样，G-buffer 的 u8、v8 换成 RGB565。M5.3 之前（见第 3 节第 9 条）。
  金模型已实现（2026-11-20），但**默认未启用**：脸部机位有 1 个深度并列像素因裁决键低 16 位变化换了赢家，
  不满足「逐位相同」；`render_lit(bind_color=True)` 可开，见 [golden-model.md](golden-model.md) 第 12 节。

规范依据：`docs/spec/primitive-fd-bicubic-v0.md`（0.7.0；位宽、舍入、公共边位移第 14 节）、
`docs/spec/asset-format-v0.md`（0.5.2）、`docs/spec/motion-state-v1.md`（1.1.0）、
`docs/spec/fixed-point-v0.md`、`docs/spec/gbuffer-v0.md`。
金模型与规范不一致时以金模型为准，并在对应子系统的现状文档里单独提出。

## 3. 设计原则

2026-11-20 与用户讨论后整理。第 1–8 条是写 RTL 的原则，第 9 条是一处金模型改动。
术语（选切分幂次、拆分、面片设置、前向差分、填充、缝合、路）见计划书 M5 节和 [golden-model.md](golden-model.md)。

1. **先定外壳，再写核心。** 静态区放 PCIe Gen3 x8 + DMA、两路 DDR4（加宽口，支持长突发和多个主端口）、
   PR 控制器、PLL 与复位、寄存器块（SHELL_ID/CAPS）、温度监控与过温停时钟；渲染核心整个放在 PR 区。
   外壳 ↔ 核心的接口（DDR 口数量 / 位宽 / 突发、寄存器口、帧缓冲布局）在 M5.1 之前写成规范，定了就不改——
   改了就要重编所有 persona，还要走 JTAG 加重启。
2. **PR 区里没有初值。** 倒数表、rsqrt 表、sRGB 表等查找表，由主机在 persona 启动时写入，或复位后由状态机生成。
   M20K 能否用 .mif 初始化，先查 Intel 文档确认再定写法。
3. **全部做成流。** 每级每拍处理一个元素（II=1）；片、四边形、像素三级数量差几十倍，级间用 FIFO 解耦。
   帧时间由最慢的一级决定，不是各级相加。
4. **随机访问只在片上 M20K。** DDR 只做顺序突发：按片的顺序成块读控制点和贴图，帧按顺序写出。
5. **拿乘法器换周期。** DSP 很充裕（1518 块，原预算只用约 3%）。四边形建立做成每拍一个，
   不照搬周期模型（`golden.frame_cycles`）里的 12 拍串行。
6. **填充 + z-buffer 做成 N 路并行，路数是参数。** 屏幕按小方块交错分给各路，每路独占自己那份 z-buffer，
   总存储量不变；深度相等的裁决与顺序无关（计划书已定事项第 34 条），所以多路结果仍与金模型逐位一致。
   先用 1 路做逐位一致验收，再扩到 2、4 路；目标 4 路。上游（切分、投影）1 路就够。
   2026-11-19 正式资产实测：脸部特写每帧 208 万次写入，1 路约等于整帧预算，4 路约 40%（含着色这一遍）。
7. **一切有上界。** 拆分深度、每片采样数、每纹素层数都要有最坏情况的上限；不接受无界链表、无界递归。
8. **主机算少、FPGA 算多。** 骨骼姿态和摇摆骨骼（`sru/rig/spring.py` 本来就是浮点）在主机算，每帧只传几 KB 矩阵；
   控制点更新及之后的一切在 FPGA 上。
9. **颜色贴图在填充阶段采样（计划书已定事项第 40 条）。** 现在 `sru/shading/shade.py` 在延迟着色时按（片号, u, v）对每个像素随机读 DDR。
   改为填充时按片的顺序预取贴图块、当场采样，RGB565 写进 G-buffer 原来 u8、v8 的 16 位（u、v 只有这一处在用），
   G-buffer 仍是 64 位。条件（用户 2026-11-20 定）：**不影响画质和速度**才改——改前改后整帧颜色要逐位相同，
   金模型出图时间不变慢；同时改 `docs/spec/gbuffer-v0.md` 并升版本。在写 M5.3 的 RTL 之前完成。

## 4. 现状

| 子项 | 状态 |
|---|---|
| M5.0 仿真环境 | ✅ 2026-11-20 |
| 外壳 ↔ 核心接口规范 | 草案 0.1.0，待用户确认（[`spec/shell-core-interface-v0.md`](spec/shell-core-interface-v0.md)） |
| M5.1 切分器 | ✅ 2026-11-20（没覆盖到的分支见 4.2） |
| 金模型：深度相等的裁决与顺序无关（已定事项第 34 条） | ✅ 2026-11-20，见 [golden-model.md](golden-model.md) 第 10 节 |
| 金模型：颜色贴图在填充阶段采样（已定事项第 40 条） | 实现完成但**默认未启用**（2026-11-20，脸部机位 1 个像素不逐位相同），见 [golden-model.md](golden-model.md) 第 12 节 |
| M5.2 透视、填充与 z-buffer | 进行中：倒数、投影、采样点截短三个单元已对拍；填充、缝合、z-buffer 未开始 |
| M5.2b 性能单元 | 进行中：深度分桶排序已对拍；Hi-Z、N 路填充未开始 |
| M5.3 G-buffer 与延迟着色 | 进行中：法线、G-buffer 打包、不缝合的整帧 G-buffer 已对拍；着色电路未开始 |
| M5.4 – M5.5 | 未开始 |

### 4.1 仿真环境（M5.0，2026-11-20 实测）

一条命令完成「导出向量 → `vlog` → `vsim -c` → 逐位比较」，退出码 0 一致 / 1 不一致 / 2 工具问题：

```bash
python -m tools.rtl_sim stream_reg                    # 直通模块，随机反压 50%
python -m tools.rtl_sim stream_reg --bp 0 --seed 9 --n 5000
python -m tools.rtl_sim stream_reg --corrupt --no-sim # 比较器自检，应得退出码 1
python -m pytest tests/test_rtl_vec.py tests/test_rtl_sim.py -q
```

- 组成：向量文件库 `tools/rtl/vec.py`（格式 `sru-vec-1`：二进制记录 + JSON 头，字段可宽于 64 位、可有符号；
  按顺序比较和按键排序后比较两种方式）；`tools/rtl/questa.py`（按 `QUESTA_ROOTDIR`、`D:/questasim64_2024.1/win64` 找 Questa）；
  用例表 `tools/rtl/cases.py`；入口 `tools/rtl_sim.py`；测试平台 `rtl/tb/`（`vec_source`、`vec_sink`、`tb_clkrst`）；
  直通模块 `rtl/src/sru_stream_reg.sv`。目录、模块表、编码约定见 `rtl/README.md`。不用 DPI。
- 仿真串行：入口先拿 `tmp/questa.lock`，再等机器上别的 `vsim / vlog / vopt` 进程结束（默认最多等 30 分钟，`--wait` 可改）。
  许可证能否同时跑多个仿真没有确认过。
- 实测（Questa 2024.1）：

| 运行 | 结果 | 仿真拍数 | 墙钟 |
|---|---|---:|---:|
| 默认（2000 条，seed 1，反压 50%） | 逐位一致，退出码 0 | 5034 | 约 4.5 s |
| `--bp 0`（2000 条） | 一致 | 2202（约 1 条 / 拍） | 约 5 s |
| `--bp 90`（2000 条） | 一致 | 25 214 | 约 4 s |
| `--seed 5 --n 20000` | 一致 | 48 376 | 约 4 s |
| `--corrupt --no-sim`（翻转期望值 1 位） | 报第 1000 条字段 `a` 不一致，退出码 1 | — | 0.6 s |
| 改坏 RTL（`m_data` 第 40 位取反，300 条） | 报字段 `c` 不一致，退出码 1；改回后 0 | — | — |

- pytest：`tests/test_rtl_vec.py` 15 条（纯 Python）、`tests/test_rtl_sim.py` 7 条（其中调用 Questa 的只启动一次仿真、300 条记录；
  没有 Questa 或 Questa 正忙时跳过），两个文件合计约 6 s。全量 pytest 见 [setup.md](setup.md) 第 3 节。
- 实测到的工具行为：`$fwrite("%u")` 按小端写 4 个字节，`vec_sink` 先倒字节再写；`$fatal` 之后 Questa 的退出码仍是 0，
  所以仿真成败靠日志里的 `TB_DONE` / `TB_TIMEOUT` / `Error` / `Fatal` 判定。
- 注意：记录末尾补到 4 字节倍数的那几位是填充位，不参与比较（直通用例里是最低 16 位）；测试平台顶层连线时只接字段位。

### 4.2 切分器（M5.1，2026-11-20 实测）

一句话：圆环和茶壶在 5 个机位下的全部采样点、每片的切分幂次和拆分结果，RTL 与金模型逐位一致。

```bash
python -m tools.rtl_sim --all                  # 全部 20 个用例的完整回归，约 95 s
python -m tools.rtl_sim dice_front_teapot      # 单个用例
SRU_RTL_SIM=all python -m pytest -q            # pytest 里也跑全部仿真（约 105 s）；默认只跑 stream_reg 和 dice_front_teapot 两次仿真
```

模块（`rtl/src/`）与各自的金模型：

| 模块 | 做什么 | 金模型 | 单元用例（记录数） |
|---|---|---|---|
| `sru_view_xform` | 控制点乘视图矩阵，Q12 半到偶舍入；9 个 20×16 乘法 | `golden.view_transform` | `view_xform`（50 024，含 24 个恰好半数的点） |
| `sru_bs2bz` | B 样条 → Bézier 基变换（放大 36 倍），只用移位加 | `patch.bspline_to_bezier_int` | `bs2bz`（3184） |
| `sru_recip` | 倒数单元，7 级，4 个乘法；查找表经写口装入 | `golden.reciprocal` | `recip`（200 000） |
| `sru_project` | 透视投影（64 位回绕语义与金模型相同），共 14 级，12 个乘法 | `golden.project` | `project`（119 835） |
| `sru_k_select` | 投影 16 个控制点，求可见性、是否跨近平面、两个方向所需幂次；16 拍 / 子片 | `fill._estimate_lengths` + `_ks_from_lengths` | `k_select`（10 368） |
| `sru_bezier_split` | de Casteljau 对半拆，半数远离零舍入 | `patch.split_bezier_ctrl` | `bezier_split`（20 000） |
| `sru_patch_split` | 自适应拆分控制器：判定、位宽判据、深度优先的有界栈（64 项，上界 49） | `fill.prepare` 的拆分循环（`subs` + `sub_pc`） | `patch_split_teapot` / `_torus` / `_teapot_close`（120 / 1152 / 196） |
| `sru_patch_setup` | Bézier 控制点 → 差分初值，4 级，只用移位加 | `patch.fd_init_state` | `patch_setup`（1184） |
| `sru_fd_dicer` | 双层前向差分，每拍一个采样点（位置 + 两个切向量），45 个 48 位加法器 | `patch.dice_with_tangents` | `fd_dicer`、`dicer_chain`（各 59 928） |
| `sru_dice_front` | 顶层：`bs2bz → patch_split → patch_setup → fd_dicer` | `fill.prepare` + `patch.dice_with_tangents` | 见下表 |

整体对拍（`sru_dice_front`，800×600，g = 4 像素；输出按（片号, 拆分路径, 行, 列）排序后比较，因为硬件深度优先、金模型广度优先）：

| 用例 | 场景 / 相机眼点 | 根面片 | 子片 | 采样点 | 拆分深度 u / v | 丢弃的工作项 | 仿真拍数（反压 50%） | 结果 |
|---|---|---:|---:|---:|---|---:|---:|---|
| `dice_front_teapot` | 茶壶 (0, 2.2, 4) | 32 | 120 | 11 000 | 2 / 1 | 0 | 22 808 | 一致 |
| `dice_front_torus` | 圆环 (0, 2.2, 4) | 1152 | 1152 | 16 450 | 0 / 0 | 0 | 46 275 | 一致 |
| `dice_front_teapot_close` | 茶壶 (0, 1.2, 2) | 32 | 196 | 22 988 | 3 / 3 | 6 | 46 349 | 一致 |
| `dice_front_torus_close` | 圆环 (1, 1, 1.6) | 1152 | 684 | 25 132 | 2 / 0 | 500 | 59 522 | 一致 |
| `dice_front_torus_inside` | 圆环 (1, 0.15, 0) 看向 (0, 0, 1) | 1152 | 279 | 19 069 | 2 / 1 | 932 | 66 201 | 一致 |

验证时做的破坏实验（每个模块至少一处，改坏后对应用例都返回 1，改回后返回 0）：切分器内层加法链少加一项、面片设置输出加 1、
倒数查表索引错一位、近平面比较 `>` 改 `>=`、拆分舍入不分正负、可见标志不置位、视图变换半到偶取反、拆分判定 `>` 改 `>=`、
顶层 `ku / kv` 接反。

过程中抓到的真问题：`sru_patch_split` 在「两个方向都拆、且 v 方向已拆过」时把子片的 `iv` 多乘了一次 2。默认机位下拆分深度不够，模块级用例没有暴露；
近景茶壶的整体对拍抓到（44 / 196 个子片），修正后加了模块级的近景用例。教训：单元用例要有会走到深层拆分的机位。

实测到的数字（给后面的预算用）：

- 切分寄存器：5 个机位里金模型报的最大位宽 48 位（近景茶壶与圆环内部机位），默认机位 47 / 44 位；RTL 按 48 位做。切向量实际 40 位（字段 52 位）。
- 拆分控制器每个工作项约 40–44 拍（其中 16 拍送控制点、约 16 拍等投影流水线）。它是串行的简单状态机，一次只处理一个工作项；
  正式资产 16 128 片、每帧上万个工作项时这里是几十万拍，要不要并行化在 G5 里看。
- 栈最大深度实测 7（上界 49，容量 64）。

没做到 / 没覆盖：

- 「拆到最深（每方向 8 层）仍不够密」的分支：5 个机位下 `undersampled_patches` 都是 0，RTL 按公式实现了但没有向量走到。
- `ku = kv = 4` 只在近景茶壶里出现（4 个子片）。
- `sru_view_xform` 只做了单元对拍，还没接进顶层（它在控制点表的上游，等控制点存储和面片索引读取做的时候一起接）。
- 背面剔除、弦高准则、`force_ks`、`max_k` 这些金模型里的可选路径没有做 RTL（默认路径不用）。
- 只在仿真里验证过，没有综合；栈「能推断成块存储器」未经综合确认。

### 4.3 透视、填充与 z-buffer（M5.2，进行中；2026-11-20 实测）

已对拍通过的单元（都在 `python -m tools.rtl_sim --all` 里）：

| 模块 | 做什么 | 金模型 | 用例（记录数） |
|---|---|---|---|
| `sru_vertex_q16` | 切分输出加回局部原点，除以 `fs_q`（9·2ⁿ 或 81·2ⁿ）半到偶舍入成 Q16；11 级，逐位长除法，不用乘除法器 | `fill.prepare`（`x_q / y_q / d_q`） | `vertex_q16_torus` / `_teapot`（38 754 / 33 304） |
| `sru_div_floor` | 有符号被除数、正除数的精确向下取整除法，64 位 ÷ 32 位默认 18 级 | `numpy.floor_divide`（`_fill_quads` 的插值） | `div_floor`（100 000） |
| `sru_quad_raster` | 微四边形 / 缝合扇形的覆盖判定（左上规则、扇形外扩 1/16 像素），边函数增量更新 | `fill._fill_quads`（覆盖） | `quad_raster_teapot` / `_torus` / `_teapot_close`（262 652 / 497 354 / 806 532 个片段） |
| `sru_quad_interp` | 重心权重插值深度、u、v（通道数是参数），每通道 12 个 22×16 乘法加一个除法器，共 24 级 | `fill._fill_quads`（深度 / u / v） | `quad_fill_teapot` / `_torus` / `_teapot_close`（同上） |
| `sru_zbuf` | 读-改-写，读延迟 2 拍，2 级同像素前递；深度相等比较 G-buffer 字；清空与读出状态机 | `zbuffer.run_zbuffer`、`fill.render_prepared`（depth + gbuffer） | `zbuf_small`、`zbuf_teapot` / `_torus`（整帧 480 000 像素，输入片段随机打乱） |
| `sru_rsqrt` | 倒数平方根，查找表经写口装入，11 级 | `normal._rsqrt_unit` | `rsqrt`（200 000） |

每个模块都做过破坏实验（改坏一处后对应用例返回 1）。`sru_zbuf` 缺一级前递只有小规模压力用例（64 个地址）抓得到，整帧用例抓不到。

实测到的数字（给预算和 G5 用）：

- 微四边形并不都小：正式资产三个机位下四边形包围盒的中位数 4–8 像素，但最大 99 / 189 / 31 像素（胸像 / 脸 / 全身），近景茶壶最大 319 像素；
  角点坐标都在 15 位（Q4）以内。所以填充单元按 20 位坐标、与金模型相同的 64 位回绕语义来做，没有假设「四边形只有几个像素」。
- 插值的中间量实际很小：三个场景里权重和 `den` 最大 21 位、三个乘积之和最大 38 位（按 64 位做的）。综合后如果除法器太大，可以按实测收窄并加越界标志。
- `sru_quad_raster` 第一版逐个判定包围盒里的每个候选像素，再加每个四边形约 14 拍建立：每写入一个片段约 3–4 拍、每个四边形 93–172 拍
  （金模型的周期模型是四边形 12 拍 + 写入 2 拍）。这是目前吞吐上最需要改的单元。

之后又对拍通过的单元：`sru_quad_assemble`（投影后的顶点流按行缓冲组成微四边形，`quad_assemble_*` 4 个用例）、
`sru_normal_tan` 与 `sru_normalize_q14`（顶点法线、片段法线归一化，各约 7.7 万条；`normal_tan`、`normalize_q14`）。

**深度通路整帧对拍（`sru_depth_pipe`，不含缝合，2026-11-20）。** 顶层把
`dice_front → vertex_q16 → project → quad_assemble → quad_raster → quad_interp → zbuf` 串起来，输入每个根面片的 16 个视图空间控制点，输出 800×600 深度图；
金模型一侧是 `fill.prepare` + `render_prepared`、不调用 `stitch_prepared`。四个机位全部 480 000 个像素逐位一致：

| 用例 | 根面片 | 被覆盖像素 | 从放行输入到通路排空的拍数（反压 50%） |
|---|---:|---:|---:|
| `depth_pipe_teapot` | 32 | 124 697 | 599 595 |
| `depth_pipe_torus` | 1152 | 247 528 | 1 048 733 |
| `depth_pipe_teapot_close` | 32 | 376 533 | 2 542 277 |
| `depth_pipe_torus_inside` | 1152 | 479 982 | 1 573 234 |

这些拍数是 1 路填充、没有排序和 Hi-Z、覆盖单元逐个判定候选像素的第一版数字，只说明功能对了，不代表最终吞吐。
破坏实验：像素地址的行列写反、顶点投影误用放大过的近平面参数，都返回 1。

**M5.2 的验收（含缝合的深度图逐位一致）还没有达到：缝合扇形的生成（`sru.core.stitch`）没做，这里有一个要用户拍板的取舍，见第 5 节。**
没覆盖到的分支：四个机位里没有任何一个四边形带深度无效的角点（`keep = 0` 的路径没有向量走到）；坐标越界和栈溢出两个错误标志在正式数据里都是 0。

### 4.4 性能单元（M5.2b，进行中；2026-11-20 实测）

- `sru_depth_sort`（深度分桶排序，金模型 `golden.depth_bucket_order`）：已对拍。用例 `depth_sort_scenes`（圆环 1152 片 + 茶壶 32 片两帧）、
  `depth_sort_random`（4 帧：随机正数、含负数、单面片、全相同）、`depth_sort_asset`（正式资产 16 128 片，胸像与脸两个机位）全部逐位一致；
  正式资产一帧 64 671 拍（约 4 拍 / 片），存储约 1.74 Mb（5 块 `PMAX` 项的存储器）。
  读金模型时发现两点，RTL 都照金模型做了：(1) 桶号能取到 `NB`（跨度恰为 `NB` 时），所以非负桶是 65 个而不是 64 个；
  (2) `lo = max(min(dmin), 1)`，`dmin <= 0` 的面片桶号为负且没有小的下界，RTL 把它们单独成一类用 4 趟 8 位基数排序。
  破坏实验：`step` 的向上取整改成向下取整，三个用例都返回 1。没覆盖到：提交的向量里桶号最多到 63（`b == NB` 的桶只在不进仓库的实验里对拍过）；
  `step` 的舍入差 1（`+NB` 与 `+NB-1`）只在跨度恰为 `NB` 的倍数时有区别，现有向量抓不到。
- 四边形级 Hi-Z、N 路填充：未开始。
- 每帧周期与 `golden.frame_cycles` 的对比：未开始（目前只有 4.3 节深度通路第一版的拍数）。

### 4.5 G-buffer 与延迟着色（M5.3，进行中；2026-11-20 实测）

- 已对拍的单元：`sru_rsqrt`、`sru_normal_tan`、`sru_normalize_q14`（见 4.3）、`sru_gbuf_pack`（八面体法线编码 + 64 位字拼装；用例 `gbuf_pack` 直接拿茶壶、圆环
  800×600 成品帧的 372 240 个被覆盖像素对拍，另加边界与随机，共 422 462 条）。八面体编码金模型用的是倒数单元而不是 `gbuffer-v0.md` 伪代码里的整除，RTL 以金模型为准，规范的文字还没改。
- **G-buffer 通路整帧对拍（`sru_gbuf_pipe`，参数模式、不含缝合）。** 在深度通路上加了顶点法线（与位置一路分叉、经两个 64 项 FIFO 汇合）、6 通道插值、片段法线归一化、
  G-buffer 打包，z-buffer 的载荷是 64 位字、深度相等时按字裁决。四个机位（`gbuf_pipe_teapot` / `_torus` / `_teapot_close` / `_torus_inside`）
  全部 480 000 个像素的「是否覆盖、深度、64 位字」与 `fill.render_prepared`（不缝合）逐位一致；拍数与深度通路基本相同（599 624 / 1 048 762 / 2 542 306 / 1 569 503）。
  破坏实验：法线错开一个采样点、`u8` / `v8` 去掉舍入项、载荷接 0，都返回 1。
  没覆盖到：四个机位里「同一像素深度并列」的只有 1 个像素（圆环内部机位），按字裁决主要靠 `zbuf_small` 用例验证。
- 没做：颜色模式（低 16 位 RGB565，等用户决定是否启用已定事项第 40 条）、MToon 着色电路、整帧颜色对拍。

## 5. 没做到 / 待定

- 外壳 ↔ 核心接口规范（第 3 节第 1 条）已写成草案，等用户确认；确认前不做 M5.4。
- 局部重配置下 M20K 能否用 `.mif` 初始化还没查 Intel 文档；接口规范按「不能」设计（查找表由主机写入）。
- z-buffer 比较用完整的 Q16 深度（倒数单元输入上限 28 位），而 [hardware-budget.md](hardware-budget.md) 第 3 节的 G-buffer 30.7 Mb 只含 16 位截短深度：
  每像素实际要存约 76 位（28 位深度 + 48 位其余字段），约 36.5 Mb。列入 G5 材料。
- 05_ddr4 外壳的 PR 区装不下 G-buffer，SRU 的外壳布局（重新划 PR 区或整体平铺）待定，见 hardware-budget 第 1 节。
- **缝合的硬件结构待用户确认（2026-11-20）。** 金模型的缝合（`sru/core/stitch.py`）是整帧一次性做的：把所有子片的边界按「边界控制点的数值」全局配对，
  再在粗侧与细侧之间补扇形。硬件做不了全局配对，需要：(1) 一张离线算好的邻接表（每片 4 条边各自的边号与方向；正式资产的 `DISP_EDGE` 块里已有 `patch_edge_id`，
  茶壶 / 圆环要由工具生成），用边号代替数值配对；(2) 片上的「边缓冲」，把先到一侧的边界顶点（位置、深度、u、v、法线，外加向内一排的位置）存到另一侧到达。
  按面片的自然提交顺序实测，边缓冲要同时存的量是：

  | 场景 | 子片 | 同时打开的公共边（最大） | 同时缓冲的边界顶点（最大） |
  |---|---:|---:|---:|
  | 茶壶 / 近景茶壶 | 120 / 196 | 11 / 11 | 261 / 397（另有片内拆分线 146 / 537） |
  | 圆环 | 1152 | 52 | 234 |
  | 圆环（相机在环内） | 279 | 28 | 281（另有片内拆分线 166） |
  | 正式资产 胸像 / 脸 / 全身 | 13 033 / 2844 / 15 961 | 1107 / 426 / 1107 | 3363 / 2735 / 3333 |

  每个顶点约 150 位，3400 个顶点约 0.5 Mb，片上放得下；但这个量取决于提交顺序——开了深度分桶排序（M5.2b）以后相邻面片不再相邻，要重新测。
  原语规范 14.9 第 2 条（边缓冲容量与提交顺序的约束）本来就是待定项。要确认的是：是否同意「离线邻接表 + 片上边缓冲」这条路，以及排序与缝合冲突时谁让谁。
- 器件速度等级未定（2 级或 3 级），影响 M5.5 主频结论。
