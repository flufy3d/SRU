# RTL

先有位精确的金模型（`sru/`），再写 RTL；验收是仿真输出与金模型逐位一致。
现状、运行命令和实测数字见 [`docs/rtl.md`](../docs/rtl.md)；本文只写目录、模块划分和编码约定。

## 目录

```text
rtl/src/    可综合源码（SystemVerilog），按数据流分子目录：
  common/   包、流寄存器、倒数 / rsqrt / 除法 / 归一化等运算单元
  dice/     切分与顶点：面片设置与拆分、前向差分、视图变换、顶点、法线、投影、四边形组装、前端
  stitch/   缝合与属主复制：边截取、目录、配对、缝合顶层、子片缓冲
  fill/     填充：覆盖判定、插值、G-buffer 打包、z-buffer、Hi-Z、一路填充
  tex/      贴图与 DDR：装载、采样、位移、片段颜色、读口仲裁、成品帧写出
  shade/    延迟着色
  top/      顶层：深度通路、单路 / 多路 G-buffer 通路
rtl/tb/     测试平台，子目录与 rtl/src/ 对应；common/ 里是可复用的流式数据源 / 接收端、时钟复位
rtl/vec/    从金模型导出的测试向量和仿真工作目录（不提交，已忽略）
rtl/syn/    Quartus 工程：只综合 SRU 核心，器件字符串 10AXF40AA（10AX115 级）
```

工具：Questa 2024.1 仿真、Quartus Prime Pro 25.1 综合，由用户安装维护（`docs/rtl.md` 第 1 节）。
板级工程（外壳、DDR4、PCIe）到上板阶段也建在本仓库，参考硬件实验室仓库 `../MS-FPGA1768-Hardware-Lab`，
复制过来的文件在文件头注明来源（计划书已定事项第 36 条）。

## 跑仿真

```bash
python -m tools.rtl_sim --list            # 列出用例
python -m tools.rtl_sim stream_reg        # 导出向量 → vlog → vsim -c → 逐位比较
python -m tools.rtl_sim --all             # 全部用例的完整回归
```

退出码：0 逐位一致，1 不一致，2 工具问题（找不到 Questa、编译或仿真出错、等仿真器超时）。
常用参数：`--seed`、`--bp`（随机反压的百分比，0 为关）、`--n`（记录条数）、`--corrupt --no-sim`（比较器自检，应得 1）。
仿真一律串行：入口会等别的 Questa 进程结束、并用 `tmp/questa.lock` 互斥。

## 模块划分

数据流：控制点 → 视图变换 → 面片设置（选幂次、拆分、基变换、差分初值）→ 前向差分切分 → 截短、投影 →
（排序、Hi-Z）→ 微四边形填充与缝合 → z-buffer / G-buffer → 延迟着色 → 帧写出。
计划书已定事项第 35 条：每帧前端（选幂次、拆分、排序、Hi-Z）都在 FPGA 上。

| 模块 | 功能 | 金模型入口 | 里程碑 |
|---|---|---|---|
| `sru_stream_reg` | valid/ready 寄存器片（仿真环境验收用的直通模块，也是各级之间的时序切分） | —（直通） | M5.0 |
| `view_xform` | 控制点乘视图矩阵，Q12 舍入 | `sru.core.golden.view_transform` | M5.1 |
| `patch_setup` | 取 16 个控制点，B 样条 → Bézier 基变换，差分初值 | `sru.core.patch`（`bspline_to_bezier_int`、`fd_init_matrix`） | M5.1 |
| `k_select` | 投影 16 个控制点，按相邻控制点屏幕间距选两个方向的切分幂次，可见性判定 | `sru.core.fill.prepare` 里的 `_estimate_lengths`、`_ks_from_lengths` | M5.1 |
| `patch_split` | 自适应拆分（de Casteljau 对半拆，有界队列），位宽判据 | `sru.core.fill.prepare` 的拆分循环、`sru.core.patch.split_bezier_ctrl` | M5.1 |
| `fd_dicer` | 双层前向差分，逐点输出位置与两个切向量，寄存器 ≤48 位 | `sru.core.patch.dice`、`dice_with_tangents` | M5.1 |
| `recip` | 倒数单元（256 项查找表 + 2 次牛顿） | `sru.core.golden.reciprocal` | M5.2 |
| `project` | 截短到 Q16、透视、Q4 像素坐标 | `sru.core.golden.project` | M5.2 |
| `quad_fill` | 微四边形覆盖判定（左上规则）与深度、u、v、法线插值 | `sru.core.fill.render_prepared`（`_fill_quads`） | M5.2 |
| `stitch_fan` | 相邻子片公共边的缝合扇形 | `sru.core.stitch` | M5.2 |
| `zbuf` | M20K 读-改-写，同像素前递；深度相等时比较 G-buffer 字（裁决与顺序无关） | `sru.core.zbuffer`、`sru.core.fill._resolve` | M5.2 |
| `depth_sort` | 深度分桶排序（只影响周期，不影响输出） | `sru.core.fill.bucket_of_patch`、`sru.core.golden.depth_bucket_order` | M5.2b |
| `hiz` | 四边形级 Hi-Z 剔除（只影响周期，不影响输出） | `sru.core.fill.hiz_cull` | M5.2b |
| `normal_unit` | 切向量块浮点截短、叉乘、rsqrt 归一化、八面体编码 | `sru.core.normal` | M5.3 |
| `gbuf_pack` | 64 位 G-buffer 打包 | `sru.core.golden._pack_gbuffer` | M5.3 |
| `shade` | 按材质的延迟着色（MToon） | `sru.shading.shade` | M5.3 |
| `tex_burst` | 与切分器同步的 DDR 突发调度，位移与材质贴图顺序读 | `sru.asset.textures.render_kwargs`、`sru.asset.format` | M5.4 |
| `frame_out` | 成品帧按行顺序写 DDR | [`shell-core-interface-v0`](../docs/spec/shell-core-interface-v0.md) 第 5 节 | M5.4 |
| `sru_core` | 核心顶层，端口见外壳 ↔ 核心接口规范 | 整帧 | M5.4 / M5.5 |
| `ctrl_update` | 骨骼矩阵 + 表情增量 → 控制点，乘加阵列 | `sru.rig.control_update` | M5 之后 |
| `shadow` | 阴影深度与 Deep Shadow Maps | `sru.shading.shadow`、`sru.shading.dsm` | M5 之后 |

已经写出来的模块以 `docs/rtl.md` 第 4 节的清单为准（`sru_view_xform`、`sru_bs2bz`、`sru_recip`、`sru_project`、`sru_k_select`、`sru_bezier_split`、
`sru_patch_split`、`sru_patch_setup`、`sru_fd_dicer`、`sru_dice_front`、`sru_vertex_q16`）；表里其余的模块名是计划，写到时以实际文件为准；每个模块对应 `tools/rtl/cases.py` 里至少一个仿真用例。

## 编码约定

1. **语言**：SystemVerilog（IEEE 1800-2012 的可综合子集）。每个文件开头 `` `default_nettype none ``，结尾 `` `default_nettype wire ``；
   一个文件一个模块，文件名 = 模块名。只用 `always_ff` / `always_comb` / `assign`。
   输入端口写 `input wire logic`（`default_nettype none` 下 Questa 对 `input logic` 报 vlog-2892），输出端口写 `output logic`。
2. **时钟与复位**：核心单时钟 `clk`，同步、高有效复位 `rst`。不用异步复位、门控时钟、锁存器。
3. **没有上电初值**（`docs/rtl.md` 第 3 节第 2 条：PR 区里没有初值）：不写 `logic x = 0;`，可综合代码里不写 `initial`。
   起作用的寄存器（valid、状态机、计数器、指针）都在 `if (rst)` 分支里置位；纯数据寄存器可以不复位。
   存储器不靠 `$readmemh` / `.mif` 得到内容：查找表由主机经寄存器口写入（接口规范第 6 节），z-buffer 等由状态机清零。
4. **全部做成流**：模块之间只用 valid/ready 流，名字 `s_*`（上游来）/ `m_*`（往下游）。
   - `valid && ready` 的上升沿传一条；`valid` 拉高后握手前不得撤回、数据不得变；`ready` 可任意变化；
     `valid` 不得组合依赖同一通道的 `ready`。
   - 每级 II=1（每拍能处理一个元素）；数量差别大的级之间用 FIFO 解耦。
   - 模块输出尽量直接来自寄存器；跨模块的长组合路径用 `sru_stream_reg` 切开。
5. **一切有上界**：FIFO、队列、栈的深度是参数并有最坏情况的说明；不写无界结构。溢出是设计错误，用断言抓，不是靠丢数据。
6. **位宽写清楚**：每个算术信号在声明处注释格式（如 `// Q16 有符号 32 位`），与 `docs/spec/fixed-point-v0.md` 对应；
   舍入方式（截断、半入、半到偶）写在做舍入的那一行。有符号数用 `logic signed`，不靠隐式扩展。
7. **乘法**：操作数不超过 27×27 的写成一个 `*`，让综合映射到一个 DSP 块；更宽的自己拆级并写明拆法。除法只允许常数除数。
8. **存储器**：随机访问只在片上 M20K（`docs/rtl.md` 第 3 节第 4 条）。按 Intel 推荐的推断模板写（同步读、单独的写口），
   读-改-写的前递逻辑自己写，不依赖器件的读写同址行为。
9. **参数**：路数、位宽、深度用 `parameter int`；跨模块共用的常数放 `rtl/src/common/sru_pkg.sv`，数值与金模型常数同名同值。
10. **不做的事**：通用三角形光栅化、可编程着色器、任意属性插值（`AGENTS.md`「不要做」）。

## 测试向量与测试平台

- 向量格式 `sru-vec-1`：二进制记录文件加 JSON 头（字段名、位宽、有无符号、来源函数、git 提交号），
  定义在 `tools/rtl/vec.py` 文件头。字段按字节对齐、大端，测试平台 `$fread` 进一个打包向量后按生成的
  `<流名>_vec.svh` 里的 `*_LSB` / `*_W` 切字段。不用 DPI。
- 期望值只从金模型函数导出（JSON 头的 `source` 字段记是哪个函数）；测试平台不自己算期望值。
- `rtl/tb/common/vec_source.sv`、`rtl/tb/common/vec_sink.sv` 是通用的数据源和接收端，带可复现的随机空拍 / 反压（`+seed`、`+bp`）。
  每个模块的测试平台顶层只做连线。
- 新用例写在 `tools/rtl/cases_<名字>.py` 里（`tools/rtl/cases.py` 末尾自动导入），不要都往 `cases.py` 末尾追加。
- pytest 默认只启动两次仿真（`stream_reg` 和 `dice_front_teapot`），其余仿真测试在 `SRU_RTL_SIM=all` 时才跑；完整回归用 `python -m tools.rtl_sim --all`。
- 比较有两种方式：按顺序逐条比较；或两边各自按键排序后比较（输出顺序不是契约的模块用，例如多路填充）。
