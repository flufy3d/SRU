# RTL

M5 开始之前这里是空的。先有位精确的金模型（`sru/`），再写 RTL；验收是仿真输出与金模型逐位一致。

计划的模块划分（对应 `docs/spec/primitive-fd-bicubic-v0.md` 第 3 节）：

| 模块 | 功能 | 金模型对照 | 里程碑 |
|---|---|---|---|
| `ctrl_update` | 骨骼矩阵 + 表情增量 → 控制点，乘加阵列 | M3.1 | M5 之后 |
| `patch_setup` | 取 16 个控制点，剔除，选切分幂次，基变换，差分初值 | `sru.core.patch` | M5.1 |
| `fd_dicer` | 双层前向差分，逐点输出 | `sru.core.patch.dice` | M5.1 |
| `project` | 倒数单元、透视、像素坐标 | M1.2 | M5.2 |
| `zbuf` | M20K 读-改-写，同像素前递 | M1.5 | M5.2 |
| `gbuf_shade` | G-buffer、按材质的延迟着色 | M1.4、M4.1 | M5.3 |
| `tex_burst` | 与切分器同步的 DDR 突发调度 | M2.5 | M5.4 |
| `shadow` | 阴影深度与 Deep Shadow Maps | M4.2、M4.3 | M5 之后 |

> 2026-11-19：上表写于 M1.8 之前，缺选切分幂次、自适应拆分、深度分桶排序、四边形级 Hi-Z、
> 微四边形填充（`sru.core.fill`）、缝合（`sru.core.stitch`）这几个单元。按计划书已定事项第 35 条，
> 它们都放在 FPGA 上，M5.0 时补进本表。归属：选幂次与拆分归 M5.1，填充与缝合归 M5.2，
> 排序与 Hi-Z 单列为 M5.2b（计划书 M5 节）。

目录约定（M5.0 建立）：

```text
rtl/src/    可综合源码（SystemVerilog）
rtl/tb/     测试平台
rtl/vec/    从金模型导出的测试向量（不提交，已忽略）
rtl/syn/    Quartus 工程：只综合 SRU 核心（M5.5），器件字符串 10AXF40AA（10AX115 级）
```

工具：Questa 2024.1 仿真、Quartus Prime Pro 25.1 综合，都在 FPGA 机上（见 `docs/rtl.md` 第 1 节；金模型入口与设计原则见同一文档）。
M6 的板级工程（外壳、DDR4、PCIe）也建在本仓库，参考硬件实验室仓库 `../MS-FPGA1768-Hardware-Lab`
的 `projects/05_ddr4` 等工程，复制过来的文件在文件头注明来源（计划书已定事项第 36 条）；目录到 M6 再定。
