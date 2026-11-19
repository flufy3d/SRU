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

目录约定（M5.0 建立）：

```text
rtl/src/    可综合源码（SystemVerilog）
rtl/tb/     测试平台
rtl/vec/    从金模型导出的测试向量（不提交，已忽略）
rtl/syn/    Quartus 工程（目标器件 10AX115）
```
