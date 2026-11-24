# 给实现代理的工作约定

你在 SRU 仓库里按 [`docs/SRU-总体计划书.md`](docs/SRU-总体计划书.md) 实现某个里程碑。开工前读计划书对应的小节、
[`docs/spec/primitive-fd-bicubic-v0.md`](docs/spec/primitive-fd-bicubic-v0.md)，以及对应子系统的现状文档
（[`docs/overview.md`](docs/overview.md) 里有索引）。

## 做什么

- 一次只做被指派的那个里程碑编号（例如 M1.1）。它的「产出」和「验收」两栏就是任务范围。
- 验收里的每个数字都要实测。达不到就如实写达到了多少，不要改验收标准。
- 发现计划书或规范有错（公式、预算、依赖顺序），在对应子系统的现状文档里写明，并单独提出，不要悄悄绕过。

## 怎么做

- **金模型是整数。** `sru/` 里对应硬件的运算只用整数、移位、加法、乘法，位宽和舍入方式写在代码注释和规范里。
  浮点只允许出现在离线工具（资产编译器）、参考实现和测试的对照里。
- **RTL 以金模型为准。** RTL 的测试向量从金模型导出，验收是逐位一致。两边不一致时先查 RTL。
- **参考画面来自 `vrm-viewer/`。** 不要为了让对比数字好看去改查看器的渲染。
- **Motion State v0 已冻结。** 18 维的名称、顺序、范围不能动；需要新字段就按规范升版本。
- 新功能配测试，放在 `tests/`。提交前 `python -m pytest` 全部通过。
- 外部数据（茶壶控制点等）从公开来源获取并在文件头注明出处，不凭记忆录入。

## 跑测试

- 全量 `python -m pytest` 的目标是 180 秒以内（2026-11-18 由 60 秒放宽到 100 秒，2026-11-21 用户再放宽到 180 秒，都是测试数量增长所致）。超过说明代码或测试写慢了，先修慢的原因，不要靠加长超时硬等。
- 多数代理的 shell 工具默认 120 秒超时。跑全量测试时显式把超时设到 600 秒；改代码过程中只跑相关的那个测试文件
  （`python -m pytest tests/test_xxx.py -q`），全量只在收尾时跑一次。
- 找慢的测试用 `python -m pytest --durations=10`。
- 金模型的热点必须整批用 numpy 向量化，不要对面片或采样点写 Python 循环。参考速度：800×600 茶壶 1 秒内，
  圆环（约 500 万采样点）几秒内。
- 同一帧被多个测试用到时，用 `scope="session"` 的 fixture 渲染一次后共享；只验证逻辑、不验证验收数字的测试
  用小分辨率（例如 200×150）。
- 确实要跑很久的实验放在 `tmp/` 或分支里，不放进 `tests/`，也不进 `tools/`。

## 不要做

- 不要把模型文件（`.vrm`、`.blend`、`.glb`）、编译出的资产（`.sru`）或贴图提交进仓库。溟月是 CC BY-NC-SA 4.0。
- 不要引入通用三角形光栅化、神经网络或通用着色器作为「临时方案」。可见性一级是用切分网格上 2×2 采样点构成的
  微四边形做精确覆盖填充（含相邻子片公共边的缝合扇形）；填充单元只接受这种固定拓扑的四边形和扇形，不接受任意
  三角形输入，没有顶点着色器和通用属性插值器（只支持深度、u、v、法线外加一路可选标量）。把这条路径扩成通用
  三角形渲染器（索引三角形、任意属性、可编程着色）的改动属于本条禁止的范围。
- 不要恢复 `neural-a-stage-final` 标签里的旧代码。

## 交付

- 工作结果写进对应子系统的现状文档：`docs/overview.md`、`golden-model.md`、`asset-compiler.md`、
  `animation.md`、`shading-shadow.md`、`acceptance.md`、`hardware-budget.md`、`reference-viewer.md`、`rtl.md`、`board.md`；
  环境与资产写进 `setup.md`。
  需要新文档时按子系统命名（例如 `texture-streaming.md`，仍放在 `docs/` 下），**不要按里程碑编号建结果文档**。
  内容：一句话结论、运行命令、实测数字（注明日期）、图片、没做到的部分。
- 实验脚本放 `tmp/` 或分支里，不进 `tools/`。`tools/` 只放可重复运行的构建/验收工具。
- 测试按被测模块/子系统命名（`tests/test_cage_alloc.py`、`tests/test_shading.py`），文件名不出现里程碑编号。
- 改动后核对基线：全量 `python -m pytest` 通过；动了资产编译默认值就重编正式资产并核对
  MD5 `f399d243c28851d43e8111feb4805bf7`（见 [`docs/setup.md`](docs/setup.md) 第 3 节）。
- 完成后更新 `README.md` 的状态表和计划书里对应里程碑的状态。
- 提交信息：摘要行一句话说清改了什么，细节放正文短要点；不加任何 AI 署名行。

## 环境

- 仓库在两台 PC 上开发（建模机；M5 起的 FPGA 机）。文档和代码里的路径一律写成相对仓库根目录
  （`tmp/...`、`../deepseek-chan-vrm/...`），不写盘符；只存在于某一台机器上的外部工具除外，并注明是哪台。
- Windows（建模机 Windows 11，FPGA 机 Windows 10），Python 在 `.venv/`（`.venv/Scripts/python.exe`）。
- Blender 4.5 LTS：建模机上在 `D:/Tools/blender-4.5.16-windows-x64/blender.exe`；只在重建控制笼时需要，
  FPGA 机上没有，相关测试跳过。
- 溟月模型：`../deepseek-chan-vrm/DeepSeek-chan.vrm`（与本仓库同级）。没有时
  `git clone https://github.com/flufy3d/deepseek-chan-vrm ../deepseek-chan-vrm`。
- 临时输出放 `tmp/`（已忽略）。
- FPGA 工具在 FPGA 机上，由用户安装维护，代理不安装、不升级：
  仿真器 Questa 2024.1（`D:\questasim64_2024.1`，或环境变量 `QUESTA_ROOTDIR`），
  Quartus Prime Pro 25.1（带 Arria 10 器件包）。器件字符串写 `10AXF40AA`（10AX115 级；
  Quartus 不认时退回 `10AX115N4F40E3SG`，引脚相同）。
- 板卡的实测资料（引脚、时钟、PCIe、DDR4、局部重配置外壳）以硬件实验室仓库为准：
  `../MS-FPGA1768-Hardware-Lab`（<https://github.com/flufy3d/MS-FPGA1768-Hardware-Lab>）。
  SRU 的板级工程建在本仓库里，可以参考、复制那里的工程文件（在文件头注明来源），不跨仓库引用文件。
  上板只用 `.sof` 易失加载；写配置 flash 必须先问用户。板卡通电超过几分钟要有风扇。
- 溟月的资产和控制笼不在仓库里，换机器时单独拷到 `tmp/`，见 [`docs/setup.md`](docs/setup.md)。
