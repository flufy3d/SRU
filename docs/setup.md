# 环境与资产

一句话：仓库在两台 PC 上开发（建模机；M5 起的 FPGA 机），代码从远端拉取，溟月的资产和控制笼不进仓库，
换机器时单独拷到 `tmp/`；本文写要拷什么、怎么装环境、怎么确认环境没问题。
（2026-11-20 由原 `rtl-handoff.md` 第 2–4 节改写；该文件已删除，原文见 git 历史。）

路径一律相对仓库根目录。FPGA 工具与板卡见 [rtl.md](rtl.md) 与 [hardware-budget.md](hardware-budget.md) 第 1 节。

## 1. 仓库外的东西

| 东西 | 在哪 | 怎么得到 | 备注 |
|---|---|---|---|
| 仓库 | 远端 `flufy3d/SRU` | 两台 PC 都从远端拉取，放在哪个盘都可以 | 回退标签 `pre-refactor-2026-11-19`（重构前的历史脚本和结果文档） |
| 资产与控制笼 | `tmp/sru_handoff_assets.zip`（建模机生成，31.8 MB，1371 个文件，MD5 `ea61286f2d9db3d930e5d67e82d5027b`） | 自己拷，解压到仓库根目录（得到 `tmp/...`） | 溟月 CC BY-NC-SA 4.0，资产和由模型得来的笼都不进仓库、不上传 |
| 溟月模型 | `../deepseek-chan-vrm/DeepSeek-chan.vrm`（与仓库同级） | `git clone https://github.com/flufy3d/deepseek-chan-vrm ../deepseek-chan-vrm` | 重编资产、核对资产 MD5、查看器参考图、`tests/test_vrm.py` 要用 |
| 硬件实验室 | `../MS-FPGA1768-Hardware-Lab`（与仓库同级） | `git clone https://github.com/flufy3d/MS-FPGA1768-Hardware-Lab ../MS-FPGA1768-Hardware-Lab` | 板卡实测资料与板级工程参考；只看、可复制（注明来源），不跨仓库引用 |

压缩包内容（解压后的路径）：

| 路径 | 用途 |
|---|---|
| `tmp/mingyue_5000.sru` | 正式资产（16 128 片 / 19 446 点 / 15 113 001 B，MD5 `f399d243c28851d43e8111feb4805bf7`） |
| `tmp/m41_shade.sru` | 正式资产加材质表（只多一个 MATERIAL 块），着色 / 阴影用 |
| `tmp/mingyue_5000_pre_m262.sru` | 上一版正式资产，留作对照 |
| `tmp/m3_1_mingyue.sru` | M3 测试用的资产（`tests/test_spring.py`、`test_motion_body.py`、`test_control_update.py` 等读它，没有时这些测试跳过） |
| `tmp/cage_mix/m262_shoe`、`tmp/fit_mix/m262_shoe` | 正式资产的控制笼与拟合（资产 META 里记的就是这两个目录名） |
| `tmp/cage_grid/5000`、`tmp/fit/5000` | 同一份笼的默认目录（`sru.asset.compile` 不带参数时读这里），及 `_pre_m262` 备份 |
| `tmp/cage`、`tmp/cage_quad`、`tmp/m2_3_work` | 旧建笼流程的输入，个别测试和 `sru/asset/cage.py` 读 |
| `tmp/m248_eval/*.json` | 整套评估的基线（`tools/evaluate_asset.py --judge` 对它判定） |

## 2. 装环境

```bash
# Python 3.12
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
# 可选：显卡后端（CUDA 13 驱动；12 用 cupy-cuda12x[ctk]）
uv pip install --python .venv/Scripts/python.exe "cupy-cuda13x[ctk]"
```

| 工具 | 哪台机器 | 用途 | 没有时 |
|---|---|---|---|
| Python 3.12 + `.venv` | 两台 | 金模型、资产编译、测试 | — |
| CuPy | 可选 | 显卡后端 | CUDA 相关测试跳过 |
| Blender 4.5 LTS | 建模机（`D:/Tools/blender-4.5.16-windows-x64/blender.exe`） | 重建控制笼、建笼研究 | 相关测试跳过 |
| Node + Vite | 需要时 | `vrm-viewer/` 出参考图 | — |
| Questa 2024.1 | FPGA 机（`D:\questasim64_2024.1` 或 `QUESTA_ROOTDIR`） | RTL 仿真 | RTL 仿真测试跳过 |
| Quartus Prime Pro 25.1（Arria 10 器件包） | FPGA 机 | 综合、上板 | — |

FPGA 工具由用户安装维护，代理不安装、不升级。

FPGA 机的记录（2026-11-20）：系统登记的 Python 3.12 指向已不存在的目录，用 Anaconda 的 pip
`pip install --user uv` 装了 uv，由 uv 下载 Python 3.12.11 建 `.venv`；没装 CuPy（显卡 RTX 3070）。

## 3. 确认环境没问题

```bash
.venv/Scripts/python.exe -m pytest
# 资产编译可复现（约 15 分钟）
.venv/Scripts/python.exe -X utf8 -m sru.asset.compile --budget 5000 \
    --cage-dir tmp/cage_mix/m262_shoe --fit-dir tmp/fit_mix/m262_shoe --out tmp/check.sru
md5sum tmp/check.sru        # 应为 f399d243c28851d43e8111feb4805bf7
```

| 日期 | 机器 | pytest | 资产 MD5 |
|---|---|---|---|
| 2026-11-19 | 建模机（重构后） | 502 passed，约 64 s | 见 [asset-compiler.md](asset-compiler.md) 第 9 节 |
| 2026-11-20 | FPGA 机（无 CuPy、有溟月模型） | 497 passed、6 skipped（都是 CUDA），71 s | `f399d243c28851d43e8111feb4805bf7`，与正式资产一致（15 113 001 B，编译约 15 分钟，同时有别的编译在占 CPU） |
| 2026-11-20 | FPGA 机（加入 RTL 仿真环境后） | 519 passed、6 skipped（都是 CUDA），62 s；其中调用 Questa 的测试 1 次仿真 | 同上 |
| 2026-11-20 | FPGA 机（切分器 RTL 完成后） | 557 passed、15 skipped（6 个 CUDA + 9 个只在 `SRU_RTL_SIM=all` 时跑的仿真），71 s | 同上 |
| 2026-11-20 | FPGA 机（G-buffer 通路顶层合并后） | 593 passed、27 skipped（6 个 CUDA + 21 个只在 `SRU_RTL_SIM=all` 时跑的仿真），93 s——离 100 秒预算只剩 7 秒，下次加测试前要先找慢的（`--durations=10`） | 同上 |
| 2026-11-20 | FPGA 机（Hi-Z 接入、缝合流式模型与配对单元合并后） | 614 passed、30 skipped，92 s——余量仍然只有 8 秒 | 没有重编资产 |

全量 pytest 预算 180 秒（`AGENTS.md`；2026-11-21 由 100 秒放宽，当时 FPGA 机上 709 项约 97–99 秒）。

注意 META 块记录的是 `--cage-dir` / `--fit-dir` 的字符串：用 `tmp/cage_grid/5000` 编出来的内容相同，
但那两行不同，MD5 对不上（见 [asset-compiler.md](asset-compiler.md) 第 9 节）。
