# NRU — Neural Rendering Unit

把大型生成模型的角色与场景视觉能力,蒸馏成一个**不需要独立显卡**就能实时运行的专用神经渲染器。

原代号 GenGPU。

> **2026-11-13 路线调整（重要）**
>
> B 阶段 H3 教师路线已停止：关键姿态的可控性与数据成本没有达到继续投入的条件。
> B 阶段实验完整备份在 `backup/b8-full-2026-11-13` 分支；`main` 从 A 阶段继续，
> 本次 VRM 工作已提交到 `main`（本地提交，尚未 push）。
>
> **新的短期主线不再训练学生**：直接把冻结的 Motion State v0（18 维）接到 VRM 1.0 角色。
> 目前已打通「导入 VRM → 18 维参数 → 浏览器查看器」，详见
> [桥接规范](docs/spec/vrm-motion-bridge-v0.md) 与 [查看器结果](docs/results/vrm_viewer.md)。
> 训练、蒸馏、INT8/FPGA 暂时不做。

## 当前主线：VRM 直驱

<img src="docs/images/vrm_viewer.png" width="720" alt="NRU VRM Motion Viewer：DeepSeek-chan + 18 维控制面板" />

<sub>模型：DeepSeek-chan（CC BY-NC-SA 4.0；原作「溟月」上善无形 / 女仆设计 ZipZipPipe / 3D 模型 ニケ）。</sub>

| 项 | 状态 |
|---|---|
| VRM 1.0 导入（DeepSeek-chan，41 个表情，humanoid + 40 条 spring 链） | ✅ |
| Motion State v0 18 维滑条 / 鼠标 / 相机映射 | ✅ |
| 18 维响应验证 | **18/18 PASS**（2026-11-13 修复 VRM 视线后） |
| `params.npz` → JSON 片段 → 浏览器回放 | ✅ |
| 自然垂手 / T-pose 查看姿态 | ✅ |
| 领口宝石拉伸 / 视线不动 / 头发穿胸（模型侧修复） | ✅ 已修复并更新 VRM |
| iPad UDP 桥接、身体动作 | 待做 |

```bash
# 1. 把模型放到查看器能找到的位置（模型不进入仓库）
mkdir -p vrm-viewer/public
cp ../deepseek-chan-vrm/DeepSeek-chan.vrm vrm-viewer/public/

# 2. 启动
cd vrm-viewer
npm install
npm run dev
# http://127.0.0.1:5173
```

查看器操作：左侧 18 个滑条、左键转头、右键镜头、滚轮远近、空格播放/暂停、`R` 归零、
`1`–`7` 预设、`S` 截图；「验证 18 维」会逐维测响应。

## 原始计划（保留）

- **教师**：MiniMax H3 只生成少量关键姿态画面；中间教师把免费的 Blender 灰模画面翻译成鲸鱼娘画面，放大数据；第一版则由灰模直接当教师。
- **学生**：很小的两段式网络（特征生成 + 逐像素解码），蒸馏中间教师，实时推理。
- **两种后端**：集显（ONNX Runtime / DirectML）与 FPGA（Catapult v3），跑同一个 INT8 模型，输出逐位一致。
- **两代**：第一代是 18 维面部动捕加有限相机；第二代加身体动作与自由镜头。

最终画质由 H3 教师决定，中间教师和学生逐级接近上一级教师；通用性换效率。

## 路线

```text
P 环境准备 → A 灰模蒸馏 →（B H3 教师：暂停，归档）
                              ↓
                        当前：VRM 直驱（导入 + 18 维 + 查看器）
                              ↓
                    C/D/E（训练、INT8、FPGA、第二代）：暂缓
```

关键关卡：流程跑通（A，已完成）、H3 遵守驱动（B，已停止）、VRM 参数到画面是否成立（当前，18/18）、
画质是否值得继续（暂缓）、专用电路相对集显的倍数（暂缓）、三维路线可行性（暂缓）。

## 文档

- [NRU 总体计划书](docs/NRU-总体计划书.md)
- [Motion State v0](docs/spec/motion-state-v0.md)
- [Motion State v0 → VRM 1.0 桥接](docs/spec/vrm-motion-bridge-v0.md)
- [VRM 直驱查看器结果](docs/results/vrm_viewer.md)
- [阶段 P/A 总结（历史）](docs/results/phase_P_A_summary.md)

## A 阶段状态（历史，main 保留）

阶段 P（P1、P2，P3 按用户要求跳过）与阶段 A 已完成（A3 的 QAT、A5 真实 iPad 待设备）。关键数字：

- **P1**：Blender 4.5.16 LTS + MPFB 2.0.18 + 52 个 ARKit 形变；5 秒 256×256 测试片段；0 帧对齐；两次渲染逐字节一致。
- **P2**：一条命令训练→评估；真实 20 帧过拟合 **51.90dB**（MSE-only）；固定种子两次运行逐位一致。
- **A1**：600 训练 + 40 组合 + 5 真实 ARKit 动捕，全部完成（645 段 / 77,400 帧）；组合集与训练集不相交；测试集与全量 manifest 已冻结/校验。
- **A2**：两段式学生 0.406M 参数；256 组合测试 **33.48dB** / 真人动捕 **35.84dB**；带滑条查看器。
- **A2+**：真 512 全量池（645 段 / 19GB，头部 173×231px）；22.4M 参数、7.6k MAC/像素；组合测试 **40.60dB**（face **36.50dB**），真人动捕 **48.46dB**（face **40.66dB**）；512 查看器 146fps / 6.25ms。
- **A3**：INT8 + 纯整数参考；preview 模型下降 **0.73/0.95dB**，逐位一致；A2+ 512 模型 PTQ 掉 **11.7dB**（per-channel 激活后 4.1dB），需 QAT，逐位一致。
- **A4**：256：Motion σ≈0.03 → 1dB、标签像素 ≈1% → 1dB；A2+ 512 收紧到 σ≈0.003–0.004、像素 ≤0.2%。
- **A5**：Live Link Face / iFacialMocap UDP 通路与查看器；真实 iPad 待连接。
- **A6**：20k 高斯 360° 灰模，验证 PSNR **35.59dB**，0.131 GMAC/帧，26.5ms/帧。

详见 [阶段 P/A 总结](docs/results/phase_P_A_summary.md)。

### 旧链路快速开始（历史）

```bash
# Python 环境（已在本机 .venv 中装好）
uv venv --python 3.12 .venv
uv pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cu128

# 环境自检
.venv/Scripts/python.exe tools/check_env.py

# 生成灰模场景
"D:/Tools/blender-4.5.16-windows-x64/blender.exe" -b -P blender/build_scene.py

# 渲染一段测试片段
"D:/Tools/blender-4.5.16-windows-x64/blender.exe" -b assets/grey_model_fast.blend \
  -P scripts/render_clip_fast.py -- --plan-json data/plans/train/clip_000000.json \
  --out-dir tmp/clip --frames 120 --resolution 256 --mask

# 训练 → 评估（当前主线不跑）
.venv/Scripts/python.exe -m nru.train --config configs/train_256.yaml

# 旧的学生查看器（18 个滑条；--ipad livelink / ifacialmocap 接 iPad）
.venv/Scripts/python.exe -m nru.viewer --checkpoint runs/a2p_512_final/best.pth \
  --replay data/pool512/combo_test/combo_000012
```

详细验收记录见 `docs/spec/acceptance.md`、`docs/results/`。
