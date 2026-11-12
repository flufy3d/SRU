# NRU — Neural Rendering Unit

把大型生成模型的角色与场景视觉能力,蒸馏成一个**不需要独立显卡**就能实时运行的专用神经渲染器。

原代号 GenGPU。

## 核心思路

- **教师**:MiniMax H3 只生成少量关键姿态画面;中间教师把免费的 Blender 灰模画面翻译成鲸鱼娘画面,放大数据;第一版则由灰模直接当教师。
- **学生**:很小的两段式网络(特征生成 + 逐像素解码),蒸馏中间教师,实时推理。
- **两种后端**:集显(ONNX Runtime / DirectML)与 FPGA(Catapult v3),跑同一个 INT8 模型,输出逐位一致。
- **两代**:第一代是 18 维面部动捕加有限相机;第二代加身体动作与自由镜头。

最终画质由 H3 教师决定,中间教师和学生逐级接近上一级教师;通用性换效率。

## 路线

```text
P 环境准备 → A 灰模蒸馏 → B H3 鲸鱼娘 + 标签反推 + 独立运行时 → C 专用化研究 → D FPGA 实现 → E 第二代
```

关键关卡:流程跑通(A)、H3 遵守驱动(B)、中间教师是否成立(G3b)、画质是否值得继续(G4)、专用电路相对集显的倍数(G5)、三维路线可行性(G6/G7)。

## 文档

- [NRU 总体计划书](docs/NRU-总体计划书.md)

## 当前状态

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

### 阶段 B（进行中，2026-11-12 路线修订）

- **B1 参考图**：选定 **3D CG / CGI 卡通**，定稿 `data/teacher/b1/final/mingyue_b1_final.png`（2048×2048）。
- **B 相机**：`b1_closeup` preset（50mm / 9.5mm sensor，shift_y -0.18，zoom 1.47），与 B1 近景对齐。
- **B2 旧路线（已归档）**：4 段 H3 教师试验 + 4 个受控试验完成；**G3 FAIL**——相机会抄灰模、环绕段几乎全灰、头部偏航被压回正面、表情滞后 3–8 帧。证据：[G3 复核](docs/results/g3_review.md)、[B2 批次](docs/results/b2_batch.md)。
- **新主线**：H3 不再输入灰模驱动视频，改为**文本表演脚本自由生成 10~15 秒**；用**视频→18D 标签反推器**给每帧打标签；学生拆为**共享 base + 每角色 asset**。**Gemini 退出主链路**，只作为可选素材工具。
- 新路线施工图与子代理分工：[阶段 B 计划](docs/results/phase_B_plan.md)。旧 B4/B4.5/B5/B7 组件保留：关键姿态覆盖表、中间教师框架、teacher clip 构建器、ONNX/DirectML 运行时。
- 下一步从三个并行工作流开始：MediaPipe 标签反推 baseline（零 API）、H3 自由表演配方、base/asset 拆分。

### 快速开始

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

# 训练 → 评估
.venv/Scripts/python.exe -m nru.train --config configs/train_256.yaml

# 查看器（18 个滑条；--ipad livelink / ifacialmocap 接 iPad）
# 键位：空格 播放/暂停，F 人脸 1/2/3x，C target/pred，D 差异，右键拖拽镜头
.venv/Scripts/python.exe -m nru.viewer --checkpoint runs/a2p_512_final/best.pth \
  --replay data/pool512/combo_test/combo_000012

# INT8 查看器（PyTorch 整数仿真；512 约 12fps，256 约 34fps）
.venv/Scripts/python.exe -m nru.viewer --int8 runs/a2p_512_qat2_distill/int8_qat_best \
  --replay data/pool512/combo_test/combo_000012

# 512 查看器性能基准（不受 vsync 限制）
.venv/Scripts/python.exe -m nru.viewer --checkpoint runs/a2p_512_final/best.pth --bench 300
```

详细验收记录见 `docs/spec/acceptance.md`、`docs/results/`。
