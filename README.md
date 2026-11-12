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
P 环境准备 → A 灰模蒸馏 → B H3 鲸鱼娘 + 中间教师与独立运行时 → C 专用化研究 → D FPGA 实现 → E 第二代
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

### 阶段 B（进行中）

- **B1 参考图**：选定 **3D CG / CGI 卡通**，用 Gemini 3.1 Flash 图像编辑，以 `大肥鱼.png` 真脸 + Live2D 官方全身渲染为参考。定稿：`data/teacher/b1/final/mingyue_b1_final.png`（2048×2048）。
- **B 相机**：新增 `b1_closeup` preset（50mm / 9.5mm sensor，shift_y -0.18，zoom 1.47），与 B1 近景对齐；A 阶段 256 数据不变。
- **B2 教师视频**：RunningHub 消费级 Key 走自定义 ComfyUI workflow（`POST /task/openapi/create` + 完整 `workflow` JSON）跑通 MiniMax H3 Ref2VA。关键经验：不能喂完整 5 秒灰模视频，只喂 **1 秒动作参考**，输出 5 秒 512×512 / 124 帧；实测全片为 3D CG 溟月，**8~12 积分/条**。
- 配方、失败模式、模型文件名与可复现脚本：[B2 H3 配方](docs/results/b2_h3_recipe.md)、[tools/runninghub](tools/runninghub/README.md)。
- B2 的 4 段批量尚未运行；下一步从该配方生成转头、表情、相机、绕角色 4 段，进入 G3 评审。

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
