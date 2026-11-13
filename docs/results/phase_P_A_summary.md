# 阶段 P / A 交付总结

日期：2026-11-11  
范围：P1、P2（P3 按用户要求跳过）、A0–A6

> **2026-11-13 注**：B 阶段 H3 路线已停止，实验备份在 `backup/b8-full-2026-11-13`。
> 本文保留为 P/A 阶段历史记录；新的 VRM 直驱主线见
> [`docs/results/vrm_viewer.md`](vrm_viewer.md) 和
> [`docs/spec/vrm-motion-bridge-v0.md`](../spec/vrm-motion-bridge-v0.md)。

## 1. 一句话

阶段 A 收官：真 512 学生组合测试 **40.60dB / face 36.50dB**、查看器 146fps；Blender 数据管线、INT8 整数参考、iPad 软件通路和 360° 高斯预研均已跑通。瓶颈转到 INT8 的 QAT 精度（PTQ -11.7dB）与 B 阶段教师质量。

## 2. 环境（P1）

| 项 | 锁定值 |
|---|---|
| Blender | **4.5.16 LTS**（portable） |
| MPFB | **2.0.18** |
| 资产 | makehuman_system_assets、faceunits01（52 ARKit）、visemes01/02 |
| Python / PyTorch | 3.12.13 / **2.11.0+cu128** |
| GPU | RTX 5080 Laptop 16GB（sm_120） |

详见 `docs/results/p1_environment.md`、`tools/env.lock.json`。

## 3. P1 Blender

- `assets/grey_model.blend`：中性灰模、default rig、52 ARKit 形变、眼睛/眉毛/牙齿/舌头、口腔内膛、灰背景+柱子、三灯、头肩胸像相机。
- 18 维参数脚本；5 秒 120 帧 256×256 测试片段；真实 ARKit CSV / stand-in 驱动路径。
- 18 维扫描：44 张 512 面板 + 18 条对比 + 总览，全部响应方向正确。
- 0 帧对齐：5/5 整帧 + 5/5 mask SHA 相同；扰动后 98.25% 像素改变。
- 可复现：两次独立渲染 frames/masks/params/meta 逐字节一致。
- 渲染：安静机器约 0.15–0.2 s/帧（fast path）；600×120 约 3–4h。本机负载下基准见 `p1_render_benchmark.md`。

详见 `docs/results/p1_blender.md`。

## 4. P2 训练框架

- 一条命令：`python -m nru.train --config configs/train_256.yaml` → 训练 → eval → metrics/grids。
- 断点续训、TensorBoard/CSV、配置、数据集、评估、确定性 grid_sample 反向。
- 真实 20 帧过拟合：**51.90 dB**（MSE-only，`runs/overfit20_mse`）；生产损失同数据 38.79dB（alpha IoU 0.9997）。
- 确定性：200 step 两次运行最终 loss 与 state_dict SHA256 **逐位一致**（`tmp/train/determinism_256_report.json`）。
- **58 个测试通过**（含整数参考/量化）。

详见 `docs/results/p2_framework.md`。

## 5. A0 规范

- Motion State v0（18 维 + 预留字段）
- ARKit 52→18、18→Blender 映射
- 数据包格式 v0、测试集定义、指标脚本
- 版本规则：字段变化必须升版本

详见 `docs/spec/`、`docs/results/a0_spec.md`。

## 6. A1 数据管线

- 计划：600 训练 + 40 组合 + 5 真实 ARKit 动捕（AI-SPEAK，CC BY 4.0）；**全部完成，645 段 / 77,400 帧 / 5.20GB**。
- 组合集与训练集激活集合完全不相交；18 维训练覆盖 ≥156。
- 测试集已冻结：`data/manifests/combo_test_v0.json`、`mocap_test_v0.json`，verify 通过；全量 `pool_v0.json` 645 段 verify 0 errors。
- 审计：train 600 段、combo 40 段、mocap 5 段均 **0 errors / 0 warnings**。
- 0 帧对齐；可复现；断点续跑；in-progress clip 自动跳过。

详见 `docs/results/a1_pipeline.md`、`docs/results/a1_combo_audit.md`、`docs/results/a1_mocap_audit.md`。

## 7. A2 浮点学生

- 两段式双层：FrameNet → z + 2×16×16 warp；角色/场景特征表 + 1×1 MLP → RGB+alpha；按 alpha 合成。
- 参数 0.406M，3488 MAC/像素（256）。
- 组合测试：**33.48 dB / SSIM 0.947 / mask IoU 0.994**。
- 真人动捕测试：**35.84 dB / SSIM 0.963 / IoU 0.997**。
- 18 维响应全部非零；相机维响应最大，表情维较小但可读。
- 带滑条查看器 `nru/viewer.py`，支持回放与 iPad 模式。
- 512 版：`configs/train_512_fast.yaml` 从 256 初始化，800 step 评估 **PSNR 33.86dB / SSIM 0.9676 / IoU 0.9897**（`runs/train_512/eval/metrics.json`）。

详见 `docs/results/a2_student.md`、`docs/results/a2_param_sweep/`。

### 7.1 A2+ 真 512 学生（阶段 A 收官）

旧 512 模型是 256 放大后微调，脸糊的主因不是分辨率：256 数据里头部只有 67×90 px。A2+ 用 `tight512` 构图重渲真 512 数据，头部 173×231 px（线性 2.57×），并针对人脸/眼睛/嘴加权训练。

- **数据**：`data/pool512`，645 段 / 77,400 帧 / 19 GB（train 600、combo_test 40、mocap_test 5），全部 `regions.npz`；审计 0 errors / 0 warnings。参数与 256 池逐位相同，0 帧对齐；构图/审计/对比见 `docs/results/a2p_pilot512.md`。
- **结构**：0.406M → **22.376M 参数**（16×24×192×192 dyn basis 占 14.2M）；**7,634 MAC/像素**（含采样/合成的整数清单为 7,729），512 下约 **2.0 GMAC/帧**。
- **训练**：从 A2 256 对齐模型扩展初始化，fp32（`amp: none`），12,000 step；`table_pyramid 5` + `warp_smooth 0.5` + `dyn_basis 16 / dyn_table 192`。
- **结果**（验收脚本全量评估）：

| split | 帧数 | PSNR | face PSNR | SSIM | face SSIM | mask IoU |
|---|---:|---:|---:|---:|---:|---:|
| val（抽样） | 1,200 | 37.871 | 35.930 | 0.9684 | 0.9719 | 0.99787 |
| combo_test | 4,800 | **40.601** | **36.499** | 0.9856 | 0.9907 | 0.99797 |
| mocap_test | 600 | **48.463** | **40.662** | 0.9969 | 0.9910 | 0.99992 |

- **验收**：`scripts/a2p_acceptance.py` **PASS 24/24**（全图 ≥32、face ≥30、IoU ≥0.99、18 维 face MAE ≥0.001）。补充诊断（`--min-dim-ratio 0.5 --min-dim-corr 0.5`）58/60：`eye_gaze_x` / `eye_gaze_y` 的 Δ相关 0.299 / 0.241 未过 0.5，即视线变化幅度够但空间位置与真值不符（见 `docs/results/a2p_student512_diag.md`）。
- **查看器**：512 预览 RTX 5080 Laptop 上 free **146 fps / 6.25 ms**，拖滑条 **81.5 fps / 12.2 ms**（1400×820 窗口）。截图：`tmp/a2p/viewer_final/full_pred.png`、`face_pred_3x.png`、`face_target_3x.png`、`face_diff_3x.png`。

## 8. A3 INT8

- 权重 per-channel INT8、激活 per-tensor INT8、INT32 累加、round-half-away、LUT。
- **验收通过（preview A2 模型）**：combo 30.14→29.42dB（**-0.73dB**），mocap 31.96→31.01dB（**-0.95dB**）。
- numpy 参考 vs PyTorch 整数仿真：34 个中间张量 + 最终输出 **max_abs_diff = 0**。
- 逐层清单：3510 MAC/像素、2.30 亿 MAC/帧（256）、13.81 GMAC/s@60fps、约 40 DSP。
- **stage1 checkpoint（33.09dB）**的 PTQ 掉点 3.16dB：char 分支激活重尾，per-tensor 激活 scale 被极端值撑大；percentile 校准最好 -3.04dB。QAT 尝试因 freeze/尺度 bug 失败（18.0dB），已停止。
- **A2+ 512 final（A3-final-2）**：dyn_basis 的整数路径已实现并测试（12 项），逐位 `max_abs_diff=0`（8 帧 × 40 层）。PTQ **未达标**：combo 40.60→28.88dB（**-11.72**），mocap 48.46→29.60dB（**-18.87**）；per-channel 激活（`--act-per-channel char scene`）把 combo 1,200 帧改善到 **-4.07dB**，仍 >1dB。根因：per-tensor 激活 + 特征表 per-tensor scale + dyn 表固定 scale 过粗（典型帧仅 2–3 级）+ `feat_sum` 截断。**需 QAT + per-channel，且建议 dyn 表 per-frame scale。**
- 代价：512 模型 INT8 参数 **22.4MB**（dyn basis 14.2MB），2.04 GMAC/帧、122.4 GMAC/s@60fps，FPGA 原生估算 DSP 350 / M10K 18,177——存储是 C 阶段的硬约束。
- 结论：A3 整数工程完整且逐位一致；≤1dB 只在 preview 模型上成立；A2+ final 必须走 QAT/per-channel（已实测 per-channel 单独不够）。

详见 `docs/results/a3_quantization.md`。

## 9. A4 标签噪声

256 模型（历史）：

- Motion 噪声 σ≈0.03 → 1dB；建议 B2/B3 控制在 0.02。
- 标签像素噪声 ≈2.5/255（1%）→ 1dB。
- 时间错位在当前平滑片段上 <0.1dB；建议仍按 <1 帧对齐，B2 用快速动作复测。

**A2+ 512（最终模型，2026-11-11 复测）**：

- Motion σ=0.01 已掉 **4.56dB**（combo）/ **5.68dB**（mocap）；1dB 点约 **σ=0.003–0.004**（face 更严），比 256 收紧 8–10 倍。
- 标签像素噪声 1/255 掉 **2.66dB**（combo）/ **3.15dB**（mocap）；1dB 点约 **0.5/255（0.2%）**。
- 时间错位 combo 1 帧 0.39/0.69dB，mocap 1 帧 0.92/1.07dB（全图/face）；**B3 必须 <1 帧，快速动作 <0.5 帧**。
- 原因：基线从 ~34dB 提到 45–48dB，同样的绝对误差在 dB 上被放大；B2/B3 预算必须按 512 表重做，不能沿用 256 数字。

详见 `docs/results/a4_noise.md` 第 5 节、`a4_noise_combo512.md`、`a4_noise_mocap512.md`。

## 10. A5 iPad

- Live Link Face（UDP 11111 JSON）与 iFacialMocap（UDP 49983 文本）解析、后台接收、ARKit→Motion State、GPU 推流查看器。
- 本机模拟包验证：两种协议各 50+ 包连续接收、头部角度与表情正确。
- 真实 iPad 设备验收待连接；软件路径与回放路径相同。

详见 `docs/results/a5_ipad.md`。

## 11. A6 自由视角高斯

- 108 视角（36 azimuth × 3 elevation）360° 灰模数据；顶点反投影 100% 落在 mask 内。
- 20,000 高斯 + 128² 特征 + A2 解码器；2000 step，96/12 划分。
- 验证 PSNR **35.59dB** / SSIM 0.9785 / mask IoU 0.9816。
- 单帧 26.5ms（纯 PyTorch，非 60fps 实现）；**0.131 GMAC/帧**，60fps→7.86 GMAC/s；200k 高斯外推 ~17.3 GMAC/s，与计划同一量级。

详见 `docs/results/a6_gauss.md`、`runs/a6_gauss/metrics.json`。

## 12. 未完成 / 下一步

- **A3 final checkpoint 的 QAT**：preview 已通过 ≤1dB；stage1 PTQ -3.16dB；A2+ 512 PTQ -11.72dB，per-channel 激活也只到 -4.07dB。整数链路逐位一致，瓶颈是 PTQ 精度。下一步：QAT + per-channel 激活 + dyn 表 per-frame scale（或 basis QAT）；同时评估 22.4MB 参数的存储方案。
- **A5 真实 iPad 连接验收**：软件通路、回放、模拟 UDP 已验证，等待设备。
- **B2/B3 噪声预算**：必须按 A2+ 512 的新数字（σ≤0.003–0.004、像素噪声 ≤0.2%、对齐 <1 帧）重做，不能沿用 256 的 0.03/1%。
- **画质主观验收**：512 模型数字已达标，是否“可接受”由用户看查看器决定；eye_gaze 的空间相关仍弱（0.30/0.24）。
- P3（Quartus）按用户要求跳过；不进入 B 阶段、不调用 H3 API。
