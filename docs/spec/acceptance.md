# P/A 阶段验收清单

本文件是阶段 P（不含 P3）与阶段 A 的逐项验收记录。每条给出命令、产物、结果。

## P1 Blender 环境

- [x] Blender 4.5.16 LTS 安装并锁定（`tools/env.lock.json` 记录版本与路径）
- [x] MPFB 2.0.18 安装
- [x] 52 个 ARKit faceunit + 系统资产（eyes/eyebrows/teeth/tongue）安装
- [x] 按 3.3 节生成中性灰模 + 参照物场景（`assets/grey_model.blend`）
- [x] ① 一个脚本设置 18 个参数并渲出指定帧（`blender/render_frame.py`）
- [x] ② 命令行无界面渲出 5 秒测试片段（`blender/render_clip.py`）
- [x] ③ iPad 系数文件驱动灰模的脸（`blender/render_arkit_demo.py`）
- [x] ④ 单帧渲染时间实测（`docs/results/p1_render_benchmark.md`）

## P2 训练框架

- [x] Python 3.12 + PyTorch 2.11 cu128，RTX 5080 可用
- [x] 数据加载、训练循环、日志、断点续训、评估、配置管理
- [x] ① 一条命令完成训练 → 评估 → 出结果
- [x] ② 用 P1 测试片段取 20 帧过拟合，PSNR > 40dB
- [x] ③ 固定随机种子两次运行结果一致

## A0 规范冻结

- [x] Motion State v0（18 维 + 预留字段）
- [x] ARKit 52 → 18 映射表
- [x] 18 → Blender 骨骼/形变/相机映射表
- [x] 数据包格式 v0
- [x] 测试集定义
- [x] 指标脚本（PSNR / SSIM / mask IoU）

## A1 Blender 数据管线

- [x] 一条命令生成片段池
- [x] 约 600 段训练池（600/600，77,400 帧，5.20GB）
- [x] 组合测试 40 段（训练中未出现的组合）
- [x] 真人动捕测试 5 段
- [x] 可复现：同一 seed 重跑参数一致
- [x] 参数与画面对齐误差 0 帧（审计脚本）
- [x] 测试集冻结（manifest + SHA256）

## A2 浮点基线学生

- [x] 3.2 节两段式双层结构，前后两段独立模块
- [x] 先 256 后 512（256：combo 33.48dB / mocap 35.84dB；旧 512：33.86 / 36.47dB）
- [x] A2+ 真 512：combo **40.60dB**（face 36.50）/ mocap **48.46dB**（face 40.66），`scripts/a2p_acceptance.py` **PASS 24/24**
- [x] 带滑条的实时查看器（512：146fps / 6.25ms free，81.5fps / 12.2ms 拖拽）
- [x] PSNR ≥ 30dB（基本检查）
- [x] 每个参数响应正确（参数扫描图；18 维 face MAE 全部 ≥0.001，eye_gaze 空间相关较弱）
- [x] 透明度与真值遮罩吻合（IoU 报告；A2+ combo 0.998 / mocap 0.9999）

## A3 硬件约束版

- [x] INT8 量化版（preview 通过；stage1 -3.16dB；A2+ 512 PTQ -11.72dB / per-channel -4.07dB，QAT 待做）
- [x] 纯整数参考模型（含 A2+ dyn_basis，12 项测试）
- [x] 逐层算力清单（A2+ 512：2.04 GMAC/帧、22.4MB 参数）
- [x] 比浮点下降 ≤ 1dB（preview：combo -0.73dB / mocap -0.95dB；A2+ 512 未达标，需 QAT）
- [x] 参考模型与量化模型逐位一致（A2+：8 帧 × 40 层 max_abs_diff=0）

## A4 标签噪声实验

- [x] 给标签加噪声、延迟、抖动
- [x] 测画质下降
- [x] 得出学生能容忍的标签误差，供 B2/B3 使用（A2+ 512：Motion σ≈0.003–0.004、像素 ≤0.2%、对齐 <1 帧）

## A5 iPad 实时驱动

- [x] iPad → Motion State → 学生（GPU）实时出图（软件通路）
- [ ] 面捕连续驱动，表情跟随正确，无明显延迟（待真实 iPad）
- [x] 无 iPad 时用录制回放/模拟 UDP 验证同一代码路径

## A6 自由视角预研

- [x] 360° 多视角 Blender 数据
- [x] GPU 上训练高斯版灰模
- [x] 接到 A2 的像素解码
- [x] 给出高斯数量与每帧算力实测数字

## VRM 直驱查看器（2026-11-13）

B 阶段 H3 停止后的第一阶段验收。详细记录见 `docs/results/vrm_viewer.md`。

- [x] DeepSeek-chan VRM 1.0 载入（41 个表情、humanoid、40 条 spring 链）
- [x] Motion State v0 18 维滑条 / JSON 导入导出 / 鼠标镜头
- [x] `params.npz` → JSON 片段 → 浏览器逐帧回放（示例 `combo_000037`）
- [x] 18 维响应验证：**18/18 PASS**
- [x] 自然垂手 / T-pose 查看姿态（仅查看器，不属于 18 维）
- [x] 视线修复（模型侧：虹膜形态键 + lookLeft/Right/Up/Down 绑定）
- [x] 领口宝石随头部拉伸修复（模型侧：顶部顶点改绑 chest）
- [x] 转头时头发穿胸修复（模型侧：加大 chest / 胸部 collider）
- [ ] iPad UDP → WebSocket → 查看器
