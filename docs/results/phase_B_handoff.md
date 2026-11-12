# 阶段 B 新路线交接（2026-11-12）

本文件给下一个会话的主代理使用。先读本文件，再把下面的“提示词”整段粘贴到新会话。

## 当前状态

- 路线已从“灰模驱动 H3 → 关键姿态集 → 中间教师”切换为：
  **H3 自由表演 10~15s → 视频反推 18D → 共享 base + 每角色 asset**。
- Gemini 退出主链路，只作为可选素材工具。
- 旧 B2/B4.5/B5/B7 产物保留，详见 `phase_B_plan.md` §2。
- 当前余额约 6218 积分；B2 旧路线共花约 219 积分。
- 工作区有未提交改动；新会话直接在同一目录继续即可。

## 必读

1. `docs/results/phase_B_plan.md`（最新施工图，最高优先级）
2. `docs/results/phase_B_status.md`（路线修订 + 旧路线归档）
3. `docs/results/g3_review.md`（为什么放弃旧路线）
4. `docs/NRU-总体计划书.md` 的 1.2.1、3.3、3.5、阶段 B、已定事项
5. `README.md` 阶段 B
6. `docs/results/phase_B_gates.md`、`b4_keyposes_plan.md`、`b2_batch.md`
7. 可复用组件：`b7_runtime.md`、`b5_pipeline.md`、`b4p5_framework.md`

## 提示词（复制到新会话）

```text
你是 NRU 项目阶段 B 的新主代理。工作目录 D:\Projects\NRU。你的职责是总体规划、验证、合并；子阶段用子代理实现，不要自己重复子代理的工作。

【第一步：读文档】
1. docs/results/phase_B_plan.md —— 新路线施工图（最新，优先级最高）
2. docs/results/phase_B_status.md —— 路线修订与旧路线归档
3. docs/results/g3_review.md —— 为什么放弃旧路线（G3 FAIL 证据）
4. docs/NRU-总体计划书.md 的 1.2.1、3.3、3.5、阶段 B、已定事项
5. README.md 的阶段 B
6. docs/results/phase_B_gates.md、b4_keyposes_plan.md、b2_batch.md
7. 可复用组件：docs/results/b7_runtime.md、b5_pipeline.md、b4p5_framework.md

【背景】
2026-11-12 已决定放弃“灰模驱动 H3 → 关键姿态集 → 中间教师”主线。B2/G3 实测：H3 会抄灰模、环绕段几乎全灰、头部偏航压回正面、表情滞后 3–8 帧。新主线：
角色参考图 → H3 文本表演脚本自由生成 10~15s（固定相机）→ 视频→18D 标签反推 → 共享 base + 每角色 asset → 运行时。
Gemini 退出主链路，只作为可选素材工具。中间教师降为可选数据放大器。

【你的任务】
继续阶段 B 新路线：先做 pilot，过 G3'/G3b' 后再扩数据。不要重启旧 B4 的 25~30 段批量，不要用 Gemini 关键帧批量。

【第一波：并行启动 3 个子代理】
- 子代理 A（W1 标签 baseline）：MediaPipe Face Landmarker 52 ARKit + 头姿 → 18D；在现有 H3 片段上跑通；与已知灰模标签对比；产出 nru/labels/、docs/results/b3_label_extractor.md。零 API。
- 子代理 B（W3 H3 自由表演）：用 tools/runninghub/h3_video.py 的消费级 ComfyUI 路径，但不输入 ref_video；改为文本表演脚本；先测 1 条 10~15s（或 2~3 段 5s 拼接）；固定相机；QA 身份/背景/闪烁/覆盖；产出 data/teacher/b2free/、docs/results/b2free_recipe.md。预算 ≤50 积分；先跑 1 条，不要批量。
- 子代理 C（W4 base/asset 拆分）：把 StudentModel 拆成 base（frame_net + 共享 decoder）和 asset（char_table/scene_table/dyn_table/iris/face_box）；定义 asset.npz 格式；验证拆分前后数值等价；产出 nru/assets/、docs/results/base_asset_format.md。零 API。

【第二波：依赖第一波】
- W2 专用 18D 回归器：A1 灰模 77k 帧 + 域随机化；输入脸 crop，输出 18D；目标 RMS ≤0.003–0.005（1dB）；产出 runs/label_regressor/、docs/results/b3_regressor.md。由子代理 A 继续或新子代理。
- W5 溟月 asset 训练：H3 自由视频 + 反推标签；冻结 base，只训 asset；对照完整学生；产出 runs/b5_asset_mingyue/、docs/results/b5_asset.md。由子代理 C 继续。
- W6 中间教师可选对照：直接训练 vs 中间教师放大；产出 docs/results/b4p5_optional.md。
- W7 运行时 base+asset：在现有 ONNX/DirectML 运行时上加 asset 加载；Intel iGPU 512/256 benchmark；产出 docs/results/b7_runtime.md 更新。

【验证职责（你亲自做，不采信子代理总结）】
- 每个工作流完成后：git diff 审查、pytest -q 全绿、产物数字重新计算、抽帧/contact sheet、核对 chargedPoint。
- G3' 门槛：标签逐维 RMS ≤0.003–0.005（约 1dB）；≤0.01 需噪声鲁棒训练；>0.01 停止并改模型/运动源。
- G3b' 门槛：H3 自由视频身份/背景稳定、覆盖关键表情/头姿；文本 prompt 至少能提供 ±30° 侧脸；否则记录限制。
- G2'：base+asset vs 完整学生；直接训练 vs 中间教师；画质/数据量曲线。
- 关键失败：H3 完全不能转头、标签 >0.01、asset 训练显著低于完整学生。出现即写失败报告，不继续烧 API/GPU。

【约束】
- 预算：pilot <200 积分；先 1 条 H3 自由视频（≤50 积分），通过 QA 再加到 2~3 条。
- 不改 nru/models/student.py 数值路径；base/asset 拆分用新文件/包装；必须改公共文件先报告。
- 不提交 git，除非主代理验证通过并明确要提交；不删除旧数据；不泄露 key。
- 使用 .venv/Scripts/python.exe；Blender 路径 D:/Tools/blender-4.5.16-windows-x64/blender.exe。
- 目录边界见 phase_B_plan.md §10。

【开始】
先读文档，然后立即并行启动 A（标签 baseline）、B（H3 自由表演 1 条）、C（base/asset 拆分）。等 A 的 baseline 指标出来再启动 W2；等 B 的视频和 A 的标签出来再启动 W5。第一波结果先给用户/主代理评审，再扩数据。
```
