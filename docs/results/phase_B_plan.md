# 阶段 B 执行计划（2026-11-12 路线修订）

> **本文件取代 2026-11-12 上午的旧版计划。**
> 旧版“灰模驱动 H3 → 关键姿态集 → 中间教师”已被 B2/G3 实测否决：
> H3 会抄灰模、压回头部偏航、时间滞后 3–8 帧。旧产物保留作证据，不再作为主线。
>
> 新主线：**H3 自由表演 10–15 秒 → 视频反推 18 维 Motion State → 通用 base + 角色 asset**。
> **Gemini 退出主链路**，只作为可选的素材生成工具。

## 0. 当前基线

| 项 | 状态 |
|---|---|
| 阶段 P/A | 完成（A3 QAT、A5 真实 iPad 待设备） |
| A2+ 512 学生 | `runs/a2p_512_final/best.pth`，combo 40.60dB / mocap 48.46dB |
| A3 INT8 | `runs/a2p_512_qat2_distill/int8_qat_best/int8.npz`，逐位一致 |
| B1 | 3D CG 溟月定稿 `data/teacher/b1/final/mingyue_b1_final.png` |
| B2 旧路线 | 4 段 + 4 个试验已完成；**G3 FAIL**，证据在 `docs/results/b2_batch.md`、`g3_review.md` |
| B4.5 框架 | 8.43M U-Net 可训练；`proto_1s` 过拟合 18.94dB，细节偏软；保留为可选放大器 |
| B5 管线 | `scripts/build_teacher_clips.py` 可构造 frame+label clip；smoke 通过 |
| B7 运行时 | ONNX/DirectML 已跑通；Intel iGPU 512 14.2fps / 256 50.1fps |
| 测试 | 全仓 156 passed |
| RunningHub | 约 6218 积分（2026-11-12 暂停时） |

## 1. 新架构

```text
角色参考图（用户原画 / 截图 / H3 首帧 / 任意来源）
        │
        ▼
H3 自由表演 10~15s（文本表演脚本；相机固定）
        │  不输入灰模驱动视频
        ▼
标签反推器：视频 → 18D Motion State（逐帧）
        │  头姿 / 眼 / 眉 / 嘴 / 相机
        ▼
(frame, 18D label) 数据集
        │
        ├─→ base 预训练（A1 灰模，精确 18D 标签）
        │       Motion State → z / char_warp / scene_warp
        │
        └─→ 角色 asset 训练（H3 视频 + 反推标签）
                char_table / scene_table / dyn_table / 轻量 adapter
        ▼
运行时：iPad ARKit 52 → 18D → base + asset → 画面
```

核心原则：

1. **H3 只负责“好看的表演”**，不再负责“严格跟随灰模”。
2. **标签从视频本身反推**，画面与标签天然同帧，不需要 1 秒参考窗口。
3. **base 共享，asset 每角色不同**；换角色 = 一张参考图 + 一段 H3 视频 + 一个 asset。
4. **Gemini 不在主链路**；需要补侧脸/设定图时再作为可选工具。

## 2. 旧路线资产处置

| 旧资产 | 处置 |
|---|---|
| `data/teacher/b2/**`、`docs/results/b2_batch.md`、`g3_review.md` | 保留为 G3 失败证据，不再作为训练数据主来源 |
| `docs/results/b4_keyposes_plan.md` | 保留为“表演脚本覆盖检查表”；30 个姿态改成文本 beats |
| `nru/midteacher/**`、`runs/midteacher_overfit` | 保留；降为可选数据放大器/域桥 |
| `nru/data/teacher_pairs.py`、`scripts/build_teacher_clips.py` | 保留；用于构造 H3 帧 + 反推标签的 ClipDataset 兼容数据 |
| `nru/deploy/**`、`nru/viewer_onnx.py` | 保留；扩展为 base + asset 加载 |
| B1 定稿、A1 灰模池、A2+ 学生、A3 INT8 | 保留；灰模池用于 base 预训练与反推器监督 |

## 3. 工作流与子代理

| 工作流 | 内容 | 依赖 | 子代理 | 产出 |
|---|---|---|---|---|
| W1 | 标签反推器 baseline（MediaPipe 52 ARKit + 头姿 → 18D） | 无 | A | `nru/labels/`、`docs/results/b3_label_extractor.md` |
| W2 | 专用 18D 回归器（A1 灰模 77k 帧 + 域随机化） | W1 数据/评估口径 | B | `runs/label_regressor/`、`docs/results/b3_regressor.md` |
| W3 | H3 自由表演配方（10~15s、文本表演脚本、固定相机） | 无 | C | `data/teacher/b2free/**`、`docs/results/b2free_recipe.md` |
| W4 | base/asset 拆分与格式冻结 | 无（先用 A1/A2 权重） | D | `nru/assets/`、`docs/results/base_asset_format.md` |
| W5 | 溟月 asset 训练（H3 自由视频 + 反推标签） | W1/W2/W3/W4 | D | `runs/b5_asset_mingyue/`、`docs/results/b5_asset.md` |
| W6 | 中间教师可选对照（直接训练 vs 放大器） | W5 | E | `docs/results/b4p5_optional.md` |
| W7 | 运行时 base+asset 加载 / ONNX 导出 | W4 | E | `docs/results/b7_runtime.md` 更新 |

### 并行顺序

```text
第一波（现在）：W1、W3、W4、W7（格式部分）
第二波：W2（依赖 W1 口径）、W5（依赖 W1/W3/W4）
第三波：W6（对照）、W7（接 W5 模型）
关卡：G3'（W1/W2）→ G3b'（W3）→ G2'（W5）→ G4（主观）
```

## 4. 标签反推器（W1/W2）

### 4.1 Baseline：MediaPipe Face Landmarker

- 输出 52 个 ARKit blendshape + 4×4 面部变换矩阵。
- 52 → 18D 复用 `nru.motion.arkit_to_motion`，与 iPad 输入同一语义。
- 头姿从变换矩阵取 yaw/pitch/roll；相机固定时，相机维度置 0。
- 零训练、零 API；先在现有 H3 片段上跑通。
- 风险：3D CG/二次元脸的检测与 blendshape 精度未知。

### 4.2 专用 18D 回归器

- 数据：A1 灰模池 77,400 帧，18D 精确标签。
- 输入：脸部裁剪（256 或 384），可加灰模/颜色/光照域随机化。
- 输出：18D；可分头姿、眼、眉、嘴四组头，便于加权。
- 验证：留出灰模帧（应接近精确）；H3 帧用人工/伪标签抽查。
- 目标：Motion RMS **≤0.003–0.005**（约 1dB）；≤0.01 需噪声鲁棒训练；>0.01 停止并改模型。
- 语义一致性：训练与运行时都用同一套 ARKit→18D 映射；反推器只引入估计噪声，不引入域偏移。

### 4.3 评估口径

| 项 | 方法 |
|---|---|
| 逐维 RMS | 18 维分别统计，重点 head_yaw/pitch/roll、blink、gaze、mouth_open/smile/o/u |
| 相关性/滞后 | 与已知灰模标签对比；H3 自由视频无真值，用人工抽查 |
| 时间抖动 | 相邻帧标签差分的均值/最大值；必要时低通滤波 |
| 域 gap | 灰模 vs H3 帧的误差对比；颜色/光照/风格分层 |
| 失败案例 | 侧脸、闭眼、张嘴、O/U、快速转头 |

## 5. H3 自由表演（W3）

### 5.1 生成

- 目标 10~15 秒；先测当前模型能否直接出更长 `length`，不行就 2~3 段拼接（用上一段末帧做下一段参考）。
- 相机固定（prompt 明确 “static camera, no camera movement”），避免相机/角色运动混淆。
- 表演脚本覆盖：眨眼、单眼眨、挑眉/皱眉、张嘴、微笑、撇嘴、O/U、抿嘴、左右转头、抬头/低头、侧倾、回到中立。
- 每个角色 2~3 段，覆盖不同表情/头姿组合；不要只生成一段。
- 成本：按 5 秒 8~12 积分估算，10~15 秒约 20~50 积分/角色。

### 5.2 QA

| 项 | 门槛 |
|---|---|
| 身份 | 与参考图的脸/发/服装一致；无换人/换装 |
| 背景 | 段内稳定；无突然切换 |
| 闪烁 | 相邻帧高频能量不高于 B2 通过段 |
| 覆盖 | 反推器统计 18 维范围；关键表情/头姿至少各出现一次 |
| 构图 | 头部大小/肩线与参考一致；无裁切 |
| 伪影 | 手、身体、头发穿模；必要时过滤 |

### 5.3 关键风险：H3 文本 prompt 能否转头

- 先做 1 条 “头向左转 30°、再向右转 30°、再回正” 的文本 prompt 试验。
- 如果能：侧脸覆盖由 H3 自己提供，不需要 Gemini。
- 如果只能小幅转头：第一代接受有限偏航，或把相机 ±20° 作为侧视补充；不要为了侧脸重新引入 Gemini 主链路。
- 如果完全不能转头：G3b' 失败，退回“正面 + 小角度相机”的范围，或另找运动源（Wan 等）。

## 6. 通用 base + 角色 asset（W4/W5）

### 6.1 拆分

当前 `StudentModel` 可拆为：

| 部分 | 归属 | 内容 |
|---|---|---|
| base | 共享 | `frame_net`（Motion→z/warps）+ 共享 pixel decoder 权重 |
| asset | 每角色 | `char_table`、`scene_table`、`dyn_table`、iris/face_box 等小权重 |

目标格式：

```text
runs/base/base.pth                 # 共享 base
runs/assets/mingyue/asset.npz      # 角色表示层
runs/assets/<char>/asset.npz       # 新角色只替换这个
```

### 6.2 训练

1. 用 A1 灰模数据预训练/复用 base（A2+ 权重可直接作为起点）。
2. 冻结 base，训练溟月 asset：H3 自由视频帧 + 反推 18D 标签。
3. 可选：解冻 base 的最后一块/小 adapter 联合微调，比较画质。
4. 对照：直接训练完整学生 vs base+asset；中间教师作为可选放大器。

### 6.3 跨角色

- 第一代先做溟月单角色，但格式必须支持多角色。
- 第二个角色可用用户原画/截图 + H3 自由视频验证；**不要求 Gemini**。
- 不同体型/五官比例需要 per-character geometry adapter；第一代先保持同一 canonical rig。

## 7. 关卡

| 关卡 | 位置 | 判断 | 不通过 |
|---|---|---|---|
| G3' | W1/W2 后 | 标签反推器精度 ≤0.003–0.005（1dB）；≤0.01 需鲁棒训练 | 改进模型/域随机化；>0.01 停止 |
| G3b' | W3 后 | H3 自由视频身份/背景稳定、覆盖关键表情/头姿；文本 prompt 能提供足够偏航 | 调 prompt/分段；仍不行则收缩范围或换运动源 |
| G2' | W5 后 | base+asset 能从 H3 视频 + 反推标签学到画质；直接 vs 中间教师有结论 | 改 asset 容量、解冻 base、加数据 |
| G4 | W5 后 | 主观画质是否值得继续 | 回 B 改进或调整目标 |

## 8. 主代理验证协议

1. **代码**：`git diff` 逐文件审查；无密钥、无大文件、无跨目录改动；`pytest -q` 全绿。
2. **标签**：逐维 RMS/相关性/抖动；不采信子代理总结；抽查失败案例。
3. **H3 视频**：帧数/fps/分辨率；身份/背景/闪烁/覆盖；contact sheet。
4. **base/asset**：拆分后数值等价（同一输入输出一致）；asset 训练前后对比；跨角色格式检查。
5. **运行时**：ONNX vs PyTorch parity；Intel iGPU provider/延迟；base+asset 加载正确。
6. **成本**：核对 task.json/ledger 的 chargedPoint；与预算对比。

## 9. 预算

| 项 | 预计 |
|---|---:|
| H3 自由表演（2~3 段/角色） | 40~150 积分 |
| 标签反推 baseline | 0（本地 MediaPipe） |
| 专用回归器训练 | 0 API（GPU 电费） |
| asset 训练 | 0 API（GPU） |
| **pilot 合计** | **<200 积分** |

不再需要 B4 的 25~30 段批量（约 300 积分），也不再需要 Gemini 关键帧批量（约 200~600 积分）。

## 10. 子代理目录边界

| 子代理 | 可写目录 |
|---|---|
| A（W1 标签 baseline） | `nru/labels/**`、`scripts/label_*`、`tests/test_labels*`、`docs/results/b3_label_extractor.md`、`runs/labels_baseline/**` |
| B（W2 回归器） | `nru/labels/regressor/**`、`configs/label_regressor*.yaml`、`tests/test_label_regressor*`、`docs/results/b3_regressor.md`、`runs/label_regressor/**` |
| C（W3 H3 自由表演） | `data/teacher/b2free/**`、`tools/runninghub/h3_freeform.py`、`docs/results/b2free_recipe.md`、`tmp/b2free/**` |
| D（W4/W5 base+asset） | `nru/assets/**`、`configs/asset_*.yaml`、`scripts/train_asset.py`、`tests/test_assets*`、`docs/results/base_asset_format.md`、`docs/results/b5_asset.md`、`runs/assets/**` |
| E（W6/W7 中间教师/运行时） | `nru/deploy/**`、`nru/viewer_onnx.py`、`tests/test_deploy*`、`docs/results/b4p5_optional.md`、`docs/results/b7_runtime.md`、`runs/onnx/**` |

公共只读：`nru/models/student.py`、`nru/train.py`、`nru/data/dataset.py`、`nru/motion.py`。

## 11. 停止条件

- 标签反推误差 >0.01（1dB 预算的 3 倍以上），且专用回归器也无法改善。
- H3 自由视频身份/背景严重漂移，10~15 秒内无法稳定。
- base+asset 训练后画质显著低于完整学生，且解冻/加数据无改善。
- 每出现一次，先写失败报告，不继续烧 API/GPU。

## 12. 首次执行顺序

1. **W1 + W3 + W4 并行**：MediaPipe baseline（零 API）、H3 自由表演 1 条试验（低成本）、base/asset 拆分格式。
2. W1 出精度后启动 W2；W3 出视频后启动 W5；W4 格式冻结后启动 W7 的 base+asset 加载。
3. 主代理按第 8 节独立复核，过 G3'/G3b' 后再扩大数据量。
