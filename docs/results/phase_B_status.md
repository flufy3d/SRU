# 阶段 B 状态（2026-11-12，路线修订）

## 路线修订（最新）

2026-11-12 决定：**放弃“灰模驱动 H3 → 关键姿态集 → 中间教师”主线**，改为：

```text
角色参考图 → H3 自由表演 10~15s（文本表演脚本、固定相机）
          → 视频反推 18D Motion State
          → 共享 base + 每角色 asset
          → 运行时（iPad 18D）
```

- **H3 不再输入灰模驱动视频**；不再要求它跟随转头/相机/口型。
- **B3 标签反推器升为主线**：MediaPipe 52 ARKit + 头姿 baseline；不够再用 A1 灰模 77k 帧训练专用 18D 回归器。
- **Gemini 退出主链路**，只作为可选素材生成/侧脸补位工具。
- **中间教师降为可选数据放大器**；直接训练与放大器做对照。
- **学生拆为 base + asset**：base 共享，asset 每角色不同。

旧路线的 B1/B2/B4.5/B5/B7 产物保留作证据和可复用组件。新路线施工图见
`docs/results/phase_B_plan.md`；G3 失败证据见 `docs/results/g3_review.md`、
`docs/results/b2_batch.md`。

### 新路线下一步

| 工作流 | 内容 | 依赖 |
|---|---|---|
| W1 | MediaPipe 标签反推 baseline + 评估口径 | 无 |
| W2 | A1 灰模专用 18D 回归器 | W1 |
| W3 | H3 自由表演 10~15s 配方 + QA | 无 |
| W4 | base/asset 拆分与格式冻结 | 无 |
| W5 | 溟月 asset 训练（H3 + 反推标签） | W1/W2/W3/W4 |
| W6 | 中间教师可选对照 | W5 |
| W7 | 运行时 base+asset 加载 | W4 |

### 新路线预算

单角色 H3 自由表演 2~3 段，约 40~150 积分；标签反推与 asset 训练本地 GPU；不再需要 B4 的 25~30 段批量或 Gemini 关键帧批量。pilot 合计 <200 积分。

### 第一波结果（2026-11-12）

| 工作流 | 结果 |
|---|---|
| W1 MediaPipe baseline | **可用，但只够 QA**：灰模同域 head_yaw r=0.997（幅度 0.91），blink 幅度仅 0.31、O 0.44、mouth_close 0.20；H3 域表情幅度进一步压缩；90° 侧脸完全检不到。训练级标签必须用 W2 回归器。 |
| W3 H3 自由表演 | **成立**：3 条 pilot / 35.02 积分。5 秒 turn 段左右各约 35~45° 3/4 侧脸，固定相机（背景 SSIM 0.89–0.90，位移 <0.4px），身份 0.87；5 秒 face 段身份 0.978、表情稳定；10 秒 full 段有 1.94× 推近、偏航仅 ±8°，**不要用 10 秒密集脚本**。推荐 2~3 条 124 帧专注脚本（turn → face → pitch）。 |
| W4 base/asset | **通过**：base 1.43MB / asset 88.08MB；8 帧 512 渲染逐位一致（max diff 0）；11 tests passed。 |
| W2 18D 回归器 | **灰模同域可用，H3 零样本需校准**：20 epoch / 25m52s；灰模 held-out face15 RMS **0.0464**（head 0.0189 / eyes 0.0422 / mouth 0.0458），比 MediaPipe 好 **4.2×**；head_yaw RMS 0.0113（r=0.999）。H3 零样本大幅转头幅度压缩 3–7×，闭眼漏检；每角色中性+线性校准后 yaw MAE 0.022–0.036。G3' **部分通过**：灰模可训练，H3 需校准/微调。 |
| W5 溟月 asset | **asset-only 不成立，full fine-tune 可交付**：asset-only PSNR 16.76 / SSIM 0.487 / face 19.35；full 22.37 / 0.692 / face 21.37。base 的 27/28 个 key 在 full 中变化 >10%，瓶颈是冻结 base 的几何/解码不匹配，不是 asset 容量。G2' 触发“asset 明显低于完整学生”分支。 |

**关键结论**：
1. H3 自由表演 + 文本 prompt 能提供真正的侧脸，不需要 Gemini，也不需要灰模驱动。
2. 标签反推：灰模同域可用；H3 零样本幅度会缩水，必须做每角色校准或伪标签微调。
3. “冻结 base、只换 asset”当前不成立；第一代建议 **full fine-tune**（248 帧约 15 分钟），base+asset 格式保留作打包/分发。
4. 通用 base 需要 per-character adapter、解冻 decoder/FiLM，或多角色 base 训练后再验证。
5. 全仓 **202 passed, 1 skipped**。

---

## 旧路线记录（2026-11-12 上午，已归档）

> 以下内容为旧路线（灰模驱动 H3 + 关键姿态集 + 中间教师）的记录。G3 已判 FAIL，不再作为主线；保留作证据与可复用组件。

### 已完成

### B1 参考图定稿

- 风格：**3D CG / CGI 卡通**。
- 生成：Gemini 3.1 Flash image edit（RunningHub AI App `2027290461697740801`）。
- 参考：`data/teacher/refs/mingyue_face.png`（`大肥鱼.png` 真脸）+ `data/teacher/refs/mingyue_full.png`（Live2D 官方全身渲染）。
- 定稿：`data/teacher/b1/final/mingyue_b1_final.png`（2048×2048）。
- 对照：`data/teacher/b1/style_refs/contact_sheet.png`（二次元 / 3D CG / 真人）。
- 费用：风格筛选 + 定稿候选共约 160 积分（详见 `data/teacher/b1/style_refs/README.md` 与 `runs/teacher/app_runs.jsonl`）。

### B 相机 preset

- `blender/nru_blender.py` 新增：

```python
"b1_closeup": {"sensor_width": 9.5, "shift_x": 0.0, "shift_y": -0.18}
```

- 用法：`--resolution 512 --framing b1_closeup`。
- 与 B1 近景对齐：zoom 1.47，head ~60%，肩线在底部；A 阶段 256 数据不变。
- 测试帧：`tmp/camera_b_preset/frames/000000.png`。
- 对比图：`data/teacher/b1/final/framing_compare_b.png`。

### B2 H3 教师视频配方

- 标准模型 API `/openapi/v2/...` 对消费级 Key 返回 `1014`（只允许 Enterprise-Shared）。
- 消费级 Key 可走 RunningHub **ComfyUI 工作流 API**：`POST /task/openapi/create` + 完整 `workflow` JSON。
- `workflowId` 不能传 0；传一个真实正数 ID 作为计费/访问锚点，API 会忽略它并使用 `workflow` 字段的内容。
- H3 Ref2VA 模型与文件名（RunningHub 公共模型）见 `docs/results/b2_h3_recipe.md`。
- **失败模式**：把完整 5 秒灰模视频作为 `ref_videos`，H3 会在前几帧生成溟月后直接抄灰模。
- **有效配方**：只给 **1 秒（24 帧）** 灰模动作参考，输出 5 秒（`length=124`），prompt 明确“Video 1 只是动作/时间参考，绝不渲染灰模”。
- 实测：512×512、5 秒、4 步，**8.16 积分**，124 帧全为 3D CG 溟月；失败对照 12.07 积分；首测 9.86 积分。
- 成功视频：`data/teacher/b2/proto_1s/proto_0.mp4`；抽帧：`data/teacher/b2/proto_1s/contact_sheet.png`。

### B2 四段批量与配对长度（2026-11-12）

- 4 段驱动（转头 / 表情 / 相机 / 360° 环绕）均为 24 帧 / 512×512 / `b1_closeup`；
  驱动与 H3 输出在 `data/teacher/b2/drivers/`、`data/teacher/b2/runs/`。
- 4 段 H3 输出均为 124 帧 / 512×512 / 24 fps；成本 16.83 + 8.84 + 9.01 + 8.84 =
  **43.52 积分**，全部一次成功。
- **灰模泄漏**：`b2_camera` 帧 0–47（48 帧，face_gray max 0.765）、`b2_orbit`
  帧 0–34（35 帧，max 1.000）；转头/表情为 0。相机/环绕段 f48/f35 有硬切。
- **动作跟随**：转头/表情/相机都只在前约 1 秒跟随；把 1 秒驱动平铺到 124 帧后
  与输出相关仅 r≈0.03。转头段鼻尖行程 17 px vs 驱动 86 px，偏航严重不足；
  表情嘴部滞后约 8 帧、眨眼约 16 帧。
- **配对长度**：`length=24` 实际输出 39 帧 / 1.625 s（成本 9.69，无成本优势）；
  2 秒参考输出 56 帧 / 2.333 s，两个转头周期可跟（r=0.99/0.79，成本 6.29）；
  5 秒肤色代理不被抄，但只有第 1 个周期跟随。**H3 的对齐窗口约 1 秒，不随参考/
  输出长度扩展。**
- **G3：FAIL（当前批次），需补测。** 不能直接进入 B4；建议 camera/orbit 驱动
  先上肤色（`camera_proxy` 已证无灰模）并重跑，配对时裁掉 4–8 帧延迟。
- 完整 QA 数字、成本与复现命令：`docs/results/b2_batch.md`。

### 可复现脚本

- `tools/runninghub/b1_gemini.py`
- `tools/runninghub/h3_video.py`
- `tools/runninghub/h3_ref2va_api.json`
- `tools/runninghub/b2_drivers.py` / `b2_test_drivers.py` / `b2_h3_batch.py` / `b2_qa.py`
- `blender/render_clip_skinproxy.py`；`blender/render_orbit.py --framing`
- 说明：`tools/runninghub/README.md`

## 未完成 / 下一步（旧路线，已不再执行）

> 以下为旧路线的收尾记录；新路线见顶部“路线修订（最新）”和 `phase_B_plan.md`。

1. **B2 的 4 段批量已完成**（2026-11-12，77.52 积分含试验），但 G3 判 FAIL：
   camera/orbit 灰模泄漏、偏航不足、时间不对齐。证据在 `b2_batch.md`、`g3_review.md`。
2. B2 质检已完成：灰模泄漏、背景 SSIM/PSNR、身份直方图、动作跟随、闪烁、
   1 秒 vs 后 4 秒运动幅度均写入 `docs/results/b2_batch.md`。
3. 旧路线原计划 G3 通过后进入 B4；**B4 的 25~30 段批量未启动**，不再按旧配方执行。
4. 角色定稿图的限制：2D Live2D 是正面朝向，`ParamAngleX/Z` 不产生真实侧头/侧身；侧视/背视/顶视只能 AI 近似，不能当精确设定。新路线改用 H3 自由表演 + 标签反推，不再依赖灰模驱动的“精确侧头”。

## 关键路径（旧路线，已归档）

```text
B1 定稿 (3D CG) ──▶ b1_closeup 灰模驱动 ──▶ H3 Ref2VA (1s 动作参考) ──▶ B2 4 段 ──▶ G3 FAIL
```

新路线关键路径：

```text
B1 参考图 ──▶ H3 自由表演 10~15s ──▶ 18D 标签反推 ──▶ base + asset ──▶ G2/G4
```

## 运行入口

```bash
# B1 风格图（Gemini，消费级 AI App）
.venv/Scripts/python.exe tools/runninghub/b1_gemini.py --variants 2

# B2 H3（1 秒灰模动作参考）
.venv/Scripts/python.exe tools/runninghub/h3_video.py \
  --image data/teacher/b1/final/mingyue_b1_final.png \
  --ref-video data/teacher/b2/drivers/clip_000000_b1_closeup_1s.mp4 \
  --out-dir data/teacher/b2/runs/clip_000000 --name clip_000000
```
