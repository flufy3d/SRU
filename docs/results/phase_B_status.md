# 阶段 B 状态（2026-11-12）

## 已完成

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

### 可复现脚本

- `tools/runninghub/b1_gemini.py`
- `tools/runninghub/h3_video.py`
- `tools/runninghub/h3_ref2va_api.json`
- 说明：`tools/runninghub/README.md`

## 未完成 / 下一步

1. **B2 的 4 段批量**（转头、表情、相机 ±15°、绕角色一圈）：每段 5 秒，预计 8~12 积分/段，合计约 32~48 积分。
2. B2 质检：动作贴合（头姿/眨眼/口型时序）、背景跨片段 SSIM/PSNR、身份一致性（脸/发色/服装/鲸鳍耳）、是否有灰模帧/闪烁。
3. G3 评审通过后进入 B4：25~30 段关键姿态，约 300 积分。
4. 角色定稿图的限制：2D Live2D 是正面朝向，`ParamAngleX/Z` 不产生真实侧头/侧身；侧视/背视/顶视只能 AI 近似，不能当精确设定。第一代头肩胸像 + ±20° 相机不需要这些视图。

## 关键路径

```text
B1 定稿 (3D CG) ──▶ b1_closeup 灰模驱动 ──▶ H3 Ref2VA (1s 动作参考) ──▶ B2 4 段 ──▶ G3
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
