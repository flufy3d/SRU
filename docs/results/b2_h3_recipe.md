# B2 H3 教师视频配方（2026-11-12 实测）

## 结论

RunningHub 消费级 Key 可以跑 H3 Ref2VA 自定义 ComfyUI workflow，不需要企业级-共享 Key。

- 标准模型 API `/openapi/v2/...` 仍被 1014 挡住。
- ComfyUI 工作流 API `POST /task/openapi/create` 支持直接传完整 `workflow` JSON。
- `workflowId` 不能传 0；传一个真实可访问的 workflowId（例如 `2027286197722161154`），API 会忽略它并使用 `workflow` 字段里的自定义图。
- 5 秒 512×512、4 步 H3 片段实测 **8~12 积分/条**，约 1 分钟生成。

## 关键失败模式

**不要直接把 5 秒灰模视频全部作为 `ref_videos`。** H3 Ref2VA 会在前几帧生成溟月，然后把灰模参考视频“抄”进输出（第 10 帧之后基本全是灰模）。

**有效做法：只给 1 秒灰模动作参考，输出 5 秒。**

- `ref_videos.ref_video_0` = 1 秒（24 帧）灰模片段，只提供头部动作/眨眼/口型/相机运动。
- `length` = 124（5 秒，24fps；node 会把 120 对齐到 124）。
- prompt 明确写“Video 1 只是动作/时间参考，绝不允许渲染灰模、灰皮肤、灰房间或灰背景；每一帧都必须是 Picture 1 的 3D CG 溟月”。
- 输出 124 帧全部是溟月，饱和度扫描无灰模帧。

## 实测配方

### 相机

灰模驱动片段用 `b1_closeup`：

```bash
blender -b assets/grey_model_fast.blend -P scripts/render_clip_fast.py -- \
  --plan-json data/plans/train/clip_000000.json \
  --out-dir tmp/driver_b1 --resolution 512 --framing b1_closeup --start 0 --end 120
```

`sensor_width=9.5`, `shift_y=-0.18`, `zoom=1.47`，与 B1 定稿（`data/teacher/b1/final/mingyue_b1_final.png`）的头/下巴/肩线对齐。

### H3 模型文件名（RunningHub 公共模型）

| 节点 | 文件名 |
|---|---|
| UNETLoader | `minimax_h3_ref2va_pruned_int8_convrot.safetensors` |
| LoraLoaderModelOnly | `minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors` |
| CLIPLoader (`type=minimax`) | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` |
| VAELoader（视频） | `minimax_h3_video_vae_fp16.safetensors` |
| VAELoader（音频） | `minimax_h3_audio_vae_fp32.safetensors` |

注意：`qwen3vl_32b_minimax_h3_int4_convrot.safetensors` 不在 CLIPLoader 列表里，不能用；必须用 `nvfp4_awq`。

### workflow 结构

基于 `tmp/runninghub/h3_ref2va_api.json`（ComfyUI 官方 Ref2VA API 图），修改：

- 删除 `MiniMaxLowVRAMAttention` / `MiniMaxChunkFeedForward` 两个可选节点，模型直接接到 `MiniMaxH3SigmaShift`。
- `ref_images.ref_image_0` = B1 定稿（`LoadImage`）。
- `ref_videos.ref_video_0` = `LoadVideo` → `GetVideoComponents.images`（1 秒、24fps、灰模）。
- `width=512`, `height=512`, `length=124`, `ref_image_size=max`, `steps=4`。
- `CreateVideo` fps=24，`SaveVideo` 输出 mp4。

### prompt 要点

```
<Picture 1> 是溟月的精确 3D CG 近景定稿；使用它的脸、发型、头饰、鲸鳍耳、服装、
材质、灯光和深海观测室背景。

<Video 1> 只是动作/时间参考；严格跟随它的头部姿态、转头角度、眨眼时序、口型、
呼吸、肩部和相机运动。

CRITICAL: 绝不渲染灰模、灰皮肤、灰房间或灰背景；每一帧都必须是 <Picture 1> 的
3D CG 溟月。
```

## 实测记录

| 测试 | 参考视频 | 结果 | 扣费 |
|---|---|---|---|
| H3 首测 | 无（仅二次元参考图） | 全片二次元溟月，4.46s | 9.86 |
| B2 原型 1 | 5 秒灰模 | 前几帧溟月，之后抄灰模 | 12.07 |
| B2 原型 2 | **1 秒灰模** | **124 帧全溟月，3D CG，动作跟随** | **8.16** |

视频：

- 成功：`data/teacher/b2/proto_1s/proto_0.mp4`
- 对照帧：`data/teacher/b2/proto_1s/contact_sheet.png`
- 失败对照：`data/teacher/b2/proto/proto_0.mp4`

## 可复现脚本（tracked）

- `tools/runninghub/h3_video.py`：上传图片/1 秒参考视频、构建 workflow、提交、轮询、下载，并打印 `chargedPoint`。
- `tools/runninghub/h3_ref2va_api.json`：API 格式 H3 Ref2VA 模板。
- `tools/runninghub/README.md`：用法与模型文件名。

```bash
.venv/Scripts/python.exe tools/runninghub/h3_video.py \
  --image data/teacher/b1/final/mingyue_b1_final.png \
  --ref-video data/teacher/b2/drivers/clip_000000_b1_closeup_1s.mp4 \
  --out-dir data/teacher/b2/runs/clip_000000 --name clip_000000
```

## 下一步 B2

按 4 段驱动（转头、表情、相机、绕角色）各取 1 秒动作参考，用同一配方生成 5 秒教师片段；每段预计 8~12 积分，4 段约 40 积分。生成后做：

- 动作贴合：头部姿态/眨眼/口型时序；
- 背景跨片段 SSIM/PSNR；
- 身份一致性：脸、发色、服装、鲸鳍耳；
- 是否有灰模帧/闪烁。

通过后再进 B4 的 25~30 段。
