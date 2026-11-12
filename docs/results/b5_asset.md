# W5 溟月 asset 训练报告

日期：2026-11-12　状态：完成（asset-only + 完整学生对照）
数据：H3 自由表演 pilot 两段（248 帧）+ W1 18D 反推标签
产物：`runs/b5_asset_mingyue/`（asset-only）、`runs/b5_asset_mingyue_full/`（完整学生对照）

## 1. 结论

| 项 | 结果 |
|---|---|
| 冻结 base、只训 asset | **能切换角色身份与大致配色**：face PSNR 10.00 → 19.35 dB，PSNR 8.73 → 16.76 dB，mask IoU 0.641 → 0.883 |
| asset-only 画质 | **仍明显低于完整学生**：PSNR 16.76 vs 22.37（−5.61 dB），face PSNR 19.35 vs 21.37（−2.02 dB），SSIM 0.487 vs 0.692 |
| 视觉 | asset-only 轮廓/发色/瞳色/服装色块正确，但整体发软、低饱和；完整学生明显更锐、背景更接近目标 |
| 闪烁 | 两者都低于目标运动量（asset 0.325×、full 0.535× target MAD），无超阈值闪烁；asset 的低比值部分来自“过度平滑” |
| alpha | mask IoU 0.883（full 0.940）；覆盖率 0.968× mask（full 0.990×），轻微欠覆盖，无明显溢出 |
| G2' | **触发“asset 明显低于完整学生”分支**：换角色只换 asset 在成本/画质上不成立；完整微调只多 0.36M 参数（base 的 1.6%），却显著更好。建议新风格角色直接完整微调，或至少解冻 decoder/FiLM + 加 adapter |

一句话：**base+asset 格式本身可用，但“冻结 base”不是溟月这种跨域（灰模 3D → 二次元鲸鱼娘）换角色的正确成本点。** asset 只适合做身份/配色的粗切换；要接近完整学生，必须让 base 的共享运动映射和像素 decoder 适配新角色。

## 2. 数据与标签

### 2.1 源数据

| clip | 源 | 帧数 | 分辨率/fps | 内容 |
|---|---|---|---:|---|
| `clip_000000` | `pilot_03_face_chain_0.mp4` | 124 | 512×512 / 24 | 表情/身份稳定；face_hist 0.978，背景 SSIM 0.902 |
| `clip_000001` | `pilot_02_turn_0.mp4` | 124 | 512×512 / 24 | ±25–30° 转头；face_hist 0.867，背景 SSIM 0.889 |

输出：`data/teacher_whale/asset_mingyue/{clip_000000,clip_000001}/`，包含 `frames/`（124 张 PNG）、`masks/`（124 张软 mask）、`params.npz`、`regions.npz`、`meta.json`；根目录 `dataset.json` 记录审计信息。`_labels/` 保存了 labels18 与 aux 的副本，便于复现。

### 2.2 标签来源

- 使用主代理提供的 **W1 labels18**，不是 W3 的 `face_labels.json`：
  - `tmp/verify/labels18/pilot_03_face_chain_0_labels.npz`
  - `tmp/verify/labels18/pilot_02_turn_0_labels.npz`
- 每个 npz 含完整 52 ARKit blendshape、`head_deg`、`detected`、`motion`；`motion` 与 `arkit_to_motion(arkit, head_deg)` 的逐帧最大差 < 6e-8，确认同一映射。
- 相机 3 维置 0（固定相机）。18D 的生成完全走 `nru.motion.arkit_to_motion`，没有另写映射。
- W3 的 `face_labels.json` 只有 12 个 blendshape（browInnerUp/browDown/eyeBlink/jawOpen/mouthClose/mouthFunnel/mouthPucker/mouthSmile/cheekPuff），**没有** gaze、mouthFrown、mouthU、browOuterUp 等；因此没有把它当 52 维使用。两套标签的检测率也不同（face_labels 96.8%/72.6%；labels18 100%/74.2%），本报告全部以 labels18 为准。

### 2.3 缺失帧与插值

| clip | detected | 缺失比例 | 缺失区间（帧） |
|---|---:|---:|---|
| `clip_000000` | 124/124 | 0.0% | — |
| `clip_000001` | 92/124 | 25.8% | 5–6, 14, 16–32, 75–84, 86–87 |
| **合计** | 216/248 | **12.9%** | — |

- labels18 使用 `--missing hold`；直接把 hold 后的 `motion` 用于训练会在长缺失段（16–32、75–84，正好是转头中段）产生“画面在动、标签不动”的错配。
- `scripts/build_asset_clips.py` 在构建时用 `detected` 标记对 **52 ARKit + head_deg 做线性插值**，再重新算 18D。`params.npz` 同时保存：
  - `motion`：插值后的训练标签；
  - `motion_hold`：labels18 原始 hold 标签；
  - `detected`：检测标记。
- 影响：`clip_000001` 全帧平均 |interp−hold| = 0.0096，缺失帧平均 0.037、最大 0.614（最大出现在 gaze/brow 的跳变）。头部 yaw 的端点范围不变（−0.91..0.77）；插值只改变缺失段内部的轨迹。
- 没有做额外时间低通（`smooth=1`）。标签相邻帧变化较大（gaze/brow 的 RMS 0.05–0.13），但试跑显示 3/5 帧平滑对 char warp 的时间幅度只降约 9%，不足以解决主要模糊，故保持原始标签，避免额外改动。

### 2.4 mask 与 regions

- **mask**：MediaPipe `selfie_multiclass_256x256`（float32，约 16 MB，公开模型，本地推理，零 API）。取 `1 − P(background)` 作为软前景，保存为 8-bit PNG（0–255）。248/248 帧齐全。
  - 先测试了二分类 `selfie_segmenter`：它会把左侧台灯也判成人物，alpha 会学错；多分类模型把台灯留在背景，故采用多分类。
  - mask 是软标签，边缘有 1–2 px 过渡；个别帧窗口边框有少量背景被算入，IoU 仍足够做弱监督。
- **regions**：MediaPipe Face Landmarker 每帧 468 点，取 head（face box 外扩 35%/42%）、face、eye_l、eye_r、mouth 五个归一化框，写入 `regions.npz`；缺失帧同样线性插值。248/248 帧齐全，用于 face/eye/mouth 加权和 face PSNR。
- 生成脚本：`scripts/extract_asset_aux.py`（在 `tmp/labels_env` 里跑，主 `.venv` 不需要 MediaPipe）。

## 3. 训练设置

| 项 | asset-only | full（对照） |
|---|---|---|
| 初始化 | `runs/assets/mingyue/base.pth` + `asset.npz`（A2+ 灰模外观） | 同左 |
| 可训练参数 | `char_feature_table`、`scene_feature_table`、`char_dyn_basis` = **22,020,096** | 全部 **22,375,831** |
| 冻结参数 | `frame_net.*`、`char_decoder.*`、`scene_decoder.*`、`char_film.*`、`scene_film.*` = **355,735** | 无 |
| 分辨率 / batch | 512×512 / 4（fp32，无 OOM） | 512×512 / 4 |
| 优化器 | AdamW，lr 1e-3，wd 1e-4，warmup 100，cosine 到 5% | 同左 |
| 步数 | 2000 | 2000 |
| 数据 | 216 train / 32 val（每 clip 每 8 帧留 1 帧） | 同左 |
| 损失 | MSE 1.0 + L1 0.5 + alpha BCE 0.1；face×3、eye×5、mouth×5；无 VGG/SSIM/时间平滑 | 同左 |
| 训练加速 | `table_pyramid=5`（粗到细，训练时把两级金字塔折叠回普通表；导出 asset 仍是 3 个张量） | 同左 |
| 耗时 | **667.7 s（11.1 min）**，含 5 次 eval + flicker | **873.6 s（14.6 min）** |
| 设备 | RTX 5080 Laptop 17.07 GB | 同左 |

说明：

- asset-only 的优化器实际参数是 24.63M：22.02M asset + 2.61M 金字塔粗层（最细层是原表副本）。这只是收敛技巧，导出不带金字塔。
- 每次 eval（0/500/1000/1500/2000）保存 `eval/step_XXXXXX/`：`grid_*.png`（target | pred | alpha | error）、`face_grid_*.png`，并计算全片段 flicker。最终 best 的 grid 复制到 `eval/grid_*.png`。
- 训练曲线（asset-only，step: loss / mse / face_psnr）：

```text
    0:  -        -        10.00
  100:  0.4774   0.0953   -
  250:  0.2236   0.0385   -
  500:  0.1342   0.0245   18.59
 1000:  0.1080   0.0219   19.09
 1500:  0.0985   0.0188   19.30
 2000:  0.0997   0.0201   19.35
```

500 step 后 face 指标已进入平台；1500→2000 仅 +0.045 dB，继续加步数收益很小。

正式 2000 step 前先跑过 500 step 趋势试验（同配置、cosine 在 500 step 就到 5e-5）：face PSNR 18.07、PSNR 15.05、mask IoU 0.856，确认“冻结 base”确实在学外观且未发散，再把 schedule 拉长到 2000 step。500 step 试验的 LR 提前衰减，因此不能与正式 run 的 step 500 直接比较。

## 4. 结果

### 4.1 总体（32 个留出帧）

| 指标 | 初始 A2+（灰模） | asset-only | full | Δ asset vs full |
|---|---:|---:|---:|---:|
| PSNR (dB) | 8.730 | **16.759** | **22.366** | −5.61 |
| SSIM | 0.2710 | **0.4868** | **0.6920** | −0.205 |
| face PSNR (dB) | 10.003 | **19.346** | **21.370** | −2.02 |
| face SSIM | 0.2535 | **0.5945** | **0.6692** | −0.075 |
| mask IoU | 0.6406 | **0.8832** | **0.9400** | −0.057 |
| eye MAE | 0.3431 | **0.1403** | **0.1088** | +0.032 |
| mouth MAE | 0.1387 | **0.0881** | **0.0776** | +0.011 |
| alpha 覆盖率 / mask | 0.696× | **0.968×** | **0.990×** | — |

### 4.2 分 clip（每 clip 16 个留出帧）

| clip | 模型 | PSNR | SSIM | face PSNR | mask IoU |
|---|---|---:|---:|---:|---:|
| `clip_000000` 稳定脸 | initial | 8.66 | 0.270 | 9.74 | 0.645 |
| | asset | **17.10** | **0.493** | **19.08** | **0.895** |
| | full | **22.56** | **0.698** | **21.00** | **0.942** |
| `clip_000001` 转头 | initial | 8.80 | 0.273 | 10.27 | 0.636 |
| | asset | **16.42** | **0.481** | **19.61** | **0.871** |
| | full | **22.17** | **0.686** | **21.74** | **0.939** |

asset-only 在转头片段上 face PSNR 19.61，略高于稳定片段 19.08；没有出现“一转头就崩”的额外退化。整体画质差异主要来自外观/背景的低频化，而不是头姿覆盖不足。

### 4.3 闪烁 / 时间稳定性

定义：相邻帧平均绝对差 `pred_mad` / `target_mad`；二阶时间差分同理。目标为 H3 原始帧，阈值按计划“不高于目标 1.5×”。

| 模型 | pred MAD | target MAD | flicker ratio | second ratio |
|---|---:|---:|---:|---:|
| asset-only | 0.00589 | 0.01813 | **0.325** | 0.301 |
| full | 0.00971 | 0.01813 | **0.535** | 0.498 |

分 clip：asset 0.335（稳定）/0.316（转头）；full 0.555/0.518。两者都远低于 1.5×，没有时间闪烁。注意 asset 的 0.325 不是“更稳”，而是预测整体更软、跟不动细节；full 的 0.535 更接近目标运动量。

### 4.4 视觉

- `runs/b5_asset_mingyue/eval/grid_000.png` … `grid_007.png`：最终 asset 的 target | pred | alpha | error。
- `runs/b5_asset_mingyue/eval/face_grid_*.png`：脸部裁剪对照。
- `runs/b5_asset_mingyue/eval/compare_asset_vs_full.png`：4 个姿态的 target | 初始 A2+ | asset-only | full 四联图（推荐先看这张）。
- 观感：asset-only 能画出鲸鱼娘的双马尾、鲸鱼耳、女仆发带、蓝瞳、服装轮廓和蓝绿色调；但脸、发丝、窗框、水族箱细节都明显发软，颜色偏灰。full 的背景更接近蓝色水族箱，眼睛/发色更饱和，细节更锐，但仍未达到目标帧的清晰度（248 帧、单角色、跨域，仍属欠拟合）。

## 5. asset-only vs full：为什么差

- full 只比 asset 多 0.36M 参数（base 的 1.6%），但画质差距很大（+5.6 dB PSNR）。说明 **base 虽然小，却包含对画质最关键的运动映射和像素 decoder**。
- 对 full checkpoint 的 base 部分做相对变化统计（相对原 A2+ base 的 L2 norm）：

| base 组 | 参数量 | 相对变化（全局 L2） |
|---|---:|---:|
| `frame_net.*` | 346,656 | **79%** |
| `char_decoder.*` | 3,748 | 28% |
| `scene_decoder.*` | 3,699 | 37% |
| `char_film.*` | 816 | 28% |
| `scene_film.*` | 816 | 46% |

- 解释：A2+ 的 `frame_net` 学的是灰模几何下的 motion→warp；鲸鱼娘的头型/发量/五官比例不同，同样的 18D 标签需要不同的 warp 才能对齐。冻结 base 时，asset 只能在固定 warp 下把表“抹平”，于是发软。full 把 frame_net 大幅改写（全局相对 L2 79%，delta RMS 0.041 vs 原 RMS 0.052），并把 decoder/FiLM 调向新域，因此颜色和细节明显改善。
- 结论：这不是“asset 容量不够”（asset 有 22M），而是 **共享 base 的运动/解码语义与新角色不匹配**。与 W4 文档 §10 的预判一致：v1 只支持同一 canonical rig；跨风格/体型需要 geometry adapter 或解冻 base。
- 成本视角：asset 占 98.4% 参数，full 只多 1.6%；“只训 asset”节省的参数/显存非常有限，却损失 5.6 dB。对单角色/少量角色，**直接完整微调更划算**；若要保留“共享 base、多 asset”的运行时结构，建议每角色加一个轻量 decoder/FiLM adapter（约 9k 参数）或低秩 warp residual，而不是只训三张表。

## 6. G2' 判定

计划 §5 的判据：

| 判据 | 本次结果 | 判定 |
|---|---|---|
| asset 训练画质接近完整学生 → 换角色成本成立 | asset 16.76 dB / face 19.35；full 22.37 / 21.37；视觉明显更软 | **不成立** |
| asset 明显低于完整学生 → 解冻 base 最后一块/加 adapter/加数据 | ΔPSNR 5.61 dB，Δface 2.02 dB；full 只多 0.36M 参数 | **触发改进分支** |

**G2' 结论：**
1. “冻结 base、只换 asset”能把灰模外观粗切换到鲸鱼娘（身份、轮廓、配色），但不能达到可交付画质；在本数据/本判据下 **不通过“接近完整学生”这一条**。
2. 下一步优先级：
   - **P0**：新风格角色直接完整微调（本次 full 已证明有效；只多 1.6% 参数，2000 step 比 asset-only 多约 3.4 min，full 总耗时 14.6 min）。
   - **P1**：若必须保持共享 base，解冻 `char_decoder`/`scene_decoder`/`FiLM`（约 9k 参数）或加 per-character adapter，再训 asset；预计能补回颜色/细节，但 warp 几何仍需验证。
   - **P2**：加数据（更多 H3 段/角色/头姿）和更长的 schedule；当前 248 帧、单角色，asset-only 在 1500 step 后已平台。
3. 不建议把“asset 很小所以换角色便宜”作为卖点：W4 已指出 asset 比 base 大 62×；本次进一步说明，真正决定画质的是那 0.36M 的 base。

## 7. 产物与复现

### 7.1 代码/配置

- `nru/assets/train_asset.py`：训练核心（冻结、table pyramid、损失、eval、flicker、保存）。
- `scripts/train_asset.py`：CLI。
- `scripts/build_asset_clips.py`：H3 mp4 + labels18 → ClipDataset 兼容 clip。
- `scripts/extract_asset_aux.py`：MediaPipe mask/regions（可选，需 labels 环境）。
- `configs/asset_mingyue.yaml`：asset-only 配置。
- `tests/test_asset_training.py`：1 step smoke、base 冻结/grad、asset 梯度、保存/加载、frame split。
- 未修改 `nru/models/student.py`、`nru/train.py`、`nru/labels/` 的数值路径。

### 7.2 运行产物

```text
runs/b5_asset_mingyue/
  best.pth                 # step 2000，asset_state + metadata（无 optimizer）
  asset.npz / asset.json   # W4 格式，best asset；base_sha256 与共享 base 一致
  last.pth                 # step 2000，含 optimizer，可续训
  last/asset.npz/json      # last asset
  metrics.csv              # 每 step loss/mse/l1/bce/...
  summary.json             # 配置、freeze、eval history、best
  eval/step_000000/ ...    # step 0/500/1000/1500/2000 的 grid/face_grid
  eval/grid_*.png          # best step 的四联 grid
  eval/compare_asset_vs_full.png
  eval/per_clip.json

runs/b5_asset_mingyue_full/
  best.pth / last.pth      # 完整 StudentModel checkpoint（base 已变，不是 W4 共享 base）
  metrics.csv / summary.json
  eval/...
```

### 7.3 复现命令

```bash
# 1) 构建 clip（labels18 + 可选 aux/masks）
.venv/Scripts/python.exe scripts/build_asset_clips.py \
    --root data/teacher_whale/asset_mingyue --force

# 2) asset-only 2000 step
.venv/Scripts/python.exe scripts/train_asset.py \
    --config configs/asset_mingyue.yaml \
    --run-dir runs/b5_asset_mingyue --max-steps 2000

# 3) 完整学生对照
.venv/Scripts/python.exe scripts/train_asset.py \
    --config configs/asset_mingyue.yaml --mode full \
    --run-dir runs/b5_asset_mingyue_full --max-steps 2000

# 4) 测试
.venv/Scripts/python.exe -m pytest tests/test_asset_training.py -q
.venv/Scripts/python.exe -m pytest -q     # 202 passed, 1 skipped
```

## 8. 限制与阻塞

1. **验证集不是独立 H3 片段**：32 个 val 帧是按每 8 帧留 1 帧从两段里抽的，只能说明帧级泛化，不能说明“新表演/新头姿”泛化。真正留出一整段 H3 的对照尚未做。
2. **标签是伪标签**：MediaPipe 在二次元脸上的 blendshape/头姿有偏差；绝对 pitch 用前 3 帧做 baseline。`clip_000001` 有 32 帧缺失（25.8%），插值虽然比 hold 合理，但长缺失段的 gaze/brow 仍是猜的。
3. **mask 是弱监督**：多分类 selfie 模型在个别帧把窗框/头发边缘算错；alpha BCE 权重 0.1，mask IoU 0.883，仍有轻微欠覆盖。没有做像素级人工 mask。
4. **单角色、单场景、248 帧**：asset-only 和 full 都明显欠拟合；结论“full 更好”是可靠的，但“asset-only 的上限”可能随数据量提高。不过 base 的固定 warp/decoder 是结构性瓶颈，不是单纯数据量问题。
5. **完整学生对照改变了 base**：`runs/b5_asset_mingyue_full/best.pth` 是独立 StudentModel checkpoint，不能与 `runs/assets/mingyue/base.pth` 或原 asset 混用；若采用，需要按 W4 §8.2 发布新 base 并重绑所有 asset。
6. **没有 RunningHub API 调用**；只下载了两个公开 MediaPipe 模型文件（face_landmarker 3.6 MB、selfie_multiclass 16 MB）用于本地推理。
7. 训练期间未 OOM；batch 4 / 512 在 17 GB 显卡上稳定。若换 16 GB 卡或更大 batch，建议保持 batch 4 或降到 2。
