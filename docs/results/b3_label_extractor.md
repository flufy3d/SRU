# W1 标签反推 baseline：MediaPipe Face Landmarker（2026-11-12）

> 范围：W1 子代理 A。零 RunningHub API、零训练。目标是用 MediaPipe 从 H3 视频帧
> 反推 52 ARKit + 头姿，再映射到 18 维 Motion State，给出 baseline 精度与 G3' 结论。
>
> 结论先行：**MediaPipe 在正面/小角度人脸上可用，但不足以作为训练级 18D 标签器。**
> 头姿在灰模同域上接近真值（yaw r=0.997），但 H3 二次元脸的 blendshape 幅度被严重
> 压缩、中性偏置很大；90° 侧脸完全检不到。G3' 必须进入 W2 专用回归器，MediaPipe
> 只保留为 QA/诊断和初始化工具。

## 0. 摘要

| 项 | 结果 |
|---|---|
| 环境 | 独立 venv `tmp/labels_env`，Python 3.12.13，mediapipe 1.2.3，opencv-contrib-python 5.0.0.93 |
| 模型 | `face_landmarker.task`（3.58 MB），478 landmarks，52 类（51 ARKit + `_neutral`，缺 `tongueOut`） |
| 训练环境 | `.venv` 未安装 mediapipe；torch 2.11.0+cu128 / numpy 2.5.4 未改动 |
| H3 正面检测 | 4/5 段 124/124；`b2_camera` 123/124（缺帧 48，灰模泄漏段末尾） |
| 头姿同域上限 | 灰模 head_turn：yaw r=0.997，幅度比 0.91；pitch r=0.945，幅度比 1.74 |
| H3 head_turn | yaw 仅 ±3.4°（driver 27°），r=0.67，best r=0.89（+3 帧），幅度比 0.14 |
| 表情同域上限 | jaw r=0.991、smile r=0.982、O r=0.944；blink r=0.997 但幅度比仅 0.31；U 有 -4 帧滞后；mouth_close 失败 |
| H3 表情 | jaw 全片与像素嘴部暗区 r=0.76，但首秒 H3 尚未张嘴；blink/smile 幅度远低于 driver |
| static_pose sanity | yaw absmax=0.066（2.0°，正确偏低）；mouth_open max=0.139（truth 0.9，幅度失败） |
| Gemini 90° | **0 张脸**，confidence 0.05–0.5、裁剪/镜像/缩放/旋转均失败；YuNet 也失败 → 无法给出 yaw |
| Gemini “30°” | 实际正面：pose30 yaw=-1.27°，yaw30 yaw=+0.19° |
| G3' | **MediaPipe baseline 不通过 18D 精度门槛**；W2 专用回归器为必需项 |

## 1. 环境与安装（可复现）

没有把 mediapipe 装进 `.venv`。用 `uv` 建独立 venv，避免 mediapipe 的
opencv/numpy 依赖影响 torch 训练环境：

```bash
cd D:/Projects/NRU
uv venv tmp/labels_env --python 3.12
uv pip install --python tmp/labels_env/Scripts/python.exe mediapipe

# 模型（约 3.58 MB）
mkdir -p runs/labels_baseline/model
curl -L -o runs/labels_baseline/model/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

实际解析到的包：

```text
Python 3.12.13
mediapipe==1.2.3
opencv-contrib-python==5.0.0.93
numpy==2.5.4
matplotlib==3.11.2
```

说明：

- mediapipe 1.2.3 已经移除 `mp.solutions`，只能用 Tasks API
  `mediapipe.tasks.python.vision.FaceLandmarker`；本文代码按 Tasks API 编写。
- 训练环境 `.venv` 仍只有 torch/numpy 等原依赖；`import mediapipe` 在 `.venv`
  会失败，`nru.labels` 因此做了惰性导入，普通测试不需要 mediapipe。
- 额外下载了 OpenCV YuNet `face_detection_yunet_2023mar.onnx` 作为侧脸检测的
  对照诊断（见 §7），不是主链路依赖。
- 所有抽取都在 CPU 上完成，5 段视频 + 4 张图总耗时约 10 秒，无 API、无费用。

## 2. 模型与输出格式

MediaPipe Face Landmarker 每帧返回：

1. 478 个归一化脸部 landmark；
2. 52 个 blendshape 分数：`_neutral` + 51 个 ARKit 名称；**没有 `tongueOut`**；
3. 4×4 facial transformation matrix（face → camera，row-major）。

`nru/labels/mediapipe_extractor.py` 的 `ExtractResult` / `labels.npz` 字段：

| key | 形状 | 含义 |
|---|---|---|
| `motion` | (T,18) | 18D Motion State，已 clamp |
| `arkit` | (T,52) | 52 维顺序与 `nru.motion.ARKIT_52` 一致，`tongueOut=0` |
| `head_deg` | (T,3) | 校准后的 (yaw,pitch,roll)，度 |
| `confidence` | (T,) | 该帧是否检到脸（1/0）；Tasks API 不暴露 detector score |
| `detected` | (T,) | 布尔 mask |
| `timestamps` | (T,) | 秒 |
| `pose_offset_deg` | (3,) | 减掉的中性头姿 |
| `blendshape_base` | (52,) | 减掉的 52 维中性分数 |
| `dim_names` / `arkit_names` | — | 顺序 |
| `fps` / `meta_json` | — | 元数据（检测率、校准模式、模型路径等） |

同时输出 `<stem>_curves.json`：18 维曲线、头姿曲线、confidence、逐维 min/max/mean/std。
没有做人脸时默认 `missing="zero"`（18D/52/头姿全 0，confidence=0）；可选
`missing="hold"` 保持上一帧，但 `detected` 仍为 False。

CLI：

```bash
tmp/labels_env/Scripts/python.exe -m nru.labels.cli \
  --input <mp4|png|dir> [更多文件...] \
  --out-dir runs/labels_baseline/clips \
  [--neutral-image data/teacher/b1/final/mingyue_b1_final.png] \
  [--pose-baseline none|first|median] \
  [--blendshape-baseline none|first|median] \
  [--missing zero|hold]
```

`scripts/label_extract.py` 是同一入口的薄包装。

## 3. 映射与校准

### 3.1 52 → 18D

完全复用 `nru.motion.arkit_to_motion`，未改 `nru/motion.py`：

- `eye_blink_*`、`brow_*`、`mouth_*`、`gaze_*` 按 spec 表映射；
- 头姿用 `arkit_to_motion(head_deg=...)`，尺度为 yaw/30、pitch/20、roll/20；
- 相机三维固定置 0（固定相机假设）；
- 每帧结果 `clamp_motion` + `validate_motion`。

### 3.2 头姿分解与符号

4×4 矩阵取 3×3 旋转块，按 `R = Rz(roll) @ Ry(yaw) @ Rx(pitch)` 分解：

```text
yaw   = asin(-R[2,0])
pitch = atan2(R[2,1], R[2,2])
roll  = atan2(R[1,0], R[0,0])
```

用 B2 灰模 driver 和旋转图片实测出的符号：

| 维 | MediaPipe 原始 | Motion State | 验证 |
|---|---|---|---|
| yaw | `+yaw_mp` | `-yaw_mp` | 灰模 driver +27° → MediaPipe -24.1°，取反后 +24.1° |
| pitch | `+pitch_mp` | `-pitch_mp` | driver 抬头 +0.12 → MediaPipe pitch 变小，取反后同向 |
| roll | `+roll_mp` | `+roll_mp` | B1 图顺时针转 10° → MediaPipe roll -10.8°，与“角色向左倾=负”一致 |

gimbal lock（|yaw|≈90°）时退化为 `pitch=atan2(-R[1,2],R[1,1])`、`roll=0`，保证不产生 NaN。

### 3.3 中性校准（必须）

MediaPipe 在二次元/风格化脸上有巨大的中性偏置。B1 正面图和 H3 正面帧的原始分数：

| blendshape | B1 正面 | H3 正面 | 说明 |
|---|---:|---:|---|
| `mouthPucker` | 0.843 | ~0.54 | 中性嘴被判成强力噘嘴 |
| `browOuterUpLeft` | 0.443 | ~0.44 | 中性眉被判成挑眉 |
| `browOuterUpRight` | 0.339 | ~0.34 | 同上 |
| `browInnerUp` | 0.275 | ~0.26 | 同上 |
| `eyeLookUpLeft` | 0.221 | ~0.22 | 中性眼被判成向上看 |
| `eyeLookUpRight` | 0.206 | ~0.21 | 同上 |

头姿也有固定 pitch 偏置：灰模约 +10.4°，B1 约 +15.6°，H3 约 +17.6°。这是
**人脸几何/模型拟合偏置，不是真实低头**，不能用一个全局常数修掉。

当前默认校准：

- **pose baseline**：视频取前 3 个检到脸的帧的中位数，从 yaw/pitch/roll 中减去；
  单张图默认 `none`（保留绝对姿态）。
- **blendshape baseline**：视频取前 3 个检到脸帧的逐维中位数 `base`，按
  `(raw - base) / max(1 - base, 0.15)` 映射，clamp 到 [0,1]。
  这样中性→0，原始 1.0→1.0；`0.15` 是防止 `base≈1` 时分母爆炸。
- 也支持 `--neutral-image` 用角色设定图做 per-character 校准。

实测：H3 剪辑用 **clip-first** 校准明显优于 B1 设定图校准。B1 的 pucker 中性
0.84 比 H3 的 0.54 高，用 B1 校准会把 H3 的正常嘴型减成 0，同时把轻微嘴型放大成
假 U：`b2_expression` 的 `mouth_u` max 从 clip-first 的 0.08 变成 B1-neutral 的 0.95。
因此默认 clip-first；B1 校准只作为“有干净角色正面图”时的可选方案，且需要人工复核。
B1-neutral 的对照结果留在 `runs/labels_baseline/clips_b1neutral/`，不作为主标签。

没有做时间低通滤波，保留原始逐帧噪声供 W2 决定；抖动统计见 §8。

## 4. 逐段结果

输出目录：`runs/labels_baseline/clips/`。完整 18 维 min/max/mean/std 在
`runs/labels_baseline/eval_summary.json`；下面列关键维。

### 4.1 `b2_expression_0`（124 帧，检测 124/124）

| dim | min | max | mean | std |
|---|---:|---:|---:|---:|
| `head_yaw` | -0.100 | +0.022 | -0.033 | 0.023 |
| `head_pitch` | -0.303 | +0.442 | +0.101 | 0.181 |
| `head_roll` | -0.468 | +0.118 | -0.034 | 0.109 |
| `eye_blink_l` | +0.000 | +0.204 | +0.012 | 0.029 |
| `eye_blink_r` | +0.000 | +0.085 | +0.002 | 0.010 |
| `eye_gaze_x` | -0.414 | +0.483 | -0.008 | 0.116 |
| `eye_gaze_y` | -0.258 | +0.155 | -0.022 | 0.052 |
| `mouth_open` | +0.000 | +0.232 | +0.042 | 0.059 |
| `mouth_smile` | +0.000 | +0.291 | +0.038 | 0.082 |
| `mouth_o` | +0.000 | +0.178 | +0.033 | 0.052 |
| `mouth_u` | +0.000 | +0.080 | +0.001 | 0.010 |

要点：

- yaw 全程只有 ±3°，H3 表情段确实没有明显转头；
- pitch/roll 有真实的小幅点头/侧倾（pitch -0.30..0.44）；
- 视频里 f22/f45 有闭眼、f34 有微笑、f78 有张嘴，但提取的 blink 仅 0.20/0.08、
  smile 0.29、f78 jawOpen 0.03：**幅度严重压缩**；
- `mouth_u` 很干净（≤0.08），说明 clip-first 校准把中性 pucker 压掉了。

### 4.2 `b2_head_turn_0`（124 帧，检测 124/124）

| dim | min | max | mean | std |
|---|---:|---:|---:|---:|
| `head_yaw` | -0.124 | +0.102 | -0.023 | 0.033 |
| `head_pitch` | -0.408 | +0.251 | +0.020 | 0.152 |
| `head_roll` | -0.156 | +0.103 | -0.012 | 0.050 |
| `eye_blink_l` | +0.000 | +0.402 | +0.021 | 0.082 |
| `eye_blink_r` | +0.000 | +0.345 | +0.009 | 0.045 |
| `eye_gaze_x` | -0.203 | +0.260 | +0.001 | 0.061 |
| `eye_gaze_y` | -0.498 | +0.181 | -0.017 | 0.097 |
| `mouth_open` | +0.000 | +0.057 | +0.007 | 0.013 |
| `mouth_smile` | +0.000 | +0.000 | +0.000 | 0.000 |
| `mouth_o` | +0.000 | +0.076 | +0.004 | 0.010 |
| `mouth_u` | +0.000 | +0.126 | +0.008 | 0.024 |

要点：driver 是 0→+0.9(27°)→0→-0.5→0，H3 输出 yaw 只有 -0.124..+0.102
（约 ±3.4°），与 G3 复核“H3 把 27° 偏航拉回正面”完全一致。这是提取器对 H3
行为的独立复测，而不是提取器失效：同一提取器在灰模 driver 上 yaw r=0.997。

### 4.3 `b2_camera_0`（124 帧，检测 123/124）

| dim | min | max | mean | std |
|---|---:|---:|---:|---:|
| `head_yaw` | -0.463 | +0.083 | -0.048 | 0.118 |
| `head_pitch` | -0.740 | +0.487 | -0.147 | 0.183 |
| `head_roll` | -0.124 | +0.185 | -0.024 | 0.070 |
| `eye_blink_l` | +0.000 | +0.402 | +0.017 | 0.061 |
| `eye_blink_r` | +0.000 | +0.064 | +0.010 | 0.015 |
| `eye_gaze_x` | -0.112 | +0.383 | +0.015 | 0.075 |
| `eye_gaze_y` | -0.303 | +0.238 | +0.031 | 0.088 |
| `mouth_open` | +0.000 | +0.064 | +0.003 | 0.009 |
| `mouth_smile` | +0.000 | +0.000 | +0.000 | 0.000 |
| `mouth_o` | +0.000 | +0.048 | +0.006 | 0.008 |
| `mouth_u` | +0.000 | **+0.968** | +0.360 | 0.380 |

要点：

- driver 头姿本应为 0，但相机环绕被提取成 `head_yaw=-0.463`（约 -14°）。
  单脸没有世界坐标，相机运动必然泄漏进头姿；**固定相机是硬前提**。
- `mouth_u` 在相机段大面积假阳性（mean 0.36，max 0.97），说明 pucker 分数对
  视角/透视很敏感，不能直接当 U 标签。
- 缺帧 48 是 H3 灰模泄漏段（0–47）结束后的过渡帧；该帧被 zero-fill，导致
  pitch 出现单帧大跳变（见 §8）。

### 4.4 `proxy_head_turn_1s`（124 帧，检测 124/124）

| dim | min | max | mean | std |
|---|---:|---:|---:|---:|
| `head_yaw` | -0.053 | +0.165 | +0.006 | 0.038 |
| `head_pitch` | -0.247 | +0.525 | +0.056 | 0.170 |
| `head_roll` | -0.141 | +0.124 | -0.026 | 0.046 |
| `eye_blink_l` | +0.000 | +0.395 | +0.010 | 0.048 |
| `eye_blink_r` | +0.000 | +0.153 | +0.004 | 0.020 |
| `eye_gaze_x` | -0.372 | +0.931 | +0.029 | 0.113 |
| `eye_gaze_y` | -0.601 | +0.206 | -0.005 | 0.099 |
| `mouth_open` | +0.000 | +0.140 | +0.010 | 0.023 |
| `mouth_smile` | +0.000 | +0.000 | +0.000 | 0.000 |
| `mouth_o` | +0.000 | +0.408 | +0.025 | 0.064 |
| `mouth_u` | +0.000 | +0.878 | +0.328 | 0.284 |

要点：yaw 仍然只有 ±5°，没有真正的 27° 转头；U/O 假阳性明显，gaze 也出现
不合理的 ±0.6~0.9，说明风格化眼睛上的 eyeLook 系列不可靠。

### 4.5 `static_pose_0`（124 帧，检测 124/124）

| dim | min | max | mean | std |
|---|---:|---:|---:|---:|
| `head_yaw` | -0.056 | +0.066 | +0.017 | 0.024 |
| `head_pitch` | -0.631 | +0.330 | -0.038 | 0.265 |
| `head_roll` | -0.100 | +0.064 | -0.027 | 0.031 |
| `eye_blink_l` | +0.000 | +0.206 | +0.008 | 0.032 |
| `eye_blink_r` | +0.000 | +0.107 | +0.003 | 0.014 |
| `eye_gaze_x` | -0.047 | +0.109 | +0.025 | 0.037 |
| `eye_gaze_y` | -0.069 | +0.387 | +0.054 | 0.100 |
| `mouth_open` | +0.000 | +0.139 | +0.016 | 0.032 |
| `mouth_smile` | +0.000 | +0.000 | +0.000 | 0.000 |
| `mouth_o` | +0.000 | +0.292 | +0.024 | 0.056 |
| `mouth_u` | +0.000 | +0.656 | +0.172 | 0.229 |

sanity check（驱动真值 head_yaw=0.9、mouth_open=0.9）：

- **yaw**：absmax=0.066（1.98°），mean=0.017 → 正确给出“低 yaw”，
  证明 H3 把静态 27° 姿态拉回了正面；这一项通过。
- **mouth_open**：max=0.139，mean=0.016，远低于 0.9。H3 输出在 f24 确实有
  可见张嘴（像素嘴部暗区与 jawOpen 的 best r=0.797 @ lag +1），所以时间形状对，
  但幅度只有 1/6。一部分是 H3 没达到 0.9，另一部分是 MediaPipe 对二次元嘴的
  幅度压缩；无论哪部分，**不能用 0.9 的标签训练**。
- `mouth_u` 0.656、`mouth_o` 0.292 是假阳性，说明静态正面也会被 pucker 偏置污染。

## 5. 与灰模驱动标签对比

### 5.1 同域上限：在灰模 driver 视频上重跑提取器

这是“估计器本身能做到多好”的上限，不是 H3 真值：

| dim | r@lag0 | 最优 r (lag) | driver max | 提取 max | 幅度比 |
|---|---:|---:|---:|---:|---:|
| `head_yaw` | +0.997 | +0.997 (0) | 0.900 | 0.815 | 0.91 |
| `head_pitch` | +0.945 | +0.945 (0) | 0.120 | 0.208 | 1.74 |
| `eye_blink_l` | +0.997 | +0.997 (0) | 1.000 | 0.308 | **0.31** |
| `eye_blink_r` | +0.939 | +0.939 (0) | 1.000 | 0.244 | **0.24** |
| `mouth_open` | +0.991 | +0.991 (0) | 0.700 | 0.700 | 1.00 |
| `mouth_smile` | +0.982 | +0.982 (0) | 0.950 | 0.783 | 0.82 |
| `mouth_o` | +0.944 | +0.944 (0) | 0.900 | 0.398 | **0.44** |
| `mouth_u` | +0.464 | +0.789 (-4) | 0.900 | 0.988 | 1.10 |
| `mouth_close` | +0.200 | +0.200 (0) | 0.850 | 0.009 | **0.01** |

解读：

- **头姿**：yaw 极好（r≈1.0，幅度 0.91），pitch 方向对但幅度高估 1.74×，roll
  在 driver 中为 0 无法验证；
- **jaw/smile**：同域非常好；
- **blink**：形状对但幅度只有真值的 1/4–1/3；
- **O**：幅度只有 0.44×；
- **U**：有 4 帧滞后且与其它嘴型混叠；
- **mouth_close**：几乎完全无效（0.01×）。

### 5.2 H3 前 1 秒 vs driver 前 1 秒（只做分布/指示性相关）

H3 时间被拉长/不对齐，不能把逐帧当逐帧真值。下表只用于看“方向/幅度量级”：

`b2_expression_0`（前 24 帧）：

| dim | r@0 | 最优 r (lag) | driver max | H3 max | 幅度比 |
|---|---:|---:|---:|---:|---:|
| `eye_blink_l` | -0.090 | -0.197 (-4) | 1.000 | 0.172 | 0.17 |
| `eye_blink_r` | -0.099 | +0.610 (-4) | 1.000 | 0.085 | 0.08 |
| `mouth_open` | +0.543 | +0.659 (-1) | 0.700 | 0.001 | 0.00 |
| `mouth_smile` | -0.185 | -0.211 (+3) | 0.950 | 0.021 | 0.02 |
| `mouth_o` | -0.098 | -0.120 (-4) | 0.900 | 0.004 | 0.00 |
| `mouth_u` | -0.063 | -0.086 (-6) | 0.900 | 0.009 | 0.01 |
| `mouth_close` | -0.169 | -0.257 (-6) | 0.850 | 0.000 | 0.00 |

`b2_head_turn_0`（前 24 帧）：

| dim | r@0 | 最优 r (lag) | driver max | H3 max | 幅度比 |
|---|---:|---:|---:|---:|---:|
| `head_yaw` | +0.671 | +0.894 (+3) | 0.900 | 0.124 | **0.14** |
| `head_pitch` | -0.198 | -0.883 (+5) | 0.120 | 0.184 | 1.53 |

解读：

- H3 表情段首秒还没有张嘴/微笑（H3 把 1 秒的 beats 摊到 5 秒），所以“首秒
  逐帧对比”天然失败；jaw 的 r=0.54 只是弱指示，不能当精度；
- H3 转头段首秒 yaw r=0.67、best r=0.89（+3 帧），说明 **H3 确实有与 driver
  同相的小幅转头**，但幅度只有 driver 的 14%（±3.4° vs 27°）。这是对 G3
  “头部偏航基本不跟随”的量化补充：不是完全没有，而是被压到 1/7。

### 5.3 全片像素事件相关（不是真值，只验证时间形状）

用 `b2_qa` 的像素曲线（嘴部暗区、眼蓝区、MAD、鼻尖位移）与提取标签做全片相关：

| clip | jawOpen vs mouth_dark | blinkL vs -eye_blue | smile vs MAD | yaw vs -nose_x |
|---|---:|---:|---:|---:|
| `b2_expression_0` | **+0.756** (lag -2) | +0.189 (-1) | +0.397 (+6) | +0.097 (-12) |
| `b2_head_turn_0` | +0.644 (0) | +0.228 (-6) | -0.502 (+6) | **-0.760** (-9) |
| `b2_camera_0` | +0.529 (+1) | -0.302 (+5) | +0.090 (-2) | +0.275 (0) |
| `static_pose_0` | **+0.797** (+1) | — | — | — |
| `proxy_head_turn_0` | +0.715 (-6) | — | — | — |

解读：

- **jaw 的时间形状是可信的**（0.53–0.80），问题在幅度；
- blink 与像素眼蓝区的相关只有 0.19–0.30，签名不稳定；
- smile 的相关不稳定（0.40 / -0.50 / 0.09），二次元嘴角变化与 MediaPipe 的
  mouthSmile 语义不一致；
- `b2_head_turn` 的 yaw 与 -nose_x 有 -0.76（lag -9），说明存在真实但很小的
  同相头动；`b2_expression`/`b2_camera` 的 yaw 与鼻子位移基本无关，符合“没有
  真转头/只有相机视差”的判断。

## 6. Gemini 图结果

| 图 | 检测 | yaw (deg) | pitch (deg, raw) | roll (deg) | mouth_open |
|---|---:|---:|---:|---:|---:|
| `gemini_pose/v1_0.png`（90° profile） | **否** | — | — | — | — |
| `gemini_yaw45_from_profile/v1_0.png` | **否** | — | — | — | — |
| `gemini_pose30/v1_0.png` | 是 | **-1.27** | -8.47 | -0.99 | 0.237 |
| `gemini_yaw30/v1_0.png` | 是 | **+0.19** | -17.59 | -0.78 | 0.001 |

90° profile 的检测尝试：

- `min_face_detection_confidence` = 0.5 / 0.3 / 0.2 / 0.1 / 0.05，全部 0 张脸；
- 裁剪脸部区域、镜像、缩小后加边、旋转 ±15°/±30°，全部 0 张脸；
- OpenCV YuNet（`face_detection_yunet_2023mar.onnx`）在 90° 和 45° profile 上
  也返回 0 张脸；YuNet 能检出 `gemini_pose30`，但检不出 `gemini_yaw30`。

结论：

1. **MediaPipe 无法给 90° profile 任何 yaw**。不是“接近 ±90°”，而是根本没有
   输出；`gemini_pose` 的 18D 全 0、confidence=0。视觉上这张图约 75–85° 侧脸，
   但 baseline 不能量化它。
2. 两张所谓“30°”图实际都接近正面：pose30 yaw=-1.27°，yaw30 yaw=+0.19°。
   这与 G3 复核“文本角度控制不可靠、输出仍接近正面”一致；MediaPipe 的 yaw
   判断与视觉一致。
3. 单张图的绝对 pitch 有 -8.5/-17.6° 的偏置（未做 pose baseline），说明
   **单图标签也必须给中性参考姿态**，否则 pitch 会整体偏。

## 7. 失败案例

| 案例 | 现象 | 影响 | 处理 |
|---|---|---|---|
| 90° 侧脸 | 0 张脸（confidence 0.05 也检不到；YuNet 也失败） | 无法给侧脸 18D，`gemini_pose` 全 0 | 侧脸必须由 W2/其它模型解决；H3 第一代只做正面/小角度 |
| 全遮挡 | 黑块盖脸后 0 张脸；blank 图 0 张脸 | 输出全 0 + confidence 0，安全 | `missing=zero`；下游按 mask 丢弃 |
| 闭眼 | 真值 blink=1.0 → 提取 0.24–0.31；H3 闭眼帧仅 0.08–0.20 | 眨眼标签不可训练 | 不能直接用；W2 需要专门监督/校准 |
| 张嘴 | 灰模真值 jawOpen=0.70 → 0.70（同域好）；H3 视觉张嘴 f78 → 0.03 | 二次元张嘴幅度严重压缩 | jaw 可做弱标签/事件检测，不能做强度真值 |
| O 型 | 同域幅度比 0.44；H3 多数帧 <0.18 | O 强度不可用 | 仅保留事件检测 |
| U 型 | 同域 lag -4；相机段假阳性 0.97；static 假阳性 0.66 | U 完全不可用 | 建议 W1 baseline 的 U 维直接置 0，交给 W2 |
| `mouth_close` | 同域 r=0.20、幅度比 0.01 | 不可用 | 置 0 或交给 W2 |
| 相机运动 | 相机环绕被提取成 head_yaw=-0.46；pitch 单帧跳 0.84 | 头姿/表情全部被视角污染 | W3 必须静态相机；QA 用背景位移剔除运动段 |
| 极端侧脸 | 约 >60–75° 逐渐检不到 | 侧脸覆盖断崖 | 不依赖 MediaPipe 做侧脸标签 |
| 低光/蓝光 | 检测率仍 99–100%，但 blendshape 中性偏置更大、U/O 假阳性 | 表情精度下降 | 用角色中性图校准；保留 confidence/质量标记 |
| 时间抖动 | yaw Δ 0.009–0.015/帧；pitch Δ 0.034–0.05/帧，最大 0.84；camera U Δ 0.063/帧，最大 0.92 | 直接训练会学到噪声 | W2 前做低通/One-Euro，评估滞后 |

## 8. 抖动统计（关键维，逐帧 |Δ|）

| clip | yaw mean/max | pitch mean/max | blinkL mean/max | jaw mean/max | U mean/max |
|---|---|---|---|---|---|
| `b2_expression_0` | 0.011 / 0.047 | 0.034 / 0.212 | 0.009 / 0.154 | 0.010 / 0.104 | 0.001 / 0.067 |
| `b2_head_turn_0` | 0.012 / 0.087 | 0.037 / 0.314 | 0.007 / 0.331 | 0.004 / 0.052 | 0.006 / 0.126 |
| `b2_camera_0` | 0.015 / 0.202 | 0.050 / **0.841** | 0.013 / 0.312 | 0.002 / 0.029 | 0.063 / **0.917** |
| `static_pose_0` | 0.009 / 0.062 | 0.051 / 0.283 | 0.004 / 0.150 | 0.005 / 0.069 | 0.046 / 0.553 |

pitch 的 0.84 单帧跳变来自 `b2_camera` 的缺帧 48（zero-fill）；U 的大跳变来自
pucker 对视角的敏感。建议 W2 前至少做 3–5 帧中值/低通，且对 `detected=False`
的帧做插值/丢弃，而不是 zero-fill 后直接训练。

## 9. 对 G3' 的结论

### 9.1 MediaPipe baseline 是否够用

**不够用作最终 18D 标签器。** 理由：

1. **幅度误差远大于 G3' 目标**。G3' 要求 Motion RMS ≤0.003–0.005（约 1dB）。
   MediaPipe 在灰模同域上 blink 幅度只有 0.24–0.31（误差 ~0.7），O 只有 0.44
   （误差 ~0.5），U 有 4 帧滞后且假阳性可达 0.97，mouth_close 基本为 0。
   这些不是靠平滑能修的。
2. **二次元域进一步退化**。H3 上 smile max 0.29（driver 0.95）、jaw 在明显
   张嘴帧只有 0.03、blink max 0.20–0.40；风格化眼睛/嘴的几何变化与真人
   blendshape 语义不一致。
3. **侧脸硬失败**。90° profile 完全检不到；如果第一代要覆盖 iPad 的 ±30°+
   转头，MediaPipe 不能提供侧脸标签。
4. **相机运动污染**。相机环绕被当成头 yaw；固定相机是硬前提。

**但它在以下用途足够好：**

- 正面/±30° 的头姿幅度/方向检测（yaw r=0.997、幅度 0.91，误差约 1–2°）；
- H3 QA：判断“有没有转头、转了多少度、是否只动嘴不动头”；
- jaw/smile 的事件级检测（时间形状 r≈0.7–0.8）；
- 初始化/弱标签：给 W2 提供 pose 先验和“有没有表情”的粗信号。

### 9.2 是否必须训练专用回归器

**必须。** 建议 W2 按以下口径推进：

1. **数据**：A1 灰模池 77,400 帧 + 精确 18D；这是唯一有逐帧真值的域。
2. **域随机化**：颜色/光照/风格/分辨率/压缩，向 H3 二次元域靠拢；可加
   MediaPipe landmark/pose 作为辅助输入特征，但**不要把 MediaPipe 输出当目标**。
3. **分组头**：头姿、眼、眉、嘴四组分开，blink/mouth 幅度单独加权；否则
   pose 的大误差会淹没表情。
4. **验证**：
   - 灰模留出帧应接近精确（这是回归器的上限）；
   - H3 帧用人工抽查 + 像素代理（mouth_dark、eye_blue、nose_x）做 sanity；
   - 侧脸用灰模 profile 帧（有真值）验证，不要用 Gemini 90°（无标签）。
5. **标签后处理**：中性校准（per-character/clip）、低通/One-Euro、缺失帧插值；
   这些应在 W1/W2 的共同口径里冻结，避免训练/运行时不一致。
6. **H3 数据门槛**：W3 必须静态相机；QA 拒绝背景运动段；第一代接受正面/小
   角度，侧脸由 W2 的灰模 profile 能力覆盖，而不是靠 MediaPipe 从 H3 反推。

### 9.3 建议的下一步

- 把 W1 的 `motion` 作为 **诊断标签**（不是训练真值）接到 W3 的 QA：
  - 统计每条 H3 自由表演的 head_yaw/pitch/roll 范围，确认覆盖；
  - 用 jaw/mouth_dark 相关检查“嘴是否真的动”；
  - 用 confidence/detected 检查遮挡与出画。
- W2 先用灰模 77k 帧训一个 18D 回归器，目标 RMS ≤0.005；H3 域只做
  域随机化 + 少量人工抽检，不追求 W1 的逐帧精度。
- 若 W2 在 H3 域仍 >0.01，按计划停止并改模型/数据，不要回到“用 MediaPipe
  标签直接训 asset”的路线。

## 10. 复现命令

```bash
# 1) 隔离环境 + 模型
uv venv tmp/labels_env --python 3.12
uv pip install --python tmp/labels_env/Scripts/python.exe mediapipe
curl -L -o runs/labels_baseline/model/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task

# 2) 5 段 H3 + 4 张 Gemini 图
tmp/labels_env/Scripts/python.exe -m nru.labels.cli \
  --input \
    data/teacher/b2/runs/b2_expression/b2_expression_0.mp4 \
    data/teacher/b2/runs/b2_head_turn/b2_head_turn_0.mp4 \
    data/teacher/b2/runs/b2_camera/b2_camera_0.mp4 \
    data/teacher/b2/tests/proxy_head_turn_1s/proxy_head_turn_0.mp4 \
    data/teacher/b2/tests/static_pose/static_pose_0.mp4 \
    data/teacher/b2/tests/gemini_pose/v1_0.png \
    data/teacher/b2/tests/gemini_yaw30/v1_0.png \
    data/teacher/b2/tests/gemini_pose30/v1_0.png \
    data/teacher/b2/tests/gemini_yaw45_from_profile/v1_0.png \
  --out-dir runs/labels_baseline/clips

# 3) 灰模 driver 上限
tmp/labels_env/Scripts/python.exe -m nru.labels.cli \
  --input \
    data/teacher/b2/drivers/b2_expression_1s.mp4 \
    data/teacher/b2/drivers/b2_head_turn_1s.mp4 \
    data/teacher/b2/drivers/b2_camera_1s.mp4 \
  --out-dir runs/labels_baseline/drivers

# 4) 评估
.venv/Scripts/python.exe scripts/label_eval.py

# 5) 测试
.venv/Scripts/python.exe -m pytest tests/test_labels.py -q
.venv/Scripts/python.exe -m pytest -q          # 全仓：183 passed, 1 skipped
```

## 11. 产出清单

| 路径 | 内容 |
|---|---|
| `nru/labels/mediapipe_extractor.py` | 抽取、头姿分解、校准、missing 策略、npz/json 输出 |
| `nru/labels/cli.py` | 单文件/批量 CLI |
| `scripts/label_extract.py` | CLI 包装 |
| `scripts/label_eval.py` | 与 driver/static/Gemini 的评估，生成 JSON+Markdown |
| `tests/test_labels.py` | 映射形状/范围、符号、校准、missing、CLI smoke、可选 mediapipe smoke |
| `runs/labels_baseline/clips/` | 5 段 H3 + 4 张 Gemini 的 `*_labels.npz` / `*_curves.json` |
| `runs/labels_baseline/drivers/` | 3 段灰模 driver 的提取结果（同域上限） |
| `runs/labels_baseline/model/` | `face_landmarker.task`、YuNet 诊断模型 |
| `runs/labels_baseline/eval_summary.json` | 全 18 维统计、driver 对比、抖动、像素相关 |
| `runs/labels_baseline/eval_summary.md` | 同上的可读版本 |

## 12. 阻塞与风险

- **无阻塞**：mediapipe 在 Windows/Python 3.12 可用，模型可下载，5 段视频全部跑通。
- **硬限制**：90° profile 检不到，任何依赖 MediaPipe 的侧脸标签路线都不可行。
- **已知偏差**：H3 与 driver 时间不对齐，本文所有 H3↔driver 对比只做分布/指示性
  相关，不作逐帧真值宣称。
- **环境隔离**：`tmp/labels_env` 与模型文件都在 `.gitignore` 的 `tmp/`、`runs/`
  下，不会进 git；复现需按 §10 重新下载模型。
- **未改核心**：未修改 `nru/motion.py`、`nru/models/student.py`、`nru/train.py`、
  `nru/data/dataset.py`，未提交 git，未删除旧数据。
