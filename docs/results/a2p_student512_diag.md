# A2+ 512 学生验收（人脸加权 / 逐维响应）

**总体结论：FAIL**（58/60 项通过，2 项 FAIL）

- checkpoint: `runs\a2p_512_final\best.pth`
- 数据: `data\pool512`，分辨率 512x512
- 模型: 22.376M 参数，7634 MACs/pixel
- 模型配置: `{"input_dim": 36, "z_dim": 16, "warp_grid": 16, "warp_scale": 0.15, "channels": 24, "char_table": [256, 256], "scene_table": [512, 512], "frame_hidden": 256, "pixel_hidden": 48, "resolution": [512, 512], "dyn_basis": 16, "dyn_table": 192, "dyn_window": [0.3, 0.27, 0.7, 0.7]}`
- 生成时间: 2026-11-11 14:46:18

判定全部基于未取整的原始浮点数；无法测量的项计为 FAIL。

## 1. 验收项

| 分组 | 项目 | 实测 | 阈值 | 结论 | 备注 |
|---|---|---:|---:|:---:|---|
| combo_test | full PSNR (dB) | 40.601 | >= 32 | PASS |  |
| combo_test | face-crop PSNR (dB) | 36.499 | >= 30 | PASS |  |
| combo_test | mask IoU | 0.99797 | >= 0.99 | PASS |  |
| mocap_test | full PSNR (dB) | 48.463 | >= 32 | PASS |  |
| mocap_test | face-crop PSNR (dB) | 40.662 | >= 30 | PASS |  |
| mocap_test | mask IoU | 0.99992 | >= 0.99 | PASS |  |
| response | dim 00 `head_yaw` face MAE | 0.06559 | >= 0.001 | PASS |  |
| response | dim 01 `head_pitch` face MAE | 0.06119 | >= 0.001 | PASS |  |
| response | dim 02 `head_roll` face MAE | 0.05987 | >= 0.001 | PASS |  |
| response | dim 03 `eye_blink_l` face MAE | 0.00660 | >= 0.001 | PASS |  |
| response | dim 04 `eye_blink_r` face MAE | 0.00633 | >= 0.001 | PASS |  |
| response | dim 05 `eye_gaze_x` face MAE | 0.00210 | >= 0.001 | PASS |  |
| response | dim 06 `eye_gaze_y` face MAE | 0.00115 | >= 0.001 | PASS |  |
| response | dim 07 `brow_raise` face MAE | 0.01677 | >= 0.001 | PASS |  |
| response | dim 08 `brow_furrow` face MAE | 0.01413 | >= 0.001 | PASS |  |
| response | dim 09 `mouth_open` face MAE | 0.02667 | >= 0.001 | PASS |  |
| response | dim 10 `mouth_smile` face MAE | 0.01128 | >= 0.001 | PASS |  |
| response | dim 11 `mouth_frown` face MAE | 0.00463 | >= 0.001 | PASS |  |
| response | dim 12 `mouth_o` face MAE | 0.00592 | >= 0.001 | PASS |  |
| response | dim 13 `mouth_u` face MAE | 0.00408 | >= 0.001 | PASS |  |
| response | dim 14 `mouth_close` face MAE | 0.01124 | >= 0.001 | PASS |  |
| response | dim 15 `cam_orbit_x` face MAE | 0.08947 | >= 0.001 | PASS |  |
| response | dim 16 `cam_orbit_y` face MAE | 0.07056 | >= 0.001 | PASS |  |
| response | dim 17 `cam_distance` face MAE | 0.06294 | >= 0.001 | PASS |  |
| response | dim 00 `head_yaw` model/GT face MAE | 1.011 | >= 0.5 | PASS |  |
| response | dim 01 `head_pitch` model/GT face MAE | 0.992 | >= 0.5 | PASS |  |
| response | dim 02 `head_roll` model/GT face MAE | 0.988 | >= 0.5 | PASS |  |
| response | dim 03 `eye_blink_l` model/GT face MAE | 1.316 | >= 0.5 | PASS |  |
| response | dim 04 `eye_blink_r` model/GT face MAE | 1.226 | >= 0.5 | PASS |  |
| response | dim 05 `eye_gaze_x` model/GT face MAE | 0.790 | >= 0.5 | PASS |  |
| response | dim 06 `eye_gaze_y` model/GT face MAE | 0.603 | >= 0.5 | PASS |  |
| response | dim 07 `brow_raise` model/GT face MAE | 1.164 | >= 0.5 | PASS |  |
| response | dim 08 `brow_furrow` model/GT face MAE | 1.128 | >= 0.5 | PASS |  |
| response | dim 09 `mouth_open` model/GT face MAE | 0.922 | >= 0.5 | PASS |  |
| response | dim 10 `mouth_smile` model/GT face MAE | 1.120 | >= 0.5 | PASS |  |
| response | dim 11 `mouth_frown` model/GT face MAE | 0.969 | >= 0.5 | PASS |  |
| response | dim 12 `mouth_o` model/GT face MAE | 0.793 | >= 0.5 | PASS |  |
| response | dim 13 `mouth_u` model/GT face MAE | 0.789 | >= 0.5 | PASS |  |
| response | dim 14 `mouth_close` model/GT face MAE | 0.978 | >= 0.5 | PASS |  |
| response | dim 15 `cam_orbit_x` model/GT face MAE | 0.982 | >= 0.5 | PASS |  |
| response | dim 16 `cam_orbit_y` model/GT face MAE | 0.988 | >= 0.5 | PASS |  |
| response | dim 17 `cam_distance` model/GT face MAE | 0.991 | >= 0.5 | PASS |  |
| response | dim 00 `head_yaw` delta corr vs GT | 0.953 | >= 0.5 | PASS |  |
| response | dim 01 `head_pitch` delta corr vs GT | 0.985 | >= 0.5 | PASS |  |
| response | dim 02 `head_roll` delta corr vs GT | 0.986 | >= 0.5 | PASS |  |
| response | dim 03 `eye_blink_l` delta corr vs GT | 0.915 | >= 0.5 | PASS |  |
| response | dim 04 `eye_blink_r` delta corr vs GT | 0.956 | >= 0.5 | PASS |  |
| response | dim 05 `eye_gaze_x` delta corr vs GT | 0.299 | >= 0.5 | **FAIL** |  |
| response | dim 06 `eye_gaze_y` delta corr vs GT | 0.241 | >= 0.5 | **FAIL** |  |
| response | dim 07 `brow_raise` delta corr vs GT | 0.978 | >= 0.5 | PASS |  |
| response | dim 08 `brow_furrow` delta corr vs GT | 0.974 | >= 0.5 | PASS |  |
| response | dim 09 `mouth_open` delta corr vs GT | 0.862 | >= 0.5 | PASS |  |
| response | dim 10 `mouth_smile` delta corr vs GT | 0.799 | >= 0.5 | PASS |  |
| response | dim 11 `mouth_frown` delta corr vs GT | 0.600 | >= 0.5 | PASS |  |
| response | dim 12 `mouth_o` delta corr vs GT | 0.742 | >= 0.5 | PASS |  |
| response | dim 13 `mouth_u` delta corr vs GT | 0.639 | >= 0.5 | PASS |  |
| response | dim 14 `mouth_close` delta corr vs GT | 0.766 | >= 0.5 | PASS |  |
| response | dim 15 `cam_orbit_x` delta corr vs GT | 0.912 | >= 0.5 | PASS |  |
| response | dim 16 `cam_orbit_y` delta corr vs GT | 0.988 | >= 0.5 | PASS |  |
| response | dim 17 `cam_distance` delta corr vs GT | 0.997 | >= 0.5 | PASS |  |

## 2. 定量指标

| split | 帧数 | PSNR | PSNR p10 | SSIM | mask IoU | face PSNR | face PSNR p10 | face SSIM | head PSNR | eye MAE | mouth MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| combo_test | 4800 | 40.601 | 31.754 | 0.9856 | 0.99797 | 36.499 | 30.543 | 0.9907 | 37.482 | 0.01954 | 0.01099 |
| mocap_test | 600 | 48.463 | 45.090 | 0.9969 | 0.99992 | 40.662 | 35.378 | 0.9910 | 41.989 | 0.00876 | 0.00867 |

PSNR/MAE 为逐帧平均（0..1 量程）；face/head = `regions.npz` 中逐帧框内像素；face SSIM 在重采样到 128x128 的人脸裁剪上计算；p10 = 逐帧第 10 百分位。

## 3. 18 维响应

- 中性人脸框 (x0,y0,x1,y1): 0.3648, 0.3267, 0.6352, 0.6611（来源：sweep regions.npz (neutral frame)）
- 真值 sweep: `data\sweep512`
- sweep 帧对真值：平均 PSNR 40.767 dB，平均 face PSNR 34.003 dB，最低 face PSNR 22.963 dB

face MAE = 中性人脸框内 mean |帧 − 中性帧|，速度 0；有符号维取 ±1 中较弱的一侧。「模型/真值」「Δ相关」（模型与真值变化图在人脸框内的相关系数，1 = 变化位置/方向正确）仅供参考，不参与判定。

| # | 维 | face MAE | +1 | −1 | 区域 | 区域 MAE | 真值 face MAE | 模型/真值 | Δ相关 | face PSNR | 结论 |
|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|:---:|
| 0 | `head_yaw` | 0.06559 | 0.06559 | 0.06763 | - | n/a | 0.06378 | 1.011 | 0.953 | 29.86 | PASS |
| 1 | `head_pitch` | 0.06119 | 0.07144 | 0.06119 | - | n/a | 0.06164 | 0.992 | 0.985 | 33.07 | PASS |
| 2 | `head_roll` | 0.05987 | 0.05987 | 0.06249 | - | n/a | 0.06062 | 0.988 | 0.986 | 34.46 | PASS |
| 3 | `eye_blink_l` | 0.00660 | 0.00660 | n/a | eye_l | 0.04502 | 0.00502 | 1.316 | 0.915 | 35.63 | PASS |
| 4 | `eye_blink_r` | 0.00633 | 0.00633 | n/a | eye_r | 0.05022 | 0.00516 | 1.226 | 0.956 | 38.01 | PASS |
| 5 | `eye_gaze_x` | 0.00210 | 0.00225 | 0.00210 | eye_l+eye_r | 0.00603 | 0.00266 | 0.790 | 0.299 | 30.99 | PASS |
| 6 | `eye_gaze_y` | 0.00115 | 0.00115 | 0.00161 | eye_l+eye_r | 0.00344 | 0.00190 | 0.603 | 0.241 | 33.05 | PASS |
| 7 | `brow_raise` | 0.01677 | 0.01677 | n/a | - | n/a | 0.01441 | 1.164 | 0.978 | 36.26 | PASS |
| 8 | `brow_furrow` | 0.01413 | 0.01413 | n/a | - | n/a | 0.01253 | 1.128 | 0.974 | 36.82 | PASS |
| 9 | `mouth_open` | 0.02667 | 0.02667 | n/a | mouth | 0.05921 | 0.02892 | 0.922 | 0.862 | 26.45 | PASS |
| 10 | `mouth_smile` | 0.01128 | 0.01128 | n/a | mouth | 0.02405 | 0.01007 | 1.120 | 0.799 | 34.46 | PASS |
| 11 | `mouth_frown` | 0.00463 | 0.00463 | n/a | mouth | 0.00977 | 0.00478 | 0.969 | 0.600 | 37.36 | PASS |
| 12 | `mouth_o` | 0.00592 | 0.00592 | n/a | mouth | 0.01132 | 0.00747 | 0.793 | 0.742 | 36.81 | PASS |
| 13 | `mouth_u` | 0.00408 | 0.00408 | n/a | mouth | 0.00814 | 0.00517 | 0.789 | 0.639 | 38.42 | PASS |
| 14 | `mouth_close` | 0.01124 | 0.01124 | n/a | mouth | 0.02346 | 0.01149 | 0.978 | 0.766 | 34.94 | PASS |
| 15 | `cam_orbit_x` | 0.08947 | 0.12119 | 0.08947 | - | n/a | 0.09109 | 0.982 | 0.912 | 22.96 | PASS |
| 16 | `cam_orbit_y` | 0.07056 | 0.07056 | 0.09551 | - | n/a | 0.07054 | 0.988 | 0.988 | 33.55 | PASS |
| 17 | `cam_distance` | 0.06294 | 0.06294 | 0.07080 | - | n/a | 0.06347 | 0.991 | 0.997 | 40.12 | PASS |

逐维拼图：`runs\a2p_512_final\a2p_acceptance\response\response_sheet.png`

## 4. 产物

- report: `D:\Projects\NRU\docs\results\a2p_student512.md`
- json: `D:\Projects\NRU\docs\results\a2p_student512.json`
- work_dir: `runs\a2p_512_final\a2p_acceptance`
- response_sheet: `runs\a2p_512_final\a2p_acceptance\response\response_sheet.png`
