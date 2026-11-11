# A2 浮点基线学生验收

checkpoint: `runs\train_256_final\best.pth`

## 定量指标

| split | PSNR (dB) | SSIM | mask IoU | 样本数 |
|---|---:|---:|---:|---:|
| combo_test | 33.48 | 0.9471 | 0.9939 | 1200 |
| mocap_test | 35.84 | 0.9628 | 0.9974 | 600 |

## 18 维响应

| 维 | mean abs diff | max abs diff | changed fraction |
|---|---:|---:|---:|
| `head_yaw` | 0.00764 | 0.388 | 10.83% |
| `head_pitch` | 0.00530 | 0.380 | 9.07% |
| `head_roll` | 0.00894 | 0.400 | 11.02% |
| `eye_blink_l` | 0.00044 | 0.043 | 0.23% |
| `eye_blink_r` | 0.00043 | 0.043 | 0.22% |
| `eye_gaze_x` | 0.00089 | 0.047 | 0.79% |
| `eye_gaze_y` | 0.00075 | 0.035 | 0.39% |
| `brow_raise` | 0.00063 | 0.122 | 0.69% |
| `brow_furrow` | 0.00048 | 0.098 | 0.35% |
| `mouth_open` | 0.00060 | 0.071 | 0.63% |
| `mouth_smile` | 0.00050 | 0.035 | 0.30% |
| `mouth_frown` | 0.00062 | 0.047 | 0.50% |
| `mouth_o` | 0.00040 | 0.031 | 0.20% |
| `mouth_u` | 0.00043 | 0.078 | 0.17% |
| `mouth_close` | 0.00070 | 0.051 | 0.73% |
| `cam_orbit_x` | 0.06650 | 0.408 | 93.21% |
| `cam_orbit_y` | 0.03648 | 0.384 | 77.06% |
| `cam_distance` | 0.03403 | 0.392 | 60.16% |

## 结论

- 18 维中最小平均响应：`0.00040`；所有维均 > 0（若某维为 0 说明该参数未驱动）。
- 组合测试集与动捕测试集的 PSNR 见上表；A2 基本检查为 PSNR ≥ 30dB。
- 拼图与逐维 strip 在 `docs/results/a2_param_sweep/`。

## 训练数据与 512 版

- 256 最终版 `runs/train_256_final/best.pth` 在 **600 段训练池**上微调 3000 step（从 213 段 stage1 checkpoint 初始化），combo 33.48dB / mocap 35.84dB。
- 512 版 `runs/train_512/best.pth` 从 256 初始化，800 step 微调：

| split | PSNR (dB) | SSIM | mask IoU | 样本数 |
|---|---:|---:|---:|---:|
| combo_test | 33.86 | 0.9676 | 0.9897 | 300 |
| mocap_test | 36.47 | 0.9749 | 0.9927 | 300 |

512 版在 256 基础上小幅提升，证明“先 256 后 512”的流程成立。
