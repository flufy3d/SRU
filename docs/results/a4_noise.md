# A4 标签噪声实验（汇总）

日期：2026-11-11  
模型：`runs/train_256_stage1/best.pth`（A2 浮点学生，combo 33.08dB / mocap 35.47dB）  
数据：`combo_test` 6 段、`mocap_test` 3 段，256×256，24fps

## 1. 结果

| 条件 | 幅度 | combo 下降 (dB) | mocap 下降 (dB) |
|---|---:|---:|---:|
| 干净 | - | 0（34.41dB） | 0（35.50dB） |
| Motion 高斯噪声 σ | 0.01 | 0.14 | 0.17 |
| | 0.02 | 0.51 | 0.62 |
| | 0.05 | 1.71 | 2.05 |
| | 0.10 | 3.42 | 4.04 |
| Motion 平滑抖动 σ | 0.01 | 0.13 | 0.16 |
| | 0.02 | 0.52 | 0.60 |
| | 0.05 | 1.73 | 2.17 |
| | 0.10 | 3.42 | 3.92 |
| 标签像素噪声 σ | 1/255 | 0.20 | 0.23 |
| | 2/255 | 0.74 | 0.86 |
| | 4/255 | 2.37 | 2.34 |
| 标签时间错位 | 1–8 帧 | ≈0 | ≈0 |

完整逐项表：`docs/results/a4_noise_combo.md`、`docs/results/a4_noise_mocap.md`。

## 2. 容忍度（以“下降 1dB”为阈值）

- **Motion State 误差**：σ ≈ **0.03**（归一化 18 维）。建议 B2/B3 把姿态/表情误差控制在 **0.02 以内**（约 0.5dB），最差不超过 0.03。
- **平滑抖动**：与高斯噪声同量级，σ ≤ 0.03。
- **标签像素噪声**：σ ≈ **2.5/255（1%）**；建议 H3 视频/压缩噪声控制在 ≤1%，超过 2% 会明显掉点。
- **时间对齐**：当前 combo/mocap 片段运动较平滑，1–8 帧错位 <0.1dB；但这是“学生输出偏软、对快速运动不敏感”的混合结果，不能据此放宽 B3。**建议仍按 <1 帧对齐**，并在 B2 用快速表情片段复测。
- **B2/B3 可接受标签误差（建议）**：
  - Motion State：每维误差 ≤ 0.02（RMS），峰值 ≤ 0.03。
  - 标签像素噪声：≤ 1%（σ ≤ 2.5/255）。
  - 帧对齐：≤ 1 帧；快速动作 ≤ 0.5 帧。

## 3. 观察与限制

1. **延迟项为 0 的原因**：当前 combo 片段多为慢速单/双维运动；mocap 片段虽来自真实 ARKit，但 24fps 下表情变化平滑，且 A2 学生尚未完全锐化，输出对 1–8 帧错位不敏感。这是一个**需要 B2 复测**的点，不应视为“延迟不敏感”的结论。
2. **模型偏软**：A2 在 33dB 时画面仍偏软，可能低估了真实学生对快速运动的敏感度。B2 应使用更锐利的教师数据和快速表情片段重做 A4。
3. **标签像素噪声的上限**：σ=2/255 时教师上限 42.1dB；σ=4/255 时上限 36.1dB，已经接近学生画质，掉点主要来自标签本身，不是模型。
4. **实验只用了 6+3 段**以控制时间；更大样本的数字可能略变，但趋势稳定。

## 4. 复现命令

```bash
.venv/Scripts/python.exe -m nru.noise_experiment \
  --checkpoint runs/train_256_stage1/best.pth \
  --root data/pool/combo_test --max-clips 6 \
  --out docs/results/a4_noise_combo.md --json-out docs/results/a4_noise_combo.json

.venv/Scripts/python.exe -m nru.noise_experiment \
  --checkpoint runs/train_256_stage1/best.pth \
  --root data/pool/mocap_test --max-clips 3 \
  --out docs/results/a4_noise_mocap.md --json-out docs/results/a4_noise_mocap.json
```
