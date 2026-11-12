# A4 标签噪声实验（汇总）

日期：2026-11-11  
模型：`runs/train_256_stage1/best.pth`（A2 浮点学生，combo 33.08dB / mocap 35.47dB）  
数据：`combo_test` 6 段、`mocap_test` 3 段，256×256，24fps

> **最终模型请看第 5 节**：2026-11-11 在 A2+ 512 模型上复测，噪声容忍度比本文件第 1–4 节的 256 结论收紧约 8–10 倍。B2/B3 预算使用第 5 节数字。第 1–4 节保留为 256 历史记录。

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

---

## 5. 512 / A2+ 模型（2026-11-11）

模型 `runs/a2p_512_final/best.pth`（A2+ 真 512，combo 40.60dB / mocap 48.46dB）。**第 1–4 节的 256 结论保留为历史记录，不再适用于最终 512 模型**：基线从 ~34dB 提到 45–48dB 后，同样的绝对扰动在 dB 上被放大，1dB 容忍度明显收紧。

测试：`combo_test` 6 段（干净 **45.13dB**，face 39.65）、`mocap_test` 3 段（干净 **47.87dB**，face 39.74），512×512。

### 5.1 Motion State 扰动（教师画面不变）

| 条件 | 幅度 | combo 全图下降 | combo face 下降 | mocap 全图下降 | mocap face 下降 |
|---|---:|---:|---:|---:|---:|
| 高斯噪声 σ | 0.01 | 4.56 | 6.37 | 5.68 | 6.84 |
| | 0.02 | 7.84 | 10.09 | 9.48 | 10.42 |
| | 0.05 | 12.63 | 15.25 | 15.02 | 15.62 |
| | 0.10 | 16.09 | 18.51 | 18.70 | 18.83 |
| 平滑抖动 σ | 0.01 | 4.63 | 6.61 | 5.73 | 6.94 |
| | 0.02 | 8.15 | 10.45 | 9.78 | 10.76 |
| | 0.05 | 12.96 | 15.69 | 15.23 | 15.86 |
| | 0.10 | 16.14 | 18.59 | 18.94 | 19.18 |
| 时间延迟 | 1 帧 | 0.39 | 0.69 | 0.92 | 1.07 |
| | 2 帧 | 0.91 | 1.47 | 1.76 | 2.05 |
| | 4 帧 | 1.70 | 2.63 | 2.49 | 2.91 |
| | 8 帧 | 2.78 | 4.17 | 3.06 | 3.65 |

### 5.2 标签像素噪声 / 标签错位

| 条件 | 幅度 | combo 全图下降 | combo face 下降 | mocap 全图下降 | mocap face 下降 |
|---|---:|---:|---:|---:|---:|
| 像素高斯 σ | 1/255 | 2.66 | 1.02 | 3.15 | 1.14 |
| | 2/255 | 5.86 | 2.62 | 6.95 | 2.78 |
| | 4/255 | 10.30 | 5.67 | 12.12 | 5.81 |
| 标签错位 | 1 帧 | 0.40 | 0.63 | 0.93 | 1.09 |
| | 2 帧 | 0.92 | 1.43 | 1.73 | 2.02 |
| | 4 帧 | 1.67 | 2.57 | 2.44 | 2.89 |
| | 8 帧 | 2.65 | 3.99 | 3.11 | 3.75 |

### 5.3 对 B2/B3 的新预算

以“下降 1dB”为阈值，按 MSE ∝ σ²（延迟按实测插值）从 0.01 档反推的近似值：

- **Motion State 误差**：σ ≈ **0.003–0.004**（全图），face 更严约 0.003。比 256 时代的 0.03 收紧约 8–10 倍。建议 B2/B3 每维 RMS 误差 ≤0.003，峰值 ≤0.005。
- **平滑抖动**：与高斯同量级，σ ≤0.003–0.004。
- **标签像素噪声**：全图 1dB 约 **0.5/255（0.2%）**；face 约 1/255。建议 H3 视频/压缩噪声 ≤0.2%，不要超过 0.5%。
- **时间对齐**：combo 1 帧 0.39/0.69dB，mocap 1 帧 0.92/1.07dB。**B3 必须 <1 帧，快速动作 <0.5 帧**；256 时代“1–8 帧 <0.1dB”的结论不适用于 512 锐利模型。
- **解释**：dB 降幅变大不代表模型变差，而是基线更高、画面更锐利；同样的绝对误差在 45dB 基线上比 34dB 基线上更显眼。B2/B3 的预算应按上表重做，不能沿用旧 256 数字。

复现命令见本节产物：

```bash
.venv/Scripts/python.exe -m nru.noise_experiment --mode eval \
  --checkpoint runs/a2p_512_final/best.pth --resolution 512 \
  --root data/pool512/combo_test --max-clips 6 \
  --jitter-sigmas 0.01 0.02 0.05 0.1 \
  --out docs/results/a4_noise_combo512.md --json-out docs/results/a4_noise_combo512.json
.venv/Scripts/python.exe -m nru.noise_experiment --mode eval \
  --checkpoint runs/a2p_512_final/best.pth --resolution 512 \
  --root data/pool512/mocap_test --max-clips 3 \
  --jitter-sigmas 0.01 0.02 0.05 0.1 \
  --out docs/results/a4_noise_mocap512.md --json-out docs/results/a4_noise_mocap512.json
```

产物：`docs/results/a4_noise_combo512.md`、`a4_noise_combo512.json`、`a4_noise_mocap512.md`、`a4_noise_mocap512.json`。

### 5.4 2026-11-12 复测（final vs iris-fix）

`a2p_512_final` 的 512 表已逐值复现。新增的 stage-1 iris-fix checkpoint 在同协议下**没有退化**：A4 的 9 段中 7 段与 final 逐值一致、2 段提升（+2.58 / +1.19 dB）。细网格实测把 Motion 1 dB 预算收紧到 face ≈0.0018 / 全图 ≈0.0026–0.0030（旧的反推值 0.003 偏松约 1.7×）；像素噪声 ≈0.46–0.52/255（与旧估计一致）；错位 face ≈0.90 帧。

完整表格、逐段配对证据与 B2/B3 预算见 `docs/results/a4_noise_512_recheck.md`。
