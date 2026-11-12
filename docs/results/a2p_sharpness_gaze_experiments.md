# A2+ 清晰度 / eye_gaze 实验报告（负结果）

日期：2026-11-11  
模型：`runs/a2p_512_final/best.pth`（真 512，combo 40.60dB / face 36.50dB）  
目的：在不改数据、不重训主干的前提下，用可选分支提升脸部高频细节、让虹膜产生可见的 gaze 位移。

**结论：两个目标都没有靠“小分支/后处理”达成。** 前几轮的 atlas/refiner/eye-warp 实验代码已删除；iris 层作为可选 scaffold 保留，实测见第 8 节。下面是可复现的数字和原因分析。

---

## 1. 基线

48 帧 `combo_test`，512×512，face/eye 均取 `regions.npz` 的逐帧框：

| 指标 | 基线 |
|---|---:|
| face PSNR | 36.499 dB |
| face Laplacian variance / GT | **0.781** |
| eye Laplacian variance / GT | **0.838** |
| gaze 虹膜质心位移 / GT（x+ / x− / y+ / y−） | **0.03 / 0.14 / 0.03 / 0.17** |

gaze 的真值虹膜位移只有约 2px；模型只有 0.1–0.3px，且方向不稳定。

## 2. 实验与结果

| 方案 | 参数量 | MAC/px | face PSNR (combo) | face Laplacian / GT | gaze 位移比 |
|---|---:|---:|---:|---:|---:|
| 基线 | — | 7,729 | 36.499 | 0.781 | 0.03–0.17 |
| canonical RGB 残差 atlas（512²，4k step） | +786k | +15 | **36.646** | 0.782 | 0.03–0.17 |
| 3×3 RGB refiner（MSE/L1，2.5k step） | +499 | +480 | 36.48 | 0.756 | — |
| 3×3 RGB refiner（grad×5，1.5k step） | +499 | +480 | 36.27 | **0.655** | — |
| 每眼 2D 平移 head（2k step） | +1k | +12 | 36.492 | 0.78 | 0.03–0.16 |

- **atlas**：PSNR +0.15dB（同 1,200 帧子集），mocap +0.35dB，但高频能量完全没有提高。它学到的是一张姿态无关的低频残差。
- **refiner**：MSE/L1 下 Laplacian 从 0.781 降到 0.756；把梯度损失加到 5× 反而降到 0.655。后处理只能平滑/放大已有边缘，不能恢复 3×3 邻域里没有的高频。
- **eye warp**：学到的偏移约 0.05–0.5px，方向与真值不一致；对 gaze 指标没有改善。

## 3. 为什么失败

### 3.1 清晰度

1. **条件均值**：MSE/L1 的最优解是给定输入下的条件均值。当前输入（36 维 motion + 全局 warp）不足以唯一确定虹膜/睫毛/牙齿的高频位置，模型选择“模糊但平均正确”的解。
2. **表示分辨率**：char 表 256² 覆盖整张 512 图，32px 的眼睛只有 16 texels，虹膜约 **4 texels**。一张 512² 的固定残差 atlas 不能改变这个事实；它只能补低频。
3. **对齐**：唯一位移通路是 16×16 全局 warp（一格 32px）。高频细节需要亚像素对齐，全局 warp 的误差先把细节抹掉，残差表再清晰也对不上。
4. **后处理的极限**：3×3 refiner 看不到邻域外的信息；训练目标若仍以 MSE/L1 为主，它会学成去噪/平滑。

### 3.2 gaze

- 真值要求虹膜相对眼白/眼睑做**局部位移**；当前结构只有**整张角色共用**的全局 warp。
- 让 char 表的眼睛区域做 2D 平移，移动的是 4-texel 的模糊虹膜，既没有清晰边界，也没有独立的眼白/眼睑层；学到的偏移很小且方向不稳。
- dyn basis 是**加性外观**，不是位移；它可以改变颜色，但不能让虹膜滑动。

## 4. 对通用架构的启示

这两个失败不是调参问题，而是**表示层**的问题：

- 单张全图 canonical 表 + 单张全局 warp + 全局低秩外观基，无法表达“局部、独立、可动”的部件（虹膜、下颌、触手、尾巴、手指）。
- 每加一个部件就加一个分支（eye/refiner/atlas）不可扩展；多角色、怪兽、场景互动会让分支数量爆炸。
- 正确的方向是把“**场景/实体/部件**”从渲染器里分离出来：
  - 场景 = 实体集合 + 关系；
  - 实体 = canonical 表示 + 关节/控制；
  - 渲染 = 共享的、entity-agnostic 的合成器。
- 具体到 NRU 的实时/INT8/FPGA 约束，优先考虑 **2.5D 分层 canonical 表示（LDI）**：每个实体若干 RGBA 层 + 每层一个局部变形场，按深度合成；怪兽只是不同拓扑的层集合，多角色只是多个实体槽位，场景互动是实体间的变换/接触/遮挡关系。自由视角需求变强时，再把层换成 3D Gaussian/point 表示，场景图和共享渲染器不变。

根治方向见本报告第 4 节；具体接口可在下一轮设计文档中冻结。

## 5. 保留的代码与产物

- 本报告：`docs/results/a2p_sharpness_gaze_experiments.md`
- 测量脚本（通用，不含实验模型分支）：
  - `scripts/a2p_sharpness.py`（face/eye Laplacian）
  - `scripts/a2p_gaze_metrics.py`（虹膜质心/眼框变化）
- 实验 run（`runs/` 被 gitignore，仅本机保留）：
  - `runs/a2p_512_detail_atlas`
  - `runs/a2p_512_refiner`
  - `runs/a2p_512_refiner_grad5`
  - `runs/a2p_512_eye_warp`
- 已删除：`face_detail` / `face_refiner` / `eye_warp` 模型分支及对应配置/测试；`nru/losses.py` 回到 `b563216`。
- 保留为可选 scaffold（默认关闭）：`nru/models/iris.py`、`configs/a2p_512_iris.yaml`、`configs/a2p_512_iris_ft.yaml`、`assets/iris_neutral.npz`；实测见第 8 节。`nru/models/student.py` / `nru/train.py` 只增加了 iris 集成和 `trainable_prefix`，旧 checkpoint 行为不变。

## 6. 复现测量

```bash
# 高频能量（face/eye Laplacian，48 帧）
.venv/Scripts/python.exe scripts/a2p_sharpness.py \
  --checkpoint runs/a2p_512_final/best.pth --data-root data/pool512 \
  --split combo_test --resolution 512 --max-samples 48

# 虹膜质心/gaze（sweep512）
.venv/Scripts/python.exe scripts/a2p_gaze_metrics.py \
  --checkpoint runs/a2p_512_final/best.pth --sweep data/sweep512
```

## 7. 下一步（建议）

1. **专用 iris 层**：2×64² RGBA canonical iris + 显式 gaze 变换 + 眼睑 aperture mask；只训 iris 层，再联合微调。目标：质心位移比 ≥0.7、gaze Δcorr ≥0.7、eye Laplacian ≥0.95。
2. **实体-场景图 + 分层 canonical 表示**：见第 4 节；这是支持多角色/怪兽/互动的根治方向，不是再加 eye/refiner 分支。
3. 不再在全局表/后处理 refiner 上投入；它们已经被证明只改善 PSNR，不改善高频。

---

## 8. iris 层实测（2026-11-11 晚，追加）

按第 7 节建议做了专用 iris 层原型：

- `nru/models/iris.py`：每只眼一张 **64×64 RGBA** canonical 眼纹理（从 `data/sweep512` neutral 眼框初始化），4 维 gaze head（36→4），瞳孔 iris mask，blink 缩放椭圆 aperture；合成到 base image。
- 参数量 **+32,916**，算力 **+60 MAC/px**；默认关闭，旧 checkpoint 不变。
- 资产：`assets/iris_neutral.npz`（`scripts/build_iris_asset.py` 生成）。

### 8.1 只训 gaze head（2k step，alpha=1.0）

| split | full PSNR | face PSNR |
|---|---:|---:|
| combo_test | 37.42 | **29.85** |
| mocap_test | 43.56 | 33.59 |

- face PSNR 从 36.50 掉到 **29.85**，眼区被 neutral 眼纹理覆盖，和姿态/表情不匹配。
- gaze 虹膜质心位移比只有 **0.08 / 0.07 / 0.02 / 0.04**（x+/x−/y+/y−），仍然几乎不动。

### 8.2 联合微调 texture + head（alpha=0.7，1.5k/2.5k step 停止）

- val face PSNR 从 32.84（500）→ 33.57（1000）→ **34.00（1500）**，仍比基线 36.50 低 **2.5dB**，继续训也只能缓慢恢复。
- 说明问题不是“纹理不够清晰”，而是**固定 canonical 眼框无法对齐每帧的眼睛位置/形状/眼睑**。

### 8.3 原因

1. 唯一的几何通路仍是 16×16 全局 warp（一格 32px），而眼睛框本身只有 32×31px；全局 warp 的误差足以让 64² 眼纹理错位 1–2px。
2. neutral 眼纹理不包含姿态/表情相关的眼睑、眼白阴影；固定贴图会“贴纸化”。
3. iris mask/aperture 是固定的；blink 只缩放 aperture，不能重建眼睑形状。
4. gaze head 只能平移纹理，不能修正贴图位置；位移和贴图误差混在一起，优化器选择不动。

### 8.4 结论

- **iris 层本身不是解法；必须配 per-eye 的屏幕空间/局部对齐**（预测眼中心、尺度、旋转，或从人脸 landmark 反推），再在该局部坐标系里做 iris 变换；并且 texture 要与 base 联合训练，而不是固定贴图。
- 当前 iris 代码保留为**默认关闭的实验 scaffold**（`nru/models/iris.py`、`configs/a2p_512_iris*.yaml`），不进入最终模型；`runs/a2p_512_iris` 的数字只作为负结果记录。
- 如果继续，优先级应是 **per-eye alignment head / 局部 warp**，而不是把 iris 纹理做得更大。

---

## 9. EyeAligner + 屏幕空间虹膜 warp（2026-11-11 晚，续）

第 8 节失败后，改成了两步：

1. **EyeAligner**：`motion (36) -> MLP -> 每眼 (cx,cy,w,h)`，直接用 `regions.npz` 的 `eye_l` / `eye_r` 框做 L1 监督。眼睛不再依赖 16×16 全局 warp 定位。
2. **屏幕空间虹膜 warp**：在预测眼框内对 **base 图像本身** 做局部位移（soft iris disc），不替换纹理；`eye_gaze_x/y` 直接接到位移量，另加一个零初始化的小残差头。这样不会引入“neutral 贴图”外观错误。

### 9.1 对齐精度（combo_test / mocap_test）

| split | center error | size error | corner error | IoU |
|---|---:|---:|---:|---:|
| combo_test | **0.60 px** | 0.61 px | 0.68 px | 0.924 |
| mocap_test | **0.22 px** | 0.20 px | 0.24 px | 0.970 |

对齐已经到亚像素级，不再是瓶颈。

### 9.2 画质 / gaze（对比 phase A final）

| 指标 | final | iris warp | 变化 |
|---|---:|---:|---:|
| combo PSNR | 40.601 | 40.406 | -0.20 dB |
| combo face PSNR | 36.499 | 36.133 | -0.37 dB |
| mocap PSNR | 48.463 | 47.666 | -0.80 dB |
| mocap face PSNR | 40.663 | 39.331 | -1.33 dB |
| face Laplacian / GT | 0.781 | **0.771** | -1.3% |
| eye Laplacian / GT | 0.838 | 0.817 | -2.5% |
| gaze x+ / x- | 0.03 / 0.14 | **0.57 / 0.67** | 明显改善 |
| gaze y+ / y- | 0.03 / 0.17 | **0.46 / 0.92** | 明显改善（y 的 GT 本身不稳定） |

- 当前正式测量的 Laplacian（48 帧 combo）：face **0.771**，eye **0.817**（见 `tmp/a2p/sharp_warp2.json`）。
- 参数量 22,403,443（+27,612），MAC/px 7,694（+60）。
- 训练只放开 `iris.aligner`（1,500 step，约 3 分钟）；纹理/残差头冻结/零初始化。
- 结论：**gaze 从“几乎不动”变成肉眼可见、方向正确**；代价是 combo face -0.37 dB、mocap face -1.33 dB，以及轻微高频损失。当前版本是可用原型，不是无回归的最终版。

### 9.3 仍存在的问题

1. 局部 warp 会重采样虹膜边缘，放大观察时能看到轻微拖影/暗边（`tmp/a2p/warp_final_pair.png`）。
2. warp mask 覆盖部分眼白/眼睑；mocap 的姿态变化更大，PSNR 回退也更明显。
3. y 方向 GT 质心位移本身不一致（y+ 和 y− 都向同一侧偏），当前直接映射按物理方向给位移，指标只能作参考。
4. 清晰度没有提升，反而略降；这一支解决的是 gaze，不是 sharpness。

### 9.4 下一步

- 把 mask 收窄到虹膜/瞳孔本体，并在 warp 后做局部高频补偿，目标：face PSNR 回退 ≤0.1 dB、eye Laplacian ≥0.95×GT。
- 或者改成“只提取虹膜环带 + 局部 sclera 修补”的 forward warp，避免整块眼白被重采样。
- sharpness 仍应回到独立的高频分支，不要和 gaze warp 混在一起。

当前工作配置：`configs/a2p_512_iris_warp.yaml`，checkpoint：`runs/a2p_512_iris_warp/best.pth`。默认关闭，旧 checkpoint 行为不变。

---

## 10. Stage-1 修复：收窄 warp mask + 软 gaze 响应（2026-11-11 晚）

### 10.1 诊断

把第 9 节的 checkpoint 与 `a2p_512_final` 逐帧对比后，回归主要不是 aligner，而是 **warp mask 本身**：

1. 资产 `iris_mask` 的中心在 64² 眼框纹理的 `(32, 27)`，而虹膜实际中心约 `(32, 36)`；圆盘半径 27 texels（约 13 px），虹膜半径只有约 9 px。mask 因此覆盖了上眼睑/眼白，并只覆盖虹膜的上半部分。
2. 回归集中在 **gaze 很小** 的帧：combo_test 240 帧子集里 198 帧 `|eye_gaze_x| < 0.05`，这些帧的 eye-box MSE 从 0.00163 升到 0.00215（+32%）；真正大 gaze 的帧反而略有改善。旧实现没有死区，0.05 的控制量也会产生约 0.16 px 的重采样。
3. y 方向的控制量在数据里噪声很大：`mocap_test` 内去均值后 GT 虹膜质心对 `eye_gaze_y` 的斜率只有 +0.69 px/unit、相关 0.19（combo 为 −4.56、−0.49），因此 y warp 在 mocap 上主要是引入误差。

### 10.2 修复

`nru/models/iris.py` / `nru/models/student.py` 新增默认关闭的选项：

- `iris_warp_mask: tight`：解析式虹膜椭圆（`center=(0.50,0.58)`，`radius=0.30`，feather 0.15×半径），不再使用宽大的资产 mask。
- `iris_warp_mask_union: true`：mask 与位移后的 mask 取并集。前缘不会被裁掉，后缘从虹膜后方采样眼白修补，避免“旧虹膜残留 + 新虹膜缺边”。
- `iris_gaze_soft_lo/hi`：平滑死区，`|gaze|<=lo` 不响应，`>=hi` 全响应；x 用 `(0.05,0.25)`，y 单独用 `(0.30,0.80)`（数据里 y 控制量噪声大）。
- x 位移提高到 0.28（GT 实测约 −2.8 px/unit），y 保持 0.20。旧配置/旧 checkpoint 完全不受影响。

### 10.3 结果（完整 1200 / 600 帧）

| 指标 | final 基线 | 旧 iris warp | 新 fix |
|---|---:|---:|---:|
| combo full PSNR | 40.601 | 40.406 | **40.668** |
| combo face PSNR | 36.499 | 36.133 | **36.542** |
| mocap full PSNR | 48.463 | 47.666 | **48.712** |
| mocap face PSNR | 40.663 | 39.331 | **40.976** |
| 48 帧 face Laplacian / GT | 0.781 | 0.771 | **0.782** |
| 48 帧 eye Laplacian / GT | 0.838 | 0.817 | **0.842** |
| gaze x+ / x− | 0.03 / 0.14 | 0.57 / 0.67 | **0.92 / 1.10** |
| gaze y+ / y− | 0.03 / 0.17 | 0.46 / 0.92 | **0.56 / 1.25** |
| aligner center error combo / mocap | — | 0.60 / 0.22 px | **0.53 / 0.25 px** |

- 新的四项 PSNR 全部 **高于** 基线；Laplacian 也不再回退。
- 代价：gaze x 有一定过冲（1.10×GT），y+ 只有 0.56；y− 的 GT 本身方向不一致，指标只看位移模长。
- 训练：只放开 `iris.aligner`，1,500 step（约 3 分钟，`runs/a2p_512_iris_fix`）；最佳 checkpoint 在 step 500，与冻结权重版本几乎一致。
- 配置：`configs/a2p_512_iris_fix.yaml`；checkpoint：`runs/a2p_512_iris_fix/best.pth`；证据 JSON：`tmp/a2p/fix_*.json`、`tmp/a2p/stage1_final_evidence.json`。
- 默认关闭；已验证旧 checkpoint（final 与 iris warp）在新代码下 CPU 输出逐 bit 相同，`pytest -q` 106 passed。
