# A6 — 360° 高斯特征预研

自由视角预研：用 Blender 渲染 108 个 360° 视角，训练一个最小可训练的 3D Gaussian
feature splatting 模型，并接到 A2 的像素解码器上，实测高斯数量与每帧算力。

## 目录

```text
a6/
  render_orbit.py      Blender 360° 多视角渲染（36 az × 3 el, 256×256）
  verify_orbit.py      用 meta.json 的相机矩阵反投影 mesh，校验 mask/相机
nru/gauss/
  model.py             GaussianFeatureModel + 向量化 EWA splat + A2 解码器
  data.py              orbit 数据加载 / train-val 划分
  init.py              mesh 表面采样、尺度/quaternion/feature 初始化
  train.py             训练入口（输出 runs/a6_gauss）
  evaluate.py          重新加载 checkpoint 评估 / 导出预测图
data/gauss/orbit/
  views/000000.png …   108 张 RGB
  masks/000000.png …   108 张 mask
  meta.json            每视角内参/外参/时间
  mesh.npz             中立姿态 mesh（世界坐标）
runs/a6_gauss/
  best.pth             最优 checkpoint（val PSNR）
  metrics.json         最终指标 + 算力
  metrics.csv          训练曲线
  eval/                对比图 / contact sheet / curve
```

## 复现

```bash
# 1) 渲染 108 视角（约 40 s）
"D:/Tools/blender-4.5.16-windows-x64/blender.exe" -b assets/grey_model.blend \
  -P a6/render_orbit.py -- --out data/gauss/orbit --force

# 2) 校验相机与 mask（可选）
.venv/Scripts/python.exe a6/verify_orbit.py --root data/gauss/orbit \
  --views 1,19,37,55,73,91

# 3) 训练（A2 decoder 自动从 runs/*/best.pth 选 best_psnr 最高者）
.venv/Scripts/python.exe -m nru.gauss.train --out runs/a6_gauss \
  --data data/gauss/orbit --num-gaussians 20000 --feature-res 128 \
  --steps 2000 --batch-size 2

# 4) 重新评估
.venv/Scripts/python.exe -m nru.gauss.evaluate \
  --checkpoint runs/a6_gauss/best.pth --split val --save-images
```

只跑单视角构图检查：

```bash
blender -b assets/grey_model.blend -P a6/render_orbit.py -- \
  --out data/gauss/orbit_test --only 1
```

## 关键约定

- 相机：场景 50 mm 镜头 / 14 mm sensor，距离 2.2002 m，FOV 15.94°，256×256。
  `meta.json` 存 `world_to_camera`（`p_cam = R p_world + t`，-Z 前向，+Y 上）、
  `fx=fy=914.2857 px`、`cx=cy=128`。像素中心按 `(i+0.5)` 处理。
- 背景：隐藏 `NRU_Background`；RGB 是角色 + 世界环境灰底，mask 单独 1 sample 渲染。
- 小资产 SUBSURF 关闭；Human 保留 Armature + “Hide helpers” MASK。
- 高斯：position(3)、log_scale(3)、quaternion(4)、opacity logit(1)、feature(16)。
  表面采样按三角形面积加权；切向 σ = 5.13 mm（采样间距中位数），法向 σ = 0.2×切向。
- 渲染：128×128 特征 + alpha 的双线性上采样到 256，再送入 A2 `char_decoder`
  （16→32→32→3/4）；每个高斯固定 9×9 窗口，按半径不分桶、无 host 同步。
- 合成：order-independent soft-depth 加权平均
  `alpha = 1-exp(-Σ a_i)`、`feat = Σ a_i f_i / Σ a_i`；没有深度排序。
- 背面剔除：用高斯 local +Z 作为 surfel 法向，`dot(normal, camera-means) <= 0` 剔除。

## 已知限制

见 `docs/results/a6_gauss.md` 第 7 节。
