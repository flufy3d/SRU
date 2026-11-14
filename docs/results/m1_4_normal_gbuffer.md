# M1.4 法线与 G-buffer

## 一句话结论

> **M1.8（2026-11-14）**：可见性一级已改为微面元填充，本文数字是**点采样方式**下的历史结果；新数字见
> `docs/results/m1_8_microquad_golden.md`。


法线整帧通路已修好：根因是切向量在 z-buffer 之后被二次缩放归零；现改为在采样点发射时由切分器差分寄存器求切向量，
随 z-buffer 胜出写入 G-buffer。G-buffer 改为 64 位新格式（深度 16、法线八面体 2×9、patch_id 14、u/v 各 8），
patch_id 支持 ≥ 1 万片。golden 输出 Lambert 延迟着色图，茶壶明暗清楚（受光面亮、背光面暗）。

## 运行命令

```bash
.venv/Scripts/python.exe -m pytest tests/test_normal.py tests/test_gbuffer.py -q
.venv/Scripts/python.exe -m sru.render --scene teapot --golden --view shade --out docs/images/m1_4_teapot.png
.venv/Scripts/python.exe -m sru.render --scene torus --golden --view shade --out docs/images/m1_4_torus.png
.venv/Scripts/python.exe -m sru.render --scene teapot --golden --view normal --out docs/images/m1_4_teapot_normal.png
```

## 实测数字

- 块浮点有效位 T = 16（含符号）；T 对随机面片法线最大夹角（归一化后）：T=12 → 0.103°、T=14 → 0.0197°、T=16 → 0.00885°、T=18 → 0.00338°。
- rsqrt 单元：LUT 256 项 + 2 次牛顿，尾数 19 位；密集抽样最大相对误差 4.99e-6（< 2^-17）。
- 法线夹角（整帧，编码前定点法线 vs 浮点参考）：茶壶最大 0.0030°、99.9 分位 0.0027°、中位 0.0013°；
  圆环最大 0.0030°、99.9 分位 0.0027°、中位 0.0013°。
- 法线夹角（整帧，G-buffer 解码法线 vs 浮点参考）：茶壶最大 0.466°、99.9 分位 0.414°、中位 0.153°；
  圆环最大 0.463°、99.9 分位 0.428°、中位 0.161°。
- 退化点：按 `|Xu × Xv| < 1e-6 * max` 判定，茶壶/圆环均为 0 个。
- 八面体编码/解码往返：最大角度 0.703°（9 位）。
- G-buffer：64 位/像素，patch_id 14 位（≤ 16383），u/v 8 位（Q8，64 纹素 ×4）。
- 480000 像素 = 30.7 Mb。
- 着色图被覆盖像素亮度标准差：茶壶 50.5（8 位亮度）；法线可视化图不同颜色数：46114。
- 渲染耗时：茶壶 1.1s、圆环 5.3s（含着色）。

## 图

![茶壶着色](../images/m1_4_teapot.png)
![圆环着色](../images/m1_4_torus.png)
![茶壶法线](../images/m1_4_teapot_normal.png)

## 没做到的部分

- 延迟着色仍为单光源灰度 Lambert，材质差异化留待 M4。
