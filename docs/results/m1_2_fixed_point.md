# M1.2 全定点通路

## 一句话结论

`sru.golden` 已作为 RTL 对照的唯一入口：视图变换、面片设置、切分、倒数、像素坐标、深度与 z-buffer 全部整数化；茶壶与圆环均可经 `--golden` 出图，亚像素坐标与浮点参考最大误差 0.0313 像素，两次运行逐字节一致，25 项测试全部通过。

## 运行命令

```bash
.venv/Scripts/python.exe -m sru.render --scene teapot --golden --out tmp/teapot_golden.png
# -> {"out": "tmp\\teapot_golden.png", "patches": 32, "patches_visible": 32,
#    "samples": 135200, "covered_pixels": 64259,
#    "samples_per_covered_pixel": 2.1, "dicer_bits": 63, "k_max": 6}

.venv/Scripts/python.exe -m sru.render --scene torus --golden --out tmp/torus_golden.png
# -> {"out": "tmp\\torus_golden.png", "patches": 1152, "patches_visible": 1152,
#    "samples": 4867200, "covered_pixels": 249190,
#    "samples_per_covered_pixel": 19.53, "dicer_bits": 63, "k_max": 6}

.venv/Scripts/python.exe -m pytest
# -> 25 passed
```

图复制到 `docs/images/m1_2_teapot.png`、`docs/images/m1_2_torus.png`。

## 实测数字

- 最大亚像素坐标误差：茶壶 0.0313 像素、圆环 0.0313 像素（均 < 1/16 像素）。
- 倒数单元：dense 抽样 + 边界上误差 0 ulp（上界 0.5 ulp，RECIP_FRAC=80）。
- 各级位宽：控制点/视图坐标 Q12；倒数 Q80；亚像素 4 位；深度 Q12；切分寄存器 65 位（bigint 回退）。
- 运行时间：茶壶 0.62 秒，圆环 25.05 秒（Python 参考实现）。
- 测试：25 项全部通过（原有 20 + 新增 5）。

![茶壶 golden](../images/m1_2_teapot.png)
![圆环 golden](../images/m1_2_torus.png)

## 没做到的部分 / 遗留

- 密度仍偏保守：圆环每被覆盖像素约 19.5 个采样，超出 M1.3 的 8 个预算；孔洞率与密度上界留给 M1.3。
- `choose_k` 为整数保守近似，与浮点参考的幂次可能不同，但误差测试使用 golden 自身幂次。
- 法线、G-buffer、着色未实现（M1.4）；当前可视化为深度灰度图。
- 性能为 Python 参考实现，RTL 吞吐需 M5 评估。

## 发现的计划书/规范问题

- 计划书 M1.2 验收要求「金模型里没有浮点运算」；本实现将浮点严格限制在 `sru.quantize`（离线量化）与 `sru.raster`（参考实现），`sru.golden` 通过 AST 静态检查。
- 倒数单元位宽取 80 位以保证亚像素误差 < 1/16；硬件实现需按此预算评估 DSP/ALM。